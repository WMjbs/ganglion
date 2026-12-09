"""Symbolic verification: prove a network matches the rules on *every* input without enumerating them.

The question asked to the CP-SAT solver is

    is there an (input, state) such that some output unit of the network differs from
    the unit the rules demand?

Everything is exact integer arithmetic:
  * inputs     -> bool vars (0/1), int vars with their declared range, one-hot bools for enums
  * rules      -> fire_i = cond_i AND no earlier condition holds; the expected unit e_k is pinned
                  by whichever rule fires (or keeps the state / takes the default)
  * network    -> each ReLU unit h = max(z, 0) with interval bounds; integer weights, so no rounding
  * mismatch   -> OR over units of (y_k != e_k)

INFEASIBLE means no such input exists: a proof over the whole input space.
A solution is a real counterexample; it is re-checked with the interpreter and a concrete forward pass.

Claims (cut points).  A network may carry lemmas about its hidden units (Network.claims, written by the
compiler): "unit j of layer l lies in [lo, hi]" or "this affine sum of layer l equals the rules' term
x*y / floor(t/d)".  Each is proved first, as its own small question over the model built so far, and only
then added as a constraint; an unproved claim is dropped.  So claims never weaken the proof, they only
split it: a 1e9-range product feeding a long division is hopeless as one question, easy as a chain.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .ast import (And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Program, Ref, domain_size, is_div,
                  key_from_json, lin_range, prod_split, term_range)
from .codec import DecodeError, decode, encode, encode_value, input_labels, output_labels
from .interp import step
from .network import Network
from .verify import Counterexample


@dataclass
class SymReport:
    status: str  # "proved" | "counterexample" | "unknown"
    space: int
    seconds: float
    example: Optional[Counterexample] = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "proved"

    def summary(self) -> str:
        if self.status == "proved":
            return (f"VERIFIED (symbolic): no input among all {self.space} cases makes the network differ "
                    f"from the rules - CP-SAT proof, {self.seconds:.1f}s" + (f"; {self.detail}" if self.detail else ""))
        if self.status == "counterexample":
            return f"FAILED (symbolic): found an input where the network differs ({self.seconds:.1f}s)"
        return f"UNKNOWN (symbolic): solver stopped without an answer ({self.detail}, {self.seconds:.1f}s)"


def _space(prog: Program) -> int:
    n = 1
    for v in prog.inputs + prog.states:
        n *= domain_size(v.type)
    return n


BOUND_LIMIT = 1 << 40  # hidden-unit interval bounds past this are re-derived by the solver
KEEP_LIMIT = 1 << 60  # ... and kept as they are when no smaller bound holds, up to this


class _GiveUp(Exception):
    """No answer in this run (time, or a hidden unit no solver bound fits): the result is "unknown"."""


def symbolic_verify(prog: Program, net: Network, time_limit: float = 300.0, workers: int = 8,
                    log=None, infer: bool = True) -> SymReport:
    """`log`: optional callable(str) for progress (claims, sub-questions).
    `infer`: a network without valid claims (hand-made, shrunk) gets claims guessed from samples
    (infer.py); like every claim they are proved before use, and dropped if they fail."""
    t0 = time.time()
    guessed = 0
    if infer and not net.valid_claims():
        from .infer import infer_claims
        net = Network(net.input_labels, net.output_labels, net.layers)
        net.set_claims(infer_claims(prog, net))
        guessed = len(net.claims)
        if log:
            log(f"no claims: {guessed} guessed from samples ({time.time() - t0:.1f}s)")
    try:
        r = _symbolic_verify(prog, net, time_limit - (time.time() - t0), workers, log)
    except _GiveUp as e:
        return SymReport("unknown", _space(prog), time.time() - t0, detail=str(e))
    r.seconds = time.time() - t0
    if guessed and r.status == "proved":
        r.detail = f"{guessed} claims guessed from samples; " + r.detail
    return r


def _symbolic_verify(prog: Program, net: Network, time_limit: float, workers: int, log) -> SymReport:
    from ortools.sat.python import cp_model

    if net.input_labels != input_labels(prog) or net.output_labels != output_labels(prog):
        raise ValueError("network inputs/outputs do not match the program's layout")
    t0 = time.time()
    m = cp_model.CpModel()
    TRUE = m.NewConstant(1)

    # ------------------------------------------------------------ inputs and states
    var = {}      # name -> CP-SAT handle (BoolVar, IntVar, or {value: BoolVar} for enums)
    units = []    # network input units as (expr, lo, hi)
    for v in prog.inputs + prog.states:
        t = v.type
        if isinstance(t, BoolT):
            b = m.NewBoolVar(v.name)
            var[v.name] = b
            units.append((b, 0, 1))
        elif isinstance(t, IntT):
            x = m.NewIntVar(t.lo, t.hi, v.name)
            var[v.name] = x
            units.append((x, t.lo, t.hi))
        else:
            hot = {val: m.NewBoolVar(f"{v.name}={val}") for val in t.values}
            m.AddExactlyOne(hot.values())
            var[v.name] = hot
            units += [(hot[val], 0, 1) for val in t.values]

    # ------------------------------------------------------------ products x*y
    prods = {}
    types_ = {v.name: v.type for v in prog.inputs + prog.states}

    def term(key):
        if isinstance(key, str):
            return var[key]
        if is_div(key) and key not in prods:  # floor: d*q <= t <= d*q + d - 1
            _, terms, const, d = key
            lo, hi = term_range(key, types_)
            q = m.NewIntVar(lo, hi, "")
            t = sum(c * term(n) for n, c in terms) + const
            m.Add(d * q <= t)
            m.Add(t <= d * q + d - 1)
            prods[key] = q
        if key not in prods:
            # x*y spelled out over the bits of the factor with the smaller range:
            #   y - lo_y = sum 2^k b_k,  x*y = lo_y*x + sum 2^k z_k,  z_k = b_k ? x : 0
            # (CP-SAT's own multiplication constraint stalls on ranges like 30000 x 10000)
            # x*y*z: y the narrowest factor, x the product of the others (a term itself)
            x, y = prod_split(key, types_)
            ty = types_[y]
            lo, hi = term_range(key, types_)
            p = m.NewIntVar(lo, hi, "")
            zs = [partial(y, ty.lo, k, x) for k in range(len(bits_of(y, ty.lo)))]
            m.Add(p == ty.lo * term(x) + sum((1 << k) * z for k, z in enumerate(zs)))
            prods[key] = p
        return prods[key]

    bit_cache = {}

    def bits_of(key, lo):
        """Bool vars b_k with term(key) - lo = sum 2^k b_k (the term must be >= lo)."""
        if (key, lo) not in bit_cache:
            tlo, thi = term_range(key, types_)
            if tlo < lo:
                raise ValueError("bits below the term's range")
            bits = [m.NewBoolVar("") for _ in range((thi - lo).bit_length())]
            m.Add(sum((1 << k) * bk for k, bk in enumerate(bits)) == term(key) - lo)
            bit_cache[(key, lo)] = bits
        return bit_cache[(key, lo)]

    def partial(key, lo, k, x):
        """bit k of (term(key) - lo), times term x (a variable, or a product of variables)."""
        if (key, lo, k, x) not in bit_cache:
            bk, (xlo, xhi) = bits_of(key, lo)[k], term_range(x, types_)
            z = m.NewIntVar(min(0, xlo), max(0, xhi), "")
            m.Add(z == term(x)).OnlyEnforceIf(bk)
            m.Add(z == 0).OnlyEnforceIf(bk.Not())
            bit_cache[(key, lo, k, x)] = z
        return bit_cache[(key, lo, k, x)]

    # ------------------------------------------------------------ rule conditions
    def lit(e):
        """A literal that is true exactly when condition e holds."""
        if isinstance(e, Ref):
            return var[e.name]
        if isinstance(e, Not):
            return lit(e.expr).Not()
        if isinstance(e, (And, Or)):
            items = [lit(x) for x in e.items]
            t = m.NewBoolVar("")
            if isinstance(e, And):
                m.AddBoolAnd(items).OnlyEnforceIf(t)
                m.AddBoolOr([i.Not() for i in items]).OnlyEnforceIf(t.Not())
            else:
                m.AddBoolOr(items).OnlyEnforceIf(t)
                m.AddBoolAnd([i.Not() for i in items]).OnlyEnforceIf(t.Not())
            return t
        if isinstance(e, LinCmp):
            h = sum(c * term(n) for n, c in e.terms)
            t = m.NewBoolVar("")
            if e.op == ">=":
                m.Add(h >= e.const).OnlyEnforceIf(t)
                m.Add(h < e.const).OnlyEnforceIf(t.Not())
            else:
                same = e.op == "=="
                m.Add(h == e.const).OnlyEnforceIf(t if same else t.Not())
                m.Add(h != e.const).OnlyEnforceIf(t.Not() if same else t)
            return t
        assert isinstance(e, Cmp)
        t_ = prog.var(e.name).type
        h = var[e.name]
        if isinstance(t_, EnumT):
            b = h[e.value]
            return b if e.op == "==" else b.Not()
        if isinstance(t_, BoolT):
            same = h if e.value else h.Not()
            return same if e.op == "==" else same.Not()
        c = e.value
        t = m.NewBoolVar("")
        pos, neg = {
            "==": (lambda: m.Add(h == c), lambda: m.Add(h != c)),
            "!=": (lambda: m.Add(h != c), lambda: m.Add(h == c)),
            "<": (lambda: m.Add(h < c), lambda: m.Add(h >= c)),
            "<=": (lambda: m.Add(h <= c), lambda: m.Add(h > c)),
            ">": (lambda: m.Add(h > c), lambda: m.Add(h <= c)),
            ">=": (lambda: m.Add(h >= c), lambda: m.Add(h < c)),
        }[e.op]
        pos().OnlyEnforceIf(t)
        neg().OnlyEnforceIf(t.Not())
        return t

    fires = []  # (literal, rule or None for "no rule fired")
    not_yet = TRUE
    for r in prog.rules:
        c = TRUE if r.cond is None else lit(r.cond)
        f = m.NewBoolVar("")
        m.AddBoolAnd([c, not_yet]).OnlyEnforceIf(f)
        m.AddBoolOr([c.Not(), not_yet.Not()]).OnlyEnforceIf(f.Not())
        fires.append((f, r))
        nxt = m.NewBoolVar("")
        m.AddBoolAnd([c.Not(), not_yet]).OnlyEnforceIf(nxt)
        m.AddBoolOr([c, not_yet.Not()]).OnlyEnforceIf(nxt.Not())
        not_yet = nxt
        if r.cond is None:
            break
    fires.append((not_yet, None))

    # ------------------------------------------------------------ expected output units
    # (unit lists per declared output/state, built from the codec so the layout always matches)
    expected = []
    state_units = {}
    pos = 0
    for v in prog.inputs + prog.states:
        n = len(encode_value(v.type, _any_value(v.type)))
        state_units[v.name] = units[pos:pos + n]
        pos += n

    types = {v.name: v.type for v in prog.inputs + prog.states}

    def clamped(x, t):
        """min(max(sum(coef * var) + const, lo), hi) as a CP-SAT variable."""
        rlo, rhi = lin_range(x.terms, x.const, types)
        raw = m.NewIntVar(rlo, rhi, "")
        m.Add(raw == sum(c * term(n) for n, c in x.terms) + x.const)
        up = m.NewIntVar(max(rlo, t.lo), max(rhi, t.lo), "")
        m.AddMaxEquality(up, [raw, t.lo])
        out = m.NewIntVar(t.lo, t.hi, "")
        m.AddMinEquality(out, [up, t.hi])
        return out

    def pin(evars, fire, vec_or_exprs):
        for ev, target in zip(evars, vec_or_exprs):
            m.Add(ev == target).OnlyEnforceIf(fire)

    for kind, decls in (("output", prog.outputs), ("state", prog.states)):
        for v in decls:
            n = len(encode_value(v.type, _any_value(v.type)))
            lo, hi = (v.type.lo, v.type.hi) if isinstance(v.type, IntT) else (0, 1)
            evars = [m.NewIntVar(lo, hi, "") for _ in range(n)]
            for f, r in fires:
                assigns = r.assigns if r is not None else {}
                if v.name in assigns and isinstance(assigns[v.name], LinExpr):
                    pin(evars, f, [clamped(assigns[v.name], v.type)])
                elif v.name in assigns:
                    pin(evars, f, encode_value(v.type, assigns[v.name]))
                elif kind == "output":
                    pin(evars, f, encode_value(v.type, v.default))
                else:  # unset state keeps its value
                    pin(evars, f, [u[0] for u in state_units[v.name]])
            expected += evars

    # ------------------------------------------------------------ second opinion
    from . import crosscheck
    z3_before = dict(crosscheck.STATS)

    def confirm(sub, limit=None) -> bool:
        """Every INFEASIBLE a proof rests on is asked again of Z3 (crosscheck.py): CP-SAT 9.15 has
        answered INFEASIBLE on satisfiable models with big coefficients."""
        left = time_limit - (time.time() - t0)
        return crosscheck.confirm_infeasible(sub, max(5.0, min(left, limit or left)))

    # ------------------------------------------------------------ network forward pass
    def tighten(z, lo, hi):
        """Interval bounds compound through chains like long division's remainders (r - c*[r >= c]
        sees the two step neurons as independent) and can pass int64.  Prove smaller bounds instead.
        Only "no such input" (INFEASIBLE) answers are used: B is a bound once `z >= B + 1` is infeasible.
        (Asking CP-SAT to maximize z was tried first: with objectives this large it returned a wrong
        bound, 2,097,151 where z reaches 8,437,733, which silently cut real inputs out of the model.)"""
        out = []
        for sense, keep in ((1, hi), (-1, lo)):
            if abs(keep) <= BOUND_LIMIT:
                out.append(keep)
                continue
            found = None
            for k in range(0, 63, 2):  # B = 1, 4, 16, ...: the first proven bound is within 4x of the truth
                B = (1 << k) - 1
                if B >= abs(keep):
                    break
                if time.time() - t0 > time_limit:
                    raise _GiveUp(f"time limit while bounding hidden units (layer {cur_layer[0]})")
                sub = m.clone()
                sub.Add(sense * z >= B + 1)
                s = cp_model.CpSolver()
                s.parameters.num_workers = workers
                s.parameters.max_time_in_seconds = max(10.0, time_limit / 20)
                if s.Solve(sub) == cp_model.INFEASIBLE and confirm(sub):
                    found = B
                    break
            if found is None:
                # no smaller bound: the unit really is that large (water, optimized: -3e7 * relu(q - 1e7) + q
                # reaches -6e14).  The interval bound is true, so it stays - as long as CP-SAT can hold it.
                if abs(keep) <= KEEP_LIMIT:
                    out.append(keep)
                    continue
                raise _GiveUp(f"could not bound a hidden unit (layer {cur_layer[0]}, interval {lo}..{hi}): "
                              "no bound below 2^60 was proved")
            m.Add(sense * z <= found)
            out.append(found if sense > 0 else -found)
        return out[1], out[0]

    # ------------------------------------------------------------ claims
    # first each claim in its own small model (cutpoint.py); what is proved there is added below without
    # asking again, the rest is asked inside this model as before
    local_ok = set()
    if net.valid_claims():
        from .cutpoint import prove_claims
        listed = net.valid_claims()
        local_ok = {id(listed[i]) for i in prove_claims(prog, net, time_limit / 2, workers, log)}
    claims = {}
    for c in net.valid_claims():
        claims.setdefault(c.get("layer"), []).append(c)
    tally = {"proved": 0, "dropped": 0}

    def holds(violations) -> bool:
        """True when none of the given constraints can hold (each one checked alone)."""
        for v in violations:
            left = time_limit - (time.time() - t0)
            if left <= 1:
                return False
            sub = m.clone()
            sub.Add(v)
            s = cp_model.CpSolver()
            s.parameters.num_workers = workers
            s.parameters.max_time_in_seconds = min(left, max(5.0, time_limit / 10))
            s.parameters.linearization_level = 2
            if s.Solve(sub) != cp_model.INFEASIBLE or not confirm(sub):
                return False
        return True

    def pre_range(li, j, z, lo, hi):
        """A range claim on ReLU unit (li, j) checked on its input z *before* the unit gets a variable:
        post in [clo, chi] means z <= chi, and z >= clo when clo > 0.  Interval arithmetic sees
        r - c*a + c*b (a - b a bit, c ~ 1e9) as ~1e18 wide; a variable with that domain overflows
        CP-SAT's int64 checks one layer later, so the proven bound must come first."""
        if isinstance(z, int):
            return lo, hi
        for c in range_at.get((li, j), []):
            done.add(id(c))
            try:
                clo, chi = int(c["lo"]), int(c["hi"])
            except (KeyError, TypeError, ValueError):
                tally["dropped"] += 1
                continue
            nlo = max(lo, clo if clo > 0 else lo)
            nhi = min(hi, chi)
            if (nlo, nhi) == (lo, hi):
                continue
            ok = nlo <= nhi and (id(c) in local_ok or
                                 holds(([z >= nhi + 1] if nhi < hi else []) + ([z <= nlo - 1] if nlo > lo else [])))
            tally["proved" if ok else "dropped"] += 1
            if log:
                log(f"claim layer {li} range {j} (pre): {'proved' if ok else 'dropped'} at {time.time() - t0:.1f}s")
            if ok:
                m.Add(z <= nhi)
                m.Add(z >= nlo)
                lo, hi = nlo, nhi
        return lo, hi

    range_at, done = {}, set()
    for li_, cs in claims.items():
        for c in cs:
            if c.get("kind") == "range" and isinstance(c.get("unit"), int):
                range_at.setdefault((li_, c["unit"]), []).append(c)

    def use_claims(li, nxt):
        for c in claims.get(li, []):
            if id(c) in done:
                continue
            try:
                if c["kind"] == "range":
                    j = int(c["unit"])
                    e, lo, hi = nxt[j]
                    nlo, nhi = max(lo, int(c["lo"])), min(hi, int(c["hi"]))
                    if (nlo, nhi) == (lo, hi):
                        continue  # nothing new
                    if nlo > nhi:
                        raise ValueError("empty range")
                    ok = id(c) in local_ok or holds(([e >= nhi + 1] if nhi < hi else []) + ([e <= nlo - 1] if nlo > lo else []))
                    if ok:
                        m.Add(e <= nhi)
                        m.Add(e >= nlo)
                        nxt[j] = (e, nlo, nhi)
                elif c["kind"] == "term":
                    e = sum(int(w) * nxt[int(j)][0] for j, w in c["coef"]) + int(c["const"])
                    want = term(key_from_json(c["term"]))
                    ok = id(c) in local_ok or holds([e - want >= 1, want - e >= 1])
                    if ok:
                        m.Add(e == want)
                elif c["kind"] == "bit":
                    e = sum(int(w) * nxt[int(j)][0] for j, w in c["coef"]) + int(c["const"])
                    key, lo_ = key_from_json(c["term"]), int(c["lo"])
                    k = int(c["k"])
                    if not 0 <= k < len(bits_of(key, lo_)):
                        want = 0
                    elif "times" in c:
                        times = key_from_json(c["times"])
                        if is_div(times) or any(not isinstance(types_.get(n), IntT)
                                                for n in ((times,) if isinstance(times, str) else times)):
                            raise ValueError("times needs int variables (or their product)")
                        want = partial(key, lo_, k, times)
                    else:
                        want = bits_of(key, lo_)[k]
                    ok = id(c) in local_ok or holds([e - want >= 1, want - e >= 1])
                    if ok:
                        m.Add(e == want)
                else:
                    ok = False
            except (KeyError, IndexError, TypeError, ValueError):
                ok = False
            tally["proved" if ok else "dropped"] += 1
            if log:
                log(f"claim layer {li} {c.get('kind')} {c.get('unit', c.get('term'))}: "
                    f"{'proved' if ok else 'dropped'} at {time.time() - t0:.1f}s")

    cur = units
    cur_layer = [None]
    for li, layer in enumerate(net.layers):
        cur_layer[0] = li
        nxt = []
        for j in range(layer.W.shape[0]):
            terms, lo, hi = [], int(layer.b[j]), int(layer.b[j])
            for i, w in enumerate(layer.W[j]):
                w = int(w)
                if w == 0:
                    continue
                e, l, h = cur[i]
                terms.append(w * e)
                lo += min(w * l, w * h)
                hi += max(w * l, w * h)
            z = sum(terms) + int(layer.b[j]) if terms else int(layer.b[j])
            if layer.relu and terms:
                lo, hi = pre_range(li, j, z, lo, hi)
            if terms and (hi > BOUND_LIMIT or lo < -BOUND_LIMIT):
                lo, hi = tighten(z, lo, hi)
            if layer.relu and lo >= 0 and len(terms) > 1:
                # always on, but still its own variable: passing the expression on would let it grow layer by
                # layer (long division's carried remainder: dozens of ~1e9 terms), and CP-SAT then misjudged
                # objectives over it (INFEASIBLE on a feasible model)
                hv = m.NewIntVar(lo, hi, "")
                m.Add(hv == z)
                nxt.append((hv, lo, hi))
            elif not layer.relu or lo >= 0:
                nxt.append((z, lo, hi))
            elif hi <= 0:
                nxt.append((0, 0, 0))
            else:
                # explicit on/off literal per ReLU: the solver branches on activation patterns
                # instead of on huge integer domains
                on = m.NewBoolVar("")
                hv = m.NewIntVar(0, hi, "")
                m.Add(hv == z).OnlyEnforceIf(on)
                m.Add(z >= 1).OnlyEnforceIf(on)
                m.Add(hv == 0).OnlyEnforceIf(on.Not())
                m.Add(z <= 0).OnlyEnforceIf(on.Not())
                nxt.append((hv, 0, hi))
        if layer.relu:
            use_claims(li, nxt)
        cur = nxt

    # ------------------------------------------------------------ "some unit differs"
    # One small question per output unit and direction (y > e, then y < e) is much easier for
    # CP-SAT than one big disjunction: each subproblem is a single linear inequality.
    space = _space(prog)
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = workers
    # LP relaxation in the search: after the claims, the output questions are mostly linear relations
    # (required - Q >= 1 with Q = q) that bound propagation alone cannot see (90 s -> 4 s on margin_collateral_v3)
    solver.parameters.linearization_level = 2
    found = None
    # also split on which rule fires: inside one case the expected value is a single affine function
    cases = [f for f, _ in fires]
    for ui, ((y, lo, hi), e) in enumerate(zip(cur, expected)):
        for sign, ci, f in ((s_, i_, f_) for s_ in (1, -1) for i_, f_ in enumerate(cases)):
            left = time_limit - (time.time() - t0)
            if left <= 0:
                return SymReport("unknown", space, time.time() - t0, detail="time limit")
            sub = m.clone()
            sub.Add(sign * (y - e) >= 1)
            sub.AddBoolAnd([f])
            solver.parameters.max_time_in_seconds = left
            st = solver.Solve(sub)
            if log:
                log(f"output check unit {ui} sign {sign} case {ci}: "
                    f"{solver.StatusName(st)} at {time.time() - t0:.1f}s")
            if st in (cp_model.FEASIBLE, cp_model.OPTIMAL):
                found = solver
                break
            if st != cp_model.INFEASIBLE:
                return SymReport("unknown", space, time.time() - t0, detail=solver.StatusName(st).lower())
            if not confirm(sub, left):
                return SymReport("unknown", space, time.time() - t0,
                                 detail=f"CP-SAT found no input for output {ui}, but Z3 did not confirm it")
        if found:
            break
    if found is None:
        _check_not_vacuous(prog, m, var, workers)
    secs = time.time() - t0
    if found is None:
        lemmas = f"{tally['proved']} claims proved, {tally['dropped']} dropped" if sum(tally.values()) else ""
        z3n = crosscheck.STATS["confirmed"] - z3_before["confirmed"]
        z3s = crosscheck.STATS["seconds"] - z3_before["seconds"]
        check = f"every 'no input' confirmed by Z3 ({z3n}, {z3s:.1f}s)"
        return SymReport("proved", space, secs, detail=f"{lemmas}; {check}" if lemmas else check)

    # read the counterexample back and confirm it concretely (never trust the model blindly)
    def value_of(v):
        h = var[v.name]
        if isinstance(v.type, BoolT):
            return bool(solver.Value(h))
        if isinstance(v.type, IntT):
            return int(solver.Value(h))
        return next(val for val, b in h.items() if solver.Value(b))

    inputs = {v.name: value_of(v) for v in prog.inputs}
    state = {v.name: value_of(v) for v in prog.states}
    want = step(prog, inputs, state)
    y = net.forward(np.array([encode(prog, inputs, state)], dtype=np.int64))[0]
    try:
        got = decode(prog, y)
    except DecodeError as e:
        got = f"invalid output: {e}"
    if got == want:
        raise AssertionError("symbolic model disagrees with the interpreter - bug in symbolic.py")
    return SymReport("counterexample", space, secs, Counterexample(inputs, state, want, got))


def _check_not_vacuous(prog: Program, m, var, workers: int, samples: int = 12) -> None:
    """Every real input must be possible in the model.  If the model excluded inputs (a wrong bound, an
    overflow, a bug), "no input makes the network differ" would be vacuously true for them.  So before a
    proof is reported, the model must accept the all-low and all-high inputs and a few random ones."""
    import random
    from ortools.sat.python import cp_model
    # first with no input pinned: CP-SAT 9.15 has called a model INFEASIBLE that it solves once a real
    # input is pinned (presolve rules on coefficients near 1e10) - pinned samples alone would miss that
    s = cp_model.CpSolver()
    s.parameters.num_workers = workers
    s.parameters.max_time_in_seconds = 60
    st = s.Solve(m.clone())
    if st not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        raise AssertionError(f"could not confirm the symbolic model has any solution ({s.StatusName(st)}) - "
                             "a proof on it would be vacuous")
    rng = random.Random(0)
    for i in range(samples):
        sub = m.clone()
        point = {}
        for v in prog.inputs + prog.states:
            t, h = v.type, var[v.name]
            if isinstance(t, IntT):
                point[v.name] = t.lo if i == 0 else t.hi if i == 1 else rng.randint(t.lo, t.hi)
                sub.Add(h == point[v.name])
            elif isinstance(t, BoolT):
                point[v.name] = 0 if i == 0 else 1 if i == 1 else rng.randint(0, 1)
                sub.Add(h == point[v.name])
            else:
                point[v.name] = t.values[0] if i == 0 else t.values[-1] if i == 1 else rng.choice(t.values)
                sub.Add(h[point[v.name]] == 1)
        s = cp_model.CpSolver()
        s.parameters.num_workers = workers
        s.parameters.max_time_in_seconds = 60
        st = s.Solve(sub)
        if st == cp_model.INFEASIBLE:
            raise AssertionError(f"symbolic model excludes the real input {point} (would make the proof vacuous) - "
                                 "bug in symbolic.py / cutpoint.py or in a bound it was given")
        if st not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            raise AssertionError(f"could not confirm the symbolic model accepts a real input ({s.StatusName(st)})")


def _any_value(t):
    if isinstance(t, BoolT):
        return False
    if isinstance(t, IntT):
        return t.lo
    return t.values[0]
