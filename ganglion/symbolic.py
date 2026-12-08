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
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .ast import And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Program, Ref, domain_size, is_div, lin_range, term_range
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
                    f"from the rules - CP-SAT proof, {self.seconds:.1f}s")
        if self.status == "counterexample":
            return f"FAILED (symbolic): found an input where the network differs ({self.seconds:.1f}s)"
        return f"UNKNOWN (symbolic): solver stopped without an answer ({self.detail}, {self.seconds:.1f}s)"


def _space(prog: Program) -> int:
    n = 1
    for v in prog.inputs + prog.states:
        n *= domain_size(v.type)
    return n


BOUND_LIMIT = 1 << 40  # hidden-unit interval bounds past this are re-derived by the solver


def symbolic_verify(prog: Program, net: Network, time_limit: float = 300.0, workers: int = 8) -> SymReport:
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
            lo, hi = term_range(key, types_)
            p = m.NewIntVar(lo, hi, "")
            m.AddMultiplicationEquality(p, [var[key[0]], var[key[1]]])
            prods[key] = p
        return prods[key]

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

    # ------------------------------------------------------------ network forward pass
    def tighten(z, lo, hi):
        """Interval bounds compound through chains like long division's remainders (r - c*[r >= c]
        sees the two step neurons as independent) and can pass int64.  Ask the solver for proven
        bounds instead: the model so far only defines units from the inputs, so its max is the true max."""
        out = []
        for sense, keep in ((1, hi), (-1, lo)):
            if abs(keep) <= BOUND_LIMIT:
                out.append(keep)
                continue
            (m.Maximize if sense > 0 else m.Minimize)(z)
            s = cp_model.CpSolver()
            s.parameters.num_workers = workers
            s.parameters.max_time_in_seconds = max(10.0, time_limit / 10)
            st = s.Solve(m)
            m.ClearObjective()
            if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                raise ValueError(f"could not bound a hidden unit for the symbolic check ({s.StatusName(st)}: {m.Validate()[:200]})")
            bound = s.BestObjectiveBound()
            out.append(int(np.floor(bound)) if sense > 0 else int(np.ceil(bound)))
        return out[1], out[0]

    cur = units
    for layer in net.layers:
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
            if terms and (hi > BOUND_LIMIT or lo < -BOUND_LIMIT):
                lo, hi = tighten(z, lo, hi)
            if not layer.relu or lo >= 0:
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
        cur = nxt

    # ------------------------------------------------------------ "some unit differs"
    # One small question per output unit and direction (y > e, then y < e) is much easier for
    # CP-SAT than one big disjunction: each subproblem is a single linear inequality.
    space = _space(prog)
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = workers
    found = None
    # also split on which rule fires: inside one case the expected value is a single affine function
    cases = [f for f, _ in fires]
    for (y, lo, hi), e in zip(cur, expected):
        for sign, f in ((s_, f_) for s_ in (1, -1) for f_ in cases):
            left = time_limit - (time.time() - t0)
            if left <= 0:
                return SymReport("unknown", space, time.time() - t0, detail="time limit")
            sub = m.clone()
            sub.Add(sign * (y - e) >= 1)
            sub.AddBoolAnd([f])
            solver.parameters.max_time_in_seconds = left
            st = solver.Solve(sub)
            if st in (cp_model.FEASIBLE, cp_model.OPTIMAL):
                found = solver
                break
            if st != cp_model.INFEASIBLE:
                return SymReport("unknown", space, time.time() - t0, detail=solver.StatusName(st).lower())
        if found:
            break
    secs = time.time() - t0
    if found is None:
        return SymReport("proved", space, secs)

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


def _any_value(t):
    if isinstance(t, BoolT):
        return False
    if isinstance(t, IntT):
        return t.lo
    return t.values[0]
