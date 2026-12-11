"""Properties over time, proved symbolically for all time (no state enumeration): IC3/PDR via Z3's Spacer engine.

The explicit checker (temporal.py) tabulates every module over (inputs x states) and walks every reachable state;
it stops at about 10^7 module cases (a 10-client arbiter, benchmarks/s3/scale).  Here the closed loop is a
transition relation instead:
  - every module and env runs as its rules, encoded exactly as interp.step does (first matching rule; outputs not
    set take their default, states keep their value; int assignments saturate; floor division);
  - one tick runs in the order of temporal.Loop.step (before envs, system inputs, modules, outputs, after envs);
  - past-time operators and the `respond` monitor (pending bit + wait counter) become extra state.
Inv(s) <- Init(s);  Inv(s') <- Inv(s) & T(s, free, s');  query Inv(s) & Bad(s, free).
"unsat" (Bad unreachable) is a proof for every run of any length; "sat" gives a counterexample, found again by
bounded unrolling (BMC) so the run shown is a shortest one.
`respond ... within W`: the exact worst wait b is the least b in 0..W with "wait > b" unreachable (bisection).
A `respond` without `within` is not handled here (it needs a lasso search): use the explicit checker.
Open modules (weights only) are not handled here either: their behaviour is the network, not rules."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import z3

from .ast import And, BoolT, Cmp, EnumT, GangError, IntT, LinCmp, LinExpr, Not, Or, Ref, is_div
from .parser import parse
from .temporal import _ID, _TEMPORAL, Harness, Prop, _split_args, parse_harness

_OPS = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b,
        "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


class Encoder:
    """Values: bool -> Bool, int -> Int, enum value -> a global Int id per value name (wires match enums by name).
    bv=W: ints and enums as W-bit two's-complement bit-vectors instead (bit-blasted to SAT: much faster with
    divisions); W must hold every intermediate value (SymLoop picks it from the declared ranges)."""

    def __init__(self, bv: int = None):
        self.ids = {}
        self.bv = bv

    def num(self, v: int):
        return z3.BitVecVal(v, self.bv) if self.bv else z3.IntVal(v)

    def sort(self, t):
        if isinstance(t, BoolT):
            return z3.BoolSort()
        return z3.BitVecSort(self.bv) if self.bv else z3.IntSort()

    def eid(self, name: str) -> int:
        return self.ids.setdefault(name, len(self.ids))

    def const(self, t, v):
        if isinstance(t, BoolT):
            return z3.BoolVal(bool(v))
        if isinstance(t, IntT):
            return self.num(int(v))
        return self.num(self.eid(v))

    def var(self, name: str, t):
        if isinstance(t, BoolT):
            return z3.Bool(name)
        return z3.BitVec(name, self.bv) if self.bv else z3.Int(name)

    def dom(self, x, t):
        if isinstance(t, BoolT):
            return z3.BoolVal(True)
        if isinstance(t, IntT):
            return z3.And(x >= t.lo, x <= t.hi)
        return z3.Or([x == self.eid(v) for v in t.values])

    def term(self, key, env):
        if isinstance(key, str):
            return env[key]
        if is_div(key):
            _, terms, const, d = key
            x = self.lin(terms, const, env)
            if not self.bv:
                return x / d  # SMT-LIB div with a positive divisor is the floor
            return z3.If(x >= 0, x / d, (x - (d - 1)) / d)  # bit-vector / truncates: floor for negatives
        out = None
        for n in key:
            out = env[n] if out is None else out * env[n]
        return out

    def lin(self, terms, const, env):
        s = self.num(const)
        for k, c in terms:
            s = s + c * self.term(k, env)
        return s

    def cond(self, e, env, types):
        if isinstance(e, Ref):
            return env[e.name]
        if isinstance(e, Cmp):
            return _OPS[e.op](env[e.name], self.const(types[e.name], e.value))
        if isinstance(e, LinCmp):
            return _OPS[e.op](self.lin(e.terms, 0, env), e.const)
        if isinstance(e, Not):
            return z3.Not(self.cond(e.expr, env, types))
        if isinstance(e, And):
            return z3.And([self.cond(x, env, types) for x in e.items])
        if isinstance(e, Or):
            return z3.Or([self.cond(x, env, types) for x in e.items])
        raise AssertionError(e)

    def step(self, prog, ins: dict, st: dict):
        """interp.step as Z3 terms: (outputs, next state)."""
        env = {**ins, **st}
        types = {v.name: v.type for v in list(prog.inputs) + list(prog.states) + list(prog.outputs)}

        def value(v, x, fallback):
            if x is None:
                return fallback
            if isinstance(x, LinExpr):
                y = self.lin(x.terms, x.const, env)
                return z3.If(y < v.type.lo, v.type.lo, z3.If(y > v.type.hi, v.type.hi, y))
            return self.const(v.type, x)

        def chain(v, fallback):
            acc = fallback
            for r in reversed(prog.rules):
                x = value(v, r.assigns.get(v.name), fallback)
                acc = x if r.cond is None else z3.If(self.cond(r.cond, env, types), x, acc)
            return acc

        outs = {v.name: chain(v, self.const(v.type, v.default)) for v in prog.outputs}
        nxt = {v.name: chain(v, st[v.name]) for v in prog.states}
        return outs, nxt


def _width(h: Harness) -> int:
    """Bits that hold every value the rules compute: declared ranges, every linear expression and comparison
    (with their products and divisions), the wait counters; two's complement, plus a margin bit."""
    from .ast import lin_range
    big = max([1 << 8] + [(p.within or 0) + 2 for p in h.props] +
              [int(n) for p in h.props for c in p.conds.values() for n in re.findall(r"\b(?:held|once)\s*\(\s*(\d+)", c)])
    progs = [h.sys.modules[m].prog for m in h.sys.order] + list(h.envs.values())
    for p in progs:
        types = {v.name: v.type for v in list(p.inputs) + list(p.states) + list(p.outputs)}
        for v in types.values():
            if isinstance(v, IntT):
                big = max(big, abs(v.lo), abs(v.hi))
        for r in p.rules:
            for x in r.assigns.values():
                if isinstance(x, LinExpr):
                    lo, hi = lin_range(x.terms, x.const, types)
                    big = max(big, abs(lo), abs(hi))
            stack = [r.cond] if r.cond is not None else []
            while stack:
                e = stack.pop()
                if isinstance(e, LinCmp):
                    lo, hi = lin_range(e.terms, 0, types)
                    big = max(big, abs(lo), abs(hi), abs(e.const))
                elif isinstance(e, Not):
                    stack.append(e.expr)
                elif isinstance(e, (And, Or)):
                    stack.extend(e.items)
    return big.bit_length() + 3


@dataclass
class SymLoop:
    """The closed loop of a harness as Z3 terms."""
    h: Harness
    bits: bool = False  # bit-vector encoding (see Encoder)
    enc: Encoder = field(default_factory=Encoder)

    def __post_init__(self):
        h, s = self.h, self.h.sys
        if self.bits:
            self.enc = Encoder(bv=_width(h))
        for m in s.order:
            if s.modules[m].open:
                raise GangError(f"module {m} is open (weights only): the symbolic checker reads rules")
        self.state_vars = []  # (key, type, initial value)
        for m in list(s.order) + h.before + h.after:
            prog = s.modules[m].prog if m in s.modules else h.envs[m]
            self.state_vars += [(f"{m}.{v.name}", v.type, v.default) for v in prog.states]
        self.wired = {dst: src for src, dst, _ in h.wires}
        self.free = [(v.name, v.type) for v in s.inputs if v.name not in self.wired]
        for e in h.before + h.after:
            self.free += [(f"{e}.{v.name}", v.type) for v in h.envs[e].inputs if f"{e}.{v.name}" not in self.wired]
        self.types = {v.name: v.type for v in s.inputs}
        for o, src, _ in s.outputs:
            self.types[o] = s.output_type(src)
        for m in list(s.order) + list(h.envs):
            prog = s.modules[m].prog if m in s.modules else h.envs[m]
            for v in list(prog.inputs) + list(prog.outputs) + list(prog.states):
                self.types[f"{m}.{v.name}"] = v.type

    def tick(self, cur: dict, free: dict) -> tuple:
        """cur: state key -> term, free: free key -> term.  Returns (signals, next state)."""
        h, s, enc = self.h, self.h.sys, self.enc
        sig = dict(free)
        nxt = dict(cur)

        def value(src):
            if src not in sig and src in self.wired and "." not in src:
                sig[src] = value(self.wired[src])
            if src in sig:
                return sig[src]
            return cur[src]

        def run(m, prog, wire_of):
            ins = {}
            for v in prog.inputs:
                k = f"{m}.{v.name}"
                if k not in sig:
                    sig[k] = value(wire_of(v.name))
                ins[v.name] = sig[k]
            st = {v.name: cur[f"{m}.{v.name}"] for v in prog.states}
            for v in prog.states:
                sig[f"{m}.{v.name}"] = st[v.name]
            outs, ns = enc.step(prog, ins, st)
            for k, x in outs.items():
                sig[f"{m}.{k}"] = x
            for k, x in ns.items():
                nxt[f"{m}.{k}"] = x

        for e in h.before:
            run(e, h.envs[e], lambda p, e=e: self.wired[f"{e}.{p}"])
        for v in s.inputs:
            if v.name in self.wired:
                sig[v.name] = value(self.wired[v.name])
        for m in s.order:
            def wire_of(p, m=m):
                src = s.wire_into(m, p).src
                return src[1] if src[0] is None else f"{src[0]}.{src[1]}"
            run(m, s.modules[m].prog, wire_of)
        for o, src, _ in s.outputs:
            sig[o] = sig[f"{src[0]}.{src[1]}"]
        for e in h.after:
            run(e, h.envs[e], lambda p, e=e: self.wired[f"{e}.{p}"])
        for k, _, _ in self.state_vars:
            sig.setdefault(k, cur[k])
        return sig, nxt


class SymMonitors:
    """Conditions with past-time operators: each operator is extra state (as in temporal.Monitors)."""

    def __init__(self, loop: SymLoop):
        self.loop = loop
        self.ops = []  # (kind, N, [parsed conds])
        self.n = 0

    def parse(self, text: str):
        """A condition text -> (parsed .gn condition, types of what it reads).  Temporal calls become _tK bools."""
        text = self._rewrite(text)
        if text.strip() in ("true", "false"):
            return ("const", text.strip() == "true")
        names = sorted(set(re.findall(rf"\b{_ID}(?:\.{_ID})?\b", text)))
        types = {}
        for n in names:
            if n in self.loop.types:
                types[n] = self.loop.types[n]
            elif re.fullmatch(r"_t\d+", n):
                types[n] = BoolT()
        mangled = lambda n: n.replace(".", "__")  # noqa: E731
        decls = "\n".join(f"input {mangled(n)} : {t}" for n, t in types.items())
        src = f"ganglion cond\n{decls}\noutput ok : bool\nrule " + \
              re.sub(rf"\b({_ID})\.({_ID})\b", r"\1__\2", text) + " -> ok = true\n"
        try:
            prog = parse(src)
        except GangError as e:
            raise GangError(f"condition {text!r}: {e}") from None
        return ("cond", prog.rules[0].cond, {mangled(n): n for n in types}, {mangled(n): t for n, t in types.items()})

    def _rewrite(self, text: str) -> str:
        while True:
            m = next(re.finditer(rf"\b({'|'.join(_TEMPORAL)})\s*\(", text), None)
            if not m:
                return text
            start, depth, i = m.end(), 1, m.end()
            while depth:
                if i >= len(text):
                    raise GangError(f"unbalanced parentheses in {text!r}")
                depth += text[i] == "("
                depth -= text[i] == ")"
                i += 1
            args = _split_args(text[start:i - 1])
            kind = m.group(1)
            if kind in ("held", "once") and len(args) == 2:
                if not args[0].isdigit() or int(args[0]) < 1:
                    raise GangError(f"{kind}(N, c): N must be a positive integer, got {args[0]!r}")
                op = (kind, int(args[0]), [self.parse(args[1])])
            elif kind == "once" and len(args) == 1:
                op = ("since", 0, [self.parse("true"), self.parse(args[0])])
            elif kind == "prev" and len(args) == 1:
                op = ("prev", 0, [self.parse(args[0])])
            elif kind == "since" and len(args) == 2:
                op = ("since", 0, [self.parse(args[0]), self.parse(args[1])])
            else:
                raise GangError(f"{kind}(...) with {len(args)} argument(s)")
            self.ops.append(op)
            text = text[:m.start()] + f" _t{len(self.ops)} " + text[i:]

    def state(self, prefix: str) -> list:
        """(name, is_int, initial) per operator."""
        out = []
        for k, (kind, N, _) in enumerate(self.ops, 1):
            if kind in ("held", "once"):
                out.append((f"{prefix}_m{k}", True, N if kind == "once" else 0))
            else:
                out.append((f"{prefix}_m{k}", False, False))
        return out

    def run(self, sig: dict, mcur: list) -> tuple:
        """Monitor outputs and next states for this tick; returns (evaluate(parsed) -> Bool, next states)."""
        vals = dict(sig)
        enc = self.loop.enc

        def ev(p):
            if p[0] == "const":
                return z3.BoolVal(p[1])
            _, c, back, types = p
            env = {mn: vals[orig] for mn, orig in back.items()}
            return enc.cond(c, env, types)

        nxt = []
        for k, ((kind, N, args), m) in enumerate(zip(self.ops, mcur), 1):
            if kind == "prev":
                out, nm = m, ev(args[0])
            elif kind == "held":
                nm = z3.If(ev(args[0]), z3.If(m + 1 > N, N, m + 1), 0)
                out = nm >= N
            elif kind == "once":
                nm = z3.If(ev(args[0]), 0, z3.If(m + 1 > N, N, m + 1))
                out = nm < N
            else:  # since
                out = z3.Or(ev(args[1]), z3.And(ev(args[0]), m))
                nm = out
            vals[f"_t{k}"] = out
            nxt.append(nm)
        return ev, nxt


@dataclass
class SymProof:
    prop: Prop
    ok: bool
    detail: str
    trace: list = None
    bound: int = None
    seconds: float = 0.0


class _System:
    """State = loop states + monitor states + property states; one tick = loop tick + monitors + property."""

    def __init__(self, loop: SymLoop, prop: Prop, bound: int = None):
        self.loop, self.prop = loop, prop
        enc = loop.enc
        self.mon = SymMonitors(loop)
        self.parsed = {k: self.mon.parse(v) for k, v in prop.conds.items()}
        self.vars = []  # (name, sort ctor, initial term, domain(term))
        for k, t, init in loop.state_vars:
            self.vars.append((k, t, enc.const(t, init)))
        for name, is_int, init in self.mon.state("mon"):
            t = IntT(0, 10 ** 6) if is_int else BoolT()
            self.vars.append((name, t, enc.const(t, init)))
        if prop.kind == "respond":
            self.vars.append(("prop_pend", BoolT(), z3.BoolVal(False)))
            self.vars.append(("prop_wait", IntT(0, 10 ** 6), enc.num(0)))
        self.bound = bound

    def terms(self, suffix: str):
        return {n: self.loop.enc.var(n + suffix, t) for n, t, _ in self.vars}

    def free_terms(self, suffix: str):
        return {k: self.loop.enc.var(k + suffix, t) for k, t in self.loop.free}

    def free_dom(self, free: dict):
        return z3.And([self.loop.enc.dom(free[k], t) for k, t in self.loop.free])

    def step(self, cur: dict, free: dict):
        """(next state terms, bad term) for this tick."""
        lsig, lnxt = self.loop.tick({k: cur[k] for k, _, _ in self.loop.state_vars}, free)
        mcur = [cur[n] for n, _, _ in self.mon.state("mon")]
        ev, mnxt = self.mon.run(lsig, mcur)
        nxt = dict(lnxt)
        for (n, _, _), x in zip(self.mon.state("mon"), mnxt):
            nxt[n] = x
        p = self.parsed
        if self.prop.kind == "always":
            bad = z3.Not(ev(p["ok"]))
        else:
            pend = z3.And(z3.Or(cur["prop_pend"], ev(p["trigger"])), z3.Not(ev(p["goal"])))
            counted = z3.And(pend, z3.Not(ev(p["unless"]))) if "unless" in p else pend
            cap = self.bound + 1
            wait = z3.If(counted, z3.If(cur["prop_wait"] + 1 > cap, cap, cur["prop_wait"] + 1), 0)
            nxt["prop_pend"], nxt["prop_wait"] = pend, wait
            bad = wait > self.bound
        return nxt, bad, lsig

    def unreachable(self, timeout_ms: int) -> "bool | None":
        """True: bad is unreachable (proof); False: reachable; None: unknown (timeout)."""
        fp = z3.Fixedpoint()
        fp.set(engine="spacer")
        fp.set("timeout", timeout_ms)
        sorts = [self.loop.enc.sort(t) for _, t, _ in self.vars]
        inv = z3.Function("Inv", *sorts, z3.BoolSort())
        fp.register_relation(inv)
        cur, nx, free = self.terms(""), self.terms("_n"), self.free_terms("_f")
        fp.declare_var(*cur.values(), *nx.values(), *free.values())
        fp.rule(inv(*[i for _, _, i in self.vars]))
        nxt, bad, _ = self.step(cur, free)
        names = [n for n, _, _ in self.vars]
        fp.rule(inv(*[nx[n] for n in names]),
                [inv(*[cur[n] for n in names]), self.free_dom(free)] + [nx[n] == nxt[n] for n in names])
        try:
            r = fp.query(z3.And(inv(*[cur[n] for n in names]), self.free_dom(free), bad))
        except z3.Z3Exception as e:  # the time limit cancels the query
            if "canceled" in str(e):
                return None
            raise
        return True if r == z3.unsat else False if r == z3.sat else None

    def bmc(self, max_depth: int, timeout_ms: int):
        """Shortest run reaching bad: list of per-tick dicts (free values and system outputs), or None."""
        sol = z3.Solver()
        sol.set("timeout", timeout_ms)
        cur = self.terms("_0")
        names = [n for n, _, _ in self.vars]
        sol.add([cur[n] == i for n, _, i in self.vars])
        ticks = []
        for d in range(max_depth):
            free = self.free_terms(f"_f{d}")
            sol.add(self.free_dom(free))
            nxt, bad, sig = self.step(cur, free)
            ticks.append((free, sig))
            if sol.check(bad) == z3.sat:
                m = sol.model()
                return [self._show(m, f, s) for f, s in ticks]
            nx = self.terms(f"_{d + 1}")
            sol.add([nx[n] == nxt[n] for n in names])
            cur = nx
        return None

    def bmc_max_wait(self, depth: int, timeout_ms: int) -> int:
        """respond: the longest wait (capped at bound + 1) some run of <= depth ticks reaches; -1 if none counts."""
        sol = z3.Solver()
        sol.set("timeout", timeout_ms)
        cur = self.terms("_0")
        names = [n for n, _, _ in self.vars]
        sol.add([cur[n] == i for n, _, i in self.vars])
        waits = []
        for d in range(depth):
            free = self.free_terms(f"_f{d}")
            sol.add(self.free_dom(free))
            nxt, _, _ = self.step(cur, free)
            waits.append(nxt["prop_wait"])
            nx = self.terms(f"_{d + 1}")
            sol.add([nx[n] == nxt[n] for n in names])
            cur = nx
        best = -1
        while best < self.bound + 1:
            sol.push()
            sol.add(z3.Or([w > best for w in waits]))
            r = sol.check()
            sol.pop()
            if r != z3.sat:
                break
            best += 1
        return best

    def _show(self, m, free, sig) -> dict:
        s = self.loop.h.sys
        back = {v: k for k, v in self.loop.enc.ids.items()}

        def val(x, t):
            x = m.eval(x, model_completion=True)
            if isinstance(t, BoolT):
                return z3.is_true(x)
            v = x.as_signed_long() if self.loop.enc.bv else x.as_long()
            return v if isinstance(t, IntT) else back[v]
        out = {k: val(free[k], t) for k, t in self.loop.free}
        out.update({v.name: val(sig[v.name], v.type) for v in s.inputs if v.name in sig})
        out.update({o: val(sig[o], self.loop.types[o]) for o, _, _ in s.outputs})
        out.update({k: val(sig[k], t) for k, t, _ in self.loop.state_vars})
        return out


def prove_property(loop: SymLoop, prop: Prop, timeout_s: float = 300.0, bmc_depth: int = 200) -> SymProof:
    t0 = time.time()
    ms = lambda: max(1000, int((timeout_s - (time.time() - t0)) * 1000))  # noqa: E731
    if prop.kind == "always":
        sysm = _System(loop, prop)
        r = sysm.unreachable(ms())
        if r is None:
            return SymProof(prop, False, "unknown (time limit)", seconds=time.time() - t0)
        if r:
            return SymProof(prop, True, "holds on every tick of every run (IC3/PDR)", seconds=time.time() - t0)
        tr = sysm.bmc(bmc_depth, ms())
        return SymProof(prop, False, f"fails on tick {len(tr) - 1} of the run below" if tr else
                        f"fails (no run of <= {bmc_depth} ticks found)", tr, seconds=time.time() - t0)
    if prop.within is None:
        raise GangError(f"{prop.name}: respond without 'within' needs the explicit checker")
    W = prop.within
    # Proofs of a tight bound are fast and of a loose one slow (elevator: "wait <= 10" 26 s, "wait <= 40" > 300 s),
    # while runs that reach a wait are cheap to find.  So: the longest wait in runs of bounded length (BMC) first,
    # then prove it is the worst for every run; if a longer wait exists, step up and prove again.
    L = _System(loop, prop, W).bmc_max_wait(min(bmc_depth, 2 * W + 10), ms())
    L = max(L, 0)
    while True:
        if L > W:
            tr = _System(loop, prop, W).bmc(bmc_depth, ms())
            return SymProof(prop, False, f"some wait passes {W} counted tick(s); a run:" if tr else
                            f"some wait passes {W} (no run of <= {bmc_depth} ticks found)", tr,
                            seconds=time.time() - t0)
        r = _System(loop, prop, L).unreachable(ms())
        if r is None:
            return SymProof(prop, False, f"unknown (time limit); some run waits {L} counted tick(s)",
                            seconds=time.time() - t0)
        if r:
            break
        L += 1
    tr = _System(loop, prop, L - 1).bmc(bmc_depth, ms()) if L > 0 else None
    return SymProof(prop, True, f"worst wait {L} counted tick(s) (limit {W}), every run (IC3/PDR)", tr, L,
                    seconds=time.time() - t0)


def check(path: str, log=print, timeout_s: float = 300.0, bits: bool = False, runs: int = 4000,
          ticks: int = 400) -> bool:
    """Temporal properties of a .gnv, symbolically.  Module proofs (network = rules) are not run here.
    First random runs look for counterexamples (cheap: thermal guard's 47-tick false alarm in 2 s, where bounded
    unrolling took 10 min); a property they break is reported with that run and not sent to the solver."""
    from .temporal import Loop, falsify
    h = parse_harness(path)
    loop = SymLoop(h, bits=bits)
    log(f"closed loop (symbolic{', bit-vectors' if bits else ''}): {', '.join(h.before + h.after) or 'no env'}; "
        f"{len(loop.state_vars)} state variables, {len(loop.free)} free inputs per tick")
    t0 = time.time()
    broken = falsify(Loop(h), h.props, runs=runs, ticks=ticks) if runs else {}
    log(f"random runs: {runs:,} x {ticks} ticks, {len(broken)} propert{'y' if len(broken) == 1 else 'ies'} broken; "
        f"{time.time() - t0:.1f}s")
    ok = True
    for p in h.props:
        if p.name in broken:
            tr = broken[p.name]
            r = SymProof(p, False, f"a random run breaks it on tick {len(tr) - 1} (not always the shortest run)", tr)
        else:
            r = prove_property(loop, p, timeout_s)
        ok &= r.ok
        log(f"  {'PROVED    ' if r.ok else 'NOT PROVED'}  {p.name}: {p.text}")
        log(f"              {r.detail}; {r.seconds:.2f}s")
        for t, row in enumerate(r.trace or []):
            log(f"                t={t:<3} " + ", ".join(f"{k}={v}" for k, v in row.items()))
    return ok
