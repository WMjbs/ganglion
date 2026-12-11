"""A closed loop and one property as a plain transition system, written for other model checkers:
NuSMV (.smv) and Kind 2 (Lustre, .lus).  For comparison only (benchmarks/compare).

The transition system is symtemporal._System's - the same Z3 terms the symbolic checker proves - so the semantics
are Ganglion's by construction: every module and env as its rules, the tick order of temporal.Loop, past-time
operators and the respond monitor as extra state.  The property becomes "bad is never true":
  - always P: c          bad = !c
  - respond P ... (W)    bad = the run of counted ticks exceeds W  (W given: the worst wait to confirm)

Terms are DAGs; every shared subterm gets a name (SMV DEFINE, Lustre local equation).  Enum values are the
encoder's integer ids.  Floor division by a constant d is written as an exact division,
(a - ((a mod d + d) mod d)) / d, so it does not depend on how a tool rounds `/` or signs `mod`."""
from __future__ import annotations

import z3

from .ast import BoolT, EnumT, IntT
from .symtemporal import SymLoop, _System
from .temporal import parse_harness


class TS:
    def __init__(self, path: str, prop_name: str, bound: int = None):
        h = parse_harness(path)
        self.loop = SymLoop(h)
        prop = next(p for p in h.props if p.name == prop_name)
        if prop.kind == "respond" and bound is None:
            raise ValueError("respond: give the bound (worst wait) to check")
        self.sys = _System(self.loop, prop, bound)
        enc = self.loop.enc
        # monitor and property counters: their real ranges (the symbolic checker uses a loose 10^6)
        mon_ranges = {}
        for k, (kind, N, _) in enumerate(self.sys.mon.ops, 1):
            mon_ranges[f"mon_m{k}"] = IntT(0, N) if kind in ("held", "once") else BoolT()
        if prop.kind == "respond":
            mon_ranges["prop_wait"] = IntT(0, bound + 1)
        self.state = []  # (name, kind, domain, init term)
        for n, t, init in self.sys.vars:
            t = mon_ranges.get(n, t)
            self.state.append((n, t, init))
        self.free = list(self.loop.free)
        cur = {n: enc.var(n, t) for n, t, _ in self.sys.vars}
        free = {k: enc.var(k, t) for k, t in self.free}
        self.nxt, self.bad, _ = self.sys.step(cur, free)
        self.enc = enc

    def domain(self, t):
        """('bool',) | ('range', lo, hi) | ('set', ids)"""
        if isinstance(t, BoolT):
            return ("bool",)
        if isinstance(t, IntT):
            return ("range", t.lo, t.hi)
        return ("set", sorted(self.enc.eid(v) for v in t.values))


def _ident(name: str) -> str:
    return "v_" + name.replace(".", "__")


class _Printer:
    """Z3 term -> text, naming shared subterms."""

    def __init__(self, ops):
        self.ops = ops  # dialect
        self.names = {}  # ast id -> name
        self.defs = []  # (name, is_bool, text)
        self.count = {}

    def scan(self, roots):
        stack = list(roots)
        while stack:
            t = stack.pop()
            i = t.get_id()
            self.count[i] = self.count.get(i, 0) + 1
            if self.count[i] == 1:
                stack.extend(t.children())
            if t.decl().kind() == z3.Z3_OP_IDIV:  # its dividend is used twice in the exact form
                a = t.children()[0]
                self.count[a.get_id()] = self.count.get(a.get_id(), 0) + 2

    def leaf(self, t):
        """Text of a leaf term, or None."""
        k = t.decl().kind()
        if z3.is_int_value(t):
            v = t.as_long()
            return str(v) if v >= 0 else f"(-{-v})"
        if k == z3.Z3_OP_TRUE:
            return self.ops["true"]
        if k == z3.Z3_OP_FALSE:
            return self.ops["false"]
        if k == z3.Z3_OP_UNINTERPRETED and t.num_args() == 0:
            return _ident(t.decl().name())
        return None

    def text(self, root) -> str:
        """Post-order without recursion (rule chains make terms hundreds of levels deep); every shared
        subterm is named before it is used."""
        done = {}  # ast id -> text
        stack = [(root, False)]
        while stack:
            t, expanded = stack.pop()
            i = t.get_id()
            if i in self.names or i in done:
                continue
            lf = self.leaf(t)
            if lf is not None:
                done[i] = lf
                continue
            kids = t.children()
            if not expanded:
                stack.append((t, True))
                stack.extend((c, False) for c in reversed(kids))
                continue
            args = [self.names.get(c.get_id()) or done[c.get_id()] for c in kids]
            s = self.ops["build"](t.decl().kind(), args, t)
            if self.count.get(i, 0) > 1:
                name = f"d{len(self.defs)}"
                self.defs.append((name, z3.is_bool(t), s))
                self.names[i] = name
            else:
                done[i] = s
        i = root.get_id()
        return self.names.get(i) or done[i]


def _build_common(k, a, t, d):
    """Shared operator table; d = dialect dict."""
    if k == z3.Z3_OP_ITE:
        return d["ite"](a[0], a[1], a[2])
    if k == z3.Z3_OP_AND:
        return "(" + f" {d['and']} ".join(a) + ")" if a else d["true"]
    if k == z3.Z3_OP_OR:
        return "(" + f" {d['or']} ".join(a) + ")" if a else d["false"]
    if k == z3.Z3_OP_NOT:
        return f"({d['not']} {a[0]})"
    if k == z3.Z3_OP_IMPLIES:
        return f"(({d['not']} {a[0]}) {d['or']} {a[1]})"
    if k == z3.Z3_OP_EQ:
        return f"({a[0]} = {a[1]})"
    if k == z3.Z3_OP_DISTINCT:
        return f"({a[0]} {d['ne']} {a[1]})"
    ops = {z3.Z3_OP_LE: "<=", z3.Z3_OP_LT: "<", z3.Z3_OP_GE: ">=", z3.Z3_OP_GT: ">"}
    if k in ops:
        return f"({a[0]} {ops[k]} {a[1]})"
    if k == z3.Z3_OP_ADD:
        return "(" + " + ".join(a) + ")"
    if k == z3.Z3_OP_SUB:
        return "(" + " - ".join(a) + ")"
    if k == z3.Z3_OP_MUL:
        return "(" + " * ".join(a) + ")"
    if k == z3.Z3_OP_UMINUS:
        return f"(-{a[0]})"
    if k == z3.Z3_OP_IDIV:
        dv = t.children()[1]
        if not z3.is_int_value(dv) or dv.as_long() <= 0:
            raise ValueError("only division by a positive constant")
        n = dv.as_long()
        return f"(({a[0]} - ((({a[0]} {d['mod']} {n}) + {n}) {d['mod']} {n})) {d['div']} {n})"
    raise ValueError(f"operator {t.decl()} not supported")


SMV = {"true": "TRUE", "false": "FALSE", "and": "&", "or": "|", "not": "!", "ne": "!=", "mod": "mod", "div": "/",
       "ite": lambda c, x, y: f"(case {c} : {x}; TRUE : {y}; esac)"}
LUS = {"true": "true", "false": "false", "and": "and", "or": "or", "not": "not", "ne": "<>", "mod": "mod",
       "div": "div", "ite": lambda c, x, y: f"(if {c} then {x} else {y})"}


def _printer(dialect):
    p = _Printer(None)
    p.ops = {"true": dialect["true"], "false": dialect["false"],
             "build": lambda k, a, t: _build_common(k, a, t, dialect)}
    return p


def to_smv(ts: TS) -> str:
    p = _printer(SMV)
    roots = [ts.nxt[n] for n, _, _ in ts.state] + [ts.bad]
    p.scan(roots)
    nxt = {n: p.text(ts.nxt[n]) for n, _, _ in ts.state}
    bad = p.text(ts.bad)

    def typ(t):
        d = ts.domain(t)
        if d[0] == "bool":
            return "boolean"
        if d[0] == "range":
            return f"{d[1]}..{d[2]}"
        return "{" + ", ".join(map(str, d[1])) + "}"

    out = ["MODULE main", "VAR"]
    out += [f"  {_ident(n)} : {typ(t)};" for n, t, _ in ts.state]
    out += ["  v_err : boolean;", "IVAR"]
    out += [f"  {_ident(k)} : {typ(t)};" for k, t in ts.free]
    if p.defs:
        out.append("DEFINE")
        out += [f"  {name} := {s};" for name, _, s in p.defs]
    out.append("ASSIGN")
    for n, t, init in ts.state:
        out.append(f"  init({_ident(n)}) := {_Printer.const(init, SMV)};")
        out.append(f"  next({_ident(n)}) := {nxt[n]};")
    out += ["  init(v_err) := FALSE;", f"  next(v_err) := v_err | {bad};", "INVARSPEC !v_err", ""]
    return "\n".join(out)


def to_lustre(ts: TS) -> str:
    p = _printer(LUS)
    roots = [ts.nxt[n] for n, _, _ in ts.state] + [ts.bad]
    p.scan(roots)
    nxt = {n: p.text(ts.nxt[n]) for n, _, _ in ts.state}
    bad = p.text(ts.bad)

    def typ(t):
        return "bool" if isinstance(t, BoolT) else "int"

    def dom(name, t):
        d = ts.domain(t)
        if d[0] == "bool":
            return None
        if d[0] == "range":
            return f"({name} >= {d[1]} and {name} <= {d[2]})"
        return "(" + " or ".join(f"{name} = {v}" for v in d[1]) + ")"

    ins = "; ".join(f"{_ident(k)} : {typ(t)}" for k, t in ts.free)
    out = [f"node top ({ins}) returns (ok : bool);", "var"]
    out += [f"  {_ident(n)} : {typ(t)};" for n, t, _ in ts.state]
    out += [f"  n_{_ident(n)} : {typ(t)};" for n, t, _ in ts.state]
    out += [f"  {name} : {'bool' if b else 'int'};" for name, b, _ in p.defs]
    out.append("let")
    out.append("  --%MAIN;")
    for k, t in ts.free:
        c = dom(_ident(k), t)
        if c:
            out.append(f"  assert {c};")
    for name, _, s in p.defs:
        out.append(f"  {name} = {s};")
    for n, t, init in ts.state:
        out.append(f"  {_ident(n)} = {_Printer.const(init, LUS)} -> pre(n_{_ident(n)});")
        out.append(f"  n_{_ident(n)} = {nxt[n]};")
    out += [f"  ok = not {bad};", "  --%PROPERTY ok;", "tel", ""]
    return "\n".join(out)


def _const(init, d):
    if z3.is_true(init):
        return d["true"]
    if z3.is_false(init):
        return d["false"]
    v = init.as_long()
    return str(v) if v >= 0 else f"(-{-v})"


_Printer.const = staticmethod(_const)
