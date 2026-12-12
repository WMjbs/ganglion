"""Bit network: rule tables evaluated 32 rules per machine word.

A first-match rule list over bools, enums and int thresholds is a three-layer binary network:
  1. sections: each condition variable falls into one of a few sections
     (bool: 0/1, enum: its value, int: the interval between the thresholds the rules use,
      a multi-variable comparison: true/false);
  2. cubes: one bit per conjunction of the rules' conditions (in DNF), cube = AND over variables of
     "this section allows the cube"  ->  alive = AND_v MASK_v[section_v], 32 cubes per word op;
  3. priority: the first live cube (lowest set bit) picks the rule; outputs are table lookups.
The masks are the weights.  Cost grows with the number of condition variables and thresholds, not with the
number of rules, and there is no branch.

Correctness: `mirror()` builds an ordinary ReLU network with exactly this semantics (section steps, AND units,
first-match units, gated values) from the same table, and it is proved against the rules by the usual
verifier.  The C evaluator is generated from the same table; tests run it against the interpreter.
Products and divisions are lifted first (optimize.lift_terms) and computed natively, as in cexport.hybrid."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ast import And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Program, Ref, lin_range
from .codec import input_labels, output_labels
from .network import Layer, Network

MAX_CUBES = 1024


@dataclass
class Group:
    kind: str          # "bool" | "enum" | "int" | "lin"
    name: str          # variable name, or a key for "lin"
    n: int             # number of sections
    thresholds: list = field(default_factory=list)   # int: t_1 < t_2 < ...; section = #(x >= t_j)
    lin: tuple = None  # "lin": (terms, op, const)


@dataclass
class Table:
    prog: Program
    groups: list
    cubes: list        # [(rule index, {group index: frozenset(allowed sections)})], else last
    rules: list        # rule index -> assigns dict (Program.rules order; len(prog.rules) = no rule fired)


# ------------------------------------------------------------------ table

def _cmp_holds(op, a, b):
    return {"==": a == b, "!=": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]


def build(prog: Program) -> Table:
    types = {v.name: v.type for v in prog.inputs + prog.states}
    thr = {}   # int var -> set of thresholds
    lins = {}  # (terms, op, const) -> group index (filled later)

    def scan(e):
        if isinstance(e, Cmp) and isinstance(types[e.name], IntT):
            c = int(e.value)
            t = {">=": [c], ">": [c + 1], "<": [c], "<=": [c + 1], "==": [c, c + 1], "!=": [c, c + 1]}[e.op]
            thr.setdefault(e.name, set()).update(t)
        elif isinstance(e, LinCmp):
            lins.setdefault((e.terms, e.op, e.const), None)
        elif isinstance(e, Not):
            scan(e.expr)
        elif isinstance(e, (And, Or)):
            for x in e.items:
                scan(x)

    for r in prog.rules:
        if r.cond is not None:
            scan(r.cond)
    groups, gid = [], {}
    for v in prog.inputs + prog.states:
        t = v.type
        if isinstance(t, BoolT):
            gid[v.name] = len(groups)
            groups.append(Group("bool", v.name, 2))
        elif isinstance(t, EnumT):
            gid[v.name] = len(groups)
            groups.append(Group("enum", v.name, len(t.values)))
        elif v.name in thr:
            ts = sorted(x for x in thr[v.name] if t.lo < x <= t.hi)
            gid[v.name] = len(groups)
            groups.append(Group("int", v.name, len(ts) + 1, ts))
    for key in lins:
        lins[key] = len(groups)
        groups.append(Group("lin", repr(key), 2, lin=key))

    def lit(e, neg: bool):
        """DNF of a literal (or its negation): [ {group: allowed} ]."""
        if isinstance(e, Ref):
            return [{gid[e.name]: frozenset({0 if neg else 1})}]
        if isinstance(e, LinCmp):
            return [{lins[(e.terms, e.op, e.const)]: frozenset({0 if neg else 1})}]
        t = types[e.name]
        g = groups[gid[e.name]] if e.name in gid else None
        if isinstance(t, BoolT):
            want = int(bool(e.value)) if e.op == "==" else 1 - int(bool(e.value))
            ok = {want}
        elif isinstance(t, EnumT):
            i = t.values.index(e.value)
            ok = {i} if e.op == "==" else set(range(len(t.values))) - {i}
        else:
            starts = [t.lo] + g.thresholds
            ok = {s for s, a in enumerate(starts) if _cmp_holds(e.op, a, int(e.value))}
        if neg:
            ok = set(range(g.n)) - ok
        return [{gid[e.name]: frozenset(ok)}]

    def conj(a, b):
        out = []
        for x in a:
            for y in b:
                z = dict(x)
                dead = False
                for k, s in y.items():
                    z[k] = z[k] & s if k in z else s
                    dead |= not z[k]
                if not dead:
                    out.append(z)
                    if len(out) > MAX_CUBES:
                        raise ValueError("too many cubes for the bit network")
        return out

    def dnf(e, neg=False):
        if isinstance(e, Not):
            return dnf(e.expr, not neg)
        if isinstance(e, (And, Or)):
            parts = [dnf(x, neg) for x in e.items]
            if isinstance(e, And) != neg:  # AND, or a negated OR
                out = [{}]
                for p in parts:
                    out = conj(out, p)
                return out
            return [c for p in parts for c in p]
        return lit(e, neg)

    cubes = []
    for ri, r in enumerate(prog.rules):
        cs = [{}] if r.cond is None else dnf(r.cond)
        cubes += [(ri, c) for c in cs]
        if len(cubes) > MAX_CUBES:
            raise ValueError("too many cubes for the bit network")
        if r.cond is None:
            break
    else:
        cubes.append((len(prog.rules), {}))  # nothing fired
    return Table(prog, groups, cubes, [r.assigns for r in prog.rules] + [{}])


# ------------------------------------------------------------------ what each cube writes

def _out_plan(T: Table):
    """Per output/next-state variable and per cube: ("const", value) | ("expr", LinExpr) | ("keep",)."""
    plan = []
    for kind, vs in (("out", T.prog.outputs), ("state", T.prog.states)):
        for v in vs:
            row = []
            for ri, _ in T.cubes:
                a = T.rules[ri].get(v.name)
                if a is None:
                    row.append(("const", v.default) if kind == "out" else ("keep",))
                elif isinstance(a, LinExpr):
                    row.append(("expr", a))
                else:
                    row.append(("const", a))
            plan.append((kind, v, row))
    return plan


# ------------------------------------------------------------------ mirror ReLU network (for the proof)

class _L:
    """A layer under construction: units as ({prev index: coef}, bias)."""
    def __init__(self):
        self.units = []

    def add(self, coef: dict, bias: int = 0) -> int:
        self.units.append(({k: v for k, v in coef.items() if v}, bias))
        return len(self.units) - 1

    def layer(self, n_prev: int, relu: bool) -> Layer:
        W = np.zeros((len(self.units), n_prev), dtype=np.int64)
        b = np.zeros(len(self.units), dtype=np.int64)
        for j, (c, bb) in enumerate(self.units):
            for i, w in c.items():
                W[j, i] += w
            b[j] = bb
        return Layer(W, b, relu)


def _add(*ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return out


def _scale(d, s):
    return {k: v * s for k, v in d.items()}


def mirror(T: Table) -> Network:
    prog = T.prog
    types = {v.name: v.type for v in prog.inputs + prog.states}
    labels = input_labels(prog)
    col = {}
    k = 0
    for v in prog.inputs + prog.states:
        if isinstance(v.type, EnumT):
            for val in v.type.values:
                col[(v.name, val)] = k
                k += 1
        else:
            col[v.name] = k
            k += 1
    n_in = k

    def lin_in(terms, const):
        d = {}
        for name, c in terms:
            d[col[name]] = d.get(col[name], 0) + c
        return d, const

    plan = _out_plan(T)
    L0 = _L()
    # sections as linear forms over L0 units: sec[g][s] = (coef over L0, const)
    sec = []
    for g in T.groups:
        if g.kind == "bool":
            u = L0.add({col[g.name]: 1})
            sec.append([({u: -1}, 1), ({u: 1}, 0)])
        elif g.kind == "enum":
            us = [L0.add({col[(g.name, val)]: 1}) for val in types[g.name].values]
            sec.append([({u: 1}, 0) for u in us])
        else:
            if g.kind == "int":
                base, bconst = {col[g.name]: 1}, 0
                lo, hi = types[g.name].lo, types[g.name].hi
                ts = g.thresholds
            else:
                terms, op, const = g.lin
                base, bconst = lin_in(terms, 0)
                lo, hi = lin_range(terms, 0, types)
                ts = [const] if op == ">=" else [const, const + 1]
            steps = []  # [x >= t] = relu(x - t + 1) - relu(x - t), exact on integers
            for t in ts:
                if t <= lo:
                    steps.append(({}, 1))
                elif t > hi:
                    steps.append(({}, 0))
                else:
                    a = L0.add(base, bconst - t + 1)
                    b = L0.add(base, bconst - t)
                    steps.append(({a: 1, b: -1}, 0))
            if g.kind == "int":
                # section s = [x >= t_s] - [x >= t_{s+1}]  (t_0 = -inf)
                full = [({}, 1)] + steps + [({}, 0)]
                sec.append([(_add(full[s][0], _scale(full[s + 1][0], -1)), full[s][1] - full[s + 1][1])
                            for s in range(g.n)])
            else:
                op = g.lin[1]
                if op == ">=":
                    true = steps[0]
                else:
                    eq = (_add(steps[0][0], _scale(steps[1][0], -1)), steps[0][1] - steps[1][1])
                    true = eq if op == "==" else (_scale(eq[0], -1), 1 - eq[1])
                sec.append([(_scale(true[0], -1), 1 - true[1]), true])
    # values to carry: clamped expressions (shifted to >= 0) and kept states
    exprs = {}
    for kind, v, row in plan:
        for p in row:
            if p[0] == "expr" and (v.name, p[1]) not in exprs:
                e = p[1]
                d, c = lin_in(e.terms, e.const)
                lo, hi = v.type.lo, v.type.hi
                a = L0.add(d, c - lo)        # relu(v - lo)
                b = L0.add(d, c - hi)        # relu(v - hi);  clamp(v) - lo = a - b
                exprs[(v.name, e)] = (a, b, hi - lo)
    keeps = {}
    for v in prog.states:
        if isinstance(v.type, IntT):
            keeps[v.name] = [L0.add({col[v.name]: 1}, -v.type.lo)]
        elif isinstance(v.type, BoolT):
            keeps[v.name] = [L0.add({col[v.name]: 1})]
        else:
            keeps[v.name] = [L0.add({col[(v.name, val)]: 1}) for val in v.type.values]

    # L1: cubes, carried values
    L1 = _L()
    cube_u = []
    for _, c in T.cubes:
        d, const = {}, 0
        for gi, allowed in c.items():
            for s in allowed:
                d = _add(d, sec[gi][s][0])
                const += sec[gi][s][1]
        cube_u.append(L1.add(d, const - (len(c) - 1)))
    e1 = {k: L1.add({a: 1, b: -1}) for k, (a, b, _) in exprs.items()}
    k1 = {n: [L1.add({u: 1}) for u in us] for n, us in keeps.items()}
    # L2: first match
    L2 = _L()
    fire = []
    for i, u in enumerate(cube_u):
        fire.append(L2.add(_add({u: 1}, {cube_u[j]: -1 for j in range(i)})))
    e2 = {k: L2.add({u: 1}) for k, u in e1.items()}
    k2 = {n: [L2.add({u: 1}) for u in us] for n, us in k1.items()}
    # L3: gated values; fires carried
    L3 = _L()
    f3 = [L3.add({u: 1}) for u in fire]
    out_units = []  # per output vector unit: {L3 unit: coef}, const
    for kind, v, row in plan:
        t = v.type
        width = len(t.values) if isinstance(t, EnumT) else 1
        acc = [({}, 0) for _ in range(width)]
        for ci, p in enumerate(row):
            f = fire[ci]
            if p[0] == "const":
                if isinstance(t, EnumT):
                    w = t.values.index(p[1])
                    acc[w] = (_add(acc[w][0], {f3[ci]: 1}), acc[w][1])
                else:
                    val = int(p[1])
                    acc[0] = (_add(acc[0][0], {f3[ci]: val}), acc[0][1])
            elif p[0] == "expr":
                _, _, span = exprs[(v.name, p[1])]
                g = L3.add({e2[(v.name, p[1])]: 1, f: span}, -span)   # relu(u - span*(1-f)) = u*f
                acc[0] = (_add(acc[0][0], {g: 1, f3[ci]: t.lo}), acc[0][1])
            else:  # keep
                for w, ku in enumerate(k2[v.name]):
                    if isinstance(t, IntT):
                        span = t.hi - t.lo
                        g = L3.add({ku: 1, f: span}, -span)
                        acc[0] = (_add(acc[0][0], {g: 1, f3[ci]: t.lo}), acc[0][1])
                    else:
                        g = L3.add({ku: 1, f: 1}, -1)                  # AND of two 0/1 values
                        acc[w] = (_add(acc[w][0], {g: 1}), acc[w][1])
        out_units += acc
    L4 = _L()
    for d, c in out_units:
        L4.add(d, c)
    layers = [L0.layer(n_in, True), L1.layer(len(L0.units), True), L2.layer(len(L1.units), True),
              L3.layer(len(L2.units), True), L4.layer(len(L3.units), False)]
    return Network(labels, output_labels(prog), layers)


# ------------------------------------------------------------------ C

_DEBRUIJN = [0, 1, 28, 2, 29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4, 8,
             31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6, 11, 5, 10, 9]


def _ge(x: str, t: int, wide: bool = False) -> str:
    """[x >= t] without a branch (no overflow: |values| stay far inside the type)."""
    if wide:
        return f"(uint32_t)((uint64_t)((int64_t){t - 1}LL - (int64_t)({x})) >> 63)"
    return f"((uint32_t)({t - 1} - ({x})) >> 31)"


def logic_c(T: Table, name: str, t: str = "int32_t") -> str:
    """`static inline void {name}_logic(const t *x, t *y)` over T.prog's vectors."""
    prog = T.prog
    types = {v.name: v.type for v in prog.inputs + prog.states}
    col = {}
    k = 0
    for v in prog.inputs + prog.states:
        if isinstance(v.type, EnumT):
            col[v.name] = k
            k += len(v.type.values)
        else:
            col[v.name] = k
            k += 1
    nc = len(T.cubes)
    nw = (nc + 31) // 32
    wide = t == "int64_t"
    for g in T.groups:  # every threshold test must not overflow
        if g.kind == "lin":
            lo, hi = lin_range(g.lin[0], 0, types)
            mag = max(abs(lo), abs(hi)) + abs(g.lin[2]) + 1
        elif g.kind == "int":
            mag = max(abs(types[g.name].lo), abs(types[g.name].hi)) + max([abs(x) for x in g.thresholds] or [0]) + 1
        else:
            continue
        if mag >= (1 << (62 if wide else 30)):
            raise ValueError(f"values of {g.name} too large for {t}")
    L = [f"static inline void {name}_logic(const {t} *x, {t} *y) {{"]
    # masks per group and section
    tables = []
    for gi, g in enumerate(T.groups):
        rows = []
        for s in range(g.n):
            m = [0] * nw
            for ci, (_, c) in enumerate(T.cubes):
                if gi not in c or s in c[gi]:
                    m[ci // 32] |= 1 << (ci % 32)
            rows.append(m)
        if all(r == [(1 << 32) - 1 if (w + 1) * 32 <= nc else (1 << (nc - 32 * w)) - 1 for w in range(nw)]
               for r in rows):
            continue  # constrains nothing
        tables.append((gi, rows))
        flat = ", ".join(f"0x{v:08x}u" for r in rows for v in r)
        L.append(f"    static const uint32_t M{gi}[{g.n * nw}] = {{{flat}}};")
    for w in range(nw):
        full = (1 << 32) - 1 if (w + 1) * 32 <= nc else (1 << (nc - 32 * w)) - 1
        L.append(f"    uint32_t a{w} = 0x{full:08x}u;")
    for gi, rows in tables:
        g = T.groups[gi]
        if g.kind == "bool":
            s = f"(uint32_t)x[{col[g.name]}]"
        elif g.kind == "enum":
            s = " + ".join(f"{i}u*(uint32_t)x[{col[g.name] + i}]" for i in range(1, g.n)) or "0u"
        elif g.kind == "int":
            s = " + ".join(_ge(f"x[{col[g.name]}]", th, wide) for th in g.thresholds) or "0u"
        else:
            terms, op, const = g.lin
            lin = " + ".join(f"({c})*x[{col[n]}]" for n, c in terms)
            if op == ">=":
                s = _ge(lin, const, wide)
            else:
                u, sh = ("uint64_t", 63) if wide else ("uint32_t", 31)
                eq = f"(1u - (uint32_t)((({u})(({lin}) - ({const})) | ({u})(({const}) - ({lin}))) >> {sh}))"
                s = eq if op == "==" else f"(1u - {eq})"
        L.append(f"    {{ uint32_t s = {s};")
        for w in range(nw):
            L.append(f"      a{w} &= M{gi}[s*{nw} + {w}];")
        L.append("    }")
    # first live cube: lowest set bit (de Bruijn; the M0+ has no CLZ)
    L.append(f"    static const uint8_t DB[32] = {{{', '.join(map(str, _DEBRUIJN))}}};")
    L.append(f"    uint32_t idx = DB[((a{nw - 1} & -a{nw - 1}) * 0x077CB531u) >> 27] + {32 * (nw - 1)}u;")
    for w in range(nw - 2, -1, -1):
        L.append(f"    {{ uint32_t i = DB[((a{w} & -a{w}) * 0x077CB531u) >> 27] + {32 * w}u;"
                 f" uint32_t nz = 0u - ((a{w} | (0u - a{w})) >> 31); idx = (i & nz) | (idx & ~nz); }}")
    # outputs
    yk = 0
    for kind, v, row in _out_plan(T):
        tt = v.type
        if isinstance(tt, EnumT):
            m = len(tt.values)
            oh, keep = [], []
            for p in row:
                oh.append(1 << tt.values.index(p[1]) if p[0] == "const" else 0)
                keep.append(1 if p[0] == "keep" else 0)
            L.append(f"    {{ static const uint16_t OH[{nc}] = {{{', '.join(map(str, oh))}}};")
            if any(keep):
                L.append(f"      static const uint8_t KP[{nc}] = {{{', '.join(map(str, keep))}}};")
                L.append(f"      {t} kp = -({t})KP[idx];")
                for w in range(m):
                    L.append(f"      y[{yk + w}] = ((OH[idx] >> {w}) & 1) | (x[{col[v.name] + w}] & kp);")
            else:
                for w in range(m):
                    L.append(f"      y[{yk + w}] = (OH[idx] >> {w}) & 1;")
            L.append("    }")
            yk += m
            continue
        consts = sorted({int(p[1]) for p in row if p[0] == "const"})
        exprs = []
        for p in row:
            if p[0] == "expr" and p[1] not in exprs:
                exprs.append(p[1])
        opts = ["0"]  # 0: constant only
        for e in exprs:
            lin = " + ".join(f"({c})*({t})x[{col[n]}]" for n, c in e.terms) or "0"
            lo, hi = tt.lo, tt.hi
            L.append(f"    {t} e{yk}_{len(opts)} = {lin} + ({e.const});")
            # clamp without a branch: lo + relu(v - lo) - relu(v - hi)
            v_ = f"e{yk}_{len(opts)}"
            L.append(f"    {{ {t} p = {v_} - ({lo}), q = {v_} - ({hi}); p &= ~(p >> 31); q &= ~(q >> 31); {v_} = ({lo}) + p - q; }}")
            opts.append(v_)
        if any(p[0] == "keep" for p in row):
            opts.append(f"x[{col[v.name]}]")
        cval, sel = [], []
        for p in row:
            if p[0] == "const":
                cval.append(int(p[1]) if not isinstance(tt, BoolT) else int(bool(p[1])))
                sel.append(0)
            elif p[0] == "expr":
                cval.append(0)
                sel.append(1 + exprs.index(p[1]))
            else:
                cval.append(0)
                sel.append(len(opts) - 1)
        L.append(f"    {{ static const {t} CV[{nc}] = {{{', '.join(map(str, cval))}}};")
        if len(opts) > 1:
            L.append(f"      static const uint8_t SL[{nc}] = {{{', '.join(map(str, sel))}}};")
            L.append(f"      const {t} op[{len(opts)}] = {{{', '.join(opts)}}};")
            L.append(f"      y[{yk}] = CV[idx] + op[SL[idx]]; }}")
        else:
            L.append(f"      y[{yk}] = CV[idx]; }}")
        yk += 1
    L.append("}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ whole module

def prepare(prog: Program, prove: bool = True, time_limit: float = 300.0):
    """(inner program, term keys, table): products/divisions lifted, the rest as a bit network whose mirror
    ReLU network is proved exact on the inner program (terms as free inputs) - refused otherwise."""
    from .optimize import lift_terms
    inner, keys = lift_terms(prog)
    T = build(inner)
    if prove:
        net = mirror(T)
        from .symbolic import _space
        from .verify import DEFAULT_LIMIT, verify
        if _space(inner) <= DEFAULT_LIMIT:
            ok, how = verify(inner, net).ok, "exhaustive"
        else:
            from .symbolic import symbolic_verify
            r = symbolic_verify(inner, net, time_limit=time_limit)
            ok, how = r.status == "proved", f"symbolic: {r.status} {r.detail}"
        if not ok:
            raise ValueError(f"bit network not proved exact ({how}): refusing to export")
    return inner, keys, T


def module_c(prog: Program, name: str = None, parts=None) -> str:
    """C file with `{name}_net` (terms natively, then the bit network) and `{name}_rules` (if/else)."""
    from .cexport import _FDIV, _cident, hybrid_net_c, io_type, rules_c
    name = _cident(name or prog.name)
    inner, keys, T = parts or prepare(prog)
    t = io_type(prog)
    nt = "int64_t" if t == "int64_t" or io_type(inner) == "int64_t" else "int32_t"
    head = ["/* generated by ganglion bitnet - do not edit */", "#include <stdint.h>", _FDIV]
    logic = logic_c(T, name, nt)
    nl = "\n"
    return nl.join(head) + nl + hybrid_net_c(prog, inner, keys, None, name, t, logic) + nl + rules_c(prog, name, t)
