"""C export: the network as branch-free straight-line integer code, and the rules as plain if/else C.

Both functions take the codec's input vector and write its output vector (codec.py), so they can be
checked against each other and against the interpreter, and timed side by side.

Network:  every hidden unit is one statement, zero weights skipped, constants inlined.  ReLU is
`h & ~(h >> 31)` (or 63): no branch, so the time does not depend on the input (Cortex-M0+ has no
conditional execution; a `h > 0 ? h : 0` there is a branch).  The integer type is int32_t when interval
arithmetic shows no partial sum can leave int32, else int64_t; past int64 the export refuses.
`>>` on a negative value is implementation-defined in C; GCC, Clang and MSVC shift arithmetically, and
the generated file checks it at compile time.

Rules:  the if/else chain a programmer would write from the same rules: the first true condition wins,
int arithmetic in int32_t or int64_t (by its range), floor division, saturation.  It is the baseline the
network has to beat."""
from __future__ import annotations

from .ast import (And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Program, Ref, is_div, lin_range,
                  term_range)
from .codec import input_bounds, input_labels, output_labels

I32 = (1 << 31) - 1
I64 = (1 << 63) - 1


def _cident(s: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in s)


# ------------------------------------------------------------------ network

def net_bounds(prog: Program, net) -> tuple:
    """Largest |value| any input unit, hidden unit, output or partial sum can take (interval arithmetic,
    sound for every declared input), and the per-unit (lo, hi) of each layer's outputs."""
    cur = [tuple(b) for b in input_bounds(prog)]
    worst = max(max(abs(lo), abs(hi)) for lo, hi in cur) if cur else 0
    per_layer = []
    for L in net.layers:
        nxt = []
        for j in range(L.W.shape[0]):
            b = int(L.b[j])
            lo = hi = b
            mag = abs(b)  # bounds every partial sum, in any order
            for i, w in enumerate(L.W[j]):
                w = int(w)
                if w:
                    l, h = cur[i]
                    lo += min(w * l, w * h)
                    hi += max(w * l, w * h)
                    mag += abs(w) * max(abs(l), abs(h))
            worst = max(worst, mag)
            if L.relu:
                lo, hi = max(lo, 0), max(hi, 0)
            nxt.append((lo, hi))
        per_layer.append(nxt)
        cur = nxt
    return worst, per_layer


def net_c(prog: Program, net, name: str, ctype: str = None) -> str:
    worst, _ = net_bounds(prog, net)
    need = "int32_t" if worst <= I32 else "int64_t" if worst <= I64 else None
    if need is None:
        raise ValueError(f"interval bound on the network's values is {worst.bit_length()} bits (> int64): "
                         "no overflow-free C type can be shown - export the hybrid form instead")
    if ctype is None or (ctype == "int32_t" and need == "int64_t"):
        ctype = need
    shift = 31 if ctype == "int32_t" else 63
    ins = input_labels(prog)
    outs = output_labels(prog)
    lines = [f"/* {name}: {len(ins)} inputs, {len(outs)} outputs, "
             f"{sum(L.W.shape[0] for L in net.layers if L.relu)} ReLU units; |values| <= {worst} */",
             f"void {name}_net(const {ctype} *x, {ctype} *y) {{"]
    prev = [f"x[{i}]" for i in range(len(ins))]
    pb = [tuple(b) for b in input_bounds(prog)]  # interval of each value in `prev`
    for li, L in enumerate(net.layers):
        cur, cb = [], []
        for j in range(L.W.shape[0]):
            terms = []
            lo = hi = int(L.b[j])
            for i, w in enumerate(L.W[j]):
                w = int(w)
                if not w:
                    continue
                v = prev[i]
                if v == "0":
                    continue
                lo += min(w * pb[i][0], w * pb[i][1])
                hi += max(w * pb[i][0], w * pb[i][1])
                if w == 1:
                    terms.append(f"+ {v}")
                elif w == -1:
                    terms.append(f"- {v}")
                else:
                    terms.append(f"{'+' if w > 0 else '-'} {abs(w)}*{v}")
            b = int(L.b[j])
            if b:
                terms.append(f"{'+' if b > 0 else '-'} {abs(b)}")
            expr = " ".join(terms).lstrip("+ ") if terms else "0"
            if expr.startswith("- "):
                expr = "-" + expr[2:]
            if not L.relu:
                lines.append(f"    y[{j}] = {expr};")
                continue
            # the interval decides what the ReLU does: nothing (lo >= 0), always 0 (hi <= 0), or a mask
            if not terms or hi <= 0:
                cur.append(str(max(lo, 0)) if lo == hi else "0")
                cb.append((max(lo, 0), max(hi, 0)) if lo == hi else (0, 0))
                continue
            if lo >= 0 and len(terms) == 1 and terms[0].startswith("+ ") and "*" not in terms[0]:
                cur.append(expr)  # plain copy of a non-negative value: no statement
                cb.append((lo, hi))
                continue
            v = f"h{li}_{j}"
            mask = "" if lo >= 0 else f" {v} &= ~({v} >> {shift});"
            lines.append(f"    {ctype} {v} = {expr};{mask}")
            cur.append(v)
            cb.append((max(lo, 0), hi))
        prev, pb = cur, cb
    lines.append("}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ rules

class _Rules:
    def __init__(self, prog: Program, itype: str):
        self.prog, self.itype = prog, itype
        self.types = {v.name: v.type for v in prog.inputs + prog.states}
        self.index = {}
        k = 0
        for v in prog.inputs + prog.states:
            if isinstance(v.type, EnumT):
                for val in v.type.values:
                    self.index[(v.name, val)] = k
                    k += 1
            else:
                self.index[v.name] = k
                k += 1

    def var(self, n):
        return f"x[{self.index[n]}]"

    @staticmethod
    def ctype_for(mag):
        if mag <= I32:
            return "int32_t"
        if mag <= I64:
            return "int64_t"
        raise ValueError(f"rule arithmetic reaches {mag} (> int64): cannot export")

    def mag(self, terms, const):
        """Bound on every partial sum of sum c*t + const."""
        m = abs(const)
        for k, c in terms:
            lo, hi = term_range(k, self.types)
            m += abs(c) * max(abs(lo), abs(hi))
            if is_div(k):
                m = max(m, self.mag(k[1], k[2]))
            elif not isinstance(k, str):
                p = 1
                for n in k:
                    t = self.types[n]
                    p *= max(abs(t.lo), abs(t.hi))
                    m = max(m, p)
        return m

    cache: dict = None  # key -> C variable already holding it (hybrid export)

    def term(self, k, t):
        if self.cache and k in self.cache:
            return f"({t}){self.cache[k]}"
        if isinstance(k, str):
            return f"({t}){self.var(k)}"
        if is_div(k):
            _, terms, const, d = k
            num = self.lin(terms, const, t)
            lo, _ = lin_range(terms, const, self.types)
            return f"(({num}) / {d})" if lo >= 0 else f"gn_fdiv_{t[:-2]}({num}, {d})"
        return "(" + "*".join(f"({t}){self.var(n)}" for n in k) + ")"

    def lin(self, terms, const, t):
        parts = []
        for k, c in terms:
            s = self.term(k, t)
            parts.append(f"{'+' if c > 0 else '-'} {abs(c)}*{s}" if abs(c) != 1 else f"{'+' if c > 0 else '-'} {s}")
        if const or not parts:
            parts.append(f"{'+' if const >= 0 else '-'} {abs(const)}")
        out = " ".join(parts)
        return out[2:] if out.startswith("+ ") else "-" + out[2:]

    def cond(self, e):
        if isinstance(e, Ref):
            return self.var(e.name)
        if isinstance(e, Cmp):
            t = self.types[e.name]
            if isinstance(t, EnumT):
                hot = self.var_enum(e.name, e.value)
                return hot if e.op == "==" else f"!{hot}"
            if isinstance(t, BoolT):
                v = self.var(e.name)
                return v if (e.op == "==") == bool(e.value) else f"!{v}"
            return f"{self.var(e.name)} {e.op} {e.value}"
        if isinstance(e, LinCmp):
            t = self.ctype_for(max(self.mag(e.terms, 0), abs(e.const)))
            return f"({self.lin(e.terms, 0, t)}) {e.op} {e.const}"
        if isinstance(e, Not):
            return f"!({self.cond(e.expr)})"
        if isinstance(e, And):
            return " && ".join(f"({self.cond(x)})" for x in e.items)
        if isinstance(e, Or):
            return " || ".join(f"({self.cond(x)})" for x in e.items)
        raise AssertionError(e)

    def var_enum(self, name, val):
        return f"x[{self.index[(name, val)]}]"

    def assigns(self, assigns, ind):
        """Statements writing the whole output vector for one rule."""
        out, k = [], 0
        state_k = {}
        kk = 0
        for v in self.prog.inputs + self.prog.states:
            state_k[v.name] = kk
            kk += len(v.type.values) if isinstance(v.type, EnumT) else 1
        for kind, vs in (("out", self.prog.outputs), ("state", self.prog.states)):
            for v in vs:
                t = v.type
                width = len(t.values) if isinstance(t, EnumT) else 1
                if v.name in assigns:
                    a = assigns[v.name]
                elif kind == "out":
                    a = v.default
                else:
                    a = None  # keep
                if a is None:
                    for w in range(width):
                        out.append(f"{ind}y[{k + w}] = x[{state_k[v.name] + w}];")
                elif isinstance(a, LinExpr):
                    ct = self.ctype_for(self.mag(a.terms, a.const))
                    out.append(f"{ind}{{ {ct} r = {self.lin(a.terms, a.const, ct)}; "
                               f"y[{k}] = r < {t.lo} ? {t.lo} : r > {t.hi} ? {t.hi} : r; }}")
                elif isinstance(t, EnumT):
                    for w, val in enumerate(t.values):
                        out.append(f"{ind}y[{k + w}] = {1 if val == a else 0};")
                else:
                    out.append(f"{ind}y[{k}] = {int(a)};")
                k += width
        return out


_FDIV = """static inline int32_t gn_fdiv_int32(int32_t a, int32_t d) { int32_t q = a / d; return q - ((a % d) < 0); }
static inline int64_t gn_fdiv_int64(int64_t a, int64_t d) { int64_t q = a / d; return q - ((a % d) < 0); }
"""


def rules_c(prog: Program, name: str, itype: str = "int32_t") -> str:
    R = _Rules(prog, itype)
    lines = [f"void {name}_rules(const {itype} *x, {itype} *y) {{"]
    first = True
    for r in prog.rules:
        if r.cond is None:
            lines.append("    } else {" if not first else "    {")
        else:
            lines.append(f"    {'if' if first else '} else if'} ({R.cond(r.cond)}) {{")
        lines += R.assigns(r.assigns, "        ")
        first = False
        if r.cond is None:
            break
    else:
        lines.append("    } else {" if not first else "    {")
        lines += R.assigns({}, "        ")
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def io_type(prog: Program, net=None) -> str:
    """One integer type for the shared input/output vectors."""
    mag = max(max(abs(lo), abs(hi)) for lo, hi in input_bounds(prog))
    for v in prog.outputs + prog.states:
        if isinstance(v.type, IntT):
            mag = max(mag, abs(v.type.lo), abs(v.type.hi))
    return "int32_t" if mag <= I32 else "int64_t"


def hybrid(prog: Program, prove: bool = True, time_limit: float = 300.0):
    """(inner program, term keys, inner network): products and divisions lifted out as inputs
    (optimize.lift_terms), the rest compiled to a network.  The C computes each term natively and runs the
    network on the extended vector.  Exact as long as the inner network is exact for the inner program on
    *all* its inputs (terms taken as free inputs), which is what verify(inner, inner_net) shows."""
    from .optimize import compile_best, lift_terms
    inner, keys = lift_terms(prog)
    net = compile_best(inner)
    if prove:
        from .verify import DEFAULT_LIMIT, verify
        from .symbolic import _space
        if _space(inner) <= DEFAULT_LIMIT:
            ok, how = verify(inner, net).ok, "exhaustive"
        else:
            from .symbolic import symbolic_verify
            r = symbolic_verify(inner, net, time_limit=time_limit)
            ok, how = r.status == "proved", f"symbolic: {r.status} {r.detail}"
        if not ok:
            raise ValueError(f"inner network not proved exact ({how}): refusing to export")
    return inner, keys, net


def hybrid_net_c(prog: Program, inner: Program, keys: list, inner_net, name: str, t: str, logic: str = None) -> str:
    """`name_net(x, y)` over the original vectors: terms in C, then the inner network
    (or `logic`: the source of a `static inline void {name}_logic(const T *x, T *y)` over the inner vectors,
    e.g. bitnet.logic_c, which works in the vector type itself)."""
    R = _Rules(prog, t)
    R.cache = {}
    inner_labels = input_labels(inner)
    orig = {lab: i for i, lab in enumerate(input_labels(prog))}
    fresh = inner.inputs[len(prog.inputs):]
    worst, _ = net_bounds(inner, inner_net) if logic is None else (0, None)
    nt = "int32_t" if worst <= I32 else "int64_t" if worst <= I64 else None
    if nt is None:
        raise ValueError("inner network values pass int64")
    if t == "int64_t" or (logic is not None and io_type(inner) == "int64_t"):
        nt = "int64_t"
    lines = [f"void {name}_net(const {t} *x, {t} *y) {{"]
    for k, v in zip(keys, fresh):
        lo, hi = term_range(k, R.types)
        ct = R.ctype_for(max(R.mag([(k, 1)], 0), abs(lo), abs(hi)))
        cv = f"t_{_cident(v.name)}"
        lines.append(f"    {ct} {cv} = {R.term(k, ct)};")
        R.cache[k] = cv
    if not keys and nt == t:  # nothing lifted: the logic reads x directly, no copy
        if logic is not None:
            return logic.replace(f"static inline void {name}_logic(", f"void {name}_net(")
        return net_c(inner, inner_net, name, nt)
    names = {v.name: f"t_{_cident(v.name)}" for v in fresh}
    vec = []
    for lab in inner_labels:
        vec.append(f"({nt}){names[lab]}" if lab in names else f"({nt})x[{orig[lab]}]")
    lines.append(f"    {nt} a[{len(vec)}] = {{{', '.join(vec)}}};")
    n_out = len(output_labels(prog))
    if nt == t:
        lines.append(f"    {name}_logic(a, y);")
    else:
        lines.append(f"    {nt} b[{n_out}];")
        lines.append(f"    {name}_logic(a, b);")
        lines.append(f"    for (int i = 0; i < {n_out}; i++) y[i] = ({t})b[i];")
    lines.append("}")
    if logic is not None:
        nt_body = logic
    else:
        nt_body = net_c(inner, inner_net, name, nt).replace(f"void {name}_net(", f"static inline void {name}_logic(")
    body = nt_body
    return body + "\n".join(lines) + "\n"


def module_c(prog: Program, net, name: str = None, hybrid_parts=None) -> str:
    """One C file: the network function and the rules function, same vector types.
    hybrid_parts = hybrid(prog): products/divisions in native C, the rest as the network."""
    name = _cident(name or prog.name)
    if hybrid_parts is not None:
        inner, keys, inner_net = hybrid_parts
        t = io_type(prog)
        head = ["/* generated by ganglion cexport (hybrid) - do not edit */", "#include <stdint.h>",
                "typedef char gn_arith_shift_check[(-2 >> 1) == -1 ? 1 : -1];", _FDIV]
        return "\n".join(head) + "\n" + hybrid_net_c(prog, inner, keys, inner_net, name, t) + "\n" + rules_c(prog, name, t)
    worst, _ = net_bounds(prog, net)
    t = io_type(prog)
    nt = "int32_t" if worst <= I32 and t == "int32_t" else "int64_t"
    head = ["/* generated by ganglion cexport - do not edit */", "#include <stdint.h>",
            "typedef char gn_arith_shift_check[(-2 >> 1) == -1 ? 1 : -1];", _FDIV]
    body = net_c(prog, net, name, nt)
    if nt != t:  # the network needs a wider type than the vectors: widen at the edges
        body = body.replace(f"void {name}_net(const {nt} *x, {nt} *y)", f"static void {name}_net_w(const {nt} *x, {nt} *y)")
        n_in, n_out = len(input_labels(prog)), len(output_labels(prog))
        body += (f"void {name}_net(const {t} *x, {t} *y) {{\n    {nt} a[{n_in}], b[{n_out}];\n"
                 f"    for (int i = 0; i < {n_in}; i++) a[i] = x[i];\n    {name}_net_w(a, b);\n"
                 f"    for (int i = 0; i < {n_out}; i++) y[i] = ({t})b[i];\n}}\n")
    return "\n".join(head) + "\n" + body + "\n" + rules_c(prog, name, t)
