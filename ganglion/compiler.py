"""Backend A: compile a .gn program into an exact integer ReLU network.

Every condition becomes a bit (0/1) built from these parts (x integer, b bits):

    [x >= c]          = ReLU(x - c + 1) - ReLU(x - c)
    !b                = 1 - b
    b1 && ... && bk   = ReLU(sum(b) - (k - 1))
    b1 || ... || bk   = 1 - ReLU(1 - sum(b))
    fire_i            = ReLU(c_i - sum_{j<i} c_j)          (first matching rule wins)
    keep state v      = ReLU(s_v - sum(fires that set s))   (state unchanged)

Signals are affine expressions over neurons. A ReLU neuron sits one level above the
highest neuron it reads; lower neurons are relayed up with ReLU(x) = x (x >= 0) so the
result is a plain layer-by-layer MLP.
"""
from __future__ import annotations

import numpy as np

from .ast import And, BoolT, Cmp, EnumT, IntT, Not, Or, Program, Ref
from .codec import input_labels, input_nonneg, output_labels
from .network import Layer, Network


class CompileError(Exception):
    pass


class Aff:
    """Affine expression: sum(coef * node) + const."""

    __slots__ = ("t", "c")

    def __init__(self, t=None, c: int = 0):
        self.t = {k: v for k, v in (t or {}).items() if v != 0}
        self.c = c

    def __add__(self, o):
        o = _aff(o)
        t = dict(self.t)
        for k, v in o.t.items():
            t[k] = t.get(k, 0) + v
        return Aff(t, self.c + o.c)

    __radd__ = __add__

    def __neg__(self):
        return Aff({k: -v for k, v in self.t.items()}, -self.c)

    def __sub__(self, o):
        return self + (-_aff(o))

    def __rsub__(self, o):
        return _aff(o) - self

    def __mul__(self, k: int):
        return Aff({n: v * k for n, v in self.t.items()}, self.c * k)

    __rmul__ = __mul__

    def is_const(self, value=None) -> bool:
        return not self.t and (value is None or self.c == value)


def _aff(x) -> Aff:
    return x if isinstance(x, Aff) else Aff(c=x)


def _sum(items) -> Aff:
    total = Aff()
    for x in items:
        total = total + x
    return total


class Builder:
    def __init__(self, labels: list, nonneg: list):
        self.level, self.expr, self.nonneg, self.label = [], [], [], []
        self._cache = {}
        for lab, nn in zip(labels, nonneg):
            self._new(0, None, nn, lab)
        self.n_inputs = len(labels)

    def _new(self, level, expr, nonneg, label) -> int:
        self.level.append(level)
        self.expr.append(expr)
        self.nonneg.append(nonneg)
        self.label.append(label)
        return len(self.level) - 1

    def unit(self, i: int) -> Aff:
        return Aff({i: 1})

    def _relu_node(self, level: int, expr: Aff, label: str) -> int:
        key = (level, tuple(sorted(expr.t.items())), expr.c)
        if key not in self._cache:
            self._cache[key] = self._new(level, expr, True, label)
        return self._cache[key]

    def _lift(self, n: int, level: int) -> int:
        cur = n
        while self.level[cur] < level:
            if not self.nonneg[cur]:
                raise CompileError(f"cannot relay possibly-negative unit {self.label[n]!r}")
            cur = self._relu_node(self.level[cur] + 1, Aff({cur: 1}), f"relay({self.label[n]})")
        return cur

    def lift_aff(self, a: Aff, level: int) -> Aff:
        out = Aff(c=a.c)
        for n, w in a.t.items():
            out = out + Aff({self._lift(n, level): w})
        return out

    def relu(self, a, label: str = "") -> Aff:
        a = _aff(a)
        if a.is_const():
            return Aff(c=max(0, a.c))
        L = max(self.level[n] for n in a.t) + 1
        return Aff({self._relu_node(L, self.lift_aff(a, L - 1), label): 1})

    # -- bit operations (arguments must be 0/1-valued)
    def AND(self, bits, label="and") -> Aff:
        bits = [_aff(b) for b in bits]
        if any(b.is_const(0) for b in bits):
            return Aff(c=0)
        bits = [b for b in bits if not b.is_const(1)]
        if not bits:
            return Aff(c=1)
        if len(bits) == 1:
            return bits[0]
        return self.relu(_sum(bits) - (len(bits) - 1), label)

    def OR(self, bits, label="or") -> Aff:
        bits = [_aff(b) for b in bits]
        if any(b.is_const(1) for b in bits):
            return Aff(c=1)
        bits = [b for b in bits if not b.is_const(0)]
        if not bits:
            return Aff(c=0)
        if len(bits) == 1:
            return bits[0]
        return 1 - self.relu(1 - _sum(bits), label)

    def GE(self, x: Aff, c: int, lo: int, hi: int, label="") -> Aff:
        """[x >= c] for integer x in [lo, hi]."""
        if c <= lo:
            return Aff(c=1)
        if c > hi:
            return Aff(c=0)
        return self.relu(x - (c - 1), f"{label}>={c}:a") - self.relu(x - c, f"{label}>={c}:b")

    # -- assemble
    def finalize(self, outputs: list, in_labels: list, out_labels: list) -> Network:
        K = max((self.level[n] for a in outputs for n in a.t), default=0)
        outputs = [self.lift_aff(a, K) for a in outputs]

        # keep only neurons that the outputs actually use
        used, stack = set(), [n for a in outputs for n in a.t]
        while stack:
            n = stack.pop()
            if n in used:
                continue
            used.add(n)
            if self.expr[n] is not None:
                stack.extend(self.expr[n].t)

        levels = [list(range(self.n_inputs))]
        for lvl in range(1, K + 1):
            levels.append([n for n in sorted(used) if self.level[n] == lvl])
        index = [{n: i for i, n in enumerate(ids)} for ids in levels]

        layers = []
        for lvl in range(1, K + 1):
            W = np.zeros((len(levels[lvl]), len(levels[lvl - 1])), dtype=np.int64)
            b = np.zeros(len(levels[lvl]), dtype=np.int64)
            for i, n in enumerate(levels[lvl]):
                for m, w in self.expr[n].t.items():
                    W[i, index[lvl - 1][m]] += w
                b[i] = self.expr[n].c
            layers.append(Layer(W, b, relu=True))

        W = np.zeros((len(outputs), len(levels[K])), dtype=np.int64)
        b = np.zeros(len(outputs), dtype=np.int64)
        for i, a in enumerate(outputs):
            for m, w in a.t.items():
                W[i, index[K][m]] += w
            b[i] = a.c
        layers.append(Layer(W, b, relu=False))
        return Network(in_labels, out_labels, layers)


def compile_program(prog: Program) -> Network:
    for v in prog.states:
        if isinstance(v.type, IntT):
            raise CompileError(f"state {v.name}: int states are not supported yet (use bool or an enum)")

    labels = input_labels(prog)
    B = Builder(labels, input_nonneg(prog))
    pos = {lab: i for i, lab in enumerate(labels)}

    def var_unit(name, value=None) -> Aff:
        return B.unit(pos[name if value is None else f"{name}={value}"])

    def bit(e) -> Aff:
        if isinstance(e, Ref):
            return var_unit(e.name)
        if isinstance(e, Cmp):
            t = prog.var(e.name).type
            if isinstance(t, BoolT):
                b = var_unit(e.name) if e.value else 1 - var_unit(e.name)
            elif isinstance(t, EnumT):
                b = var_unit(e.name, e.value)
            else:
                x, c, lo, hi = var_unit(e.name), e.value, t.lo, t.hi

                def ge(k):
                    return B.GE(x, k, lo, hi, e.name)

                op = e.op
                if op == ">=":
                    return ge(c)
                if op == ">":
                    return ge(c + 1)
                if op == "<":
                    return 1 - ge(c)
                if op == "<=":
                    return 1 - ge(c + 1)
                b = B.AND([ge(c), 1 - ge(c + 1)], f"{e.name}=={c}")
            return 1 - b if e.op == "!=" else b
        if isinstance(e, Not):
            return 1 - bit(e.expr)
        if isinstance(e, And):
            return B.AND([bit(x) for x in e.items])
        if isinstance(e, Or):
            return B.OR([bit(x) for x in e.items])
        raise AssertionError(e)

    # first matching rule wins
    fires, earlier = [], Aff()
    for i, r in enumerate(prog.rules):
        c = Aff(c=1) if r.cond is None else bit(r.cond)
        fires.append(c if earlier.is_const(0) else B.relu(c - earlier, f"fire{i}"))
        earlier = earlier + c

    def setters(name):
        return [(f, r.assigns[name]) for f, r in zip(fires, prog.rules) if name in r.assigns]

    outs = []
    for v in prog.outputs:
        s = setters(v.name)
        unset = 1 - _sum(f for f, _ in s)
        if isinstance(v.type, EnumT):
            for val in v.type.values:
                outs.append(_sum(f for f, x in s if x == val) + (unset if v.default == val else 0))
        elif isinstance(v.type, BoolT):
            outs.append(_sum(f for f, x in s if x) + (unset if v.default else 0))
        else:
            outs.append(_sum(f * x for f, x in s) + unset * v.default)
    for v in prog.states:
        s = setters(v.name)
        any_set = _sum(f for f, _ in s)
        vals = v.type.values if isinstance(v.type, EnumT) else [True]
        for val in vals:
            cur = var_unit(v.name, val) if isinstance(v.type, EnumT) else var_unit(v.name)
            keep = cur if not s else B.relu(cur - any_set, f"keep {v.name}")
            outs.append(_sum(f for f, x in s if x == val) + keep)

    return B.finalize(outs, labels, output_labels(prog))
