"""Backend A: compile a .gn program into an exact integer ReLU network.

Every condition becomes a bit (0/1) built from these parts (x integer, b bits):

    [x >= c]          = ReLU(x - c + 1) - ReLU(x - c)
    !b                = 1 - b
    b1 && ... && bk   = ReLU(sum(b) - (k - 1))
    b1 || ... || bk   = 1 - ReLU(1 - sum(b))
    fire_i            = ReLU(c_i - sum_{j<i} c_j)          (first matching rule wins)
    keep state v      = ReLU(s_v - sum(fires that set s))   (state unchanged)
    [t >= c]          same step on an affine t = sum(a_i x_i)  (linear conditions)
    bit * v           = bit*lo + ReLU(v - lo - (hi - lo)(1 - bit))   (v in [lo, hi])
    clamp(v, L, H)    = L + ReLU(v - L) - ReLU(v - H)         (saturating arithmetic)

Signals are affine expressions over neurons. A ReLU neuron sits one level above the
highest neuron it reads; lower neurons are relayed up with ReLU(x) = x (x >= 0), or
ReLU(x - lo) + lo for units that can be negative, so the result is a plain
layer-by-layer MLP.  Every unit carries integer bounds [lo, hi].
"""
from __future__ import annotations

import numpy as np

from .ast import (And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Program, Ref, fmt_lin, is_div, key_to_json,
                  lin_range, prod_split, term_range)
from .codec import _labels, input_bounds, input_labels, output_labels
from .network import Layer, Network


class CompileError(Exception):
    pass


MAX_PRODUCT_RANGE = 1000  # step-by-step x*y and division are capped here (the bit-by-bit builds are not)
MAX_MAGNITUDE = 1 << 60  # largest |weight * unit| a one-layer bit may create (int64 forward pass, CP-SAT)
BINARY_FROM = 12  # a quotient with this many steps, or a product factor with this many values, is also built bit by bit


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
    def __init__(self, labels: list, bounds: list):
        self.level, self.expr, self.lo, self.hi, self.label = [], [], [], [], []
        self._cache = {}
        self.tight = set()      # nodes whose range was given (`known`): claimed for the verifier
        self.term_claims = []   # (Aff, claim fields): this signal equals a term of the rules, or one of its bits
        for lab, (lo, hi) in zip(labels, bounds):
            self._new(0, None, lo, hi, lab)
        self.n_inputs = len(labels)

    def _new(self, level, expr, lo, hi, label) -> int:
        self.level.append(level)
        self.expr.append(expr)
        self.lo.append(lo)
        self.hi.append(hi)
        self.label.append(label)
        return len(self.level) - 1

    def unit(self, i: int) -> Aff:
        return Aff({i: 1})

    def bounds(self, a) -> tuple:
        a = _aff(a)
        lo = hi = a.c
        for n, w in a.t.items():
            lo += min(w * self.lo[n], w * self.hi[n])
            hi += max(w * self.lo[n], w * self.hi[n])
        return lo, hi

    def _relu_node(self, level: int, expr: Aff, label: str) -> int:
        key = (level, tuple(sorted(expr.t.items())), expr.c)
        if key not in self._cache:
            lo, hi = self.bounds(expr)
            self._cache[key] = self._new(level, expr, max(0, lo), max(0, hi), label)
        return self._cache[key]

    def _lift(self, n: int, level: int) -> Aff:
        """Unit n carried up to `level`: ReLU(x) = x for x >= 0, else ReLU(x - lo) + lo."""
        cur, off = n, 0
        while self.level[cur] < level:
            shift = min(0, self.lo[cur])
            cur = self._relu_node(self.level[cur] + 1, Aff({cur: 1}, -shift), f"relay({self.label[n]})")
            off += shift
        return Aff({cur: 1}, off)

    def lift_aff(self, a: Aff, level: int) -> Aff:
        out = Aff(c=a.c)
        for n, w in a.t.items():
            out = out + self._lift(n, level) * w
        return out

    def relu(self, a, label: str = "", known: tuple = None) -> Aff:
        """ReLU(a).  `known` = true (lo, hi) of a when interval arithmetic over the parts is too loose."""
        a = _aff(a)
        if a.is_const():
            return Aff(c=max(0, a.c))
        L = max(self.level[n] for n in a.t) + 1
        n = self._relu_node(L, self.lift_aff(a, L - 1), label)
        if known is not None:
            self.lo[n] = max(self.lo[n], known[0], 0)
            self.hi[n] = max(min(self.hi[n], known[1]), self.lo[n])
            self.tight.add(n)
        return Aff({n: 1})

    def claim(self, a, key) -> None:
        """State that signal a equals the rules' term `key` (proved by the verifier before it is used)."""
        self.term_claims.append((_aff(a), {"kind": "term", "term": key_to_json(key)}))

    def claim_bit(self, a, key, lo: int, k: int, times=None) -> None:
        """State that signal a is bit k of (term `key` - lo), or that bit times term `times` (a variable, or
        the product of the other factors in x*y*z)."""
        fields = {"kind": "bit", "term": key_to_json(key), "lo": lo, "k": k}
        if times is not None:
            fields["times"] = key_to_json(times)
        self.term_claims.append((_aff(a), fields))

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

    def MULBIT(self, bit, v, label="mul") -> Aff:
        """bit * v for a 0/1 bit and an integer affine v (one neuron)."""
        bit, v = _aff(bit), _aff(v)
        if bit.is_const(0):
            return Aff(c=0)
        if bit.is_const(1):
            return v
        lo, hi = self.bounds(v)
        if lo == hi:
            return bit * lo
        return bit * lo + self.relu(v - lo - (1 - bit) * (hi - lo), label, known=(0, hi - lo))

    def squash(self, a, label="sum", min_terms: int = 3, known: tuple = None) -> Aff:
        """An integer signal built from many neurons, as ONE neuron ReLU(a - lo) + lo (one level up),
        so later layers relay one unit instead of every part.  `known` = true (lo, hi) of a, if tighter."""
        a = _aff(a)
        if len(a.t) < min_terms:
            return a
        lo, hi = self.bounds(a)
        if known is not None:
            lo, hi = max(lo, known[0]), min(hi, known[1])
        return self.relu(a - lo, label, known=(0, hi - lo)) + lo

    def MULCLAMP(self, bit, v, L: int, H: int, label="mul") -> Aff:
        """bit * min(max(v, L), H) in at most two neurons:
        bit*L + ReLU(v - L - M1(1 - bit)) - ReLU(v - H - M2(1 - bit)),  M1 = hi - L, M2 = hi - H."""
        bit, v = _aff(bit), _aff(v)
        lo, hi = self.bounds(v)
        if hi <= L:
            return bit * L
        if lo >= H:
            return bit * H
        if lo >= L and hi <= H:
            return self.MULBIT(bit, v, label)
        if bit.is_const(1):
            return self.CLAMP(v, L, H, label)
        out = bit * L + self.relu(v - L - (1 - bit) * (hi - L), f"{label}>={L}")
        if hi > H:
            out = out - self.relu(v - H - (1 - bit) * (hi - H), f"{label}<={H}")
        return out

    def CLAMP(self, v, L: int, H: int, label="clamp") -> Aff:
        """min(max(v, L), H)."""
        v = _aff(v)
        lo, hi = self.bounds(v)
        if hi <= L:
            return Aff(c=L)
        if lo >= H:
            return Aff(c=H)
        out = v if lo >= L else L + self.relu(v - L, f"{label}>={L}")
        if hi > H:
            out = out - self.relu(v - H, f"{label}<={H}")
        return out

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
        net = Network(in_labels, out_labels, layers)
        net.set_claims(self._claims(used, index))
        return net

    def _claims(self, used, index) -> list:
        out = []
        for n in sorted(self.tight & used):
            L = self.level[n]
            out.append({"kind": "range", "layer": L - 1, "unit": index[L][n], "lo": self.lo[n], "hi": self.hi[n]})
        for a, fields in self.term_claims:
            levels = {self.level[n] for n in a.t}
            if len(levels) != 1 or not set(a.t) <= used:
                continue
            L = levels.pop()
            if L == 0:
                continue
            out.append({**fields, "layer": L - 1, "coef": [[index[L][n], w] for n, w in sorted(a.t.items())],
                        "const": a.c})
        return out


def compile_program(prog: Program) -> Network:
    """Bit-by-bit products and long division need fewer neurons per value but add layers, and every other
    signal must be relayed through them; so when they are used, the step-by-step build is made too and the
    smaller network wins.  Past MAX_PRODUCT_RANGE only the bit-by-bit build exists."""
    used = []
    net = _compile(prog, BINARY_FROM, used)
    if used:
        try:
            alt = _compile(prog, None, [])
        except CompileError:
            return net
        if alt.neuron_count() <= net.neuron_count():
            return alt
    return net


def front_network(prog: Program, keys: list, out_labels: list) -> Network:
    """A network that passes every input/state unit through and appends the value of each term key
    (products, divisions): outputs = inputs, then terms, then states, in the order the optimizer's
    rewritten program expects.  Built both ways (bit-by-bit / step-by-step) when possible; smaller wins."""
    best = None
    for binary_from in (BINARY_FROM, None):
        try:
            net = _compile(prog, binary_from, [], front=keys, front_labels=out_labels)
        except CompileError:
            continue
        if best is None or net.neuron_count() < best.neuron_count():
            best = net
    if best is None:
        raise CompileError("front network: terms too large")
    return best


def _compile(prog: Program, binary_from, used: list, front=None, front_labels=None) -> Network:
    labels = input_labels(prog)
    B = Builder(labels, input_bounds(prog))
    pos = {lab: i for i, lab in enumerate(labels)}

    types = {v.name: v.type for v in prog.inputs + prog.states}
    prods = {}

    def var_unit(name, value=None) -> Aff:
        if is_div(name):
            return division(name)
        if isinstance(name, tuple):
            return product(name)
        return B.unit(pos[name if value is None else f"{name}={value}"])

    def product(key) -> Aff:
        """x*y with y the variable of smaller range:  x*y = lo_y*x + sum_k [y >= k]*x  (k = lo_y+1..hi_y),
        [y >= k]*x' = ReLU(x' - M*ReLU(k - y))  with x' = x - lo_x >= 0, M = hi_x - lo_x.
        For x*y*z, x is the product of the factors other than the narrowest (built first, the same way)."""
        if key in prods:
            return prods[key]
        a, b = key[0], key[-1]  # for labels
        x, y = prod_split(key, types)
        tx, ty = IntT(*term_range(x, types)), types[y]
        X, Y = var_unit(x), B.unit(pos[y])
        xs, M = X - tx.lo, tx.hi - tx.lo   # x' = x - lo_x in [0, M]
        corners = term_range(key, types)
        if binary_from is not None and ty.hi - ty.lo >= binary_from:
            # x*y = lo_y*x + sum_k 2^k [bit k of y - lo_y] * x
            used.append(key)
            out = X * ty.lo
            bits = peel(Y - ty.lo, ty.hi - ty.lo, [1 << k for k in range((ty.hi - ty.lo).bit_length())], f"{y}")
            for i, (c, bit) in enumerate(bits):
                B.claim_bit(bit, y, ty.lo, c.bit_length() - 1)
                part = B.MULBIT(bit, X, f"{x}*{y}:bit{c}")
                B.claim_bit(part, y, ty.lo, c.bit_length() - 1, times=x)
                out = out + part * c
                if i + 1 < len(bits):  # running sum: one unit to carry instead of every partial product
                    out = B.squash(out, f"{a}*{b}:acc{c}", min_terms=2)
            out = B.squash(out, f"{a}*{b}", min_terms=2, known=corners)
            B.claim(out, key)
            prods[key] = out
            return out
        if ty.hi - ty.lo > MAX_PRODUCT_RANGE:
            raise CompileError(f"{'*'.join(key)}: every factor's range is wider than {MAX_PRODUCT_RANGE} values")
        # x * [y >= k] = lo_x * [y >= k] + x' * [y >= k];  sum_k lo_x * [y >= k] = lo_x * (y - lo_y)
        out = X * ty.lo + (Y - ty.lo) * tx.lo
        for k in range(ty.lo + 1, ty.hi + 1):
            gate = B.relu(Y * -1 + k, f"{y}<{k}")          # 0 when y >= k, >= 1 otherwise
            out = out + B.relu(xs - gate * M, f"{x}*[{y}>={k}]")
        out = B.squash(out, f"{a}*{b}")
        B.claim(out, key)
        prods[key] = out
        return out

    def division(key) -> Aff:
        """floor(t / d) = floor(lo / d) + sum over multiples m*d in (lo, hi] of [t >= m*d]."""
        if key in prods:
            return prods[key]
        _, terms, const, d = key
        t = _sum(var_unit(n) * c for n, c in terms) + const
        lo, hi = B.bounds(t)
        steps = range((lo // d + 1) * d, hi + 1, d)
        if binary_from is not None and len(steps) >= binary_from:
            used.append(key)
            out = B.squash(binary_division(t, lo, hi, d, key), f"/{d}", known=(lo // d, hi // d))
            B.claim(out, key)
            prods[key] = out
            return out
        if len(steps) > MAX_PRODUCT_RANGE:
            raise CompileError(f"division by {d}: {len(steps)} steps (more than {MAX_PRODUCT_RANGE})")
        out = Aff(c=lo // d)
        for c in steps:
            out = out + B.GE(t, c, lo, hi, f"/{d}")
        out = B.squash(out, f"/{d}")
        B.claim(out, key)
        prods[key] = out
        return out

    def binary_division(t, lo, hi, d, key) -> Aff:
        """Long division: r = t - q0*d in [0, R];  for k high..0:  b_k = [r >= 2^k d],  r -= 2^k d b_k.
        floor(t/d) = q0 + sum 2^k b_k.  About 3 neurons per quotient bit instead of 2 per step."""
        q0 = lo // d
        R = hi - q0 * d
        out = Aff(c=q0)
        bits = peel(t - q0 * d, R, [(1 << k) * d for k in range((R // d).bit_length())], f"/{d}")
        top = q0
        for i, (c, bit) in enumerate(bits):
            B.claim_bit(bit, key, q0, (c // d).bit_length() - 1)
            out = out + bit * (c // d)
            top += c // d
            if i + 1 < len(bits):
                # the bit is a - b, which interval arithmetic sees as [-R, R]: without the true range the
                # running sum's offset became ~1e13 (a correct but absurd bias, and int64 trouble downstream)
                out = B.squash(out, f"/{d}:acc{c}", min_terms=2, known=(q0, top))
        return out

    def peel(r, R, weights, label) -> list:
        """Greedy bits of r in [0, R] against weights (each at least twice the one below, largest first):
        b = [r >= c],  r -= c*b.  One layer per bit (see below).  Interval arithmetic sees a - b as [-R, R]
        and would blow the remainder's bounds up by a factor c per bit, so each carried remainder gets its
        true range [0, R] (`known`, claimed for the verifier).  (Also claiming each carried remainder as
        a linear form over the rules' bits was tried: the ~1e9 coefficients made CP-SAT slower, not faster.)"""
        out = []
        weights = [c for c in sorted(weights, reverse=True) if c <= R]
        for i, c in enumerate(weights):
            last = i + 1 == len(weights)
            if c * (R - c + 1) <= MAX_MAGNITUDE:
                # one layer per bit:  a = ReLU(r - c + 1), b = ReLU(r - c), bit = a - b,  and r itself carried
                # alongside, so the next remainder r - c*a + c*b is affine in this layer.  c*a alone can reach
                # c*(R - c + 1) although r - c*a + c*b stays in [0, R]: hence the magnitude test
                a = B.relu(r - (c - 1), f"{label}:ge{c}:a", known=(0, R - c + 1))
                b = B.relu(r - c, f"{label}:ge{c}:b", known=(0, R - c))
                out.append((c, a - b))
                if not last:
                    r = B.relu(r, f"{label}:r{c}", known=(0, R)) - a * c + b * c
            else:
                # two layers, small numbers: gap = ReLU(c - r) in [0, c], bit = ReLU(1 - gap) in [0, 1]
                bit = B.relu(1 - B.relu(c - r, f"{label}:bit{c}:gap", known=(0, c)), f"{label}:bit{c}", known=(0, 1))
                out.append((c, bit))
                if not last:
                    r = B.relu(r, f"{label}:r{c}", known=(0, R)) - bit * c
            R = max(min(R, c - 1), R - c)
        return out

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
        if isinstance(e, LinCmp):
            t = _sum(var_unit(n) * c for n, c in e.terms)
            lo, hi = B.bounds(t)
            label = fmt_lin(e.terms)
            ge = B.GE(t, e.const, lo, hi, label)
            if e.op == ">=":
                return ge
            b = B.AND([ge, 1 - B.GE(t, e.const + 1, lo, hi, label)], f"{label}=={e.const}")
            return 1 - b if e.op == "!=" else b
        if isinstance(e, Not):
            return 1 - bit(e.expr)
        if isinstance(e, And):
            return B.AND([bit(x) for x in e.items])
        if isinstance(e, Or):
            return B.OR([bit(x) for x in e.items])
        raise AssertionError(e)

    if front is not None:
        n_in = sum(len(_labels(v.name, v.type)) for v in prog.inputs)
        units = [B.unit(i) for i in range(len(labels))]
        outs = units[:n_in] + [var_unit(k) for k in front] + units[n_in:]
        return B.finalize(outs, labels, front_labels)

    # first matching rule wins
    fires, earlier = [], Aff()
    for i, r in enumerate(prog.rules):
        c = Aff(c=1) if r.cond is None else bit(r.cond)
        fires.append(c if earlier.is_const(0) else B.relu(c - earlier, f"fire{i}"))
        earlier = earlier + c

    def setters(name):
        return [(f, r.assigns[name]) for f, r in zip(fires, prog.rules) if name in r.assigns]

    def int_unit(name, t, s, base: Aff) -> Aff:
        """sum over setters of fire * value, plus `base` (what is left when no setter fires);
        an assigned expression is clamped to t's range (saturating arithmetic)."""
        out = base
        for f, x in s:
            if isinstance(x, LinExpr):
                raw = _sum(var_unit(n) * c for n, c in x.terms) + x.const
                out = out + B.MULCLAMP(f, raw, t.lo, t.hi, f"{name}:=")
            else:
                out = out + f * x
        return out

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
            outs.append(int_unit(v.name, v.type, s, unset * v.default))
    for v in prog.states:
        s = setters(v.name)
        if isinstance(v.type, IntT):
            keep = B.MULBIT(1 - _sum(f for f, _ in s), var_unit(v.name), f"keep {v.name}")
            outs.append(int_unit(v.name, v.type, s, keep))
            continue
        any_set = _sum(f for f, _ in s)
        vals = v.type.values if isinstance(v.type, EnumT) else [True]
        for val in vals:
            cur = var_unit(v.name, val) if isinstance(v.type, EnumT) else var_unit(v.name)
            keep = cur if not s else B.relu(cur - any_set, f"keep {v.name}")
            outs.append(_sum(f for f, x in s if x == val) + keep)

    return B.finalize(outs, labels, output_labels(prog))
