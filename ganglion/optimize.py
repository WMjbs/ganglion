"""Optimizing compiler (backend A+): the hand-design tricks Claude found, turned into rules.

Pipeline
  1. Indicator algebra.  Every rule firing  fire_i = c_i * prod_{j<i} (1 - c_j)  is expanded into a
     polynomial: integer coefficients times *cubes* (conjunctions of literals such as x<c, x>=c, b, !b,
     m==v, m!=v).  Negating a whole cube stays a subtraction: !(A&B) = 1 - A*B   ("reuse by subtraction").
  2. Simplification.
       - contradictory cubes vanish, implied literals are dropped
       - adjacent intervals merge:   X*[x<15] + X*[15<=x<30]  ->  X*[x<30]
       - complements merge:          X*L + X*!L  ->  X
       - subtraction to negation:    X - X*L  ->  X*!L
       - OR folding:                 X*A + X*!A*B  ->  X*(A or B)        (at most one int threshold)
  3. Output form.  A 0/1 output unit is either P (cases where it is 1) or 1 - Q (cases where it is 0);
     the choice that needs fewer distinct cubes over all units wins       ("off = 1 - high - low").
  4. Layer 1: zero tests.  A neuron ReLU(t) is 0 exactly when a group of literals holds.  One group may
     hold one int threshold plus any number of bool/enum literals, folded with large weights
     ("fold rain in with +100").  The fewest groups covering every cube are chosen (CP-SAT if present).
  5. Layer 2: one neuron per cube,  ReLU(1 - sum of its zero tests)   (inhibitor trick).
     Output = integer combination of cubes.
  If no cube contains an int threshold, step 4 is skipped: each cube is a single neuron
  ReLU(1 - sum of bool tests) on the inputs (one hidden layer).  If every cube has at most one
  threshold, a one-layer form with two neurons per threshold cube is built too (the smaller wins).
  Arithmetic: linear conditions are literals [sum a x >= c] like thresholds; an assigned expression
  (or a kept int state) adds product neurons  cube * clamp(v) = B*cube + ReLU(v - B - (M-B)*S) - ...
  next to the cube neurons (see `products`).  Products x*y and divisions floor(t/d) are lifted out as fresh
  inputs and computed by a front network from the plain compiler (see `lift_terms`).

Every network produced here must still pass `verify`; nothing in this file is trusted on its own.
"""
from __future__ import annotations

import functools
import hashlib
import itertools
import random
from collections import defaultdict
from typing import Optional

import numpy as np

from .ast import And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Program, Ref, lin_range
from .codec import input_labels, output_labels
from .compiler import CompileError


# Budgets in work units (see _spend; about 0.15-0.6 M per second).  Measured with benchmarks/count_work.py (design 6.13):
# one visiting order costs <= 1.3 M on almost every example and benchmark, 10-16 M on the five biggest.
ORDER_WORK = 1_500_000  # try more visiting orders only while one order costs less than this (~3 s)
COMPILE_WORK = 20_000_000  # compile_best: past this, the plain compiler's network (~1 min)


class CompileBudget(CompileError):
    """The optimizer used up its work budget (compile_best then keeps the plain compiler's network)."""


# Work = terms walked by _items (every rewrite scan) + 10 per new cube normal form: these two track the
# optimizer's time within about 3x on logic and arithmetic programs alike (benchmarks/count_work.py, design 6.13).
# Counting work instead of seconds keeps every result independent of the machine's speed
# (build/recheck regenerate networks byte for byte).
_WORK = None  # [units left], or None: unlimited
_SPENT = [0]


def _spend(n=1):
    _SPENT[0] += n
    if _WORK is not None:
        _WORK[0] -= n
        if _WORK[0] < 0:
            raise CompileBudget("optimizer: work budget used up")
from .network import Layer, Network

MAX_TERMS = 20000


# ---------------------------------------------------------------- deterministic order
# Rewrite rules are applied greedily, so the order in which cubes and literals are visited can change the
# result.  Python sets iterate in hash order (PYTHONHASHSEED), so every visit goes through these keys.
# _SALT = 0 is the canonical order; other salts give other (still deterministic) orders to try.
_SALT = 0


@functools.lru_cache(maxsize=None)
def _lkey_salted(salt, L):
    r = repr(L)
    if not salt:
        return r
    return hashlib.md5(f"{salt}:{r}".encode()).hexdigest() + r


def _lkey(L):
    return _lkey_salted(_SALT, L)


def _lits(c):
    return sorted(c, key=_lkey)


@functools.lru_cache(maxsize=1 << 20)
def _ckey_salted(salt, c):
    return tuple(sorted(_lkey_salted(salt, L) for L in c))


def _ckey(c):
    return _ckey_salted(_SALT, c)


def _items(p):
    _spend(1 + len(p))
    return sorted(p.items(), key=lambda kv: _ckey(kv[0]))

# ---------------------------------------------------------------- literals
# ("ge", x, c): x >= c      ("lt", x, c): x < c
# ("b", x, v):  bool x == v
# ("eq", x, v), ("ne", x, v): enum
# ("or", frozenset{A, B}):   A or B  (A, B atomic; at most one int threshold)
# ("sh", x, "lt", c, B, d):  x < c + d*[B]     ("sh", x, "ge", c, B, d):  x >= c - d*[B]
#                            a threshold that moves when the bool/enum literal B holds
# ("lin", ((x, a), ...), c): sum a*x >= c   (linear condition over int variables)


def neg(L):
    k = L[0]
    if k == "ge":
        return ("lt", L[1], L[2])
    if k == "lt":
        return ("ge", L[1], L[2])
    if k == "b":
        return ("b", L[1], not L[2])
    if k == "eq":
        return ("ne", L[1], L[2])
    if k == "ne":
        return ("eq", L[1], L[2])
    if k == "sh":
        _, x, op, c, B, d = L
        return ("sh", x, "ge", c + d, neg(B), d) if op == "lt" else ("sh", x, "lt", c - d, neg(B), d)
    if k == "lin":  # not (sum a x >= c)  <=>  sum (-a) x >= 1 - c
        return ("lin", tuple((n, -a) for n, a in L[1]), 1 - L[2])
    raise ValueError("composite literal has no atomic negation")


def is_threshold(L) -> bool:
    return L[0] in ("ge", "lt")


def thr_like(L) -> bool:
    """Literal whose zero test reads an int variable (at most one per layer-1 neuron)."""
    return L[0] in ("ge", "lt", "sh", "lin")


def has_threshold(L) -> bool:
    return thr_like(L) or (L[0] == "or" and any(thr_like(x) for x in L[1]))


class Algebra:
    def __init__(self, prog: Program):
        self.prog = prog
        self.types = {v.name: v.type for v in prog.inputs + prog.states}

    # ---------------------------------------------------- cube normal form
    def norm(self, lits) -> Optional[frozenset]:
        """Canonical cube, or None if it is contradictory (cached)."""
        key = lits if isinstance(lits, frozenset) else frozenset(lits)
        cache = self.__dict__.setdefault("_norm_cache", {})
        if key not in cache:
            cache[key] = self._norm(key)
        return cache[key]

    def _norm(self, lits) -> Optional[frozenset]:
        _spend(10)
        lo, hi = {}, {}   # int var -> tightest x >= lo, x < hi
        bools, eqs, nes, ors, lins = {}, {}, defaultdict(set), set(), set()
        lits = set(lits)
        for L in [L for L in lits if L[0] == "sh"]:  # B decided by the cube -> plain threshold
            _, x, op, c, B, d = L
            if B in lits or neg(B) in lits:
                on = B in lits
                lits.discard(L)
                lits.add((op, x, (c + d if on else c) if op == "lt" else (c - d if on else c)))
        for L in lits:
            k = L[0]
            if k == "ge":
                lo[L[1]] = max(lo.get(L[1], L[2]), L[2])
            elif k == "lt":
                hi[L[1]] = min(hi.get(L[1], L[2]), L[2])
            elif k == "b":
                if bools.get(L[1], L[2]) != L[2]:
                    return None
                bools[L[1]] = L[2]
            elif k == "eq":
                if eqs.get(L[1], L[2]) != L[2]:
                    return None
                eqs[L[1]] = L[2]
            elif k == "ne":
                nes[L[1]].add(L[2])
            elif k == "sh":
                ors.add(L)
            elif k == "lin":
                lins.add(L)
            else:
                ors.add(L)
        out = set()
        for x in set(lo) | set(hi):
            t = self.types[x]
            a, b = max(lo.get(x, t.lo), t.lo), min(hi.get(x, t.hi + 1), t.hi + 1)
            if a >= b:
                return None
            if a > t.lo:
                out.add(("ge", x, a))
            if b <= t.hi:
                out.add(("lt", x, b))
        for L in lins:  # sum a x >= c over the box the cube leaves for each variable
            if neg(L) in lins:
                return None
            mn = mx = 0
            for x, a in L[1]:
                t = self.types[x]
                xa, xb = max(lo.get(x, t.lo), t.lo), min(hi.get(x, t.hi + 1), t.hi + 1) - 1
                mn += min(a * xa, a * xb)
                mx += max(a * xa, a * xb)
            if mx < L[2]:
                return None
            if mn < L[2]:
                out.add(L)
        out |= {("b", x, v) for x, v in bools.items()}
        for x in set(eqs) | set(nes):
            vals = self.types[x].values
            if x in eqs:
                if eqs[x] in nes[x]:
                    return None
                out.add(("eq", x, eqs[x]))
                continue
            left = [v for v in vals if v not in nes[x]]
            if not left:
                return None
            if len(left) == 1:
                out.add(("eq", x, left[0]))
            else:
                out |= {("ne", x, v) for v in nes[x]}
        for L in ors:  # an OR already implied by the cube is true
            if L[0] == "sh":
                _, x, op, c, B, d = L
                t = self.types[x]
                a = max(lo.get(x, t.lo), t.lo)
                b = min(hi.get(x, t.hi + 1), t.hi + 1)
                if op == "lt":           # x < c + d[B]
                    if b <= c:           # already x < c: always true here
                        continue
                    if a >= c + d:       # x >= c + d: never true
                        return None
                else:                    # x >= c - d[B]
                    if a >= c:
                        continue
                    if b <= c - d:
                        return None
                out.add(L)
            elif not any(self._implied(m, out) for m in L[1]):
                out.add(L)
        return frozenset(out)

    def closure(self, cube, lits) -> frozenset:
        """The cube plus every literal from `lits` that it implies (used to share layer-1 tests)."""
        out = set(cube)
        for L in lits:
            if L in out or L[0] == "or":
                continue
            if self.norm(set(cube) | {neg(L)}) is None:
                out.add(L)
        return frozenset(out)

    def _implied(self, L, cube) -> bool:
        return self.norm(set(cube) | {neg(L)}) is None if L[0] != "or" else False

    # ---------------------------------------------------- polynomials: {cube: coeff}
    @staticmethod
    def const(c):
        return {frozenset(): c} if c else {}

    def add(self, *ps):
        out = defaultdict(int)
        for p in ps:
            for k, v in p.items():
                out[k] += v
        return {k: v for k, v in out.items() if v}

    def scale(self, p, s):
        return {k: v * s for k, v in p.items()} if s else {}

    def mul(self, p, q):
        out = defaultdict(int)
        for a, x in p.items():
            for b, y in q.items():
                c = self.norm(a | b)
                if c is not None:
                    out[c] += x * y
        if len(out) > MAX_TERMS:
            raise CompileError("optimizer: too many terms (expression blow-up)")
        return {k: v for k, v in out.items() if v}

    def lit(self, *lits):
        c = self.norm(set(lits))
        return {} if c is None else {c: 1}

    def one_minus(self, p):
        return self.add(self.const(1), self.scale(p, -1))

    # ---------------------------------------------------- conditions
    def cond(self, e):
        if isinstance(e, Ref):
            return self.lit(("b", e.name, True))
        if isinstance(e, Not):
            return self.simplify(self.one_minus(self.cond(e.expr)))
        if isinstance(e, And):
            p = self.const(1)
            for x in e.items:
                p = self.mul(p, self.cond(x))
            return self.simplify(p)
        if isinstance(e, Or):
            p = self.const(0)
            for x in e.items:  # a or b = a + b - ab
                q = self.cond(x)
                p = self.add(p, q, self.scale(self.mul(p, q), -1))
            return self.simplify(p)
        if isinstance(e, LinCmp):
            ge = ("lin", e.terms, e.const)
            if e.op == ">=":
                return self.lit(ge)
            eq = self.lit(ge, neg(("lin", e.terms, e.const + 1)))
            return eq if e.op == "==" else self.simplify(self.one_minus(eq))
        assert isinstance(e, Cmp)
        t, x, c, op = self.types[e.name], e.name, e.value, e.op
        if isinstance(t, BoolT):
            v = c if op == "==" else (not c)
            return self.lit(("b", x, v))
        if isinstance(t, EnumT):
            return self.lit(("eq" if op == "==" else "ne", x, c))
        if op == ">=":
            return self.lit(("ge", x, c))
        if op == ">":
            return self.lit(("ge", x, c + 1))
        if op == "<":
            return self.lit(("lt", x, c))
        if op == "<=":
            return self.lit(("lt", x, c + 1))
        eq = self.lit(("ge", x, c), ("lt", x, c + 1))
        return eq if op == "==" else self.simplify(self.one_minus(eq))

    # ---------------------------------------------------- simplification
    def simplify(self, p, shift=False, orf=False, merge=True, diff=False):
        p = {k: v for k, v in p.items() if v}
        while True:
            q = p
            if merge:
                q = self._merge_intervals(q, diff)
                q = self._merge_pairs(q)
            if shift:
                q = self._fold_shift(q)
            if orf:
                q = self._fold_or(q)
            if q == p:
                return p
            p = q

    def _merge_intervals(self, p, diff=False):
        """X*[a<=x<b] + X*[b<=x<c] -> X*[a<=x<c] (same coefficient); also X*L + X*!L -> X."""
        changed = True
        while changed:
            changed = False
            for x, t in self.types.items():
                if not isinstance(t, IntT):
                    continue
                groups = defaultdict(list)
                for cube, v in _items(p):
                    rest = frozenset(L for L in cube if not (is_threshold(L) and L[1] == x))
                    a = next((L[2] for L in cube if L[0] == "ge" and L[1] == x), t.lo)
                    b = next((L[2] for L in cube if L[0] == "lt" and L[1] == x), t.hi + 1)
                    groups[(rest, v)].append((a, b, cube))
                # X*[a<=x<b] - X*[a<=x<c] (c<b) -> X*[c<=x<b]; X*[a<=x<b] - X*[c<=x<b] (c>a) -> X*[a<=x<c]
                byrest = defaultdict(list)
                for (rest, v), ivs in (groups.items() if diff else ()):
                    for a_, b_, c_ in ivs:
                        byrest[rest].append((a_, b_, c_, v))
                for rest, ivs in byrest.items():
                    for (a1, b1, c1, v1), (a2, b2, c2, v2) in itertools.permutations(ivs, 2):
                        if v2 != -v1:
                            continue
                        if a1 == a2 and b2 < b1:
                            lo_, hi_ = b2, b1
                        elif b1 == b2 and a2 > a1:
                            lo_, hi_ = a1, a2
                        else:
                            continue
                        new = self.norm(set(rest) | {("ge", x, lo_), ("lt", x, hi_)})
                        p = dict(p)
                        del p[c1], p[c2]
                        if new is not None:
                            p[new] = p.get(new, 0) + v1
                        p = {k: w for k, w in p.items() if w}
                        changed = True
                        break
                    if changed:
                        break
                if changed:
                    break
                for (rest, v), ivs in groups.items():
                    if len(ivs) < 2:
                        continue
                    ivs.sort()
                    for (a1, b1, c1), (a2, b2, c2) in zip(ivs, ivs[1:]):
                        if b1 == a2:
                            new = self.norm(set(rest) | {("ge", x, a1), ("lt", x, b2)})
                            p = dict(p)
                            del p[c1], p[c2]
                            if new is not None:
                                p[new] = p.get(new, 0) + v
                            p = {k: w for k, w in p.items() if w}
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
        return p

    def _merge_pairs(self, p):
        """X*L + X*!L -> X ;  a*X - a*X*L -> a*X*!L  (atomic, non-threshold L; thresholds use intervals)."""
        for cube, v in _items(p):
            if cube not in p:
                continue
            for L in _lits(cube):
                if L[0] == "or":
                    continue
                base = cube - {L}
                partner = self.norm(set(base) | {neg(L)})
                if partner is not None and partner != cube and p.get(partner) == v and not is_threshold(L):
                    p = dict(p)
                    del p[cube], p[partner]
                    p[base] = p.get(base, 0) + v
                    return {k: w for k, w in p.items() if w}
                if p.get(base) == -v and base != cube:
                    new = self.norm(set(base) | {neg(L)})
                    p = dict(p)
                    del p[cube], p[base]
                    if new is not None:
                        p[new] = p.get(new, 0) - v
                    return {k: w for k, w in p.items() if w}
        # a*C1 - a*C2 with C2 = C1 & L (after normal form, so implied literals may be gone) -> a*C1 & !L
        for c2, v in _items(p):
            for c1, w in _items(p):
                if w != -v or c1 == c2 or len(c1) > len(c2) + 1:
                    continue
                for L in _lits(c2):
                    if L[0] == "or" or L in c1:
                        continue
                    if self.norm(set(c1) | {L}) == c2:
                        new = self.norm(set(c1) | {neg(L)})
                        q = dict(p)
                        del q[c1], q[c2]
                        if new is not None:
                            q[new] = q.get(new, 0) + w
                        return {k: x for k, x in q.items() if x}
        return p

    def bounds(self, cube, x):
        """(lower, upper, rest) for int var x; None if x has more than one bound of a kind."""
        lows = [L for L in cube if L[1:2] == (x,) and (L[0] == "ge" or (L[0] == "sh" and L[2] == "ge"))]
        ups = [L for L in cube if L[1:2] == (x,) and (L[0] == "lt" or (L[0] == "sh" and L[2] == "lt"))]
        if len(lows) > 1 or len(ups) > 1:
            return None
        lo, up = (lows or [None])[0], (ups or [None])[0]
        return lo, up, cube - {lo, up}

    def _fold_shift(self, p):
        """X*[g<=x<a] + X*B*[a<=x<b] -> X*[g<=x < a + (b-a)*B]
           X*[b<=x<u] + X*B*[a<=x<b] -> X*[x >= b - (b-a)*B, x<u]"""
        items = _items(p)
        for x, t in self.types.items():
            if not isinstance(t, IntT):
                continue
            info = [(c, v, self.bounds(c, x)) for c, v in items]
            info = [(c, v, bd) for c, v, bd in info if bd is not None and (bd[0] or bd[1])]
            for c1, v, (lo1, up1, R1) in info:
                for c2, w, (lo2, up2, R2) in info:
                    if abs(w) != abs(v) or c2 == c1 or not R1 <= R2 or len(R2 - R1) != 1:
                        continue
                    B = next(iter(R2 - R1))
                    if B[0] not in ("b", "eq", "ne"):
                        continue
                    if lo2 is not None and lo2[0] != "ge" or up2 is not None and up2[0] != "lt":
                        continue
                    a = lo2[2] if lo2 else t.lo
                    bb = up2[2] if up2 else t.hi + 1
                    new = None
                    if w == -v:
                        # X*[g<=x<u] - X*B*[g<=x<b] (b<=u)  -> X*[x >= b - (b-g)*!B, x<u]
                        # X*[g<=x<u] - X*B*[a<=x<u] (a>=g)  -> X*[g<=x, x < a + (u-a)*!B]
                        g = lo1[2] if lo1 is not None and lo1[0] == "ge" else (t.lo if lo1 is None else None)
                        u = up1[2] if up1 is not None and up1[0] == "lt" else (t.hi + 1 if up1 is None else None)
                        if g is None or u is None:
                            continue
                        if a == g and bb < u and up2 is not None:
                            new = set(R1) | ({up1} if up1 else set()) | {("sh", x, "ge", bb, neg(B), bb - g)}
                        elif bb == u and a > g and lo2 is not None:
                            new = set(R1) | ({lo1} if lo1 else set()) | {("sh", x, "lt", a, neg(B), u - a)}
                    elif up1 is not None and up1[0] == "lt" and up1[2] == a and lo2 is not None                             and (lo1 is None or lo1[0] == "ge"):
                        new = set(R1) | ({lo1} if lo1 else set()) | {("sh", x, "lt", a, B, bb - a)}
                    elif lo1 is not None and lo1[0] == "ge" and lo1[2] == bb and up2 is not None                             and (up1 is None or up1[0] == "lt"):
                        new = set(R1) | ({up1} if up1 else set()) | {("sh", x, "ge", bb, B, bb - a)}
                    if new is None:
                        continue
                    cube = self.norm(new)
                    if cube is None:
                        continue
                    q = dict(p)
                    del q[c1], q[c2]
                    if cube is not None:
                        q[cube] = q.get(cube, 0) + v
                    return {k: y for k, y in q.items() if y}
        return p

    def _fold_or(self, p):
        """X*A + X*!A*B -> X*(A or B)  and  X*A + X*B - X*A*B -> X*(A or B);
        A and B atomic, not both int thresholds."""
        for cube, v in _items(p):   # inclusion-exclusion form
            for A in _lits(cube):
                for B in _lits(cube):
                    if A >= B or A[0] in ("or", "sh") or B[0] in ("or", "sh") or (thr_like(A) and thr_like(B)):
                        continue
                    X = cube - {A, B}
                    ca, cb = self.norm(X | {A}), self.norm(X | {B})
                    if p.get(ca) != -v or p.get(cb) != -v:
                        continue
                    new = self.norm(set(X) | {("or", frozenset({A, B}))})
                    q = dict(p)
                    del q[cube], q[ca], q[cb]
                    q[new] = q.get(new, 0) - v
                    return {k: x for k, x in q.items() if x}
        for cube, v in _items(p):
            for A in _lits(cube):
                if A[0] == "or":
                    continue
                X = cube - {A}
                nA = neg(A)
                for other, w in _items(p):
                    if w != v or other == cube or nA not in other:
                        continue
                    extra = other - X - {nA}
                    if not X <= other or len(extra) != 1:
                        continue
                    B = next(iter(extra))
                    if B[0] in ("or", "sh") or (thr_like(A) and thr_like(B)):
                        continue
                    new = self.norm(set(X) | {("or", frozenset({A, B}))})
                    q = dict(p)
                    del q[cube], q[other]
                    q[new] = q.get(new, 0) + v
                    return {k: x for k, x in q.items() if x}
        return p


# ---------------------------------------------------------------- program -> unit polynomials

def rewrite(alg: Algebra, p, sides: dict, positive: bool):
    """Re-express cubes as differences so that different units can share cubes.
      sides[x] == 'ge':  X*[lo<=x<up] -> X*[x>=lo] - X*[x>=up],   X*[x<up] -> X - X*[x>=up]
      sides[x] == 'lt':  X*[lo<=x<up] -> X*[x<up] - X*[x<lo],     X*[x>=lo] -> X - X*[x<lo]
      positive:          X*!b -> X - X*b,   X*[m!=v] -> X - X*[m==v]
    Bounds may be moving thresholds; an interval is only split when every lower bound <= every upper bound."""
    def step(cube):
        for x, side in sides.items():
            if side is None:
                continue
            bd = alg.bounds(cube, x)
            if bd is None:
                continue
            lo, up, rest = bd
            if lo is not None and up is not None:
                if _range(lo)[1] > _range(up)[0]:
                    continue
                if side == "ge":
                    return [(rest | {lo}, 1), (rest | {neg(up)}, -1)]
                return [(rest | {up}, 1), (rest | {neg(lo)}, -1)]
            if side == "ge" and up is not None:
                return [(rest, 1), (rest | {neg(up)}, -1)]
            if side == "lt" and lo is not None:
                return [(rest, 1), (rest | {neg(lo)}, -1)]
        if positive:
            for L in _lits(cube):
                if (L[0] == "b" and not L[2]) or L[0] == "ne":
                    rest = cube - {L}
                    return [(rest, 1), (rest | {neg(L)}, -1)]
        return None

    # work list: only cubes that were just created are examined again (deterministic order)
    from collections import deque
    out = dict(p)
    queue = deque(c for c, _ in _items(out))
    steps = 0
    while queue:
        cube = queue.popleft()
        if cube not in out:
            continue
        parts = step(cube)
        if not parts:
            continue
        steps += 1
        if steps > 200000:
            raise CompileError("optimizer: rewriting did not settle")
        v = out.pop(cube)
        for c, k in parts:
            c = alg.norm(c)
            if c is None:
                continue
            w = out.get(c, 0) + k * v
            if w:
                out[c] = w
                queue.append(c)
            else:
                out.pop(c, None)
        if len(out) > MAX_TERMS:
            raise CompileError("optimizer: too many terms (expression blow-up)")
    return out


def _range(L):
    """Range of the (possibly moving) bound of a lower/upper literal."""
    if L[0] in ("ge", "lt"):
        return L[2], L[2]
    _, x, op, c, B, d = L
    return (c - d, c) if op == "ge" else (c, c + d)


def rule_chain(prog: Program, alg: Algebra, shift: bool = False):
    """[(fire_i, assigns_i, N_i, N_{i+1})]: N_i = region where no earlier rule fired; fire_i = c_i * N_i."""
    out, not_yet = [], alg.const(1)
    for r in prog.rules:
        c = alg.const(1) if r.cond is None else alg.cond(r.cond)
        fire = alg.simplify(alg.mul(c, not_yet), shift=shift, diff=shift)
        nxt = alg.simplify(alg.mul(not_yet, alg.one_minus(c)), shift=shift, diff=shift)
        out.append((fire, r.assigns, not_yet, nxt))
        not_yet = nxt
        if r.cond is None:
            break
    if not_yet:
        out.append((not_yet, {}, not_yet, {}))
    return out


def _prod_spec(x, t: IntT, types: dict, glob: Optional[dict] = None, rng: Optional[tuple] = None):
    """How cube * clamp(x, t.lo, t.hi) is built for a LinExpr x; `types` = variable ranges inside the cube,
    `glob` = ranges everywhere (default: the same):
      ("const", k)               the clamped value is k everywhere in the cube
      ("prod", B, M, H, upper)   cube*clamp(x) = B*cube + ReLU(x - B - (M - B)*S) - [upper] ReLU(x - H - (M - H)*S)
                                 S = sum of the cube's zero tests (0 inside the cube, >= 1 outside);
                                 M = max of x everywhere, so both ReLUs are off outside the cube.
    B (the part that stays in the cube polynomial) is 0 whenever possible, so no cube neuron is needed."""
    lo, hi = rng if rng is not None else lin_range(x.terms, x.const, types)
    if hi <= t.lo or lo == hi:
        return ("const", max(t.lo, min(t.hi, lo)))
    if lo >= t.hi:
        return ("const", t.hi)
    M = lin_range(x.terms, x.const, glob)[1] if glob else hi
    B = t.lo if lo < t.lo else (0 if lo >= 0 else lo)
    return ("prod", B, max(M, B + 1), t.hi, hi > t.hi)


def _keep(name: str) -> LinExpr:
    return LinExpr(((name, 1),), 0)


def _int_value(x, t, types):
    """Contribution of an assigned value to the cube polynomial of an int unit."""
    if isinstance(x, LinExpr):
        sp = _prod_spec(x, t, types)
        return sp[1]
    return x


def _units_from(prog: Program, alg: Algebra, fires, fin):
    """Output units from fire polynomials [(poly, assigns)].  For int units the polynomial holds the
    constant part only; assigned expressions and kept int states add product neurons (`products`)."""
    units = []
    for v in prog.outputs:
        t = v.type
        if isinstance(t, IntT):
            p = alg.add(*[alg.scale(f, _int_value(a.get(v.name, v.default), t, alg.types)) for f, a in fires])
            units.append(("int", fin(p)))
            continue
        vals = t.values if isinstance(t, EnumT) else [True]
        for val in vals:
            def hit(a):
                x = a.get(v.name, v.default)
                return x == val if isinstance(t, EnumT) else bool(x)
            one = alg.add(*[f for f, a in fires if hit(a)])
            zero = alg.add(*[f for f, a in fires if not hit(a)])
            units.append(("bit", fin(one), fin(zero)))
    for v in prog.states:
        t = v.type
        if isinstance(t, IntT):
            p = alg.add(*[alg.scale(f, _int_value(a.get(v.name, _keep(v.name)), t, alg.types)) for f, a in fires])
            units.append(("int", fin(p)))
            continue
        vals = t.values if isinstance(t, EnumT) else [True]
        for val in vals:
            cur = alg.lit(("eq", v.name, val)) if isinstance(t, EnumT) else alg.lit(("b", v.name, True))
            one, zero = [], []
            for f, a in fires:
                if v.name in a:
                    hit = a[v.name] == val if isinstance(t, EnumT) else bool(a[v.name])
                    (one if hit else zero).append(f)
                else:  # kept: 1 exactly when the current state is 1
                    one.append(alg.mul(f, cur))
                    zero.append(alg.mul(f, alg.one_minus(cur)))
            units.append(("bit", fin(alg.add(*one)), fin(alg.add(*zero))))
    return units


def products(prog: Program, alg: Algebra, joint: bool = True):
    """Product terms [(unit index, cube, coef, LinExpr, spec)] and constant parts [(unit, cube, coef, None,
    None)]: for every int unit, the regions where an expression is assigned (or an int state is kept)
    times the clamped value.  Each region may be written as R or 1 - (complement of R), with or without
    enum expansion; the combination with the fewest neurons after merging per cube wins."""
    fires = [(f, a) for f, a, _, _ in rule_chain(prog, alg, shift=True)]
    out, unit = [], 0
    for v in prog.outputs + prog.states:
        t = v.type
        if not isinstance(t, IntT):
            unit += len(t.values) if isinstance(t, EnumT) else 1
            continue
        fallback = v.default if v in prog.outputs else _keep(v.name)
        regions = {}
        for f, a in fires:
            x = a.get(v.name, fallback)
            if isinstance(x, LinExpr) and _prod_spec(x, t, alg.types)[0] == "prod":
                regions[x] = alg.add(regions.get(x, {}), f)
        options = []
        for x in sorted(regions, key=repr):
            R = alg.simplify(regions[x], shift=True, diff=True)
            C = alg.simplify(alg.one_minus(R), shift=True, diff=True)
            cands = [R, _expand_enums(alg, R), _collapse_enums(alg, R)]
            cands += [alg.add(alg.const(1), alg.scale(q, -1))
                      for q in (C, _expand_enums(alg, C), _collapse_enums(alg, C))]
            uniq = []
            for q in cands:
                if q not in uniq:
                    uniq.append(q)
            options.append([(x, q) for q in uniq])
        if not joint:  # each region on its own: fewest neurons for that region alone
            pick = []
            for opts in options:
                def alone(o):
                    per = defaultdict(list)
                    for cube, coef in _items(o[1]):
                        per[cube].append((coef, o[0], t))
                    ts = _merge_cubes(alg, unit, per)
                    return (sum((1 + e[4][4]) if e[3] is not None else (1 if e[1] else 0) for e in ts),
                            len(o[1]), sum(len(c) for c in o[1]))
                pick.append(min(opts, key=alone))
            options = [[o] for o in pick]
        combos = list(itertools.product(*options))
        if len(combos) > 256:
            combos = combos[:1] + random.Random(0).sample(combos[1:], 255)
        best = None
        for combo in combos:
            per_cube = defaultdict(list)
            for x, q in combo:
                for cube, coef in _items(q):
                    per_cube[cube].append((coef, x, t))
            terms = _merge_cubes(alg, unit, per_cube)
            # neurons; then product cubes with a threshold (they rule out the one-layer form); then size
            cost = (sum((1 + e[4][4]) if e[3] is not None else (1 if e[1] else 0) for e in terms),
                    sum(1 for e in terms if e[3] is not None and any(thr_like(L) for L in e[1])),
                    len(terms), sum(len(e[1]) for e in terms))
            if best is None or cost < best[0]:
                best = (cost, terms)
        if best:
            out += best[1]
        unit += 1
    return out


def _merge_cubes(alg: Algebra, unit: int, per_cube):
    """Per cube: B*cube is already in the unit polynomial (B from the whole range); the rest is built here.
    Values that never saturate inside the cube are added up first: sum coef*cube*x = cube*(sum coef*x)."""
    wide = IntT(-10 ** 12, 10 ** 12)
    out = []
    for cube, items in sorted(per_cube.items(), key=lambda kv: _ckey(kv[0])):
        box = _box(cube, alg.types)
        held = 0
        lin_terms, lin_const, clamped = defaultdict(int), 0, []
        for coef, x, t in items:
            held += coef * _prod_spec(x, t, alg.types)[1]
            lo, hi = _xrange(x, cube, box)
            if t.lo <= lo and hi <= t.hi:
                for n, a in x.terms:
                    lin_terms[n] += coef * a
                lin_const += coef * x.const
            else:
                clamped.append((coef, x, t))
        parts = []
        terms = tuple(sorted((n, a) for n, a in lin_terms.items() if a))
        if terms:
            y = LinExpr(terms, lin_const)
            if _xrange(y, cube, box)[1] <= 0:  # never positive here: cube*y = -cube*(-y), nothing left for B
                parts.append((-1, LinExpr(tuple((n, -a) for n, a in terms), -lin_const), wide))
            else:
                parts.append((1, y, wide))
        else:
            held -= lin_const
        parts += clamped
        for coef, x, t in parts:
            sp = _prod_spec(x, t, box, alg.types, _xrange(x, cube, box))
            held -= coef * sp[1]
            if sp[0] == "prod":
                out.append((unit, cube, coef, x, sp))
        if held:
            out.append((unit, cube, -held, None, None))
    return out


def _expand_enums(alg: Algebra, p):
    """Write m != a & m != b ... as the sum over the remaining values (m == c) + (m == d) + ...,
    then merge again: lets X*[m==c & x<3] + X*[m==c & x>=3] collapse to X*[m==c]."""
    out = {}
    for cube, v in _items(p):
        nes = defaultdict(set)
        for L in cube:
            if L[0] == "ne":
                nes[L[1]].add(L[2])
        parts = [frozenset(cube)]
        for m in sorted(nes):
            left = [val for val in alg.types[m].values if val not in nes[m]]
            if len(left) > 3:
                continue
            parts = [frozenset(c - {("ne", m, a) for a in nes[m]}) | {("eq", m, val)} for c in parts for val in left]
        for c in parts:
            c = alg.norm(c)
            if c is not None:
                out[c] = out.get(c, 0) + v
    return alg.simplify({k: v for k, v in out.items() if v}, shift=True, diff=True)


def _collapse_enums(alg: Algebra, p):
    """The reverse of _expand_enums: X*[m==a] + X*[m==b] (same coefficient) -> X*[m!=c & ...] when that
    needs fewer cubes, e.g. [backwash] + [refill] -> [event != filter]."""
    p = _expand_enums(alg, p)
    changed = True
    while changed:
        changed = False
        groups = defaultdict(list)
        for cube, v in _items(p):
            for L in cube:
                if L[0] == "eq":
                    groups[(cube - {L}, L[1], v)].append(L[2])
        for (rest, m, v), vals in sorted(groups.items(), key=lambda kv: (_ckey(kv[0][0]), kv[0][1], kv[0][2])):
            allv = alg.types[m].values
            if len(vals) < 2 or len(allv) - len(vals) >= len(vals):
                continue
            new = alg.norm(set(rest) | {("ne", m, a) for a in allv if a not in vals})
            q = dict(p)
            for a in vals:
                del q[alg.norm(set(rest) | {("eq", m, a)})]
            if new is not None:
                q[new] = q.get(new, 0) + v
            p = {k: w for k, w in q.items() if w}
            changed = True
            break
    return p


def _box(cube, types: dict) -> dict:
    """Variable types narrowed by the cube's threshold literals; linear literals sum a x >= c are
    propagated to bounds on each variable (a few rounds of interval propagation)."""
    out = dict(types)
    for L in cube:
        if L[0] in ("ge", "lt"):
            t = out[L[1]]
            out[L[1]] = IntT(max(t.lo, L[2]), t.hi) if L[0] == "ge" else IntT(t.lo, min(t.hi, L[2] - 1))
    lins = [L for L in cube if L[0] == "lin"]
    for _ in range(3 if lins else 0):
        for _, terms, c in lins:
            for i, (n, a) in enumerate(terms):
                rest = sum(max(b * out[m].lo, b * out[m].hi) for j, (m, b) in enumerate(terms) if j != i)
                need = c - rest          # a * x_n >= need
                t = out[n]
                if a > 0:
                    out[n] = IntT(max(t.lo, -((-need) // a)), t.hi)
                else:
                    out[n] = IntT(t.lo, min(t.hi, need // a))
                if out[n].lo > out[n].hi:  # empty: the cube never holds; keep the old range
                    out[n] = t
    return out


def _xrange(x, cube, box: dict) -> tuple:
    """Range of LinExpr x inside the cube: the box, tightened by a linear literal with the same terms."""
    lo, hi = lin_range(x.terms, x.const, box)
    mine = dict(x.terms)
    for L in cube:
        if L[0] != "lin":
            continue
        lt = dict(L[1])
        rest = tuple((n, a) for n, a in L[1] if n not in mine)
        rlo, rhi = lin_range(rest, 0, box)
        if all(lt.get(n) == a for n, a in mine.items()):      # x_terms + rest >= c  ->  x_terms >= c - max(rest)
            lo = max(lo, L[2] - rhi + x.const)
        elif all(lt.get(n) == -a for n, a in mine.items()):   # -x_terms + rest >= c  ->  x_terms <= max(rest) - c
            hi = min(hi, rhi - L[2] + x.const)
    return lo, hi


def unit_polys(prog: Program, alg: Algebra, fold_or: bool = True, sides: Optional[dict] = None,
               positive: bool = False):
    """For each output unit: ('int', P) or ('bit', P_one, P_zero) with unit = P_one = 1 - P_zero."""
    fires = [(f, a) for f, a, _, _ in rule_chain(prog, alg)]

    def fin(p):
        p = alg.simplify(p, shift=True)
        if sides and any(sides.values()) or positive:
            p = rewrite(alg, p, sides or {}, positive)
            # no pair merging here: it would undo the rewriting
            return alg.simplify(p, shift=True, orf=fold_or, merge=False)
        return alg.simplify(p, shift=True, orf=fold_or)

    return _units_from(prog, alg, fires, fin)


def _single_cube(p) -> bool:
    return len(p) == 1 and next(iter(p.values())) == 1


def form_options(chain):
    """Per rule: which written forms exist.  'C' = the firing region is one cube;
    'T' = telescoping N_i - N_{i+1} with both regions single cubes (or empty)."""
    opts = []
    for fire, _, n0, n1 in chain:
        o = []
        if _single_cube(fire):
            o.append("C")
        if (_single_cube(n0) or not n0) and (_single_cube(n1) or not n1):
            o.append("T")
        opts.append(o or ["P"])
    return opts


def form_polys(prog: Program, alg: Algebra, chain, forms, merge: bool):
    """Units with each rule's firing written in the chosen form ('P' plain, 'C' cube, 'T' telescoping)."""
    fires = []
    for (fire, a, n0, n1), f in zip(chain, forms):
        fires.append((alg.add(n0, alg.scale(n1, -1)) if f == "T" else fire, a))

    def fin(p):
        return alg.simplify(p, merge=merge, shift=merge, diff=True)

    return _units_from(prog, alg, fires, fin)


def _candidates(u):
    """Written forms of one unit: P, and 1 - Q for 0/1 units."""
    if u[0] == "int":
        return [u[1]]
    q = {k: -v for k, v in u[2].items()}
    q[frozenset()] = q.get(frozenset(), 0) + 1
    return [u[1], {k: v for k, v in q.items() if v}]


def unit_groups(prog: Program):
    """Index lists of one-hot groups (enum outputs/states) in the unit layout."""
    groups, i = [], 0
    for v in prog.outputs + prog.states:
        n = len(v.type.values) if isinstance(v.type, EnumT) else 1
        if n > 1:
            groups.append(list(range(i, i + n)))
        i += n
    return groups


def _one_minus_rest(polys, group, m):
    q = {frozenset(): 1}
    for i in group:
        if i != m:
            for k, v in polys[i].items():
                q[k] = q.get(k, 0) - v
    return {k: v for k, v in q.items() if v}


def _union_cost(polys):
    cubes = set()
    for q in polys:
        cubes |= {k for k in q if k}
    return len(cubes), sum(len(q) for q in polys)


def one_hot_rest(polys, groups):
    """In each one-hot group, write one member as 1 - (sum of the others) if that needs fewer cubes.
    The member to rewrite is the one owning the most cubes no other unit uses."""
    from collections import Counter
    polys = list(polys)
    for g in groups:
        counts = Counter(k for q in polys for k in q if k)
        excl = {m: sum(1 for k in polys[m] if k and counts[k] == 1) for m in g}
        m = max(g, key=lambda i: excl[i])
        if excl[m] == 0:
            continue
        trial = list(polys)
        trial[m] = _one_minus_rest(polys, g, m)
        if _union_cost(trial) < _union_cost(polys):
            polys = trial
    return polys


def choose_multi(cands, groups=()):
    """cands[i] = list of equivalent polynomials for unit i; pick one each so the union of cubes is small
    (coordinate descent from a few starts; a one-hot member may also be 1 - the other members)."""
    if groups:
    
        def cost(ch):
            # the cheapest member of each group is dropped and rebuilt as 1 - rest
            polys = [cands[i][c] for i, c in enumerate(ch)]
            return _union_cost(one_hot_rest(polys, groups))
    else:
        cost = None
    if cost is None:
        def cost(ch):
            return _union_cost([cands[i][c] for i, c in enumerate(ch)])

    best_ch, best = None, None
    starts = [[0] * len(cands)] + [[min(k, len(c) - 1) for c in cands] for k in range(1, max(map(len, cands)))]
    for choice in starts:
        cur = cost(choice)
        improved = True
        while improved:
            improved = False
            for i in range(len(cands)):
                for k in range(len(cands[i])):
                    if k == choice[i]:
                        continue
                    trial = list(choice)
                    trial[i] = k
                    c = cost(trial)
                    if c < cur:
                        choice, cur, improved = trial, c, True
        if best is None or cur < best:
            best_ch, best = choice, cur
    polys = [cands[i][c] for i, c in enumerate(best_ch)]
    return one_hot_rest(polys, groups) if groups else polys


def choose_forms(units):
    """Pick P or 1 - Q per 0/1 unit so the union of cubes is small. Returns list of polynomials."""
    return choose_multi([_candidates(u) for u in units])


# ---------------------------------------------------------------- zero tests (layer 1)

class Tests:
    """Affine 'zero tests': t(x) <= 0 exactly when a literal holds, for x in the declared domains."""

    def __init__(self, prog: Program):
        self.labels = input_labels(prog)
        self.pos = {lab: i for i, lab in enumerate(self.labels)}
        self.types = {v.name: v.type for v in prog.inputs + prog.states}

    def vec(self, terms, c):
        w = np.zeros(len(self.labels), dtype=np.int64)
        for lab, k in terms:
            w[self.pos[lab]] += k
        return w, c

    def atomic(self, L):
        """(w, c, lo, hi): t = w.x + c, with its range over the domain."""
        k, x = L[0], L[1]
        if k == "lin":  # sum a x >= c  <=>  c - sum a x <= 0
            w, c = self.vec([(n, -a) for n, a in x], L[2])
            mn, mx = lin_range(x, 0, self.types)
            return w, c, L[2] - mx, L[2] - mn
        if k == "ge":   # x >= c  <=>  c - x <= 0
            t = self.types[x]
            w, c = self.vec([(x, -1)], L[2])
            return w, c, L[2] - t.hi, L[2] - t.lo
        if k == "lt":   # x < c   <=>  x - c + 1 <= 0
            t = self.types[x]
            w, c = self.vec([(x, 1)], 1 - L[2])
            return w, c, t.lo - L[2] + 1, t.hi - L[2] + 1
        if k == "sh":   # x < c + d[B]:  x - c + 1 - d*[B] <= 0 ;  x >= c - d[B]:  c - x - d*[B] <= 0
            _, x, op, c0, B, d = L
            t = self.types[x]
            wb, cb, _, _ = self.atomic(B)          # [B] = 1 - tB
            if op == "lt":
                w, c = self.vec([(x, 1)], 1 - c0)
                return w + d * wb, c + d * (cb - 1), t.lo - c0 + 1 - d, t.hi - c0 + 1
            w, c = self.vec([(x, -1)], c0)
            return w + d * wb, c + d * (cb - 1), c0 - t.hi - d, c0 - t.lo
        lab = x if k == "b" else f"{x}={L[2]}"
        positive = L[2] if k == "b" else (k == "eq")
        w, c = self.vec([(lab, -1)], 1) if positive else self.vec([(lab, 1)], 0)
        return w, c, 0, 1

    def group(self, lits):
        """One neuron ReLU(t) that is 0 exactly when all literals in the group hold."""
        lits = _lits(lits)
        comp = [L for L in lits if L[0] == "or"]
        thr = [L for L in lits if thr_like(L)]
        if len(comp) + len(thr) > 1:
            return None
        ors, ands = [], [L for L in lits if L[0] != "or" and not thr_like(L)]
        if comp:
            members = sorted(comp[0][1], key=lambda L: not thr_like(L))
            core, ors = members[0], members[1:]
        elif thr:
            core = thr[0]
        else:
            core, ands = ands[0], ands[1:]
        w, c, lo0, hi0 = self.atomic(core)
        w = w.copy()
        k2 = max(0, hi0)
        for L in ors:          # any OR member true pushes t down to <= 0
            wl, cl, _, _ = self.atomic(L)
            w, c = w + k2 * wl, c + k2 * (cl - 1)
        k1 = max(1, 1 - (lo0 - k2 * len(ors)))
        for L in ands:         # any AND member false pushes t up to >= 1
            wl, cl, _, _ = self.atomic(L)
            w, c = w + k1 * wl, c + k1 * cl
        return w, int(c)


def _cover(cubes, tests: Tests, closure=None, max_group: int = 4, time_limit: float = 20.0):
    """Fewest literal groups such that every literal of every cube is in some group the cube implies
    (a group may hold literals the cube only implies: then neighbouring cubes can share it)."""
    clo = closure or {c: c for c in cubes}
    cands = set()
    for cube in cubes:
        lits = sorted(clo[cube], key=repr)
        for r in range(1, min(len(lits), max_group) + 1):
            for g in itertools.combinations(lits, r):
                if cube.isdisjoint(g):
                    continue
                if tests.group(g) is not None:
                    cands.add(frozenset(g))
    cands = sorted(cands, key=lambda g: (len(g), repr(sorted(g, key=repr))))
    chosen = None
    try:
        from ortools.sat.python import cp_model
        m = cp_model.CpModel()
        use = [m.NewBoolVar("") for _ in cands]
        for cube in cubes:
            inside = [i for i, g in enumerate(cands) if g <= clo[cube]]
            for L in cube:
                m.AddBoolOr([use[i] for i in inside if L in cands[i]])
        # fewest neurons first, then fewest folded literals (smaller weights)
        m.Minimize(1000 * sum(use) + sum(len(g) * u for g, u in zip(cands, use)))
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = time_limit
        s.parameters.num_workers = 8
        if s.Solve(m) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            chosen = [g for g, u in zip(cands, use) if s.Value(u)]
    except ImportError:
        pass
    if chosen is None:  # greedy fallback
        chosen, need = [], {(cube, L) for cube in cubes for L in cube}
        while need:
            best = max(cands, key=lambda g: sum(1 for c, L in need if g <= clo[c] and L in g))
            chosen.append(best)
            need = {(c, L) for c, L in need if not (best <= clo[c] and L in best)}
    return chosen


# ---------------------------------------------------------------- assemble

# ---------------------------------------------------------------- global selection on cells

def _breakpoints(prog: Program, lits) -> dict:
    """Per int var, the values where some rule or literal can change truth value."""
    bp = defaultdict(set)

    def walk(e):
        if isinstance(e, Cmp) and isinstance(prog.var(e.name).type, IntT):
            bp[e.name] |= {e.value, e.value + 1}
        elif isinstance(e, Not):
            walk(e.expr)
        elif isinstance(e, (And, Or)):
            for x in e.items:
                walk(x)

    for r in prog.rules:
        if r.cond is not None:
            walk(r.cond)
    for L in lits:
        for m in (L[1] if L[0] == "or" else [L]):
            if m[0] in ("ge", "lt"):
                bp[m[1]].add(m[2])
            elif m[0] == "sh":
                bp[m[1]] |= {m[3], m[3] + m[5], m[3] - m[5]}
    return bp


def cells(prog: Program, lits):
    """One representative input per cell: every literal and every rule condition is constant on a cell,
    so a network built from cubes that is right on all cells is right everywhere."""
    from .ast import domain
    bp = _breakpoints(prog, lits)
    axes = []
    for v in prog.inputs + prog.states:
        t = v.type
        if isinstance(t, IntT):
            cuts = sorted({c for c in bp.get(v.name, ()) if t.lo < c <= t.hi} | {t.lo})
            axes.append(cuts)
        else:
            axes.append(domain(t))
    names = [v.name for v in prog.inputs + prog.states]
    for combo in itertools.product(*axes):
        yield dict(zip(names, combo))


def eval_lit(L, env) -> bool:
    k = L[0]
    if k == "lin":
        return sum(a * env[n] for n, a in L[1]) >= L[2]
    if k == "ge":
        return env[L[1]] >= L[2]
    if k == "lt":
        return env[L[1]] < L[2]
    if k == "b":
        return env[L[1]] == L[2]
    if k == "eq":
        return env[L[1]] == L[2]
    if k == "ne":
        return env[L[1]] != L[2]
    if k == "sh":
        _, x, op, c, B, d = L
        on = eval_lit(B, env)
        return env[x] < c + d * on if op == "lt" else env[x] >= c - d * on
    return any(eval_lit(m, env) for m in L[1])


def global_select(prog: Program, variant_polys, hint_polys, time_limit: float = 20.0,
                  max_cells: int = 20000, coef: int = 2):
    """Choose cubes and integer coefficients for all output units at once (exact on cells),
    minimising layer-2 cubes + layer-1 zero tests.  Returns polynomials or None."""
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return None
    from .codec import encode_outputs
    from .interp import step

    alg = Algebra(prog)
    base = set()
    for polys in variant_polys:
        base |= {k for q in polys for k in q if k}
    lits = {L for c in base for L in c}
    pool = set(base)
    for c in base:                       # neighbours: drop one literal / add one literal
        for L in c:
            d = alg.norm(c - {L})
            if d:
                pool.add(d)
        for L in lits:
            if L not in c:
                d = alg.norm(set(c) | {L})
                if d:
                    pool.add(d)
    envs = list(itertools.islice(cells(prog, lits), max_cells + 1))
    if len(envs) > max_cells:
        return None
    n_in = len(prog.inputs)
    T = []
    for env in envs:
        inputs = {v.name: env[v.name] for v in prog.inputs}
        state = {v.name: env[v.name] for v in prog.states}
        T.append(encode_outputs(prog, *step(prog, inputs, state)))
    T = np.array(T, dtype=np.int64)              # cells x units

    # indicator of each cube on each cell; drop empty cubes and duplicates (keep fewest literals)
    sig = {}
    for c in sorted(pool, key=lambda c: (len(c), repr(sorted(c, key=repr)))):
        col = tuple(all(eval_lit(L, e) for L in c) for e in envs)
        if not any(col):
            continue
        sig.setdefault(col, [])
        if len(sig[col]) < 2:
            sig[col].append(c)
    cubes = [c for cs in sig.values() for c in cs]
    for polys in hint_polys:                      # the hint must be expressible
        for q in polys:
            for k in q:
                if k and k not in cubes:
                    cubes.append(k)
    ind = np.array([[all(eval_lit(L, e) for L in c) for e in envs] for c in cubes], dtype=np.int64)

    tests = Tests(prog)
    gidx, groups = {}, []
    cube_groups = []
    all_lits = {L for c in cubes for L in c}
    for c in cubes:
        mine = []
        lits_c = sorted(alg.closure(c, all_lits), key=repr)
        for r in range(1, min(len(lits_c), 3) + 1):
            for g in itertools.combinations(lits_c, r):
                g = frozenset(g)
                if c.isdisjoint(g):
                    continue
                if g not in gidx:
                    if tests.group(g) is None:
                        continue
                    gidx[g] = len(groups)
                    groups.append(g)
                mine.append(gidx[g])
        cube_groups.append(mine)

    m = cp_model.CpModel()
    sel = [m.NewBoolVar("") for _ in cubes]
    use = [m.NewBoolVar("") for _ in groups]
    U = T.shape[1]
    co = [[m.NewIntVar(-coef, coef, "") for _ in cubes] for _ in range(U)]
    bias = [m.NewIntVar(-coef - 1, coef + 1, "") for _ in range(U)]
    for u in range(U):
        for j in range(len(cubes)):
            m.Add(co[u][j] == 0).OnlyEnforceIf(sel[j].Not())
    for j, c in enumerate(cubes):
        for L in c:
            opts = [use[g] for g in cube_groups[j] if L in groups[g]]
            m.AddBoolOr(opts).OnlyEnforceIf(sel[j])
    for k in range(len(envs)):
        on = [j for j in range(len(cubes)) if ind[j, k]]
        for u in range(U):
            m.Add(sum(co[u][j] for j in on) + bias[u] == int(T[k, u]))
    m.Minimize(sum(sel) + sum(use))

    # hint: the best variant
    hp = hint_polys[0]
    hset = {k for q in hp for k in q if k}
    for j, c in enumerate(cubes):
        m.AddHint(sel[j], c in hset)
        for u in range(U):
            m.AddHint(co[u][j], hp[u].get(c, 0))
    for u in range(U):
        m.AddHint(bias[u], hp[u].get(frozenset(), 0))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 8
    st = solver.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    out = []
    for u in range(U):
        q = {c: solver.Value(co[u][j]) for j, c in enumerate(cubes) if solver.Value(co[u][j])}
        b = solver.Value(bias[u])
        if b:
            q[frozenset()] = b
        out.append(q)
    return out


def uses_arithmetic(prog: Program) -> bool:
    """Linear conditions, expression assignments or int states (plain compiler only, for now)."""
    from .ast import LinExpr

    def walk(e):
        if isinstance(e, LinCmp):
            return True
        if isinstance(e, Not):
            return walk(e.expr)
        if isinstance(e, (And, Or)):
            return any(walk(x) for x in e.items)
        return False

    return (any(isinstance(v.type, IntT) for v in prog.states)
            or any(r.cond is not None and walk(r.cond) for r in prog.rules)
            or any(isinstance(x, LinExpr) for r in prog.rules for x in r.assigns.values()))


def _uses_products(prog: Program) -> bool:
    from .ast import has_products

    def walk(e):
        if isinstance(e, LinCmp):
            return has_products(e.terms)
        if isinstance(e, Not):
            return walk(e.expr)
        if isinstance(e, (And, Or)):
            return any(walk(x) for x in e.items)
        return False

    return (any(r.cond is not None and walk(r.cond) for r in prog.rules)
            or any(isinstance(x, LinExpr) and has_products(x.terms) for r in prog.rules for x in r.assigns.values()))


def _require_supported(prog: Program) -> None:
    if uses_arithmetic(prog):
        raise CompileError("optimizer: arithmetic (linear conditions, expression assignments, int states) "
                           "is handled by the plain compiler")


def compile_optimized(prog: Program, keep: int = 6, global_time: float = 0.0,
                      orders: int = 4, order_work: int = ORDER_WORK, work: int = None) -> Network:
    """Deterministic.  The greedy rewrite rules depend on the visiting order, so when a build is quick
    (< order_work units) a few more fixed orders are tried and the smallest network wins.
    work: total budget in work units (see _spend); CompileBudget when the first order
    does not finish within it (later orders that run out are skipped: the best finished one is kept)."""
    global _SALT, _WORK
    outer = _WORK is None and work is not None
    if outer:
        _WORK = [work]
    try:
        if _uses_products(prog):
            return _compile_with_front(prog, keep, global_time, orders, order_work)
        best = None
        for salt in range(orders):
            _SALT = salt
            try:
                w0 = _SPENT[0]
                net = _compile_once(prog, keep, global_time if salt == 0 else 0.0)
                spent = _SPENT[0] - w0
            except CompileBudget:
                if best is None:
                    raise
                break
            finally:
                _SALT = 0
            key = (net.neuron_count(), net.param_count())
            if best is None or key < best[0]:
                best = (key, net)
            if spent > order_work:
                break
        return best[1]
    finally:
        if outer:
            _WORK = None


# ---------------------------------------------------------------- products and divisions
# The rewriting algebra works on literals over inputs and builds one or two hidden layers; a product or a
# division needs a deep exact circuit (bit-by-bit product, long division).  So each such term is lifted out:
#   1. every top-level term (x*y, floor(t/d)) in the rules becomes a fresh int input _t<i> with the term's
#      range; the rewritten program has no products and goes through the optimizer as usual;
#   2. the plain compiler builds a front network: inputs -> (inputs, terms, states);
#   3. front and optimized network are joined by multiplying the front's linear output layer into the
#      optimizer's first layer, and relays nobody reads are removed.
# Exact because the optimized network is exact for *every* value of _t<i>, in particular the true one.
# The front's claims (bits, partial products, quotient) stay valid: its hidden layers are unchanged.

def lift_terms(prog: Program):
    """(rewritten program, term keys) with every top-level product/division replaced by an input."""
    from .ast import Var, term_range, term_sort_key
    types = {v.name: v.type for v in prog.inputs + prog.states}
    keys, names = [], {}
    taken = {v.name for v in prog.inputs + prog.states + prog.outputs}

    def name_of(k):
        if isinstance(k, str):
            return k
        if k not in names:
            i = len(keys)
            while f"_t{i}" in taken:
                i += 1
            names[k] = f"_t{i}"
            taken.add(names[k])
            keys.append(k)
        return names[k]

    def terms_of(terms):
        return tuple(sorted(((name_of(k), c) for k, c in terms), key=term_sort_key))

    def cond(e):
        if isinstance(e, LinCmp):
            terms = terms_of(e.terms)
            if len(terms) == 1:  # as the parser would have written it: a plain comparison
                (n, c), = terms
                if e.op == ">=" and c < 0:
                    return Cmp(n, "<=", -e.const)
                return Cmp(n, e.op, e.const * c)
            return LinCmp(terms, e.op, e.const)
        if isinstance(e, Not):
            return Not(cond(e.expr))
        if isinstance(e, (And, Or)):
            return type(e)(tuple(cond(x) for x in e.items))
        return e

    from .ast import Rule
    rules = []
    for r in prog.rules:
        assigns = {n: (LinExpr(terms_of(x.terms), x.const) if isinstance(x, LinExpr) else x)
                   for n, x in r.assigns.items()}
        rules.append(Rule(None if r.cond is None else cond(r.cond), assigns, r.line))
    fresh = [Var("input", names[k], IntT(*term_range(k, types)), None, 0) for k in keys]
    return Program(prog.name, list(prog.inputs) + fresh, list(prog.states), list(prog.outputs), rules), keys


def compose(front: Network, net: Network) -> Network:
    """net(front(x)): the front's linear last layer is multiplied into net's first layer."""
    F, N0 = front.layers[-1], net.layers[0]
    merged = Layer(N0.W @ F.W, N0.W @ F.b + N0.b, N0.relu)
    out = Network(front.input_labels, net.output_labels, front.layers[:-1] + [merged] + net.layers[1:])
    out.set_claims([c for c in front.valid_claims() if c.get("layer", -1) < len(front.layers) - 1])
    return drop_dead(out)


def drop_dead(net: Network) -> Network:
    """Remove hidden units that no later layer reads (back to front); claims are renumbered or dropped."""
    import copy
    net = copy.deepcopy(net)
    claims = net.valid_claims()
    for l in range(len(net.layers) - 2, -1, -1):
        L, N = net.layers[l], net.layers[l + 1]
        keep = [j for j in range(L.W.shape[0]) if np.any(N.W[:, j])]
        if len(keep) == L.W.shape[0]:
            continue
        new = {j: i for i, j in enumerate(keep)}
        L.W, L.b, N.W = L.W[keep], L.b[keep], N.W[:, keep]
        out = []
        for c in claims:
            if c.get("layer") != l:
                out.append(c)
            elif c.get("kind") == "range" and c["unit"] in new:
                out.append({**c, "unit": new[c["unit"]]})
            elif "coef" in c and all(j in new for j, w in c["coef"] if w):
                out.append({**c, "coef": [[new[j], w] for j, w in c["coef"] if w]})
        claims = out
    net.set_claims(claims)
    return net


def _compile_with_front(prog: Program, keep, global_time, orders, order_work) -> Network:
    from .compiler import front_network
    inner, keys = lift_terms(prog)
    net = compile_optimized(inner, keep, global_time, orders, order_work)
    front = front_network(prog, keys, input_labels(inner))
    return compose(front, net)


def _compile_once(prog: Program, keep: int = 6, global_time: float = 0.0) -> Network:
    """Try the rewriting variants; build the most promising ones and return the smallest network."""
    int_vars = [v.name for v in prog.inputs + prog.states if isinstance(v.type, IntT)]
    prod_variants = []
    for joint in (True, False):
        pv = products(prog, Algebra(prog), joint)
        if pv not in prod_variants:
            prod_variants.append(pv)
    prods = prod_variants[0]
    plans = []
    for fold_or in (True, False):
        for positive in (False, True):
            for combo in itertools.product((None, "ge", "lt"), repeat=len(int_vars)):
                sides = dict(zip(int_vars, combo))
                try:
                    polys = choose_forms(unit_polys(prog, Algebra(prog), fold_or, sides, positive))
                except CompileBudget:
                    raise
                except CompileError:
                    continue
                cubes = {k for q in polys for k in q if k}
                lits = {L for c in cubes for L in c}
                plans.append(((len(cubes) + len(lits), sum(len(q) for q in polys)), polys))
    plans.sort(key=lambda t: t[0])
    family_a, plans = plans, []
    # per-rule written forms (cube / telescoping), on the chain computed with moving thresholds
    alg = Algebra(prog)
    chain = rule_chain(prog, alg, shift=True)
    opts = form_options(chain)
    combos = list(itertools.product(*opts))
    if len(combos) > 512:
        combos = combos[:1] + random.Random(0).sample(combos[1:], 511)
    for forms in combos:
        try:
            variants = [form_polys(prog, alg, chain, forms, merge) for merge in (False, True)]
        except CompileBudget:
            raise
        except CompileError:
            continue
        cands = [[q for us in variants for q in _candidates(us[i])] for i in range(len(variants[0]))]
        groups = unit_groups(prog)
        for polys in (choose_multi(cands, groups), choose_multi(cands),
                      choose_forms(variants[0]), choose_forms(variants[1])):
            cubes = {k for q in polys for k in q if k}
            lits = {L for c in cubes for L in c}
            plans.append(((len(cubes) + len(lits), sum(len(q) for q in polys)), polys))
    plans.sort(key=lambda t: t[0])
    # build the best few of each family (the size proxy is not comparable across families)
    plans = _interleave(family_a, plans)
    keep *= 2
    linear = prods or any(L[0] == "lin" for _, ps in plans[:1] for q in ps for c in q for L in c)
    if global_time and plans and not linear and any(has_threshold(L) for _, ps in plans[:1] for q in ps for c in q for L in c):
        g = global_select(prog, [ps for _, ps in plans], [plans[0][1]], time_limit=global_time)
        if g is not None:
            plans.insert(0, ((0, 0), g))
            keep += 1
    best, built = None, 0
    for _, polys in plans:
        if built >= keep:
            break
        try:
            nets = [_assemble(prog, polys, pv) for pv in prod_variants]
        except _NeedsNoOr:
            continue
        built += 1
        for net in nets:
            key = (net.neuron_count(), net.param_count())
            if best is None or key < best[0]:
                best = (key, net)
    if best is None:
        raise CompileError("optimizer: no variant could be assembled")
    return best[1]


def _interleave(a, b):
    out = []
    for i in range(max(len(a), len(b))):
        out += a[i:i + 1] + b[i:i + 1]
    return out


class _NeedsNoOr(Exception):
    pass


def _assemble(prog: Program, polys, prods=()) -> Network:
    cubes = sorted({k for p in polys for k in p if k}, key=lambda c: (len(c), repr(sorted(c, key=repr))))
    tests = Tests(prog)
    in_labels, out_labels = input_labels(prog), output_labels(prog)
    idx = {c: i for i, c in enumerate(cubes)}
    # product neurons, deduplicated: (cube, x, spec, part) with part 0 = lower ReLU, 1 = upper ReLU
    pneurons, pout = [], []   # pout: (unit, neuron index, weight)
    pidx = {}
    extra = [e for e in prods if e[3] is None]  # constant parts: coef * cube added to the unit polynomial
    if extra:
        polys = [dict(p) for p in polys]
        for unit, cube, coef, _, _ in extra:
            polys[unit][cube] = polys[unit].get(cube, 0) + coef
        polys = [{c: v for c, v in p.items() if v} for p in polys]
        cubes = sorted({k for p in polys for k in p if k}, key=lambda c: (len(c), repr(sorted(c, key=repr))))
        idx = {c: i for i, c in enumerate(cubes)}
    for unit, cube, coef, x, sp in prods:
        if x is None:
            continue
        _, B, M, H, upper = sp
        for part, sign in ((0, 1), (1, -1)):
            if part == 1 and not upper:
                continue
            key = (cube, x, sp, part)
            if key not in pidx:
                pidx[key] = len(pneurons)
                pneurons.append(key)
            pout.append((unit, pidx[key], sign * coef))
    pcubes = sorted({k[0] for k in pneurons if k[0]}, key=lambda c: (len(c), repr(sorted(c, key=repr))))

    def out_layer(width=None):
        n = len(cubes)
        W = np.zeros((len(polys), n + len(pneurons)), dtype=np.int64)
        b = np.zeros(len(polys), dtype=np.int64)
        for i, p in enumerate(polys):
            for c, v in p.items():
                if c:
                    W[i, idx[c]] += v
                else:
                    b[i] += v
        for unit, j, w in pout:
            W[unit, n + j] += w
        return Layer(W, b, relu=False)

    def value_vec(x, at):
        """x as (weights over `at` units, bias); at maps var name -> (unit index, offset)."""
        w = {}
        c = x.const
        for name, a in x.terms:
            j, off = at[name]
            w[j] = w.get(j, 0) + a
            c += a * off
        return w, c

    def product_row(key, width, at, tests_of):
        """Weights of one product neuron:  x - K - (M - K) * S   (K = B or H)."""
        cube, x, (_, B, M, H, _), part = key
        K = B if part == 0 else H
        row = np.zeros(width, dtype=np.int64)
        w, c = value_vec(x, at)
        for j, a in w.items():
            row[j] += a
        tw, tc = tests_of(cube)
        return row - (M - K) * tw, c - K - (M - K) * tc

    all_cubes = sorted(set(cubes) | set(pcubes), key=lambda c: (len(c), repr(sorted(c, key=repr))))

    if not cubes and not pneurons:  # constant outputs
        return Network(in_labels, out_labels, [Layer(np.zeros((0, len(in_labels)), np.int64),
                                                     np.zeros(0, np.int64), True), out_layer()])

    pos = {lab: i for i, lab in enumerate(in_labels)}
    if not any(has_threshold(L) for c in all_cubes for L in c):
        # one hidden layer: cube = ReLU(1 - sum of 0/1 tests), read straight from the inputs
        def atomic_sum(c):
            w = np.zeros(len(in_labels), dtype=np.int64)
            k = 0
            for L in c:
                if L[0] == "or":
                    raise _NeedsNoOr()
                wl, kl, _, _ = tests.atomic(L)
                w, k = w + wl, k + kl
            return w, k

        W1 = np.zeros((len(cubes) + len(pneurons), len(in_labels)), dtype=np.int64)
        b1 = np.zeros(len(cubes) + len(pneurons), dtype=np.int64)
        for i, c in enumerate(cubes):
            w, k = atomic_sum(c)
            W1[i], b1[i] = -w, 1 - k
        at = {v.name: (pos[v.name], 0) for v in prog.inputs + prog.states if isinstance(v.type, IntT)}
        for j, key in enumerate(pneurons):
            W1[len(cubes) + j], b1[len(cubes) + j] = product_row(key, len(in_labels), at, atomic_sum)
        return Network(in_labels, out_labels, [Layer(W1, b1, True), out_layer()])

    step_net = None
    if all(sum(thr_like(L) for L in c) <= 1 and all(L[0] != "or" for L in c) for c in cubes)             and not any(thr_like(L) or L[0] == "or" for c in pcubes for L in c):
        step_net = _assemble_steps(prog, tests, cubes, pneurons, out_layer, product_row, pos)
    two = _assemble_two(prog, tests, cubes, all_cubes, pneurons, out_layer, product_row, pos)
    if step_net is not None and (step_net.neuron_count(), step_net.param_count()) <=             (two.neuron_count(), two.param_count()):
        return step_net
    return two


def _assemble_steps(prog, tests, cubes, pneurons, out_layer, product_row, pos):
    """One hidden layer when every cube has at most one threshold (product cubes: none):
       cube with threshold test t and 0/1 bool tests S:  ReLU(1 - t - K*S) - ReLU(-t - K*S)   (2 neurons)
       cube without threshold:                           ReLU(1 - S)                          (1 neuron)"""
    in_labels, out_labels = input_labels(prog), output_labels(prog)
    n_in = len(in_labels)

    def atomic_sum(c):
        w = np.zeros(n_in, dtype=np.int64)
        k = 0
        for L in c:
            wl, kl, _, _ = tests.atomic(L)
            w, k = w + wl, k + kl
        return w, k

    rows, bias, mix = [], [], []   # mix[i] = list of (hidden index, weight) making cube i
    for c in cubes:
        thr = [L for L in c if thr_like(L)]
        S_w, S_k = atomic_sum([L for L in c if not thr_like(L)])
        if not thr:
            rows.append(-S_w)
            bias.append(1 - S_k)
            mix.append([(len(rows) - 1, 1)])
            continue
        tw, tk, tlo, _ = tests.atomic(thr[0])
        K = max(1, 1 - tlo)
        rows += [-tw - K * S_w, -tw - K * S_w]
        bias += [1 - tk - K * S_k, -tk - K * S_k]
        mix.append([(len(rows) - 2, 1), (len(rows) - 1, -1)])
    at = {v.name: (pos[v.name], 0) for v in prog.inputs + prog.states if isinstance(v.type, IntT)}
    for key in pneurons:
        r, b = product_row(key, n_in, at, atomic_sum)
        rows.append(r)
        bias.append(b)
    W1 = np.array(rows, dtype=np.int64).reshape(len(rows), n_in)
    b1 = np.array(bias, dtype=np.int64)
    out = out_layer()
    n = len(cubes)
    W = np.zeros((out.W.shape[0], len(rows)), dtype=np.int64)
    for i in range(n):
        for h, s_ in mix[i]:
            W[:, h] += s_ * out.W[:, i]
    for j in range(len(pneurons)):
        W[:, len(rows) - len(pneurons) + j] += out.W[:, n + j]
    return Network(in_labels, out_labels, [Layer(W1, b1, True), Layer(W, out.b, relu=False)])


def _assemble_two(prog, tests, cubes, all_cubes, pneurons, out_layer, product_row, pos):
    """Layer 1: zero tests (+ relays); layer 2: one neuron per cube, plus product neurons."""
    in_labels, out_labels = input_labels(prog), output_labels(prog)
    alg = Algebra(prog)
    all_lits = {L for c in all_cubes for L in c}
    clo = {c: alg.closure(c, all_lits) for c in all_cubes}
    groups = _cover(all_cubes, tests, clo)
    # layer 1: zero tests, then relays ReLU(x - lo) of the int variables that product neurons read
    relay_vars = sorted({n for k in pneurons for n, _ in k[1].terms})
    width1 = len(groups) + len(relay_vars)
    W1 = np.zeros((width1, len(in_labels)), dtype=np.int64)
    b1 = np.zeros(width1, dtype=np.int64)
    for i, g in enumerate(groups):
        W1[i], b1[i] = tests.group(g)
    types = {v.name: v.type for v in prog.inputs + prog.states}
    at = {}
    for r, name in enumerate(relay_vars):
        i = len(groups) + r
        W1[i, pos[name]] = 1
        b1[i] = -types[name].lo
        at[name] = (i, types[name].lo)

    def tests_of(c):
        """Sum of a small subset of the groups inside the cube that still covers it."""
        w = np.zeros(width1, dtype=np.int64)
        if not c:
            return w, 0
        need = set(c)
        inside = [j for j, g in enumerate(groups) if g <= clo[c]]
        for j in sorted(inside, key=lambda j: -len(groups[j])):
            if groups[j] & need:
                w[j] = 1
                need -= groups[j]
        assert not need, "cover does not cover a cube"
        return w, 0

    W2 = np.zeros((len(cubes) + len(pneurons), width1), dtype=np.int64)
    b2 = np.zeros(len(cubes) + len(pneurons), dtype=np.int64)
    for i, c in enumerate(cubes):
        w, _ = tests_of(c)
        W2[i], b2[i] = -w, 1
    for j, key in enumerate(pneurons):
        W2[len(cubes) + j], b2[len(cubes) + j] = product_row(key, width1, at, tests_of)
    return Network(in_labels, out_labels, [Layer(W1, b1, True), Layer(W2, b2, True), out_layer()])


def compile_best(prog: Program, search: float = 0.0, work: int = COMPILE_WORK) -> Network:
    """The smaller of the optimizing compiler and the plain compiler (both exact).
    search > 0: also run the global cube selection for that many seconds.
    work: the optimizer's budget in work units (see _spend; machine independent, about 0.4 M per second); past it, the plain network.
    None: unlimited."""
    from .compiler import compile_program

    plain = compile_program(prog)
    try:
        opt = compile_optimized(prog, global_time=search, work=work)
    except CompileError:
        return plain
    key = lambda n: (n.neuron_count(), n.param_count())  # noqa: E731
    return opt if key(opt) <= key(plain) else plain
