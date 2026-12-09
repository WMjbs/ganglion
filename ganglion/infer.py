"""Guess claims for a network that has none (hand-made, shrunk, or from another tool).

The compiler states lemmas about its hidden units (range / bit / term, see symbolic.py) and the verifier proves
each one before using it.  A network without them has the same units, but nothing says what they hold, and
for deep bit-by-bit products and long divisions the interval bounds then grow past what a solver can take
(10^18 and more).  Here the network is run on sample inputs and the lemmas are read off the values:

- range: each hidden unit's sampled range, widened to the next 2^k - 1 (a looser bound is still a bound,
  and much more likely to be true than the sampled extremes);
- bit / term: each bit of a product's narrow factor (alone and times the other factors), each quotient bit
  of a division, and each product and division itself, found as one unit (a*h + c) or a difference of
  two units (h_u - h_v + c) that matches it on every sample.

These are guesses.  They go through the same proof as the compiler's claims: a wrong guess is dropped,
it can never make a proof wrong (only slower)."""
from __future__ import annotations

import random

import numpy as np

from .ast import (BoolT, IntT, LinCmp, LinExpr, Not, And, Or, Program, is_div, key_to_json, lin_range,
                  prod_split, term_range, term_value)
from .codec import encode

SAMPLES = 1500
_SAFE = float(1 << 62)


def _keys(prog: Program) -> list:
    """Every product and division term in the rules, nested ones included, in a fixed order."""
    out = []

    def add(k):
        if isinstance(k, str) or k in out:
            return
        if is_div(k):
            for kk, _ in k[1]:
                add(kk)
        else:
            x, _ = prod_split(k, _types(prog))
            add(x)
        out.append(k)

    def walk(e):
        if isinstance(e, LinCmp):
            for k, _ in e.terms:
                add(k)
        elif isinstance(e, Not):
            walk(e.expr)
        elif isinstance(e, (And, Or)):
            for i in e.items:
                walk(i)

    for r in prog.rules:
        if r.cond is not None:
            walk(r.cond)
        for v in r.assigns.values():
            if isinstance(v, LinExpr):
                for k, _ in v.terms:
                    add(k)
    return out


def _types(prog: Program) -> dict:
    return {v.name: v.type for v in prog.inputs + prog.states}


def _targets(prog: Program) -> list:
    """(claim fields, value function) for every bit and term the compiler's builds would hold."""
    types = _types(prog)
    out = []
    for key in _keys(prog):
        out.append(({"kind": "term", "term": key_to_json(key)}, lambda env, key=key: term_value(key, env)))
        if is_div(key):
            q0, _ = term_range(key, types)
            _, top = term_range(key, types)
            for k in range(max(1, (top - q0).bit_length())):
                out.append(({"kind": "bit", "term": key_to_json(key), "lo": q0, "k": k},
                            lambda env, key=key, q0=q0, k=k: (term_value(key, env) - q0) >> k & 1))
        else:
            x, y = prod_split(key, types)
            ty = types[y]
            for k in range(max(1, (ty.hi - ty.lo).bit_length())):
                out.append(({"kind": "bit", "term": y, "lo": ty.lo, "k": k},
                            lambda env, y=y, lo=ty.lo, k=k: (env[y] - lo) >> k & 1))
                out.append(({"kind": "bit", "term": y, "lo": ty.lo, "k": k, "times": key_to_json(x)},
                            lambda env, y=y, x=x, lo=ty.lo, k=k: ((env[y] - lo) >> k & 1) * term_value(x, env)))
    # the same bit can come from two products: keep one of each
    seen, uniq = set(), []
    for f, fn in out:
        tag = repr(sorted(f.items()))
        if tag not in seen:
            seen.add(tag)
            uniq.append((f, fn))
    return uniq


def _sample(prog: Program, n: int, seed: int = 0) -> list:
    """Points that reach the corners: each int at lo, hi, near a power of two above lo, or anywhere."""
    rng = random.Random(seed)
    vars_ = prog.inputs + prog.states

    def pick(t, i):
        if isinstance(t, BoolT):
            return [False, True][i % 2] if i < 2 else rng.random() < 0.5
        if not isinstance(t, IntT):
            return t.values[0] if i == 0 else t.values[-1] if i == 1 else rng.choice(t.values)
        if i == 0:
            return t.lo
        if i == 1:
            return t.hi
        r = rng.random()
        if r < 0.15:
            return t.lo
        if r < 0.30:
            return t.hi
        if r < 0.55:
            k = rng.randint(0, max(0, (t.hi - t.lo).bit_length()))
            return min(t.hi, max(t.lo, t.lo + (1 << k) - rng.randint(0, 1)))
        return rng.randint(t.lo, t.hi)

    return [{v.name: pick(v.type, i) for v in vars_} for i in range(n)]


def _forward(net, X: np.ndarray):
    """Hidden values per ReLU layer (int64), or None where a value might not fit."""
    h, out = X, []
    for L in net.layers:
        f = np.abs(h).astype(np.float64) @ np.abs(L.W).T.astype(np.float64) + np.abs(L.b).astype(np.float64)
        if (f > _SAFE).any():
            return out
        h = h @ L.W.T + L.b
        if L.relu:
            h = np.maximum(h, 0)
            out.append(h)
    return out


def _pow2_out(v: int) -> int:
    """Smallest 2^k - 1 >= v (v >= 0)."""
    return (1 << int(v).bit_length()) - 1


def infer_claims(prog: Program, net, samples: int = SAMPLES, seed: int = 0) -> list:
    points = _sample(prog, samples, seed)
    X = np.array([encode(prog, p, p) for p in points], dtype=np.int64)
    acts = _forward(net, X)
    claims = []

    # ranges
    for li, H in enumerate(acts):
        for j in range(H.shape[1]):
            lo, hi = int(H[:, j].min()), int(H[:, j].max())
            if hi == 0:
                continue  # never on in the samples: a guess of "always 0" is usually wrong somewhere
            claims.append({"kind": "range", "layer": li, "unit": j, "lo": 0, "hi": _pow2_out(hi)})

    # bits and terms
    targets = _targets(prog)
    if not targets:
        return claims
    T = [np.array([fn(p) for p in points], dtype=object) for _, fn in targets]
    for li, H in enumerate(acts):
        cols = [H[:, j] for j in range(H.shape[1])]
        live = [j for j, c in enumerate(cols) if c.min() != c.max()]
        # h_u - h_u[0] as a key: t = h_u + c  <=>  t - t[0] == h_u - h_u[0]
        shape = {}
        for j in live:
            shape.setdefault((cols[j] - cols[j][0]).tobytes(), j)
        for (f, _), t in zip(targets, T):
            if t.min() == t.max() or max(abs(int(t.min())), abs(int(t.max()))) >= (1 << 62):
                continue
            t = t.astype(np.int64)
            found = None
            # one unit, any integer scale: t = a*h + c
            for j in live:
                h = cols[j]
                i0, i1 = 0, int(np.argmax(h != h[0]))
                dh = int(h[i1] - h[i0])
                dt = int(t[i1] - t[i0])
                if dt % dh:
                    continue
                a = dt // dh
                c = int(t[0]) - a * int(h[0])
                if a and np.array_equal(a * h + c, t):
                    found = ([[j, 1]], a, c)
                    break
            if found is None:
                # two units: t = h_u - h_v + c
                for v in live:
                    s = t + cols[v]
                    u = shape.get((s - s[0]).tobytes())
                    if u is not None and u != v:
                        found = ([[u, 1], [v, -1]], 1, int(t[0]) - int(cols[u][0]) + int(cols[v][0]))
                        break
            if found is None:
                continue
            coef, a, c = found
            if a != 1:
                # a*h + c == t: claim with coefficient a on h (the claim's form is sum w*h + const == term)
                coef = [[coef[0][0], a]]
            claims.append(dict(f, layer=li, coef=coef, const=c))
    return claims
