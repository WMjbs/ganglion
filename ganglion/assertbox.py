"""Box certificates for system asserts (spec §9.3 assert evidence "boxes").

An assert is proved on an abstraction (§9.3): the opened modules are computed, everything else (system inputs,
cut module outputs, the opened modules' states) ranges over its type.  When that space is too big to enumerate,
this module splits it into boxes and decides each box by interval evaluation:

  - every free value is an interval (bool 0/1, int itself, enum 0-based index);
  - an opened rule module is evaluated on intervals: rule conditions are three-valued; the *candidate* rules are
    those whose condition is not false and before which no condition is true (plus "no rule" when no condition
    is true); each output's interval is the hull, over the candidates, of the assigned value's interval
    (an arithmetic expression: interval arithmetic as written, then clamped to the target's range) or of the
    default;
  - the assert's condition is three-valued on those intervals; a leaf box must make it true.

Every point of a box lies in the intervals, so a true leaf proves the condition on all of its points; the tree
makes the leaves a partition of the whole abstraction.  The tree format is the module box tree's (boxcert):
preorder, internal node (d, v) splits variable d at v, a leaf is -1.  Variables are the abstraction's free
values in the order of system._abstraction (spec §9.3).  Only rule modules may be opened."""
from __future__ import annotations

import time

import numpy as np

from .ast import And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Ref, is_div
from .boxcert import UNKNOWN, _atoms, _cmp3, read_tree, write_tree

BIG = 1 << 62


def _bounds_of(t):
    if isinstance(t, BoolT):
        return 0, 1
    if isinstance(t, EnumT):
        return 0, len(t.values) - 1
    return t.lo, t.hi


def _lit(t, x) -> int:
    if isinstance(t, BoolT):
        return int(bool(x))
    if isinstance(t, EnumT):
        return t.values.index(x)
    return int(x)


class _Env:
    """Intervals of the names one program (or the assert) reads, for a batch of boxes."""

    def __init__(self, B):
        self.B = B
        self.iv = {}      # name -> (lo [B], hi [B])
        self.type = {}    # name -> Type
        self.free = {}    # name -> free variable index, when the name is a free value

    def term(self, key):
        if isinstance(key, str):
            return self.iv[key]
        if is_div(key):
            _, terms, const, d = key
            a, b = self.lin(terms, const)
            return a // d, b // d
        a = b = None
        for n in key:
            x, y = self.iv[n]
            if a is None:
                a, b = x, y
            else:
                c = np.stack([a * x, a * y, b * x, b * y])
                a, b = c.min(0), c.max(0)
        return a, b

    def lin(self, terms, const):
        a = np.full(self.B, const, dtype=np.int64)
        b = a.copy()
        for key, c in terms:
            x, y = self.term(key)
            if c >= 0:
                a, b = a + c * x, b + c * y
            else:
                a, b = a + c * y, b + c * x
        return a, b

    def cond3(self, e):
        B = self.B
        if e is None:
            return np.ones(B, dtype=np.int8)
        if isinstance(e, Ref):
            lo, hi = self.iv[e.name]
            return np.where(lo == hi, lo, UNKNOWN).astype(np.int8)
        if isinstance(e, Cmp):
            lo, hi = self.iv[e.name]
            return _cmp3(lo, hi, e.op, _lit(self.type[e.name], e.value))
        if isinstance(e, LinCmp):
            a, b = self.lin(e.terms, 0)
            return _cmp3(a, b, e.op, e.const)
        if isinstance(e, Not):
            x = self.cond3(e.expr)
            return np.where(x == UNKNOWN, UNKNOWN, 1 - x).astype(np.int8)
        xs = [self.cond3(x) for x in e.items]
        if isinstance(e, And):
            out = np.ones(B, dtype=np.int8)
            for x in xs:
                out = np.where((out == 0) | (x == 0), 0, np.where((out == 1) & (x == 1), 1, UNKNOWN))
            return out.astype(np.int8)
        out = np.zeros(B, dtype=np.int8)
        for x in xs:
            out = np.where((out == 1) | (x == 1), 1, np.where((out == 0) & (x == 0), 0, UNKNOWN))
        return out.astype(np.int8)


def _value_iv(env: _Env, v, x):
    """Interval of the value x (literal, LinExpr or None = default) assigned to output v."""
    if x is None:
        x = v.default
    if isinstance(x, LinExpr):
        a, b = env.lin(x.terms, x.const)
        tlo, thi = _bounds_of(v.type)
        return np.clip(a, tlo, thi), np.clip(b, tlo, thi)
    k = np.full(env.B, _lit(v.type, x), dtype=np.int64)
    return k, k


def rules_outputs(prog, env: _Env) -> dict:
    """Output intervals of one rule module: the hull over the candidate rules."""
    lo = {v.name: np.full(env.B, BIG, dtype=np.int64) for v in prog.outputs}
    hi = {v.name: np.full(env.B, -BIG, dtype=np.int64) for v in prog.outputs}

    def add(mask, assigns):
        if not mask.any():
            return
        for v in prog.outputs:
            a, b = _value_iv(env, v, assigns.get(v.name))
            lo[v.name] = np.where(mask, np.minimum(lo[v.name], a), lo[v.name])
            hi[v.name] = np.where(mask, np.maximum(hi[v.name], b), hi[v.name])

    open_ = np.ones(env.B, dtype=bool)  # no earlier condition is true
    for rule in prog.rules:
        c = env.cond3(rule.cond)
        add(open_ & (c != 0), rule.assigns)
        open_ &= c != 1
    add(open_, {})
    return {n: (lo[n], hi[n]) for n in lo}


class AssertSpace:
    def __init__(self, s, a, opened):
        from .system import _abstraction
        self.s, self.a = s, a
        order, free, _ = _abstraction(s, a, set(opened), 1 << 200)
        if any(s.modules[m].open for m in order):
            raise ValueError("assert boxes need rule modules only")
        self.order = order
        self.keys = list(free)
        self.types = [free[k] for k in self.keys]
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.lo0 = np.array([_bounds_of(t)[0] for t in self.types], dtype=np.int64)
        self.hi0 = np.array([_bounds_of(t)[1] for t in self.types], dtype=np.int64)
        self._check_int64()

    def _check_int64(self):
        """Interval arithmetic in int64 must not overflow: a crude static bound over every expression."""
        m = max([abs(int(x)) for x in np.concatenate([self.lo0, self.hi0])] + [1])
        for name in self.order:
            prog = self.s.modules[name].prog
            for v in prog.inputs + prog.states + prog.outputs:
                lo, hi = _bounds_of(v.type)
                m = max(m, abs(lo), abs(hi))
        deg, coef = 1, 1
        for name in self.order:
            for rule in self.s.modules[name].prog.rules:
                for e in [x for x in rule.assigns.values() if isinstance(x, LinExpr)] + _atoms(rule.cond, []):
                    terms = getattr(e, "terms", ())
                    coef = max(coef, sum(abs(c) for _, c in terms) + abs(getattr(e, "const", 0)))
                    for key, _ in terms:
                        if not isinstance(key, str) and not is_div(key):
                            deg = max(deg, len(key))
        if float(coef) * float(m) ** deg > 2.0 ** 60:
            raise ValueError("assert boxes: values too large for int64 interval arithmetic")

    def names(self):
        out = []
        for k in self.keys:
            out.append(f"{k[1]}.state.{k[2]}" if k[0] == "state" else k[1] if k[0] is None else f"{k[0]}.{k[1]}")
        return out

    def evaluate(self, lo, hi, envs=None):
        """Three-valued assert condition per box (0 false, 1 true, 2 unknown)."""
        s, a = self.s, self.a
        B = lo.shape[0]
        outs = {}
        for m in self.order:
            prog = s.modules[m].prog
            env = _Env(B)
            for v in prog.inputs:
                src = s.wire_into(m, v.name).src
                env.type[v.name] = v.type
                if src in self.index:
                    i = self.index[src]
                    env.iv[v.name] = (lo[:, i], hi[:, i])
                    if _same_coding(s.source_type(src), v.type):
                        env.free[v.name] = i
                else:
                    env.iv[v.name] = outs[src[0]][src[1]]
                env.iv[v.name] = _recode(s.source_type(src), v.type, *env.iv[v.name])
            for v in prog.states:
                i = self.index[("state", m, v.name)]
                env.type[v.name] = v.type
                env.iv[v.name] = (lo[:, i], hi[:, i])
                env.free[v.name] = i
            outs[m] = rules_outputs(prog, env)
            if envs is not None:
                envs.append((prog, env))
        out_src = {o: src for o, src, _ in s.outputs}
        env = _Env(B)
        for r in a.refs:
            src = out_src.get(r, (None, r))
            env.type[r] = s.source_type(src)
            if src in self.index:
                i = self.index[src]
                env.iv[r] = (lo[:, i], hi[:, i])
                env.free[r] = i
            else:
                env.iv[r] = outs[src[0]][src[1]]
        if envs is not None:
            envs.append((None, env))
        return env.cond3(a.cond)

    # ------------------------------------------------------------------ choosing splits (heuristic only)
    def choose_split(self, lo, hi):
        """Split an undecided atom whose variables are all free values, where it changes: atoms of the assert
        first, then of the opened modules from the last to the first.  Else the widest variable at its middle."""
        B, V = lo.shape
        envs = []
        self.evaluate(lo, hi, envs)
        d = np.argmax(hi - lo, axis=1)
        v = lo[np.arange(B), d] + (hi - lo)[np.arange(B), d] // 2
        todo = np.ones(B, dtype=bool)
        for prog, env in [envs[-1]] + envs[-2::-1]:
            conds = [a for a in _atoms(self.a.cond, [])] + _refs(self.a.cond) if prog is None else \
                [x for r in prog.rules for x in _atoms(r.cond, []) + _refs(r.cond)]
            for at in conds:
                if not todo.any():
                    return d, v
                hit = self._split_atom(at, env, lo, hi, todo, d, v)
                todo &= ~hit
        return d, v

    def _split_atom(self, at, env, lo, hi, todo, d, v):
        B = lo.shape[0]
        none = np.zeros(B, dtype=bool)
        if isinstance(at, Ref):
            if at.name not in env.free:
                return none
            i = env.free[at.name]
            hit = todo & (lo[:, i] < hi[:, i])
            d[hit], v[hit] = i, lo[hit, i]
            return hit
        if isinstance(at, Cmp):
            if at.name not in env.free:
                return none
            i = env.free[at.name]
            k = _lit(env.type[at.name], at.value)
            res = _cmp3(lo[:, i], hi[:, i], at.op, k)
            # the cut: x <= t | x >= t + 1, chosen so the atom is decided on one side
            t = {">=": k - 1, ">": k, "<=": k, "<": k - 1}.get(at.op)
            t = np.full(B, t if t is not None else 0, dtype=np.int64)
            if at.op in ("==", "!="):
                t = np.where(lo[:, i] < k, k - 1, k)
            ok = todo & (res == UNKNOWN) & (t >= lo[:, i]) & (t < hi[:, i])
            d[ok], v[ok] = i, t[ok]
            return ok
        # LinCmp over plain free variables: cut the widest-moving variable where the form crosses its constant
        idx, coef = [], []
        for key, c in at.terms:
            if not isinstance(key, str) or key not in env.free:
                return none
            idx.append(env.free[key])
            coef.append(c)
        a, b = env.lin(at.terms, 0)
        res = _cmp3(a, b, at.op, at.const)
        cand = todo & (res == UNKNOWN)
        if not cand.any():
            return none
        idx = np.array(idx)
        coef = np.array(coef, dtype=float)
        wide = (hi[:, idx] - lo[:, idx]).astype(float)
        j = np.argmax(np.abs(coef) * wide, axis=1)
        mid = (lo[:, idx] + hi[:, idx]) / 2
        rest = (coef * mid).sum(1) - coef[j] * mid[np.arange(B), j]
        x = (at.const - 0.5 - rest) / coef[j]
        dv = idx[j]
        t = np.clip(np.floor(x), lo[np.arange(B), dv], hi[np.arange(B), dv] - 1).astype(np.int64)
        ok = cand & (hi[np.arange(B), dv] > lo[np.arange(B), dv])
        d[ok], v[ok] = dv[ok], t[ok]
        return ok


def _same_coding(src_t, dst_t) -> bool:
    return not isinstance(src_t, EnumT) or src_t.values == dst_t.values


def _recode(src_t, dst_t, lo, hi):
    """An enum interval in the source's value order, as an interval in the destination's order (a wire matches
    enum values by name, spec §7.2): the hull of the destination indices of the source values in [lo, hi]."""
    if _same_coding(src_t, dst_t):
        return lo, hi
    nlo = np.full(lo.shape, BIG, dtype=np.int64)
    nhi = np.full(lo.shape, -BIG, dtype=np.int64)
    for k, name in enumerate(src_t.values):
        j = dst_t.values.index(name)
        inside = (lo <= k) & (k <= hi)
        nlo = np.where(inside, np.minimum(nlo, j), nlo)
        nhi = np.where(inside, np.maximum(nhi, j), nhi)
    return nlo, nhi


def _refs(e):
    if e is None:
        return []
    if isinstance(e, Ref):
        return [e]
    if isinstance(e, Not):
        return _refs(e.expr)
    if isinstance(e, (And, Or)):
        return [r for x in e.items for r in _refs(x)]
    return []


def search(S: AssertSpace, max_leaves: int = 20_000_000, time_limit: float = 600.0, log=None):
    """(tree, leaves, status): status "ok", "false at {...}" (a whole box where the condition is false: a
    counterexample of the abstraction), or "too many leaves" / "time"."""
    t0 = time.perf_counter()
    lo, hi = S.lo0[None, :].copy(), S.hi0[None, :].copy()
    ids = np.array([0])
    split_of, next_id, leaves = {}, 1, 0
    while ids.size:
        res = np.concatenate([S.evaluate(lo[k:k + 50_000], hi[k:k + 50_000]) for k in range(0, lo.shape[0], 50_000)])
        if (res == 0).any():
            j = int(np.flatnonzero(res == 0)[0])
            S.false_point = lo[j].copy()
            return None, leaves, "false at " + str(dict(zip(S.names(), lo[j].tolist())))
        ok = res == 1
        leaves += int(ok.sum())
        if leaves > max_leaves:
            return None, leaves, "too many leaves"
        if time.perf_counter() - t0 > time_limit:
            return None, leaves, "time"
        lo, hi, ids = lo[~ok], hi[~ok], ids[~ok]
        if not ids.size:
            break
        d, v = _split_all(S, lo, hi)
        n = ids.size
        left_hi = hi.copy()
        left_hi[np.arange(n), d] = v
        right_lo = lo.copy()
        right_lo[np.arange(n), d] = v + 1
        left_ids = np.arange(next_id, next_id + n)
        right_ids = np.arange(next_id + n, next_id + 2 * n)
        next_id += 2 * n
        for k in range(n):
            split_of[int(ids[k])] = (int(d[k]), int(v[k]), int(left_ids[k]), int(right_ids[k]))
        lo = np.concatenate([lo, right_lo])
        hi = np.concatenate([left_hi, hi])
        ids = np.concatenate([left_ids, right_ids])
        if log:
            log(f"{leaves:,} leaves, {ids.size:,} open")
    tree, stack = [], [0]
    while stack:
        x = stack.pop()
        if x in split_of:
            d, v, l_, r_ = split_of[x]
            tree += [d, v]
            stack += [r_, l_]
        else:
            tree.append(-1)
    return tree, leaves, "ok"


def _split_all(S, lo, hi):
    ds, vs = [], []
    for k in range(0, lo.shape[0], 50_000):
        d, v = S.choose_split(lo[k:k + 50_000], hi[k:k + 50_000])
        ds.append(d)
        vs.append(v)
    return np.concatenate(ds), np.concatenate(vs)


def leaves(S: AssertSpace, tree) -> tuple:
    """Leaf boxes of a preorder split tree over the abstraction; ValueError if malformed."""
    tree = [int(x) for x in tree]
    los, his = [], []
    stack = [(S.lo0.copy(), S.hi0.copy())]
    i = 0
    while stack:
        lo, hi = stack.pop()
        if i >= len(tree):
            raise ValueError("tree ends early")
        if tree[i] == -1:
            los.append(lo)
            his.append(hi)
            i += 1
            continue
        if i + 1 >= len(tree):
            raise ValueError("tree ends inside a split")
        d, v = tree[i], tree[i + 1]
        i += 2
        if not (0 <= d < len(S.keys)) or not (lo[d] <= v < hi[d]):
            raise ValueError(f"bad split ({d}, {v}) of [{lo[d]}, {hi[d]}]")
        l_hi, r_lo = hi.copy(), lo.copy()
        l_hi[d], r_lo[d] = v, v + 1
        stack.append((r_lo, hi))
        stack.append((lo, l_hi))
    if i != len(tree):
        raise ValueError("trailing data after the tree")
    return np.array(los).reshape(-1, len(S.keys)), np.array(his).reshape(-1, len(S.keys))


def check_leaves(S: AssertSpace, lo, hi, chunk: int = 50_000) -> int:
    """Number of leaves where the condition is not decided true."""
    return sum(int((S.evaluate(lo[k:k + chunk], hi[k:k + chunk]) != 1).sum()) for k in range(0, lo.shape[0], chunk))


def certify_assert(s, a, opened, path: str, max_leaves: int = 20_000_000, time_limit: float = 600.0, log=None):
    """Search, write the tree, check it.  Returns the number of leaves, or None if no tree was found."""
    S = AssertSpace(s, a, opened)
    tree, n, status = search(S, max_leaves=max_leaves, time_limit=time_limit, log=log)
    if status != "ok":
        return None
    write_tree(path, tree)
    lo, hi = leaves(S, read_tree(path))
    if check_leaves(S, lo, hi):
        raise AssertionError("an assert box tree that was just built does not check")
    return n
