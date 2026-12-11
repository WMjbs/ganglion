"""Box certificates for "network = rules" (spec §9.3 module evidence "boxes"): a binary split tree over the
declared domain whose every leaf box is decided by interval arithmetic:

  - every ReLU pre-activation has a fixed sign on the box (so the network is one affine map there),
  - the fired rule is decided (earlier conditions false, its condition true, everywhere on the box),
  - every output unit of the rules is one affine map there (int assignments: the saturation side is decided;
    products and divisions only on boxes where their variables are fixed; enums fixed when they are read as
    one-hot),
  - and the two affine maps are equal: same coefficient on every variable whose interval is wider than one
    value, same value at the box's low corner.

Two affine maps equal on those terms agree on every integer point of the box, so the leaves prove the claim
over the whole domain; the tree makes the leaves an exact partition of it.  A checker walks the tree and checks
each leaf; it does no search.  This module is the producer (it searches for the splits) and a reference checker.

Tree encoding (preorder, ints): an internal node is (d, v): split variable d at v (left: x_d <= v, right:
x_d >= v + 1); a leaf is (-1).  Variables are the program's inputs then states, in declaration order; values as
in spec §9.2 (bool 0/1, int itself, enum 0-based index)."""
from __future__ import annotations

import numpy as np

from .ast import And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Ref, is_div
from .codec import input_labels, output_labels

UNKNOWN = 2


class Space:
    def __init__(self, prog, net):
        self.prog, self.net = prog, net
        self.vars = list(prog.inputs) + list(prog.states)
        self.idx = {v.name: i for i, v in enumerate(self.vars)}
        self.lo0 = np.array([0 if not isinstance(v.type, IntT) else v.type.lo for v in self.vars], dtype=np.int64)
        self.hi0 = np.array([1 if isinstance(v.type, BoolT) else len(v.type.values) - 1 if isinstance(v.type, EnumT)
                             else v.type.hi for v in self.vars], dtype=np.int64)
        # input units -> (var index, enum value index or None)
        self.units = []
        for i, v in enumerate(self.vars):
            if isinstance(v.type, EnumT):
                self.units += [(i, k) for k in range(len(v.type.values))]
            else:
                self.units.append((i, None))
        assert len(self.units) == len(input_labels(prog))
        self.W = [L.W.astype(object) if np.abs(L.W).max(initial=0) > 2 ** 40 else L.W.astype(np.int64)
                  for L in net.layers]
        self.b = [L.b.astype(np.int64) for L in net.layers]
        self.relu = [L.relu for L in net.layers]

    # ------------------------------------------------------------------ the network on boxes
    def unit_bounds(self, lo, hi):
        """Input unit intervals [B, U] for boxes lo/hi [B, V]."""
        ul, uh = [], []
        for i, k in self.units:
            if k is None:
                ul.append(lo[:, i])
                uh.append(hi[:, i])
            else:
                fixed = lo[:, i] == hi[:, i]
                on = lo[:, i] == k
                ul.append(np.where(fixed & on, 1, 0))
                uh.append(np.where(fixed & ~on, 0, 1))
        return np.stack(ul, 1), np.stack(uh, 1)

    def net_stable(self, lo, hi):
        """(stable [B] bool, per layer active masks [B, n]) by interval propagation."""
        l, u = self.unit_bounds(lo, hi)
        stable = np.ones(lo.shape[0], dtype=bool)
        masks = []
        for W, b, relu in zip(self.W, self.b, self.relu):
            Wp, Wn = np.maximum(W, 0), np.minimum(W, 0)
            pl = l @ Wp.T + u @ Wn.T + b
            ph = u @ Wp.T + l @ Wn.T + b
            if relu:
                active = pl >= 0
                inactive = ph <= 0
                stable &= (active | inactive).all(1)
                masks.append(active)
                l, u = np.maximum(pl, 0), np.maximum(ph, 0)
            else:
                l, u = pl, ph
        return stable, masks

    def net_affine(self, masks_one, lo_one):
        """Affine map of the network on one stable box, over the variables: (A [O, V], c [O])."""
        V = len(self.vars)
        # input units as affine in variables: unit = M x + m
        M = np.zeros((len(self.units), V), dtype=object)
        m = np.zeros(len(self.units), dtype=object)
        for r, (i, k) in enumerate(self.units):
            if k is None:
                M[r, i] = 1
            else:
                m[r] = int(lo_one[i] == k)  # enums read one-hot are fixed on a leaf
        A, c = M, m
        li = 0
        for W, b, relu in zip(self.W, self.b, self.relu):
            Wo = W.astype(object)
            A, c = Wo @ A, Wo @ c + b.astype(object)
            if relu:
                keep = masks_one[li].astype(bool)
                A = A * keep[:, None]
                c = np.where(keep, c, 0)
                li += 1
        return A, c

    # ------------------------------------------------------------------ the rules on boxes
    def term_bounds(self, key, lo, hi):
        if isinstance(key, str):
            i = self.idx[key]
            return lo[:, i], hi[:, i]
        if is_div(key):
            _, terms, const, d = key
            a, b = self.lin_bounds(terms, const, lo, hi)
            return a // d, b // d  # floor is monotone
        a, b = None, None
        for n in key:
            x, y = lo[:, self.idx[n]], hi[:, self.idx[n]]
            if a is None:
                a, b = x, y
            else:
                cands = np.stack([a * x, a * y, b * x, b * y])
                a, b = cands.min(0), cands.max(0)
        return a, b

    def lin_bounds(self, terms, const, lo, hi):
        a = np.full(lo.shape[0], const, dtype=np.int64)
        b = a.copy()
        for key, c in terms:
            x, y = self.term_bounds(key, lo, hi)
            if c >= 0:
                a, b = a + c * x, b + c * y
            else:
                a, b = a + c * y, b + c * x
        return a, b

    def cond3(self, e, lo, hi):
        """Three-valued condition: 0 false, 1 true, 2 unknown, per box."""
        B = lo.shape[0]
        if e is None:
            return np.ones(B, dtype=np.int8)
        if isinstance(e, Ref):
            i = self.idx[e.name]
            return np.where(lo[:, i] == hi[:, i], lo[:, i], UNKNOWN).astype(np.int8)
        if isinstance(e, Cmp):
            v = self.vars[self.idx[e.name]]
            i = self.idx[e.name]
            k = e.value
            if isinstance(v.type, BoolT):
                k = int(bool(k))
            elif isinstance(v.type, EnumT):
                k = v.type.values.index(k)
            return _cmp3(lo[:, i], hi[:, i], e.op, k)
        if isinstance(e, LinCmp):
            a, b = self.lin_bounds(e.terms, 0, lo, hi)
            return _cmp3(a, b, e.op, e.const)
        if isinstance(e, Not):
            x = self.cond3(e.expr, lo, hi)
            return np.where(x == UNKNOWN, UNKNOWN, 1 - x).astype(np.int8)
        xs = [self.cond3(x, lo, hi) for x in e.items]
        if isinstance(e, And):
            out = np.ones(B, dtype=np.int8)
            for x in xs:
                out = np.where((out == 0) | (x == 0), 0, np.where((out == 1) & (x == 1), 1, UNKNOWN))
            return out.astype(np.int8)
        out = np.zeros(B, dtype=np.int8)
        for x in xs:
            out = np.where((out == 1) | (x == 1), 1, np.where((out == 0) & (x == 0), 0, UNKNOWN))
        return out.astype(np.int8)

    def fired(self, lo, hi):
        """Index of the fired rule per box (len(rules) = none fires), or -1 when undecided."""
        B = lo.shape[0]
        out = np.full(B, -1, dtype=np.int64)
        open_ = np.ones(B, dtype=bool)  # every earlier condition is decided false
        for r, rule in enumerate(self.prog.rules):
            c = self.cond3(rule.cond, lo, hi)
            take = open_ & (c == 1)
            out[take] = r
            open_ &= c == 0
        out[open_] = len(self.prog.rules)
        return out

    def rules_affine(self, r, lo_one, hi_one):
        """Affine map of the rules' output vector on one box where rule r fires: (A, c) or None if some unit is
        not affine there (a saturation side undecided, a product or division whose variables are not fixed)."""
        prog = self.prog
        V = len(self.vars)
        assigns = prog.rules[r].assigns if r < len(prog.rules) else {}
        rows, consts = [], []
        lo1, hi1 = lo_one[None, :], hi_one[None, :]

        def const_unit(x):
            rows.append(np.zeros(V, dtype=object))
            consts.append(int(x))

        for kind, vs in (("out", prog.outputs), ("state", prog.states)):
            for v in vs:
                if v.name in assigns:
                    x = assigns[v.name]
                elif kind == "out":
                    x = v.default
                else:
                    x = ("keep", v.name)
                if isinstance(v.type, EnumT):
                    if isinstance(x, tuple):
                        i = self.idx[v.name]
                        if lo_one[i] != hi_one[i]:
                            return None
                        x = v.type.values[int(lo_one[i])]
                    for val in v.type.values:
                        const_unit(x == val)
                    continue
                if isinstance(x, tuple):
                    row = np.zeros(V, dtype=object)
                    row[self.idx[v.name]] = 1
                    rows.append(row)
                    consts.append(0)
                    continue
                if not isinstance(x, LinExpr):
                    const_unit(x)
                    continue
                a, b = self.lin_bounds(x.terms, x.const, lo1, hi1)
                tlo, thi = (0, 1) if isinstance(v.type, BoolT) else (v.type.lo, v.type.hi)
                if b[0] <= tlo:
                    const_unit(tlo)
                    continue
                if a[0] >= thi:
                    const_unit(thi)
                    continue
                if a[0] < tlo or b[0] > thi:
                    return None
                row = np.zeros(V, dtype=object)
                c0 = x.const
                for key, c in x.terms:
                    if isinstance(key, str):
                        row[self.idx[key]] += c
                        continue
                    names = _names(key)
                    if any(lo_one[self.idx[n]] != hi_one[self.idx[n]] for n in names):
                        return None
                    tl, _ = self.term_bounds(key, lo1, hi1)
                    c0 += c * int(tl[0])
                rows.append(row)
                consts.append(c0)
        return np.array(rows, dtype=object), np.array(consts, dtype=object)

    # ------------------------------------------------------------------ one leaf
    def leaf(self, lo_one, hi_one):
        """'ok', 'split', or ('wrong', point) for one box."""
        lo1, hi1 = lo_one[None, :], hi_one[None, :]
        stable, masks = self.net_stable(lo1, hi1)
        if not stable[0]:
            return "split"
        r = int(self.fired(lo1, hi1)[0])
        if r < 0:
            return "split"
        for i, (vi, k) in enumerate(self.units):  # enums read one-hot must be fixed
            if k is not None and lo_one[vi] != hi_one[vi]:
                return "split"
        rm = self.rules_affine(r, lo_one, hi_one)
        if rm is None:
            return "split"
        A, c = self.net_affine([m[0] for m in masks], lo_one)
        Ar, cr = rm
        wide = hi_one > lo_one
        base = lo_one.astype(object)
        same = all((A[o][wide] == Ar[o][wide]).all() and A[o] @ base + c[o] == Ar[o] @ base + cr[o]
                   for o in range(len(c)))
        if same:
            return "ok"
        return ("wrong", None)


def _names(key):
    if isinstance(key, str):
        return [key]
    if is_div(key):
        out = []
        for k, _ in key[1]:
            out += _names(k)
        return out
    return list(key)


def _cmp3(a, b, op, k):
    """x in [a, b] compared with k: 0 / 1 / 2 (unknown)."""
    if op == ">=":
        t, f = a >= k, b < k
    elif op == ">":
        t, f = a > k, b <= k
    elif op == "<=":
        t, f = b <= k, a > k
    elif op == "<":
        t, f = b < k, a >= k
    elif op == "==":
        t, f = (a == k) & (b == k), (b < k) | (a > k)
    else:  # !=
        t, f = (b < k) | (a > k), (a == k) & (b == k)
    return np.where(t, 1, np.where(f, 0, UNKNOWN)).astype(np.int8)


def search(prog, net, max_leaves: int = 50_000_000, log=None):
    """Build the split tree breadth-first, boxes in numpy batches.  Returns (tree list, leaves, status)."""
    S = Space(prog, net)
    V = len(S.vars)
    # nodes: id -> (lo, hi); tree as children map
    lo = S.lo0[None, :].copy()
    hi = S.hi0[None, :].copy()
    ids = np.array([0])
    split_of = {}  # node id -> (d, v, left id, right id)
    next_id = 1
    leaves = 0
    rounds = 0
    while ids.size:
        rounds += 1
        ok = _batch_ok(S, lo, hi)
        leaves += int(ok.sum())
        if leaves > max_leaves:
            return None, leaves, "too many leaves"
        lo, hi, ids = lo[~ok], hi[~ok], ids[~ok]
        if not ids.size:
            break
        wide = hi - lo
        if (wide == 0).all(1).any():  # a single point that is not decided: the claim is false there
            j = int(np.flatnonzero((wide == 0).all(1))[0])
            return None, leaves, f"wrong at {dict(zip([v.name for v in S.vars], lo[j].tolist()))}"
        d, v = _choose_split(S, lo, hi)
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
            log(f"round {rounds}: {leaves:,} leaves, {ids.size:,} open")
    tree = []
    stack = [0]
    while stack:
        x = stack.pop()
        if x in split_of:
            d, v, l_, r_ = split_of[x]
            tree += [d, v]
            stack += [r_, l_]
        else:
            tree.append(-1)
    return tree, leaves, "ok"


def _batch_ok(S: Space, lo, hi):
    """Which boxes are leaves: the vectorized check when int64 is safe, else the exact one box at a time."""
    if _fits_int64(S):
        return np.concatenate([_ok_mask(S, lo[k:k + 100_000], hi[k:k + 100_000])
                               for k in range(0, lo.shape[0], 100_000)]) if lo.shape[0] else np.zeros(0, bool)
    stable, masks = S.net_stable(lo, hi)
    fired = S.fired(lo, hi)
    cand = stable & (fired >= 0)
    for i, (vi, k) in enumerate(S.units):
        if k is not None:
            cand &= lo[:, vi] == hi[:, vi]
    out = np.zeros(lo.shape[0], dtype=bool)
    for j in np.flatnonzero(cand):
        res = S.leaf(lo[j], hi[j])
        if res == "ok":
            out[j] = True
    return out


def _float_affine(S: Space, lo, hi):
    """Per layer: pre-activation affine forms over the variables (float, a heuristic for choosing splits), with
    the ReLUs known active/inactive applied and the unknown ones taken as active.  Yields (layer, A [B,n,V],
    c [B,n], unstable [B,n])."""
    B, V = lo.shape
    M = np.zeros((len(S.units), V))
    m = np.zeros((B, len(S.units)))
    mid = (lo + hi) / 2
    for r, (i, k) in enumerate(S.units):
        if k is None:
            M[r, i] = 1
        else:
            m[:, r] = np.where(lo[:, i] == hi[:, i], (lo[:, i] == k).astype(float), 1.0 / 3)
    A = np.broadcast_to(M, (B,) + M.shape).copy()
    c = m
    l, u = S.unit_bounds(lo, hi)
    li = 0
    for W, b, relu in zip(S.W, S.b, S.relu):
        Wf = W.astype(float)
        A = np.einsum("nu,buv->bnv", Wf, A)
        c = c @ Wf.T + b
        Wp, Wn = np.maximum(W, 0), np.minimum(W, 0)
        pl = l @ Wp.T + u @ Wn.T + b
        ph = u @ Wp.T + l @ Wn.T + b
        if relu:
            unstable = (pl < 0) & (ph > 0)
            yield li, A, c, unstable
            keep = ~(ph <= 0)
            A = A * keep[:, :, None]
            c = c * keep
            l, u = np.maximum(pl, 0), np.maximum(ph, 0)
            li += 1


def _atoms(e, out):
    if e is None or isinstance(e, Ref):
        return out
    if isinstance(e, (Cmp, LinCmp)):
        out.append(e)
    elif isinstance(e, Not):
        _atoms(e.expr, out)
    else:
        for x in e.items:
            _atoms(x, out)
    return out


def _lin_row(S: Space, terms, const):
    """Linear form over the variables (float) of an expression whose terms are plain variables; None otherwise."""
    row = np.zeros(len(S.vars))
    for key, c in terms:
        if not isinstance(key, str):
            return None
        row[S.idx[key]] += c
    return row, float(const)


def _choose_split(S: Space, lo, hi):
    """Split where an undecided item changes: the first unstable ReLU, else the first undecided rule condition,
    else a saturation edge; at the point where its linear form crosses zero, on the variable that moves it most.
    Falls back to the widest variable at the midpoint."""
    B, V = lo.shape
    rows = np.full((B, V), np.nan)
    offs = np.zeros(B)
    todo = np.ones(B, dtype=bool)
    for li, A, c, unstable in _float_affine(S, lo, hi):
        has = unstable.any(1) & todo
        if has.any():
            j = np.argmax(unstable, axis=1)
            idx = np.flatnonzero(has)
            rows[idx] = A[idx, j[idx]]
            offs[idx] = c[idx, j[idx]]
            todo &= ~has
    if todo.any():
        for rule in S.prog.rules:
            for at in _atoms(rule.cond, []):
                if isinstance(at, Cmp):
                    v = S.vars[S.idx[at.name]]
                    if not isinstance(v.type, IntT):
                        continue
                    form = (np.eye(V)[S.idx[at.name]], -float(at.value) + 0.5)
                    res = _cmp3(lo[:, S.idx[at.name]], hi[:, S.idx[at.name]], at.op, at.value)
                else:
                    lf = _lin_row(S, at.terms, 0)
                    if lf is None:
                        continue
                    form = (lf[0], -float(at.const) + 0.5)
                    a, b = S.lin_bounds(at.terms, 0, lo, hi)
                    res = _cmp3(a, b, at.op, at.const)
                hit = todo & (res == UNKNOWN)
                rows[hit] = form[0]
                offs[hit] = form[1]
                todo &= ~hit
    wide = (hi - lo).astype(float)
    mid = (lo + hi) / 2
    d = np.argmax(wide, axis=1)
    v = lo[np.arange(B), d] + (hi - lo)[np.arange(B), d] // 2
    have = ~np.isnan(rows[:, 0])
    if have.any():
        r = np.nan_to_num(rows[have])
        score = np.abs(r) * wide[have]
        dd = np.argmax(score, axis=1)
        ok = score[np.arange(dd.size), dd] > 0
        k = np.arange(dd.size)
        others = (r * mid[have]).sum(1) - r[k, dd] * mid[have][k, dd]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -(offs[have] + others) / r[k, dd]
        lo_h, hi_h = lo[have], hi[have]
        vv = np.clip(np.floor(np.nan_to_num(t, nan=0.0)), lo_h[k, dd], hi_h[k, dd] - 1).astype(np.int64)
        idx = np.flatnonzero(have)[ok]
        d[idx] = dd[ok]
        v[idx] = vv[ok]
    return d, v


# ------------------------------------------------------------------ files and the reference checker

def write_tree(path: str, tree: list) -> None:
    import gzip
    with gzip.open(path, "wt", encoding="ascii", newline="\n") as f:
        for k in range(0, len(tree), 32):
            f.write(" ".join(map(str, tree[k:k + 32])) + "\n")


def read_tree(path: str) -> np.ndarray:
    import gzip
    with gzip.open(path, "rt", encoding="ascii") as f:
        return np.array(f.read().split(), dtype=np.int64)


def leaves(S: Space, tree) -> tuple:
    """Leaf boxes (lo, hi) of a preorder split tree over the declared domain; raises ValueError if malformed."""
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
        if not (0 <= d < len(S.vars)) or not (lo[d] <= v < hi[d]):
            raise ValueError(f"bad split ({d}, {v}) of [{lo[d]}, {hi[d]}]")
        l_hi, r_lo = hi.copy(), lo.copy()
        l_hi[d], r_lo[d] = v, v + 1
        stack.append((r_lo, hi))
        stack.append((lo, l_hi))
    if i != len(tree):
        raise ValueError("trailing data after the tree")
    return np.array(los), np.array(his)


def check_leaves(S: Space, lo, hi, chunk: int = 200_000) -> int:
    """Number of leaves that fail; 0 means the network equals the rules on the whole domain."""
    bad = 0
    for k in range(0, lo.shape[0], chunk):
        a, b = lo[k:k + chunk], hi[k:k + chunk]
        stable, masks = S.net_stable(a, b)
        fired = S.fired(a, b)
        ok = stable & (fired >= 0)
        for vi, e in S.units:
            if e is not None:
                ok &= a[:, vi] == b[:, vi]
        for j in np.flatnonzero(ok):
            if S.leaf(a[j], b[j]) != "ok":
                ok[j] = False
        bad += int((~ok).sum())
    return bad


def certify_module(prog, net, path: str, max_leaves: int = 20_000_000, log=None):
    """Search, write the tree, check it.  Returns the number of leaves, or None if no tree was found."""
    tree, n, status = search(prog, net, max_leaves=max_leaves, log=log)
    if status != "ok":
        return None
    write_tree(path, tree)
    S = Space(prog, net)
    lo, hi = leaves(S, read_tree(path))
    if check_leaves_fast(S, lo, hi):
        raise AssertionError("a box tree that was just built does not check")
    return n


def _fits_int64(S: Space) -> bool:
    bound = float(np.abs(np.concatenate([S.lo0, S.hi0])).max(initial=1)) + 1
    for W, b in zip(S.W, S.b):
        bound = bound * float(np.abs(W).sum(1).max(initial=0) + 1) + float(np.abs(b).max(initial=0))
    return bound < 2 ** 52


def check_leaves_fast(S: Space, lo, hi, chunk: int = 100_000) -> int:
    """check_leaves, vectorized (int64 when every intermediate provably fits, else the exact slow path)."""
    if not _fits_int64(S):
        return check_leaves(S, lo, hi)
    return sum(int((~_ok_mask(S, lo[k:k + chunk], hi[k:k + chunk])).sum()) for k in range(0, lo.shape[0], chunk))


def _ok_mask(S: Space, a, b):
    """Per box: decided and equal (the vectorized leaf check)."""
    prog = S.prog
    V = len(S.vars)
    if True:
        n = a.shape[0]
        stable, masks = S.net_stable(a, b)
        fired = S.fired(a, b)
        ok = stable & (fired >= 0)
        # network affine map [n, O, V], [n, O]
        Mu = np.zeros((len(S.units), V), dtype=np.int64)
        mu = np.zeros((n, len(S.units)), dtype=np.int64)
        for r, (i, e) in enumerate(S.units):
            if e is None:
                Mu[r, i] = 1
            else:
                ok &= a[:, i] == b[:, i]
                mu[:, r] = a[:, i] == e
        A = np.broadcast_to(Mu, (n,) + Mu.shape)
        c = mu
        li = 0
        for W, bb, relu in zip(S.W, S.b, S.relu):
            A = np.einsum("ou,nuv->nov", W, A)
            c = c @ W.T + bb
            if relu:
                keep = masks[li].astype(np.int64)
                A = A * keep[:, :, None]
                c = c * keep
                li += 1
        # rules affine map, per fired rule
        R = np.zeros_like(A)
        rc = np.zeros_like(c)
        for r in np.unique(fired[ok]):
            sel = np.flatnonzero(ok & (fired == r))
            al, bh = a[sel], b[sel]
            assigns = prog.rules[r].assigns if r < len(prog.rules) else {}
            o = 0
            good = np.ones(sel.size, dtype=bool)
            for kind, vs in (("out", prog.outputs), ("state", prog.states)):
                for v in vs:
                    x = assigns.get(v.name, v.default if kind == "out" else None)
                    if isinstance(v.type, EnumT):
                        if x is None:  # keep an enum state: fixed on the box
                            i = S.idx[v.name]
                            good &= al[:, i] == bh[:, i]
                            for kk in range(len(v.type.values)):
                                rc[sel, o + kk] = al[:, i] == kk
                        else:
                            for kk, val in enumerate(v.type.values):
                                rc[sel, o + kk] = int(x == val)
                        o += len(v.type.values)
                        continue
                    if x is None:
                        R[sel, o, S.idx[v.name]] = 1
                    elif not isinstance(x, LinExpr):
                        rc[sel, o] = int(x)
                    else:
                        lo_e, hi_e = S.lin_bounds(x.terms, x.const, al, bh)
                        tlo, thi = (0, 1) if isinstance(v.type, BoolT) else (v.type.lo, v.type.hi)
                        below, above = hi_e <= tlo, lo_e >= thi
                        inside = (lo_e >= tlo) & (hi_e <= thi)
                        good &= below | above | inside
                        row = np.zeros(V, dtype=np.int64)
                        cst = np.full(sel.size, x.const, dtype=np.int64)
                        for key, cf in x.terms:
                            if isinstance(key, str):
                                row[S.idx[key]] += cf
                                continue
                            for nm in _names(key):
                                good &= al[:, S.idx[nm]] == bh[:, S.idx[nm]]
                            tl, _ = S.term_bounds(key, al, bh)
                            cst = cst + cf * tl
                        lin = inside & ~below & ~above  # at a saturation edge the value is that constant
                        R[sel, o] = np.where(lin[:, None], row, 0)
                        rc[sel, o] = np.where(below, tlo, np.where(above, thi, cst))
                    o += 1
            ok[sel] &= good
        wide = (b > a)[:, None, :]
        same = (((A - R) * wide) == 0).all((1, 2))
        same &= ((A * a[:, None, :]).sum(2) + c == (R * a[:, None, :]).sum(2) + rc).all(1)
        ok &= same
        return ok
