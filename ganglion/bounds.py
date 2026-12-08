"""Size and depth planning from the rules alone, before any search.

1. Proven lower bound for ONE hidden layer ("kink counting")
   Fix every variable except one integer input x and walk x through its range: that is a line.
   On a line, a 1-hidden-layer ReLU network is a continuous piecewise-linear function and each
   hidden neuron adds at most one kink (the point where its pre-activation crosses 0).
   The rules give the exact output at every integer on the line, and we can compute the fewest
   kinks ANY continuous piecewise-linear function through those points needs:

     * slope Δ_i = g(i+1) - g(i).  Where Δ_{i-1} != Δ_i, the window (i-1, i+1) needs >= 1 kink.
     * Where i and i+1 both change and one kink cannot explain both, (i-1, i+2) needs >= 2 kinks.
     * Pick pairwise-disjoint windows with the largest total: a valid lower bound (see min_kinks).

   Outputs share the hidden neurons, so all outputs on a line share one kink set.
   neurons >= max over lines of (fewest kinks).  This holds for ANY real weights.

2. Depth advice (heuristic, NOT a proof)
   On a finite domain one hidden layer can always do the job (enough neurons can memorize any
   finite table), so depth is never strictly required - it is a size trade-off.  Known
   depth-separation results (Telgarsky 2016, Eldan-Shamir 2016) say shallow networks may need far
   more neurons.  The concrete case we meet: a rule that ANDs thresholds on two different wide
   integer inputs (e.g. hp > 30 && distance <= 2).  A threshold on a bit can be folded into an
   integer threshold with a big weight (one layer is enough), but two integer thresholds cannot be
   folded into one, so we recommend 2 hidden layers.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from fractions import Fraction

from .ast import And, Cmp, IntT, LinCmp, LinExpr, Not, Or, Program, Ref, domain, domain_size, fmt_lin
from .codec import encode_outputs
from .interp import step


# ------------------------------------------------------------------ 1D kink counting

def min_kinks(seqs: list) -> int:
    """A proven lower bound on the kink locations that any continuous piecewise-linear
    function needs to pass through every sequence in `seqs` (same integer grid 0..L-1,
    one shared kink set).

    Facts used (Δ_i = g(i+1) - g(i), a kink at t "covers" i when |t - i| < 1):
      A. If some sequence has Δ_{i-1} != Δ_i, the slope is not constant on (i-1, i+1),
         so that open window holds at least 1 kink.
      B. If i and i+1 are both change points and ONE kink cannot explain both (see
         `_one_kink_ok`), the window (i-1, i+2) holds at least 2 kinks.
    Kinks in disjoint windows are distinct, so the best set of pairwise-disjoint windows
    (weighted interval scheduling) gives a valid lower bound.
    """
    L = len(seqs[0])
    if L < 3:
        return 0
    deltas = [[s[i + 1] - s[i] for i in range(L - 1)] for s in seqs]
    change = [i for i in range(1, L - 1) if any(d[i - 1] != d[i] for d in deltas)]
    cset = set(change)
    windows = [(i - 1, i + 1, 1) for i in change]
    windows += [(i - 1, i + 2, 2) for i in change if i + 1 in cset and not _one_kink_ok(deltas, i)]
    windows.sort(key=lambda w: w[1])
    # weighted interval scheduling on open intervals: disjoint iff next.start >= prev.end
    import bisect
    ends = [w[1] for w in windows]
    best = [0] * (len(windows) + 1)
    for k, (a, b, wt) in enumerate(windows, 1):
        j = bisect.bisect_right(ends, a, 0, k - 1)
        best[k] = max(best[k - 1], best[j] + wt)
    return best[-1]


def _one_kink_ok(deltas: list, i: int) -> bool:
    """Can a single kink t in (i, i+1), and no other kink in (i-1, i+2), explain the
    slopes Δ_{i-1}, Δ_i, Δ_{i+1} of every sequence?  Then the slope is Δ_{i-1} left of t
    and Δ_{i+1} right of t, so Δ_i = λ Δ_{i-1} + (1-λ) Δ_{i+1} with one λ = t - i in (0, 1)
    shared by all sequences."""
    lam = None
    for d in deltas:
        a, m, b = d[i - 1], d[i], d[i + 1]
        if a == m == b:
            continue
        if a == b:  # then Δ_i would have to equal a
            return False
        l = Fraction(b - m, b - a)
        if not 0 < l < 1:
            return False
        if lam is None:
            lam = l
        elif l != lam:
            return False
    return True


@dataclass
class LineBound:
    neurons: int
    var: str = ""
    fixed: dict = None  # values of the other variables on the witness line


def one_layer_lower_bound(prog: Program, max_lines: int = 5000, seed: int = 0,
                          budget: int = 400_000, window: int = 2000) -> LineBound:
    """Proven lower bound on hidden neurons for any 1-hidden-layer ReLU network.
    Large ranges are cut to windows of consecutive values (kinks on a window <= kinks on the
    whole line, so the bound stays valid) and about `budget` interpreter steps are spent per variable."""
    rng = random.Random(seed)
    vars_ = prog.inputs + prog.states
    best = LineBound(0)
    for v in prog.inputs:
        if not isinstance(v.type, IntT) or domain_size(v.type) < 3:
            continue
        others = [u for u in vars_ if u is not v]
        full = domain(v.type)
        width = min(len(full), window)
        lines_cap = max(1, min(max_lines, budget // width))
        n_lines = 1
        for u in others:
            n_lines *= domain_size(u.type)
        if n_lines <= lines_cap and width == len(full):
            combos = itertools.product(*(domain(u.type) for u in others))
        else:
            combos = (tuple(_pick(rng, u.type) for u in others) for _ in range(lines_cap))
        for combo in combos:
            start = rng.randrange(len(full) - width + 1) if width < len(full) else 0
            xs = full[start:start + width]
            fixed = dict(zip((u.name for u in others), combo))
            ins = {u.name: fixed[u.name] for u in prog.inputs if u is not v}
            st = {u.name: fixed[u.name] for u in prog.states}
            rows = [encode_outputs(prog, *step(prog, {**ins, v.name: x}, st)) for x in xs]
            seqs = [list(col) for col in zip(*rows)]
            k = min_kinks(seqs)
            if k > best.neurons:
                best = LineBound(k, v.name, fixed)
    return best


def _pick(rng, t):
    if isinstance(t, IntT) and domain_size(t) > 10_000:
        return rng.randint(t.lo, t.hi)  # no need to build a huge list
    return rng.choice(domain(t))


# ------------------------------------------------------------------ depth advice

def _int_vars(e, prog: Program) -> set:
    if e is None or isinstance(e, Ref):
        return set()
    if isinstance(e, Cmp):
        t = prog.var(e.name).type
        return {e.name} if isinstance(t, IntT) and domain_size(t) > 2 else set()
    if isinstance(e, LinCmp):  # one threshold on one affine function
        return {"(" + fmt_lin(e.terms) + ")"}
    if isinstance(e, Not):
        return _int_vars(e.expr, prog)
    if isinstance(e, (And, Or)):
        return set().union(*(_int_vars(x, prog) for x in e.items))
    raise AssertionError(e)


@dataclass
class DepthAdvice:
    hidden_layers: int
    reason: str


def depth_advice(prog: Program) -> DepthAdvice:
    """A rule fires when its condition holds AND every earlier condition fails, so its
    effective condition mixes its own variables with those of earlier rules."""
    for r in prog.rules:
        if any(isinstance(x, LinExpr) for x in r.assigns.values()):
            where = f"line {r.line}" if r.cond is not None else "else"
            return DepthAdvice(2, f"rule at {where} assigns an arithmetic expression; "
                                  f"fire bit * value needs the bit first (one more layer)")
    if any(isinstance(v.type, IntT) for v in prog.states):
        return DepthAdvice(2, "int state: keeping its value is (no rule fired) * value, one layer after the fire bits")
    seen = set()
    for r in prog.rules:
        mine = _int_vars(r.cond, prog)
        mixed = seen | mine
        if len(mixed) >= 2 and r.assigns:
            where = f"line {r.line}" if r.cond is not None else "else"
            return DepthAdvice(2, f"rule at {where} combines thresholds on {', '.join(sorted(mixed))} "
                                  f"(own condition + earlier rules failing); two integer thresholds "
                                  f"cannot be folded into one neuron")
        seen |= mine
    if seen:
        return DepthAdvice(1, f"all integer thresholds are on {', '.join(sorted(seen))}; bits fold into them")
    return DepthAdvice(1, "only bits/enums: every rule case is one AND neuron")


# ------------------------------------------------------------------ last-layer width (any depth)

def output_rank(prog: Program, limit: int = 1_000_000) -> int:
    """Outputs = W * (last hidden layer) + b, so the last hidden layer needs at least as many
    neurons as the affine rank of the table of required outputs.  Holds for ANY depth and any
    real weights.  (Computed on every case when there are at most `limit` of them.)"""
    import numpy as np

    from .shrink import all_cases

    cs = all_cases(prog, limit=limit)
    Y = cs.Y.astype(float)
    Y = Y - Y.mean(axis=0)
    return int(np.linalg.matrix_rank(Y)) if len(Y) else 0


# ------------------------------------------------------------------ exact small-size check

def _rational_solve(H, y):
    """Solve [H 1] x = y exactly over the rationals (H, y integer). Returns x or None."""
    from fractions import Fraction

    rows = [[Fraction(int(v)) for v in list(h) + [1]] + [Fraction(int(t))] for h, t in zip(H, y)]
    ncol = len(rows[0]) - 1
    piv, r = [], 0
    for c in range(ncol):
        p = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        rows[r] = [v / rows[r][c] for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        piv.append(c)
        r += 1
    if any(all(v == 0 for v in row[:-1]) and row[-1] != 0 for row in rows):
        return None
    x = [Fraction(0)] * ncol
    for i, c in enumerate(piv):
        x[c] = rows[i][-1]
    return x


def exact_check(prog: Program, n: int, max_weight: int, log=print):
    """Is there a 1-hidden-layer network with n neurons, integer first-layer weights in
    [-max_weight, max_weight] (any biases) and ANY real output weights?

    Enumerates every such first-layer neuron (deduplicated by what it computes on the cases),
    then uses: outputs = W2 h + b2 => span(1, h_1..h_n) must contain span(1, Y) (dim D),
    so the chosen neurons' parts outside span(1, Y) fit in n + 1 - D dimensions.
    Supported for n + 1 - D <= 1 (the cases where this filter makes the search small).
    Returns ("impossible", None) or ("found", Network) - found networks are exact (rational
    output weights, scaled to integers when possible) and should still be verified.
    """
    import itertools

    import numpy as np

    from .codec import input_labels, output_labels
    from .network import Layer, Network
    from .shrink import all_cases

    cs = all_cases(prog)
    if not cs.exhaustive:
        raise ValueError("exact_check needs a domain small enough to enumerate")
    Xi, Yi = cs.X, cs.Y
    X, Y = Xi.astype(float), Yi.astype(float)
    K, d = X.shape
    B = np.column_stack([np.ones(K), Y])
    D = np.linalg.matrix_rank(B)
    spare = n + 1 - D
    if spare < 0:
        return "impossible", None  # fewer neurons than the output rank
    if spare > 1:
        raise ValueError(f"n={n} leaves {spare} spare dimensions; only n <= {D} is supported")
    Qy = np.linalg.qr(B)[0][:, :D]

    grid = np.array(list(itertools.product(range(-max_weight, max_weight + 1), repeat=d)), dtype=np.int64)
    Z = Xi @ grid.T
    W, bias, acts, seen = [], [], [], set()
    for g in range(len(grid)):
        for b in range(-int(Z[:, g].max()), -int(Z[:, g].min()) + 2):
            a = np.maximum(Z[:, g] + b, 0)
            if a.any() and a.tobytes() not in seen:
                seen.add(a.tobytes())
                W.append(grid[g])
                bias.append(b)
                acts.append(a)
    A = np.array(acts).T
    R = A - Qy @ (Qy.T @ A.astype(float))
    norms = np.linalg.norm(R, axis=0)
    inside = list(np.flatnonzero(norms < 1e-7))
    groups = [[]]
    if spare == 1:
        by_dir = {}
        for c in np.flatnonzero(norms >= 1e-7):
            u = R[:, c] / norms[c]
            u = u * np.sign(u[np.flatnonzero(np.abs(u) > 1e-9)[0]])
            by_dir.setdefault(tuple(np.round(u, 6)), []).append(c)
        groups += list(by_dir.values())
    log(f"  {A.shape[1]} distinct neurons with |w| <= {max_weight}; {len(inside)} inside span(1, outputs); "
        f"{len(groups) - 1} outside directions")

    def spans(S):
        M_ = np.column_stack([np.ones(K)] + [A[:, c] for c in S]).astype(float)
        return np.linalg.matrix_rank(np.column_stack([M_, Y]), tol=1e-7) == np.linalg.matrix_rank(M_, tol=1e-7)

    for members in groups:
        pool = inside + list(members)
        for k in range(1, n + 1):
            for S in itertools.combinations(pool, k):
                if members and not any(c in members for c in S):
                    continue
                if not spans(S):
                    continue
                H = A[:, list(S)]
                cols = [_rational_solve(H, Yi[:, r]) for r in range(Yi.shape[1])]
                if any(c is None for c in cols):
                    continue
                if any(v.denominator != 1 for col in cols for v in col):
                    # a fractional output weight cannot be stored as an integer network
                    log(f"  found neurons {list(S)} but their output weights are fractions")
                    return "found", None
                W1 = np.array([np.array(W[c]) for c in S], dtype=np.int64)
                b1 = np.array([bias[c] for c in S], dtype=np.int64)
                W2 = np.array([[int(col[j]) for j in range(len(S))] for col in cols], dtype=np.int64)
                b2 = np.array([int(col[-1]) for col in cols], dtype=np.int64)
                net = Network(input_labels(prog), output_labels(prog), [Layer(W1, b1, True), Layer(W2, b2, False)])
                return "found", net
    return "impossible", None
