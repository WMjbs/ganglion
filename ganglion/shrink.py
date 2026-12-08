"""Systematic size reduction.

Stage 1 - safe passes on an existing network (each result is re-verified):
    * constant neuron  -> fold its value into the next layer's bias
    * duplicate neuron -> merge into the identical one
    * linear layer     -> a hidden layer whose neurons are never clipped acts linearly; merge it into the next
    * greedy removal   -> drop a neuron if the network still verifies without it

Stage 2 - exact search (CP-SAT integer solver + counterexample-guided refinement, "CEGIS"):
    For n = 1, 2, ...: is there a 1-hidden-layer network with n ReLU neurons,
    integer first-layer weights in [-M, M], output weights in {-1, 0, 1}, that matches
    the rules on every case?  Solve on a few cases; verify the candidate on all cases;
    add the cases it gets wrong; repeat.  If even the few cases are infeasible, that size is
    impossible under these weight bounds - a proof, not a guess.

Stage 3 - AI-seeded pool search:
    Take first-layer neurons of the AI's (and other) networks as seeds, add nearby variants,
    and let the solver pick the fewest that reproduce every case. Because each candidate's
    output is precomputed, this is a linear selection problem and scales to wide int ranges
    where stage 2 times out. Repeat from the result.

The solver model is all-integer, so "impossible" is exact. Every network found is still
re-checked by `verify` before it is reported.
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field

import numpy as np

from .ast import Program
from .codec import encode, encode_outputs, input_labels, output_labels
from .interp import step
from .network import Layer, Network
from .verify import DEFAULT_LIMIT, _cases, verify


# ------------------------------------------------------------------ cases

@dataclass
class CaseSet:
    X: np.ndarray  # (N, n_in) encoded inputs
    Y: np.ndarray  # (N, n_out) required outputs
    exhaustive: bool


def all_cases(prog: Program, limit: int = DEFAULT_LIMIT) -> CaseSet:
    _, exhaustive, cases = _cases(prog, limit, samples=20_000, seed=0)
    n_in = len(prog.inputs)
    X, Y = [], []
    for case in cases:
        inputs = {v.name: x for v, x in zip(prog.inputs, case[:n_in])}
        state = {v.name: x for v, x in zip(prog.states, case[n_in:])}
        X.append(encode(prog, inputs, state))
        Y.append(encode_outputs(prog, *step(prog, inputs, state)))
    return CaseSet(np.array(X, dtype=np.int64), np.array(Y, dtype=np.int64), exhaustive)


def _ok(net: Network, cs: CaseSet) -> np.ndarray:
    """Boolean mask: which cases the network gets exactly right."""
    return (net.forward(cs.X) == cs.Y).all(axis=1)


# ------------------------------------------------------------------ stage 1: safe passes

def _hidden_acts(net: Network, X: np.ndarray) -> list:
    acts, h = [], X
    for L in net.layers:
        z = h @ L.W.T + L.b
        h = np.maximum(z, 0) if L.relu else z
        if L.relu:
            acts.append((z, h))
    return acts


def _drop(net: Network, l: int, j: int) -> Network:
    """Remove neuron j of hidden layer l (index into net.layers)."""
    out = copy.deepcopy(net)
    L, N = out.layers[l], out.layers[l + 1]
    L.W, L.b = np.delete(L.W, j, axis=0), np.delete(L.b, j)
    N.W = np.delete(N.W, j, axis=1)
    return out


def prune(prog: Program, net: Network, cs: CaseSet, log: list) -> Network:
    def ok(n):
        return bool(_ok(n, cs).all())

    assert ok(net), "prune needs a network that already verifies"
    changed = True
    while changed:
        changed = False
        for l in range(len(net.layers) - 1):
            z, h = _hidden_acts(net, cs.X)[l]
            # a hidden layer that never clips is linear: merge it into the next layer
            if (z >= 0).all():
                L, N = net.layers[l], net.layers[l + 1]
                merged = Layer(N.W @ L.W, N.W @ L.b + N.b, N.relu)
                cand = copy.deepcopy(net)
                cand.layers[l:l + 2] = [merged]
                if ok(cand):
                    log.append(f"merged linear hidden layer {l + 1} into the next ({L.W.shape[0]} neurons)")
                    net, changed = cand, True
                    break
            for j in reversed(range(h.shape[1])):
                col = h[:, j]
                N = net.layers[l + 1]
                if (col == col[0]).all():
                    cand = copy.deepcopy(net)
                    cand.layers[l + 1].b = cand.layers[l + 1].b + N.W[:, j] * int(col[0])
                    cand = _drop(cand, l, j)
                    why = f"constant neuron (always {int(col[0])})"
                else:
                    twin = next((k for k in range(j) if (h[:, k] == col).all()), None)
                    if twin is not None:
                        cand = copy.deepcopy(net)
                        cand.layers[l + 1].W[:, twin] += N.W[:, j]
                        cand = _drop(cand, l, j)
                        why = f"duplicate of neuron {twin}"
                    else:
                        cand = _drop(net, l, j)
                        why = "not needed"
                if ok(cand):
                    log.append(f"layer {l + 1}: removed neuron {j} - {why}")
                    net, changed = cand, True
                    break
            if changed:
                break
    return net


# ------------------------------------------------------------------ stage 2: exact search

@dataclass
class SearchStep:
    neurons: int
    result: str
    rounds: int
    cases_used: int
    seconds: float
    proven_M: int = 0  # > 0: no network of this size with |W1| <= proven_M exists


@dataclass
class SearchResult:
    net: Network = None
    steps: list = field(default_factory=list)


def _solve(Xs, Ys, n, M, Bb, Bo, time_limit, workers=8, w2=1):
    """CP-SAT model for one hidden layer of n neurons on the given cases.

    Everything is an integer, so the model is exact: "infeasible" is a real proof.
    Returns (W1, b1, W2, b2) or "impossible" / "timeout".
    """
    from ortools.sat.python import cp_model

    K, d = Xs.shape
    o = Ys.shape[1]
    m = cp_model.CpModel()
    W1 = [[m.NewIntVar(-M, M, f"W1_{j}_{i}") for i in range(d)] for j in range(n)]
    b1 = [m.NewIntVar(-Bb, Bb, f"b1_{j}") for j in range(n)]
    W2 = [[m.NewIntVar(-w2, w2, f"W2_{r}_{j}") for j in range(n)] for r in range(o)]
    b2 = [m.NewIntVar(-Bo, Bo, f"b2_{r}") for r in range(o)]
    for j in range(n - 1):  # symmetry breaking: neurons sorted by bias
        m.Add(b1[j] <= b1[j + 1])
    for k in range(K):
        x = [int(v) for v in Xs[k]]
        U = M * sum(abs(v) for v in x) + Bb
        h = []
        for j in range(n):
            z = m.NewIntVar(-U, U, "")
            m.Add(z == sum(W1[j][i] * x[i] for i in range(d) if x[i]) + b1[j])
            hj = m.NewIntVar(0, U, "")
            m.AddMaxEquality(hj, [z, 0])
            h.append(hj)
        for r in range(o):
            terms = []
            for j in range(n):
                t = m.NewIntVar(-w2 * U, w2 * U, "")
                m.AddMultiplicationEquality(t, [W2[r][j], h[j]])
                terms.append(t)
            m.Add(sum(terms) + b2[r] == int(Ys[k, r]))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = workers
    status = solver.Solve(m)
    if status == cp_model.INFEASIBLE:
        return "impossible"
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "timeout"
    val = solver.Value
    W1v = np.array([[val(v) for v in row] for row in W1], dtype=np.int64).reshape(n, d)
    b1v = np.array([val(v) for v in b1], dtype=np.int64)
    W2v = np.array([[val(v) for v in row] for row in W2], dtype=np.int64).reshape(o, n)
    b2v = np.array([val(v) for v in b2], dtype=np.int64)
    return W1v, b1v, W2v, b2v


def _weight_ladder(max_weight: int) -> list:
    out, m = [], 1
    while m < max_weight:
        out.append(m)
        m *= 2
    return out + [max_weight]


def search(prog: Program, cs: CaseSet, max_neurons: int, max_weight: int = 100,
           time_limit: float = 60.0, seed: int = 0, log=print, start: int = 1, w2: int = 1,
           deadline: float = None) -> SearchResult:
    """Smallest 1-hidden-layer network, trying n = 1, 2, ... and, for each n,
    weight bounds M = 1, 2, 4, ... so small (readable) weights are found first.

    Biases are bounded only by what can matter (a neuron that is always on or off),
    so "impossible" means: no such network with |W1| <= M exists, whatever the biases.
    """
    rng = random.Random(seed)
    N = len(cs.X)
    reach = int(np.abs(cs.X).sum(axis=1).max(initial=0))  # max sum |x| over cases
    ymax = int(np.abs(cs.Y).max(initial=0))
    in_labels, out_labels = input_labels(prog), output_labels(prog)

    # start with one case per distinct required output, plus a few random ones
    seed_set, seen = [], set()
    for k in range(N):
        key = cs.Y[k].tobytes()
        if key not in seen:
            seen.add(key)
            seed_set.append(k)
    seed_set += rng.sample(range(N), min(N, 8))
    used = sorted(set(seed_set))

    result = SearchResult()
    full_limit = time_limit
    for n in range(max(1, start), max_neurons + 1):
        time_limit = full_limit if deadline is None else min(full_limit, deadline - time.time())
        if time_limit < 1:
            log(f"  n={n}: time budget used up")
            break
        t0, rounds, status, proven_M = time.time(), 0, "timeout", 0
        ladder = _weight_ladder(max_weight)
        for li, M in enumerate(ladder):
            Bb = M * reach + 1
            Bo = ymax + n * w2 * (M * reach + Bb)
            while True:
                rounds += 1
                left = time_limit - (time.time() - t0)
                share = left if li == len(ladder) - 1 else left / 2
                if share < 0.5:
                    sol = "timeout"
                else:
                    sol = _solve(cs.X[used], cs.Y[used], n, M, Bb, Bo, share, w2=w2)
                if isinstance(sol, str):
                    break
                W1, b1, W2, b2 = sol
                cand = Network(in_labels, out_labels, [Layer(W1, b1, True), Layer(W2, b2, False)])
                bad = np.flatnonzero(~_ok(cand, cs))
                if bad.size == 0:
                    sol = "found"
                    result.net = cand
                    break
                used = sorted(set(used) | set(rng.sample(list(bad), min(len(bad), 8))))
            if sol == "found":
                status = f"found (|W1| <= {M})"
                break
            if sol == "impossible":
                proven_M = M
                status = f"impossible for |W1| <= {M}"
            elif sol == "timeout" and proven_M == 0:
                status = f"timeout at |W1| <= {M}"
            if time.time() - t0 >= time_limit - 0.5:
                break
        st = SearchStep(n, status, rounds, len(used), time.time() - t0, proven_M)
        result.steps.append(st)
        log(f"  n={n}: {status:28s} ({rounds} solver calls, {len(used)} of {N} cases, {st.seconds:.1f}s)")
        if result.net is not None:
            break
    return result


# ------------------------------------------------------------------ stage 3: AI-seeded pool search

def _first_layer_neurons(net: Network):
    L = net.layers[0]
    if not L.relu:
        return []
    return [(L.W[j].copy(), int(L.b[j])) for j in range(L.W.shape[0])]


def neuron_pool(seeds: list, X: np.ndarray, shifts: int = 3, pairs: bool = True, cap: int = 4000):
    """Candidate first-layer neurons around the seeds, deduplicated by what they compute.

    Variants: bias +-shifts, one input weight +-1, and sums / differences of two seeds.
    Returns (W, b, A) where A[k, c] is neuron c's output on case k.
    """
    cands = []
    for w, b in seeds:
        for db in range(-shifts, shifts + 1):
            cands.append((w, b + db))
        for i in range(len(w)):
            for dw in (-1, 1):
                w2 = w.copy()
                w2[i] += dw
                cands.append((w2, b))
    if pairs:
        for x in range(len(seeds)):
            for y in range(x + 1, len(seeds)):
                (w1, b1), (w2, b2) = seeds[x], seeds[y]
                for sgn in (1, -1):
                    for db in (-1, 0, 1):
                        cands.append((w1 + sgn * w2, b1 + sgn * b2 + db))
    W = np.array([w for w, _ in cands], dtype=np.int64)
    b = np.array([bb for _, bb in cands], dtype=np.int64)
    A = np.maximum(X @ W.T + b, 0)
    keep, seen = [], set()
    for c in range(A.shape[1]):
        col = A[:, c]
        if not col.any():
            continue  # never fires: useless
        key = col.tobytes()
        if key in seen:
            continue
        seen.add(key)
        keep.append(c)
    # seeds first (they are known to be useful), then the rest
    keep = keep[:cap]
    return W[keep], b[keep], A[:, keep]


def _select(A_sub, Y_sub, bo: int, time_limit: float, upper: int, workers: int = 8, w2: int = 1):
    """Decision: can at most `upper` pool neurons (output weights in {-1,0,1}) reproduce Y on these cases?"""
    from ortools.sat.python import cp_model

    K, P = A_sub.shape
    o = Y_sub.shape[1]
    m = cp_model.CpModel()
    s = [m.NewBoolVar("") for _ in range(P)]
    V = [[m.NewIntVar(-w2, w2, "") for _ in range(P)] for _ in range(o)]
    b2 = [m.NewIntVar(-bo, bo, "") for _ in range(o)]
    for r in range(o):
        for c in range(P):
            m.Add(V[r][c] == 0).OnlyEnforceIf(s[c].Not())
    m.Add(sum(s) <= upper)
    for k in range(K):
        cols = [c for c in range(P) if A_sub[k, c]]
        for r in range(o):
            m.Add(sum(int(A_sub[k, c]) * V[r][c] for c in cols) + b2[r] == int(Y_sub[k, r]))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = workers
    st = solver.Solve(m)
    if st == cp_model.INFEASIBLE:
        return "impossible", None
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "timeout", None
    chosen = [c for c in range(P) if solver.Value(s[c])]
    W2 = np.array([[solver.Value(V[r][c]) for c in chosen] for r in range(o)],
                  dtype=np.int64).reshape(o, len(chosen))
    b2v = np.array([solver.Value(v) for v in b2], dtype=np.int64)
    return ("optimal" if st == cp_model.OPTIMAL else "feasible"), (chosen, W2, b2v)


def pool_search(prog: Program, cs: CaseSet, seed_nets: list, rounds: int = 4, time_limit: float = 60.0,
                seed: int = 0, log=print, beat: int = None, call_limit: float = 20.0, w2: int = 1):
    """AI-seeded search: grow a pool of neurons around the seeds' first layers, ask the solver
    "can k of them do it?" for k = best - 1, best - 2, ... (counterexample-guided), then
    re-seed the pool from the best network and repeat.

    `beat`: only look for networks with fewer neurons than this.
    Returns the best 1-hidden-layer network found (or None).
    "impossible" here means impossible *within this pool*, not in general.
    """
    rng = random.Random(seed)
    in_labels, out_labels = input_labels(prog), output_labels(prog)
    seeds = [nw for net in seed_nets for nw in _first_layer_neurons(net)]
    N = len(cs.X)
    base = []
    seen = set()
    for k in range(N):  # one case per distinct required output
        key = cs.Y[k].tobytes()
        if key not in seen:
            seen.add(key)
            base.append(k)
    used = sorted(set(base) | set(rng.sample(range(N), min(N, 16))))

    best, upper = None, (beat if beat is not None else 10 ** 9) - 1
    for rnd in range(1, rounds + 1):
        W, b, A = neuron_pool(seeds, cs.X, pairs=len(seeds) <= 16)
        upper = min(upper, A.shape[1])
        bo = int(np.abs(cs.Y).max(initial=0) + w2 * upper * A.max(initial=0))
        improved, t0 = False, time.time()
        while upper >= 1:
            left = time_limit - (time.time() - t0)
            if left <= 0.5:
                status = "timeout"
                break
            status, sol = _select(A[used], cs.Y[used], bo, min(left, call_limit), upper, w2=w2)
            if sol is None:
                break
            chosen, W2, b2 = sol
            cand = Network(in_labels, out_labels, [Layer(W[chosen], b[chosen], True), Layer(W2, b2, False)])
            bad = np.flatnonzero(~_ok(cand, cs))
            if bad.size:
                used = sorted(set(used) | set(rng.sample(list(bad), min(len(bad), 16))))
                continue
            best, improved = cand, True
            log(f"  round {rnd}: pool {A.shape[1]} -> found {cand.neuron_count()} neurons ({len(used)} cases used)")
            upper = cand.neuron_count() - 1
        why = {"impossible": f"no network with <= {upper} neurons in this pool",
               "timeout": f"timeout while trying <= {upper}"}.get(status, status)
        log(f"  round {rnd}: pool {A.shape[1]} -> stop: {why}")
        if not improved:
            break
        seeds = _first_layer_neurons(best)
    return best


# ------------------------------------------------------------------ stage 4: two-layer pool search

def _bits(W: np.ndarray, b: np.ndarray, A: np.ndarray, Y: np.ndarray, keep: int, must=()):
    """0/1 signals available after layer 1: neurons that only output 0/1, and steps
    ReLU(z+1) - ReLU(z) from two neurons with equal weights and biases one apart.
    Signals whose activation is in `must` (the ones the seed networks actually use) are always
    kept; the remaining slots go to the most output-relevant ones.
    Returns a list of (terms {layer1 col: coef}, activation)."""
    out = []
    for c in range(A.shape[1]):
        col = A[:, c]
        if col.min() >= 0 and col.max() <= 1 and col.any() and not col.all():
            out.append(({c: 1}, col))
    by_w = {}
    for c in range(len(b)):
        by_w.setdefault(W[c].tobytes(), {})[int(b[c])] = c
    for group in by_w.values():
        for bias, c in group.items():
            c2 = group.get(bias - 1)
            if c2 is not None:
                act = A[:, c] - A[:, c2]
                if act.any() and not act.all():
                    out.append(({c: 1, c2: -1}, act))
    uniq, seen = [], set()
    for terms, act in out:
        key, comp = act.tobytes(), (1 - act).tobytes()
        if key in seen or comp in seen:
            continue
        seen.add(key)
        uniq.append((terms, act))

    def relevance(act):  # how well the bit (or its complement) lines up with some output unit
        best = 0.0
        for r in range(Y.shape[1]):
            y = Y[:, r]
            if y.std() == 0:
                continue
            best = max(best, abs(float(np.corrcoef(act, y)[0, 1])))
        return best

    must = set(must)
    first = [t for t in uniq if t[1].tobytes() in must or (1 - t[1]).tobytes() in must]
    rest = sorted((t for t in uniq if not (t[1].tobytes() in must or (1 - t[1]).tobytes() in must)),
                  key=lambda t: -relevance(t[1]))
    return first + rest[:max(0, keep - len(first))]


def _seed_signals(nets: list, X: np.ndarray) -> list:
    """0/1 signals the seed networks themselves build in layer 1 (steps and 0/1 neurons)."""
    out = []
    for net in nets:
        L = net.layers[0]
        if not L.relu:
            continue
        H = np.maximum(X @ L.W.T + L.b, 0)
        for j in range(H.shape[1]):
            if H[:, j].max() <= 1:
                out.append(H[:, j].tobytes())
            for k in range(H.shape[1]):
                if k != j and (L.W[j] == L.W[k]).all() and L.b[j] - L.b[k] == 1:
                    out.append((H[:, j] - H[:, k]).tobytes())
    return out


def _inhibitors(A: np.ndarray, Y: np.ndarray, keep: int, must=()):
    """Layer-1 neurons with integer outputs >= 0 that are not just 0/1.  In layer 2 they act as
    one-neuron tests "is this neuron zero?" (e.g. ReLU(y - 3) == 0  <=>  y <= 3): subtracting the
    neuron switches a later ReLU off as soon as it is >= 1.  Returns [(col, activation)]."""
    must = set(must)
    cands, seen = [], set()
    for c in range(A.shape[1]):
        col = A[:, c]
        if col.max() <= 1 or col.all() or not col.any():
            continue
        zero = (col == 0).astype(np.int64)
        key = zero.tobytes()
        if key in seen:
            continue
        seen.add(key)
        cands.append((c, col, zero))

    def relevance(z):
        best = 0.0
        for r in range(Y.shape[1]):
            if Y[:, r].std():
                best = max(best, abs(float(np.corrcoef(z, Y[:, r])[0, 1])))
        return best

    first = [t for t in cands if t[1].tobytes() in must]
    rest = sorted((t for t in cands if t[1].tobytes() not in must), key=lambda t: -relevance(t[2]))
    return [(c, col) for c, col, _ in first + rest[:max(0, keep - len(first))]]


def _layer2_candidates(bits: list, inhib: list = ()):
    """ReLU of simple combinations:
      0/1 signals b:   b, not b, b and b', b and not b', not b and not b'
      inhibitors a:    [a == 0], b and [a == 0], not b and [a == 0], [a == 0] and [a' == 0],
                       b and [a == 0] and [a' == 0]
    """
    K = len(bits[0][1]) if bits else len(inhib[0][1])
    cands = []

    def add(parts, const):  # parts: list of (terms, act, sign)
        terms, act = {}, np.full(K, const, dtype=np.int64)
        for t, a, sgn in parts:
            for c, w in t.items():
                terms[c] = terms.get(c, 0) + sgn * w
            act = act + sgn * a
        act = np.maximum(act, 0)
        if act.any() and not act.all():
            cands.append((terms, const, act))

    B = [(t, a) for t, a in bits]
    I = [({c: 1}, a) for c, a in inhib]
    for i, (t, a) in enumerate(B):
        add([(t, a, 1)], 0)
        add([(t, a, -1)], 1)
        for t2, a2 in B[i + 1:]:
            add([(t, a, 1), (t2, a2, 1)], -1)
            add([(t, a, 1), (t2, a2, -1)], 0)
            add([(t, a, -1), (t2, a2, 1)], 0)
            add([(t, a, -1), (t2, a2, -1)], 1)
    for j, (ti, ai) in enumerate(I):
        add([(ti, ai, -1)], 1)
        for t, a in B:
            add([(t, a, 1), (ti, ai, -1)], 0)
            add([(t, a, -1), (ti, ai, -1)], 1)
        for tj, aj in I[j + 1:]:
            add([(ti, ai, -1), (tj, aj, -1)], 1)
            for t, a in B:
                add([(t, a, 1), (ti, ai, -1), (tj, aj, -1)], 0)
    # same output, different ingredients: keep the cheapest few (fewest layer-1 parents),
    # since a cheaper one may be what makes a smaller network possible
    groups = {}
    for t, c, act in cands:
        t = {k: v for k, v in t.items() if v}
        groups.setdefault(act.tobytes(), []).append((t, c, act))
    uniq = []
    for group in groups.values():
        group.sort(key=lambda x: len(x[0]))
        parents_seen = set()
        for t, c, act in group:
            key = frozenset(t)
            if key in parents_seen:
                continue
            parents_seen.add(key)
            uniq.append((t, c, act))
            if len(parents_seen) == 3:
                break
    return uniq


def _select2(L2, used_rows, Y_sub, upper: int, time_limit: float, workers: int = 8, hint=None, w2: int = 1):
    """Choose layer-1 neurons and layer-2 candidates (outputs read layer 2 with weights in
    {-1,0,1}) so that layer1 + layer2 <= upper and every given case is reproduced."""
    from ortools.sat.python import cp_model

    o = Y_sub.shape[1]
    E = len(L2)
    l1_cols = sorted({c for t, _, _ in L2 for c in t})
    m = cp_model.CpModel()
    s1 = {c: m.NewBoolVar("") for c in l1_cols}
    s2 = [m.NewBoolVar("") for _ in range(E)]
    for e, (terms, _, _) in enumerate(L2):
        for c in terms:
            m.AddImplication(s2[e], s1[c])
    V = [[m.NewIntVar(-w2, w2, "") for _ in range(E)] for _ in range(o)]
    bo = int(np.abs(Y_sub).max(initial=0)) + w2 * upper + 1
    b2 = [m.NewIntVar(-bo, bo, "") for _ in range(o)]
    for r in range(o):
        for e in range(E):
            m.Add(V[r][e] == 0).OnlyEnforceIf(s2[e].Not())
    m.Add(sum(s1.values()) + sum(s2) <= upper)
    if hint is not None:  # start from a known network (e.g. the AI's design)
        h1, h2, hW, hb = hint
        for c, v in s1.items():
            m.AddHint(v, c in h1)
        for e in range(E):
            m.AddHint(s2[e], e in h2)
            for r in range(o):
                w = hW[r][h2.index(e)] if e in h2 else 0
                if abs(w) <= w2:
                    m.AddHint(V[r][e], int(w))
        for r in range(o):
            m.AddHint(b2[r], int(hb[r]))
    for k in used_rows:
        on = [e for e in range(E) if L2[e][2][k]]
        for r in range(o):
            m.Add(sum(int(L2[e][2][k]) * V[r][e] for e in on) + b2[r] == int(Y_sub[k, r]))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = workers
    st = solver.Solve(m)
    if st == cp_model.INFEASIBLE:
        return "impossible", None
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "timeout", None
    c1 = [c for c in l1_cols if solver.Value(s1[c])]
    c2 = [e for e in range(E) if solver.Value(s2[e])]
    W3 = np.array([[solver.Value(V[r][e]) for e in c2] for r in range(o)],
                  dtype=np.int64).reshape(o, len(c2))
    return "feasible", (c1, c2, W3, np.array([solver.Value(v) for v in b2], dtype=np.int64))


def _hint_from(nets, X, W, b, A, L2):
    """Express a 2-hidden-layer seed network in pool terms (matching by activation)."""
    pool1 = {A[:, c].tobytes(): c for c in range(A.shape[1])}
    for net in nets:
        if len(net.hidden_sizes()) != 2:
            continue
        L1, L2n, L3 = net.layers
        H1 = np.maximum(X @ L1.W.T + L1.b, 0)
        H2 = np.maximum(H1 @ L2n.W.T + L2n.b, 0)
        h1 = [pool1.get(H1[:, j].tobytes()) for j in range(H1.shape[1])]
        if None in h1:
            continue
        hs = set(h1)
        h2 = []
        for j in range(H2.shape[1]):
            key = H2[:, j].tobytes()
            fits = [i for i, e in enumerate(L2) if e[2].tobytes() == key and set(e[0]) <= hs]
            h2.append(fits[0] if fits else None)
        if None in h1 or None in h2:
            continue
        return set(h1), h2, L3.W.tolist(), L3.b.tolist()
    return None


def pool_search2(prog: Program, cs: CaseSet, seed_nets: list, beat: int, time_limit: float = 120.0,
                 bits_keep: int = 24, inhib_keep: int = 12, seed: int = 0, log=print, call_limit: float = 30.0,
                 w2: int = 1):
    """Two-hidden-layer version of the pool search: layer 1 from the seeds' first layers
    (plus pass-through neurons for bit inputs), layer 2 = AND/NOT/relay of 0/1 signals and
    "is zero" tests of integer layer-1 neurons (inhibitors).
    Finds a network with fewer than `beat` hidden neurons in total, or returns None."""
    rng = random.Random(seed)
    in_labels, out_labels = input_labels(prog), output_labels(prog)
    seeds = [nw for net in seed_nets for nw in _first_layer_neurons(net)]
    d = cs.X.shape[1]
    for i in range(d):  # pass-through for 0/1 inputs
        col = cs.X[:, i]
        if col.min() >= 0 and col.max() <= 1:
            w = np.zeros(d, dtype=np.int64)
            w[i] = 1
            seeds.append((w, 0))
    W, b, A = neuron_pool(seeds, cs.X, pairs=False)
    must = _seed_signals(seed_nets, cs.X)
    bits = _bits(W, b, A, cs.Y, bits_keep, must=must)
    seed_acts = [np.maximum(cs.X @ net.layers[0].W.T + net.layers[0].b, 0)[:, j].tobytes()
                 for net in seed_nets if net.layers[0].relu for j in range(net.layers[0].W.shape[0])]
    inhib = _inhibitors(A, cs.Y, inhib_keep, must=seed_acts)
    L2 = _layer2_candidates(bits, inhib)
    log(f"  pool: {A.shape[1]} layer-1 neurons, {len(bits)} 0/1 signals, {len(inhib)} inhibitors, "
        f"{len(L2)} layer-2 candidates")
    hint = _hint_from(seed_nets, cs.X, W, b, A, L2)
    if hint is not None:
        log(f"  hint: a seed network maps onto the pool ({len(hint[0])} + {len(hint[1])} neurons)")

    N = len(cs.X)
    used, seen = [], set()
    for k in range(N):
        key = cs.Y[k].tobytes()
        if key not in seen:
            seen.add(key)
            used.append(k)
    used = sorted(set(used) | set(rng.sample(range(N), min(N, 16))))

    best, upper, t0, status = None, beat - 1, time.time(), "timeout"
    while upper >= 2:
        left = time_limit - (time.time() - t0)
        if left <= 0.5:
            status = "timeout"
            break
        status, sol = _select2(L2, used, cs.Y, upper, min(left, call_limit), hint=hint, w2=w2)
        if sol is None:
            break
        c1, c2, W3, b3 = sol
        idx = {c: i for i, c in enumerate(c1)}
        W2 = np.zeros((len(c2), len(c1)), dtype=np.int64)
        b2 = np.zeros(len(c2), dtype=np.int64)
        for row, e in enumerate(c2):
            terms, const, _ = L2[e]
            for c, w in terms.items():
                W2[row, idx[c]] += w
            b2[row] = const
        cand = Network(in_labels, out_labels, [Layer(W[c1], b[c1], True), Layer(W2, b2, True), Layer(W3, b3, False)])
        bad = np.flatnonzero(~_ok(cand, cs))
        if bad.size:
            used = sorted(set(used) | set(rng.sample(list(bad), min(len(bad), 16))))
            continue
        best = cand
        log(f"  found {len(c1)} + {len(c2)} = {cand.neuron_count()} neurons ({len(used)} cases used)")
        upper = cand.neuron_count() - 1
    why = {"impossible": f"no 2-layer network with <= {upper} neurons from this pool",
           "timeout": f"timeout while trying <= {upper}"}.get(status, status)
    log(f"  stop: {why}")
    return best
