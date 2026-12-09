"""Cut-point proofs of a network's claims: each claim in its own small model.

symbolic.py proves claims inside one model that holds the whole network and the whole specification.  That
model grows with every layer, and CP-SAT's time on it swings wildly (2 s to 30 s for the same claim).
Here a claim about layer L is proved in a *local* model that contains only

  * the units of layer L-1, each a variable within its proven range,
  * what is already proved about them: exact forms (unit = linear form over specification atoms) and
    multi-unit facts (a - b = bit k of the quotient, ...),
  * the specification atoms those mention, with their definitions; a product or quotient that has already
    been proved equal to some unit is *cut*: it becomes a free variable within its range,
  * the units of layer L the claim reads, as ReLUs of layer L-1.

Every real input gives values that satisfy all of this, so the local model over-approximates the real
behaviour: if a violation is impossible there, it is impossible for every input.  Sound, and small.

Exact forms propagate on their own: a unit whose input is proved >= 0 equals that input, and if every
term of the input has an exact form (or is covered by a fact such as a - b = bit), so does the unit.
That is how relays of inputs and long division's carried remainders get linked to the specification
without any claim about them.
"""
from __future__ import annotations

import time

from .ast import BoolT, IntT, is_div, key_from_json, prod_split, term_range
from .codec import input_labels

Form = tuple  # (dict atom -> coef, const);  atom = ("in", label) | ("term", key) | ("bit", key, lo, k) | ("part", key, lo, k, x)


def _add(f: Form, g: Form, w: int = 1) -> Form:
    d = dict(f[0])
    for a, c in g[0].items():
        d[a] = d.get(a, 0) + w * c
        if d[a] == 0:
            del d[a]
    return d, f[1] + w * g[1]


class _Spec:
    """Specification atoms in one local CP-SAT model."""

    def __init__(self, prog, m, cut: set):
        self.prog, self.m, self.cut = prog, m, cut
        self.types = {v.name: v.type for v in prog.inputs + prog.states}
        self.cache = {}

    def inp(self, label: str):
        if label in self.cache:
            return self.cache[label]
        name = label.split("=")[0]
        t = self.types[name]
        if isinstance(t, IntT):
            self.cache[label] = self.m.NewIntVar(t.lo, t.hi, label)
        elif isinstance(t, BoolT):
            self.cache[label] = self.m.NewBoolVar(label)
        else:
            hot = {f"{name}={v}": self.m.NewBoolVar(f"{name}={v}") for v in t.values}
            self.m.AddExactlyOne(hot.values())
            self.cache.update(hot)
        return self.cache[label]

    def term(self, key):
        if isinstance(key, str):
            return self.inp(key)
        if ("term", key) in self.cache:
            return self.cache[("term", key)]
        lo, hi = term_range(key, self.types)
        v = self.m.NewIntVar(lo, hi, "")
        self.cache[("term", key)] = v
        if key in self.cut:
            return v  # proved equal to a unit already: only its range matters from here on
        if is_div(key):
            _, terms, const, d = key
            t = sum(c * self.term(n) for n, c in terms) + const
            self.m.Add(d * v <= t)
            self.m.Add(t <= d * v + d - 1)
        else:
            x, y = prod_split(key, self.types)  # x*y*z: y the narrowest factor, x the product of the others
            ty = self.types[y]
            n = len(self.bits(y, ty.lo))
            self.m.Add(v == ty.lo * self.term(x) + sum((1 << k) * self.part(y, ty.lo, k, x) for k in range(n)))
        return v

    def bits(self, key, lo):
        if ("bits", key, lo) not in self.cache:
            tlo, thi = term_range(key, self.types)
            if tlo < lo:
                raise ValueError("bits below the term's range")
            bs = [self.m.NewBoolVar("") for _ in range((thi - lo).bit_length())]
            v = self.term(key) - lo
            self.m.Add(sum((1 << k) * b for k, b in enumerate(bs)) == v)
            self.cache[("bits", key, lo)] = bs
        return self.cache[("bits", key, lo)]

    def width(self, key, lo) -> int:
        tlo, thi = term_range(key, self.types)
        if tlo < lo:
            raise ValueError("bits below the term's range")
        return (thi - lo).bit_length()

    def high(self, key, lo, k):
        """floor((term - lo) / 2^k), by its two defining inequalities"""
        if k == 0:
            return self.term(key) - lo
        if ("high", key, lo, k) not in self.cache:
            tlo, thi = term_range(key, self.types)
            h = self.m.NewIntVar(0, (thi - lo) >> k, "")
            v = self.term(key) - lo
            self.m.Add((1 << k) * h <= v)
            self.m.Add(v <= (1 << k) * h + (1 << k) - 1)
            self.cache[("high", key, lo, k)] = h
        return self.cache[("high", key, lo, k)]

    def bit(self, key, lo, k):
        """One bit, without the whole binary expansion: two floor divisions instead of n booleans and their
        sum.  (Not what made margin_v3's bit claims slow - that was the twin ReLUs, see build.twins - but
        smaller.)"""
        if ("bits", key, lo) in self.cache:
            return self.bits(key, lo)[k]
        if ("bit", key, lo, k) not in self.cache:
            b = self.m.NewBoolVar("")
            self.m.Add(b == self.high(key, lo, k) - 2 * self.high(key, lo, k + 1))
            self.cache[("bit", key, lo, k)] = b
        return self.cache[("bit", key, lo, k)]

    def part(self, key, lo, k, x):
        if ("part", key, lo, k, x) not in self.cache:
            b, (xlo, xhi) = self.bit(key, lo, k), term_range(x, self.types)
            z = self.m.NewIntVar(min(0, xlo), max(0, xhi), "")
            self.m.Add(z == self.term(x)).OnlyEnforceIf(b)
            self.m.Add(z == 0).OnlyEnforceIf(b.Not())
            self.cache[("part", key, lo, k, x)] = z
        return self.cache[("part", key, lo, k, x)]

    def atom(self, a):
        kind = a[0]
        if kind == "in":
            return self.inp(a[1])
        if kind == "term":
            return self.term(a[1])
        if kind == "bit":
            return self.bit(a[1], a[2], a[3]) if 0 <= a[3] < self.width(a[1], a[2]) else 0
        if kind == "part":
            if not 0 <= a[3] < self.width(a[1], a[2]):
                return 0
            return self.part(a[1], a[2], a[3], a[4])
        raise ValueError(a)

    def lin(self, f: Form):
        return sum(c * self.atom(a) for a, c in f[0].items()) + f[1]


def _claim_form(c) -> Form:
    """What a term/bit claim says its unit combination equals."""
    key = key_from_json(c["term"])
    if c["kind"] == "term":
        return {("term", key): 1}, 0
    lo, k = int(c["lo"]), int(c["k"])
    if "times" in c:
        return {("part", key, lo, k, key_from_json(c["times"])): 1}, 0
    return {("bit", key, lo, k): 1}, 0


def prove_claims(prog, net, time_limit: float = 150.0, workers: int = 8, log=None, trace: list | None = None) -> set:
    """Indices (into net.valid_claims()) of the claims proved by local models.

    trace, if a list, receives per layer what was proved (pre-activation bounds, exact forms, facts): for
    audits that check those against real inputs (tests/test_arith.py)."""
    from ortools.sat.python import cp_model

    from . import crosscheck  # every INFEASIBLE is asked again of Z3: CP-SAT 9.15 has been wrong on these

    t0 = time.time()
    claims = net.valid_claims()
    by_layer = {}
    for i, c in enumerate(claims):
        by_layer.setdefault(c.get("layer"), []).append(i)
    proved, cut = set(), set()

    # layer "-1": the network's input units
    labels = input_labels(prog)
    types = {v.name: v.type for v in prog.inputs + prog.states}
    bounds, exact, facts = [], [], []
    for lab in labels:
        t = types[lab.split("=")[0]]
        bounds.append((t.lo, t.hi) if isinstance(t, IntT) else (0, 1))
        exact.append(({("in", lab): 1}, 0))

    def express(coef: dict, const: int, exact_, facts_):
        """coef . units + const as a form over atoms, or None."""
        coef, form = dict(coef), ({}, const)
        for units, fc, ff in facts_:  # facts first: a - b = bit covers units with no exact form
            j0 = next(iter(units))
            if coef.get(j0, 0) % units[j0]:
                continue
            lam = coef.get(j0, 0) // units[j0]
            if lam and all(coef.get(j, 0) == lam * w for j, w in units.items()):
                for j in units:
                    del coef[j]
                form = _add(_add(form, ff, lam), ({}, -fc), lam)
        for j, w in coef.items():
            if exact_[j] is None:
                return None
            form = _add(form, exact_[j], w)
        return form

    # hist[k + 1] = (pre-activation bounds, exact forms, facts) of layer k;  k = -1: the input units
    hist = [([(lo, hi) for lo, hi in bounds], list(exact), [])]
    LIMIT = 1 << 62

    def build(li, rows, depth, viol, rb=None):
        """The local model for a claim on layer li, cut `depth` layers back; None if it cannot be built."""
        K = max(-1, li - depth)
        m = cp_model.CpModel()
        spec = _Spec(prog, m, cut)

        def post(lo, hi):
            return max(lo, 0), max(hi, 0)

        pre, ex, fa = hist[K + 1]
        dom = [(lo, hi) if K < 0 else post(lo, hi) for lo, hi in pre]
        if any(abs(x) > LIMIT for d in dom for x in d):
            return None
        u = [m.NewIntVar(lo, hi, f"L{K}u{j}") for j, (lo, hi) in enumerate(dom)]

        def facts_on(u, ex, fa):
            for j, f in enumerate(ex):
                if f is not None:
                    m.Add(u[j] == spec.lin(f))
            for units, fc, ff in fa:
                m.Add(sum(w * u[j] for j, w in units.items()) + fc == spec.lin(ff))

        ons, always = {}, set()  # unit variable index -> its on-literal;  units proved always on

        def relu(z, lo, hi, name=""):
            if lo >= 0:
                return z
            if hi <= 0:
                return 0
            on = m.NewBoolVar(name + "on")
            hv = m.NewIntVar(0, hi, name)
            m.Add(hv == z).OnlyEnforceIf(on)
            m.Add(z >= 1).OnlyEnforceIf(on)
            m.Add(hv == 0).OnlyEnforceIf(on.Not())
            m.Add(z <= 0).OnlyEnforceIf(on.Not())
            ons[hv.Index()] = on
            return hv

        def twins(L, rows, out):
            """Units with the same weights and biases d apart: 0 <= h_j - h_k <= d, and = d once h_k is on.
            True of any ReLU pair; CP-SAT would otherwise refute h_j - h_k = d one unit of bound at a time
            (the one-layer bit shape: 5e8 steps, 140 s on margin_v3).  Reading the pair's difference as one
            variable in the next layer was tried as well: twice as slow."""
            groups = {}
            for j in rows:
                groups.setdefault(L.W[j].tobytes(), []).append(j)
            for js in groups.values():
                js.sort(key=lambda j: -int(L.b[j]))
                for j, k in zip(js, js[1:]):
                    d = int(L.b[j]) - int(L.b[k])
                    hj, hk = out[j], out[k]
                    if isinstance(hj, int) or isinstance(hk, int):
                        continue
                    m.Add(hj - hk >= 0)
                    m.Add(hj - hk <= d)
                    if isinstance(hk, cp_model.IntVar) and hk.Index() in ons:
                        m.Add(hj - hk == d).OnlyEnforceIf(ons[hk.Index()])
                    elif not isinstance(hk, cp_model.IntVar) or hk.Index() in always:  # h_k = z_k: always on
                        m.Add(hj - hk == d)

        def z_of(L, j, u):
            return sum(int(w) * u[i] for i, w in enumerate(L.W[j]) if w) + int(L.b[j])

        if K >= 0:  # the window's first units are ReLU outputs too: same twin relations, on-literals made here
            for j, (lo, hi) in enumerate(pre):
                if lo < 0 < hi:
                    on = m.NewBoolVar("")
                    m.Add(u[j] >= 1).OnlyEnforceIf(on)
                    m.Add(u[j] == 0).OnlyEnforceIf(on.Not())
                    ons[u[j].Index()] = on
                elif lo >= 0:
                    always.add(u[j].Index())
            twins(net.layers[K], range(len(pre)), u)
        facts_on(u, ex, fa)
        for k in range(K + 1, li):  # whole layers in between, as ReLUs, with what is proved about them
            pre, ex, fa = hist[k + 1]
            if any(abs(x) > LIMIT for d in pre for x in d):
                return None
            u = [relu(z_of(net.layers[k], j, u), *pre[j], f"L{k}h{j}") for j in range(len(pre))]
            twins(net.layers[k], range(len(pre)), u)
            facts_on(u, ex, fa)
        prev = hist[li][0] if li > 0 else hist[0][0]
        prev_dom = [post(lo, hi) for lo, hi in prev] if li > 0 else prev
        L = net.layers[li]
        h = {}
        for j in rows:
            W = L.W[j]
            lo = int(L.b[j]) + sum(min(int(w) * prev_dom[i][0], int(w) * prev_dom[i][1]) for i, w in enumerate(W) if w)
            hi = int(L.b[j]) + sum(max(int(w) * prev_dom[i][0], int(w) * prev_dom[i][1]) for i, w in enumerate(W) if w)
            if rb is not None:  # this layer's bounds, already proved (range claims): keeps CP-SAT's propagation short
                lo, hi = max(lo, rb[j][0]), min(hi, rb[j][1])
            if abs(lo) > LIMIT or abs(hi) > LIMIT:
                return None
            h[j] = relu(z_of(L, j, u), lo, hi, f"L{li}h{j}")
        twins(L, list(h), h)
        if viol is not None:
            m.Add(viol(u, h, spec))
        return m

    sane_cache = {}

    def sane(li, rows, depth, rb) -> bool:
        """Does the window, without the violation, have a solution?  It must: every real input gives one.
        CP-SAT 9.15 has been caught calling such windows INFEASIBLE (textile, layer 29: a presolve rule
        on coefficients near 1e10), and an empty window would prove anything.  Not proved, then."""
        key = (li, tuple(sorted(rows)), depth)
        if key not in sane_cache:
            m = build(li, rows, depth, None, rb)
            s = cp_model.CpSolver()
            s.parameters.num_workers = workers
            s.parameters.max_time_in_seconds = max(5.0, time_limit / 10)
            st = s.Solve(m) if m is not None else cp_model.UNKNOWN
            sane_cache[key] = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
            if log and not sane_cache[key]:
                log(f"   window depth {depth} on layer {li}: has no solution even without the violation "
                    f"({s.StatusName(st) if m is not None else 'not built'}): not trusted")
        return sane_cache[key]

    def local(li, rows, viols, rb=None) -> bool:
        """Are all violations impossible?  Asked in the smallest window that answers: 1, 2, 4, ... layers back."""
        for viol in viols:
            depth, done = 1, False
            while not done:
                left = time_limit - (time.time() - t0)
                if left <= 1:
                    return False
                try:
                    m = build(li, rows, depth, viol, rb)
                except (TypeError, ValueError, OverflowError) as e:
                    if log:
                        log(f"   window depth {depth} on layer {li}: not built ({type(e).__name__}: {e})")
                    m = None
                if m is not None:
                    s = cp_model.CpSolver()
                    s.parameters.num_workers = workers
                    s.parameters.linearization_level = 2
                    s.parameters.max_time_in_seconds = min(left, max(5.0, time_limit / 10))
                    t1 = time.time()
                    st = s.Solve(m)
                    if log and time.time() - t1 > 1:
                        log(f"   window depth {depth} on layer {li}: {s.StatusName(st)} in {time.time() - t1:.1f}s")
                    if st == cp_model.INFEASIBLE and sane(li, rows, depth, rb) and \
                            crosscheck.confirm_infeasible(m, max(5.0, time_limit - (time.time() - t0))):
                        done = True
                        continue
                    if log and depth > li:
                        log(f"   window depth {depth} on layer {li}: {s.StatusName(st)} at the inputs")
                if depth > li:  # the window already reached the inputs
                    return False
                depth *= 2
        return True

    for li, layer in enumerate(net.layers):
        if not layer.relu:
            break
        n = layer.W.shape[0]
        nb, ne, nf = [], [None] * n, []
        for j in range(n):
            W, b = layer.W[j], int(layer.b[j])
            lo = b + sum(min(int(w) * bounds[i][0], int(w) * bounds[i][1]) for i, w in enumerate(W) if w)
            hi = b + sum(max(int(w) * bounds[i][0], int(w) * bounds[i][1]) for i, w in enumerate(W) if w)
            # range claims are about the unit's output; checked on its input z
            for ci in by_layer.get(li, []):
                c = claims[ci]
                if c.get("kind") != "range" or c.get("unit") != j:
                    continue
                try:
                    clo, chi = int(c["lo"]), int(c["hi"])
                except (KeyError, TypeError, ValueError):
                    continue
                nlo, nhi = max(lo, clo if clo > 0 else lo), min(hi, chi)
                if nlo > nhi:
                    continue

                def z_of(u, Wj=W, bj=b):
                    return sum(int(w) * u[i] for i, w in enumerate(Wj) if w) + bj

                viols = []
                if nhi < hi:
                    viols.append(lambda u, h, s, x=nhi: z_of(u) >= x + 1)
                if nlo > lo:
                    viols.append(lambda u, h, s, x=nlo: z_of(u) <= x - 1)
                if local(li, {}, viols):
                    proved.add(ci)
                    lo, hi = nlo, nhi
                    # an output range [0, hi] does not say the unit is always on; asked separately (z >= 0),
                    # so that its exact form can propagate (carried remainders, relays)
                    if lo < 0 <= hi and local(li, {}, [lambda u, h, s: z_of(u) <= -1]):
                        lo = 0
                if log:
                    log(f"local claim layer {li} range {j}: {'proved' if ci in proved else 'not proved'} at {time.time() - t0:.1f}s")
            nb.append((lo, hi))  # pre-activation, as proved
            if lo >= 0:
                ne[j] = express({i: int(w) for i, w in enumerate(W) if w}, b, exact, facts)
            elif hi <= 0:
                ne[j] = ({}, 0)
        # term / bit claims: unit combinations of this layer equal specification atoms
        for ci in by_layer.get(li, []):
            c = claims[ci]
            if c.get("kind") not in ("term", "bit"):
                continue
            try:
                coef = {int(j): int(w) for j, w in c["coef"] if int(w)}
                const = int(c["const"])
                form = _claim_form(c)
                if not coef or any(not 0 <= j < n for j in coef):
                    continue
            except (KeyError, TypeError, ValueError):
                continue

            def side(u, h, s, coef=coef, const=const):
                return sum(w * h[j] for j, w in coef.items()) + const

            ok = local(li, coef, [lambda u, h, s, f=form: side(u, h, s) - s.lin(f) >= 1,
                                  lambda u, h, s, f=form: s.lin(f) - side(u, h, s) >= 1], nb)
            if ok:
                proved.add(ci)
                if len(coef) == 1 and next(iter(coef.values())) == 1:
                    (j, _), = coef.items()
                    ne[j] = _add(form, ({}, -const))
                else:
                    nf.append((coef, const, form))
                if c["kind"] == "term":
                    cut.add(key_from_json(c["term"]))
            if log:
                log(f"local claim layer {li} {c['kind']} {c.get('term')}: {'proved' if ok else 'not proved'} "
                    f"at {time.time() - t0:.1f}s")
        if log:
            log(f"layer {li}: exact forms for units {[j for j in range(n) if ne[j] is not None]} of {n}, "
                f"{len(nf)} facts")
        hist.append((nb, ne, nf))
        if trace is not None:
            trace.append((nb, ne, nf))
        bounds, exact, facts = [(max(lo, 0), max(hi, 0)) for lo, hi in nb], ne, nf
    return proved
