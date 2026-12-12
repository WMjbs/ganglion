"""Scaling with the number of rules: synthetic control tables (thresholds on sensors, flags, a mode), first match
wins.  For N rules, on an emulated Cortex-M0+: the bit network (bitnet.py), the ReLU network (cexport hybrid,
up to RELU_MAX rules) and the if/else C.  Vectors: random points plus the points that reach the latest rules
(so the if/else worst case is really exercised)."""
import json, os, random, sys, time
G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path.insert(0, G)
from ganglion.parser import parse

SENSORS, FLAGS = 6, 6
MODES = ["off", "auto", "manual", "service", "eco"]
ACTIONS = ["idle", "heat", "cool", "fan", "vent", "alarm", "purge", "hold"]
RELU_MAX = 8


def make(n, seed=0):
    rng = random.Random(seed * 1000 + n)
    lines = [f"ganglion table{n}"]
    lines += [f"input s{i} : int[0..1000]" for i in range(SENSORS)]
    lines += [f"input f{i} : bool" for i in range(FLAGS)]
    lines.append(f"input mode : {{{', '.join(MODES)}}}")
    lines.append(f"output action : {{{', '.join(ACTIONS)}}}")
    lines.append("output level : int[0..100] = 0")
    for _ in range(n):
        conds = []
        for _ in range(rng.randint(1, 3)):
            k = rng.random()
            if k < 0.5:
                conds.append(f"s{rng.randrange(SENSORS)} {rng.choice(['>', '<'])} {rng.randrange(1, 100) * 10}")
            elif k < 0.8:
                conds.append(f"{rng.choice(['', '!'])}f{rng.randrange(FLAGS)}")
            else:
                conds.append(f"mode == {rng.choice(MODES)}")
        lines.append(f"rule {' && '.join(conds)} -> action = {rng.choice(ACTIONS)}, level = {rng.randrange(0, 101)}")
    lines.append("else -> action = idle, level = 0")
    return "\n".join(lines) + "\n"


def deep_vectors(p, n_random=300, n_deep=100, seed=1):
    """Random points, plus the points (out of many) whose firing rule comes latest."""
    from ganglion.cbench import vectors
    from ganglion.codec import encode, encode_outputs
    from ganglion.infer import _sample
    from ganglion.interp import eval_cond, step
    X, Y = vectors(p, n=n_random)
    pts = _sample(p, 20000, seed)

    def fired(pt):
        for i, r in enumerate(p.rules):
            if r.cond is None or eval_cond(r.cond, pt):
                return i
        return len(p.rules)
    pts.sort(key=fired, reverse=True)
    for pt in pts[:n_deep]:
        inp = {v.name: pt[v.name] for v in p.inputs}
        o, s = step(p, inp, {})
        X.append([int(a) for a in encode(p, inp, {})])
        Y.append([int(a) for a in encode_outputs(p, o, s)])
    return X, Y


if __name__ == "__main__":
    from ganglion import bitnet, cexport, mcubench
    sizes = [int(a) for a in sys.argv[1:]] or [4, 8, 16, 32, 64, 128]
    for n in sizes:
        p = parse(make(n))
        vecs = deep_vectors(p)
        row = dict(rules=n)
        t = time.time()
        parts = bitnet.prepare(p)
        row["bit_prove_s"] = round(time.time() - t, 1)
        row["cubes"] = len(parts[2].cubes)
        r = mcubench.run(p, source=bitnet.module_c(p, parts=parts), vecs=vecs)
        row["bit"] = {k: r["net"][k] for k in ("bad", "mean", "max", "bytes")}
        row["ifelse"] = {k: r["rules"][k] for k in ("bad", "mean", "max", "bytes")}
        if n <= RELU_MAX:
            t = time.time()
            h = cexport.hybrid(p)
            row["relu_prove_s"] = round(time.time() - t, 1)
            r = mcubench.run(p, hybrid_parts=h, vecs=vecs)
            row["relu"] = {k: r["net"][k] for k in ("bad", "mean", "max", "bytes")}
        print(json.dumps(row), flush=True)
