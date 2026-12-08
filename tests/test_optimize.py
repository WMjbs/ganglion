import os
import random
import unittest

from ganglion.compiler import CompileError

from ganglion.compiler import compile_program
from ganglion.network import Network
from ganglion.optimize import compile_best, compile_optimized
from ganglion.parser import parse, parse_file
from ganglion.symbolic import symbolic_verify
from ganglion.verify import verify

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def random_program(rng):
    ints = [(f"x{i}", rng.randint(-3, 2), rng.randint(3, 12)) for i in range(rng.randint(1, 3))]
    bools = [f"b{i}" for i in range(rng.randint(0, 2))]
    enum = rng.random() < 0.4
    st = rng.choice(["bool", "enum", None])
    lines = ["ganglion fz"]
    for n, lo, hi in ints: lines.append(f"input {n} : int[{lo}..{hi}]")
    for b in bools: lines.append(f"input {b} : bool")
    if enum: lines.append("input e : {p, q, r}")
    if st == "bool": lines.append("state s : bool = false")
    if st == "enum": lines.append("state m : {u, v, w} = u")
    out_kind = rng.choice(["enum", "bool", "int"])
    if out_kind == "enum": lines.append("output o : {A, B, C}")
    elif out_kind == "bool": lines.append("output o : bool")
    else: lines.append("output o : int[-2..5] = 0")
    def atom():
        k = rng.random()
        if k < 0.55:
            n, lo, hi = rng.choice(ints)
            return f"{n} {rng.choice(['<','<=','>','>=','==','!='])} {rng.randint(lo, hi)}"
        cands = list(bools) + (["e"] if enum else []) + (["s"] if st == "bool" else []) + (["m"] if st == "enum" else [])
        if not cands:
            n, lo, hi = rng.choice(ints); return f"{n} >= {rng.randint(lo, hi)}"
        c = rng.choice(cands)
        if c == "e": return f"e {rng.choice(['==','!='])} {rng.choice('pqr')}"
        if c == "m": return f"m {rng.choice(['==','!='])} {rng.choice('uvw')}"
        return c if rng.random() < 0.6 else f"!{c}"
    def cond(d=0):
        r = rng.random()
        if d < 2 and r < 0.25: return f"({cond(d+1)} && {cond(d+1)})"
        if d < 2 and r < 0.4: return f"({cond(d+1)} || {cond(d+1)})"
        if d < 2 and r < 0.45: return f"!({cond(d+1)})"
        return atom()
    def assigns():
        a = []
        if rng.random() < 0.85:
            v = rng.choice(["A","B","C"]) if out_kind == "enum" else (rng.choice(["true","false"]) if out_kind == "bool" else str(rng.randint(-2, 5)))
            a.append(f"o = {v}")
        if st == "bool" and rng.random() < 0.6: a.append(f"s = {rng.choice(['true','false'])}")
        if st == "enum" and rng.random() < 0.6: a.append(f"m = {rng.choice('uvw')}")
        return ", ".join(a) or ("o = " + ("A" if out_kind=="enum" else "true" if out_kind=="bool" else "1"))
    for _ in range(rng.randint(2, 6)):
        lines.append(f"rule {cond()} -> {assigns()}")
    if rng.random() < 0.6: lines.append(f"else -> {assigns()}")
    return "\n".join(lines)


class TestOptimizingCompiler(unittest.TestCase):
    def test_deterministic_across_hash_seeds(self):
        # set iteration order follows PYTHONHASHSEED; the compiler must not depend on it
        import json
        import subprocess
        import sys
        root = os.path.join(os.path.dirname(__file__), "..")
        code = ("import json,sys; from ganglion.parser import parse_file; "
                "from ganglion.optimize import compile_optimized; "
                "print(json.dumps(compile_optimized(parse_file(sys.argv[1])).to_dict()))")
        for name in ("benchmarks/problems/conveyor_interlock/conveyor_interlock.gn",
                     "benchmarks/problems/badge_airlock/badge_airlock.gn", "examples/ev_charger.gn"):
            outs = set()
            for seed in ("0", "1", "2"):
                env = dict(os.environ, PYTHONHASHSEED=seed)
                r = subprocess.run([sys.executable, "-c", code, os.path.join(root, name)], cwd=root, env=env,
                                   capture_output=True, text=True, check=True)
                outs.add(r.stdout)
            with self.subTest(name=name):
                self.assertEqual(len(outs), 1)

    def test_benchmark_problems_exact(self):
        # every parsable benchmark problem compiles to a proven-exact network
        import glob
        from ganglion.symbolic import _space
        root = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "problems")
        for f in sorted(glob.glob(os.path.join(root, "*", "*.gn"))):
            try:
                p = parse_file(f)
            except Exception:
                continue  # sketches of features the language does not have yet
            with self.subTest(f=os.path.basename(f)):
                try:
                    net = compile_best(p)
                except CompileError as e:  # recorded as too large (C) in RESULTS.md
                    self.assertRegex(str(e), "more than|wider than")
                    continue
                if _space(p) <= 10 ** 6:
                    rep = verify(p, net)
                    self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
                else:
                    self.assertEqual(symbolic_verify(p, net).status, "proved")

    def test_examples_match_hand_designs(self):
        # the optimizing rules reproduce the size of Claude's hand-designed networks
        expect = {"grade": 8, "traffic_light": 5, "thermostat": 4, "enemy_ai": 6, "irrigation": 11}
        for name, n in expect.items():
            with self.subTest(name=name):
                p = parse_file(os.path.join(EXAMPLES, f"{name}.gn"))
                net = compile_optimized(p)
                rep = verify(p, net)
                self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
                self.assertLessEqual(net.neuron_count(), n)
                ai = Network.load(os.path.join(EXAMPLES, "ai_nets", f"{name}.json"))
                self.assertLessEqual(net.neuron_count(), ai.neuron_count())

    def test_large_example_proved_symbolically(self):
        p = parse_file(os.path.join(EXAMPLES, "irrigation_fine.gn"))
        net = compile_optimized(p)
        self.assertLessEqual(net.neuron_count(), 12)
        self.assertEqual(symbolic_verify(p, net).status, "proved")

    def test_global_selection_is_exact(self):
        # the cell-based global cube selection must also give exact networks
        rng = random.Random(3)
        done = 0
        while done < 8:
            try:
                p = parse(random_program(rng))
            except Exception:
                continue
            done += 1
            net = compile_optimized(p, global_time=2)
            rep = verify(p, net)
            self.assertTrue(rep.ok and rep.exhaustive, rep.summary())

    def test_random_programs(self):
        # every rewriting rule must keep the network exact: fuzz with random rule programs
        rng = random.Random(42)
        done = 0
        while done < 60:
            try:
                p = parse(random_program(rng))
            except Exception:
                continue
            done += 1
            net = compile_best(p)
            rep = verify(p, net)
            self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
            self.assertLessEqual(net.neuron_count(), compile_program(p).neuron_count())


if __name__ == "__main__":
    unittest.main()
