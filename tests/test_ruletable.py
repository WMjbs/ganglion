import copy
import glob
import os
import random
import unittest

from ganglion import codec, interp
from ganglion import ruletable as R
from ganglion.ast import domain
from ganglion.parser import parse_file

ROOT = os.path.join(os.path.dirname(__file__), "..")
FILES = sorted(glob.glob(os.path.join(ROOT, "projects", "thermal_guard", "*.gn"))) + \
    [os.path.join(ROOT, "examples", f) for f in ("thermostat.gn", "parking.gn")]


class TestRuleTable(unittest.TestCase):
    def test_matches_interpreter(self):
        rng = random.Random(0)
        for f in FILES:
            p = parse_file(f)
            rp = R.compile_rules(p)
            with self.subTest(f=os.path.basename(f)):
                for _ in range(2000):
                    inp = {v.name: rng.choice(domain(v.type)) for v in p.inputs}
                    st = {v.name: rng.choice(domain(v.type)) for v in p.states}
                    out, nxt = interp.step(p, inp, st)
                    self.assertEqual(R.run(rp, codec.encode(p, inp, st)), codec.encode_outputs(p, out, nxt))

    def test_proved(self):
        for f in FILES:
            p = parse_file(f)
            self.assertEqual(R.prove(p, R.compile_rules(p), 60)["status"], "proved", f)

    def test_wrong_program_caught(self):
        p = parse_file(os.path.join(ROOT, "projects", "thermal_guard", "sense.gn"))
        rp = copy.deepcopy(R.compile_rules(p))
        i = next(i for i, c in enumerate(rp.code) if R.OPS[c[0]] == "CONST" and rp.consts[c[2]] == 290)
        rp.consts.append(289)
        rp.code[i] = (rp.code[i][0], rp.code[i][1], len(rp.consts) - 1, 0)
        res = R.prove(p, rp, 60)
        self.assertEqual(res["status"], "counterexample")
        self.assertEqual(res["case"]["reading"], "289")

    def test_exact_division(self):
        for d in (2, 3, 7, 25, 100):
            o, M, s = R._magic(d, -300, 300)
            for x in range(-300, 301):
                self.assertEqual(((x + o) * M >> s) - o // d, x // d)

    def test_straight_c_mentions_every_output(self):
        p = parse_file(FILES[0])
        rp = R.compile_rules(p)
        c = R.c_straight(rp, "f")
        for i in range(len(rp.out)):
            self.assertIn(f"y[{i}] =", c)


if __name__ == "__main__":
    unittest.main()
