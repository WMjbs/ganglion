"""Systems of wired ganglia: wiring checks, per-module proofs, rules vs networks tick by tick, and the C build."""
import os
import random
import shutil
import tempfile
import unittest

from ganglion import system as S
from ganglion.ast import GangError

ROOT = os.path.join(os.path.dirname(__file__), "..")
HEATER = os.path.join(ROOT, "examples", "heater", "heater.gns")
HOST_GCC = os.environ.get("GANGLION_GCC") or shutil.which("gcc") or r"D:/develop/HW/RP2040/Tools/mingw32/bin/gcc.exe"

A = """ganglion a
input  x : int[0..9]
output y : int[0..9]
output mode : {lo, hi}
rule x >= 5 -> y = x, mode = hi
else        -> y = x, mode = lo
"""
B = """ganglion b
input  v : int[0..20]
input  m : {hi, lo, mid}
state  n : int[0..3] = 0
output z : bool
rule m == hi && v >= 7 -> z = true, n = n + 1
else                   -> z = false
"""


def _write(d, files):
    for name, text in files.items():
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write(text)
    return os.path.join(d, "s.gns")


class TestWiring(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def sys_(self, body):
        return S.parse_system(_write(self.d, {"a.gn": A, "b.gn": B, "s.gns": "system s\nuse a\nuse b\n" + body}))

    GOOD = "input x : int[0..9]\nwire x -> a.x\nwire a.y -> b.v\nwire a.mode -> b.m\noutput z = b.z\n"

    def test_good(self):
        s = self.sys_(self.GOOD)
        self.assertEqual(s.order, ["a", "b"])

    def test_enum_by_name_and_order_independent(self):
        s = self.sys_(self.GOOD)
        nets = S.compile_modules(s)
        st_r, st_n = S.initial_states(s), S.initial_states(s)
        for x in [7, 7, 2, 9, 9, 9, 5, 0]:
            r, st_r, _ = S.tick(s, S.rules_engine(s), {"x": x}, st_r)
            n, st_n, _ = S.tick(s, S.net_engine(s, nets), {"x": x}, st_n)
            self.assertEqual((r, st_r), (n, st_n))

    def test_errors(self):
        cases = {
            "type mismatch": "input x : int[0..30]\nwire x -> a.x\nwire a.y -> b.v\nwire a.mode -> b.m\noutput z = b.z\n",
            "not wired": "input x : int[0..9]\nwire x -> a.x\nwire a.y -> b.v\noutput z = b.z\n",
            "already wired": self.GOOD + "wire x -> b.v\n",
            "has no input": "input x : int[0..9]\nwire x -> a.q\noutput z = b.z\n",
            "not a system input": "wire w -> a.x\noutput z = b.z\n",
            "no outputs": "input x : int[0..9]\nwire x -> a.x\nwire a.y -> b.v\nwire a.mode -> b.m\n",
        }
        for msg, body in cases.items():
            with self.assertRaises(GangError, msg=msg) as cm:
                self.sys_(body)
            self.assertIn(msg, str(cm.exception))

    def test_bool_does_not_fit_int(self):
        with self.assertRaises(GangError):
            self.sys_("input x : bool\nwire x -> a.x\nwire a.y -> b.v\nwire a.mode -> b.m\noutput z = b.z\n")

    def test_cycle(self):
        c = "ganglion c\ninput p : bool\noutput q : bool\nrule p -> q = true\nelse -> q = false\n"
        path = _write(self.d, {"c.gn": c, "s.gns": "system s\nuse c1 = c.gn\nuse c2 = c.gn\n"
                               "wire c1.q -> c2.p\nwire c2.q -> c1.p\noutput o = c1.q\n"})
        with self.assertRaises(GangError) as cm:
            S.parse_system(path)
        self.assertIn("cycle", str(cm.exception))


class TestHeater(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = S.parse_system(HEATER)
        cls.nets = S.compile_modules(cls.s)

    def test_proved(self):
        proofs = S.prove(self.s, self.nets)
        self.assertTrue(all(p.ok for p in proofs), [p.detail for p in proofs])
        self.assertLess(sum(p.space for p in proofs), S.joint_space(self.s))

    def test_random_ticks_agree(self):
        rng = random.Random(1)
        s = self.s
        st_r, st_n = S.initial_states(s), S.initial_states(s)
        for _ in range(3000):
            ext = {"adc": rng.choice([0, 1, 254, 255, rng.randint(0, 255)]), "setpoint": rng.randint(15, 30),
                   "reset": rng.random() < 0.1}
            r, st_r, _ = S.tick(s, S.rules_engine(s), ext, st_r)
            n, st_n, _ = S.tick(s, S.net_engine(s, self.nets), ext, st_n)
            self.assertEqual((r, st_r), (n, st_n), ext)

    def test_bad_system_input_rejected(self):
        with self.assertRaises(ValueError):
            S.tick(self.s, S.rules_engine(self.s), {"adc": 300, "setpoint": 20, "reset": False},
                   S.initial_states(self.s))

    @unittest.skipUnless(os.path.exists(HOST_GCC) or shutil.which(HOST_GCC), "no host gcc")
    def test_c_matches_rules(self):
        rng = random.Random(2)
        s = self.s
        ticks = [{"adc": rng.choice([0, 255, rng.randint(0, 255)]), "setpoint": rng.randint(15, 30),
                  "reset": rng.random() < 0.2} for _ in range(500)]
        st, want = S.initial_states(s), []
        for e in ticks:
            o, st, _ = S.tick(s, S.rules_engine(s), e, st)
            want.append(S.encode_system_outputs(s, o))
        for hybrid in (False, True):
            net_rows, rule_rows = S.run_c(s, self.nets, ticks, gcc=HOST_GCC, hybrid=hybrid)
            self.assertEqual(net_rows, want)
            self.assertEqual(rule_rows, want)


if __name__ == "__main__":
    unittest.main()
