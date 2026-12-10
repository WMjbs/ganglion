"""Systems of wired ganglia: wiring checks, per-module proofs, rules vs networks tick by tick, and the C build."""
import os
import random
import shutil
import sys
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


REFLEX = os.path.join(ROOT, "examples", "reflex", "reflex.gns")
SAFETY = ["trip_cuts_heat", "hot_cuts_heat", "fault_cuts_heat", "alarm_fan"]


class TestOpenModulesAndAsserts(unittest.TestCase):
    """A + B: rule modules (weights compiled or AI-written, proved equal to the rules) and open modules (AI-written
    weights, only clamped); asserts proved on abstractions that cut what they do not need."""

    def setUp(self):
        self.d = tempfile.mkdtemp()

    def _json(self, name, d):
        import json
        p = os.path.join(self.d, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f)
        return p

    def _proofs(self, s):
        return {a.name: S.prove_assert(s, a) for a in s.asserts}

    def test_reflex_good_brain(self):
        s = S.parse_system(REFLEX)
        nets = S.compile_modules(s)
        self.assertTrue(all(p.ok for p in S.prove(s, nets)))
        r = self._proofs(s)
        for name in SAFETY:
            self.assertTrue(r[name].ok, name)
            self.assertNotIn("brain", r[name].opened, name)  # holds for any brain weights
        self.assertTrue(r["no_overshoot"].ok)
        self.assertIn("brain", r["no_overshoot"].opened)

    def test_reflex_bad_brain(self):
        s = S.parse_system(REFLEX, nets={"brain": os.path.join(ROOT, "examples", "reflex", "brain_bad.json")})
        r = self._proofs(s)
        for name in SAFETY:
            self.assertTrue(r[name].ok, name)
        bad = r["no_overshoot"]
        self.assertFalse(bad.ok)
        v = bad.example["property values"]
        self.assertTrue(v["temp"] > v["setpoint"] + 1 and v["heat"] != 0)

    def test_random_brains_stay_inside_types_and_safe(self):
        rng = random.Random(3)
        for i in range(8):
            h = rng.randint(1, 5)
            brain = {"format": "ganglion-net/0.1", "inputs": ["temp", "setpoint"], "outputs": ["power"],
                     "layers": [{"W": [[rng.randint(-9, 9) for _ in range(2)] for _ in range(h)],
                                 "b": [rng.randint(-99, 99) for _ in range(h)], "relu": True},
                                {"W": [[rng.randint(-9, 9) for _ in range(h)]], "b": [rng.randint(-50, 50)],
                                 "relu": False}]}
            s = S.parse_system(REFLEX, nets={"brain": self._json(f"b{i}.json", brain)})
            nets = S.compile_modules(s)
            self.assertTrue(all(p.ok for p in S.prove(s, nets)))  # the clamp keeps power in 0..10
            for a in s.asserts:
                if a.name in SAFETY:
                    self.assertTrue(S.prove_assert(s, a).ok, (i, a.name))
            st = S.initial_states(s)
            for _ in range(200):  # and the trace never breaks the safety asserts
                ext = {"adc": rng.randint(0, 255), "setpoint": rng.randint(15, 30), "reset": rng.random() < .1}
                o, st, _ = S.tick(s, S.net_engine(s, nets), ext, st)
                self.assertFalse((o["alarm"] or o["fault"] or o["temp"] >= 45) and o["heat"])

    def test_wrong_ai_weights_for_rule_module_are_caught(self):
        import json
        with open(os.path.join(ROOT, "examples", "reflex", "gate.json"), encoding="utf-8") as f:
            g = json.load(f)
        g["layers"][0]["W"][0] = [1, 0]  # forgot that trip cuts the heat
        s = S.parse_system(REFLEX, nets={"gate": self._json("gate_bad.json", g)})
        proofs = {p.module: p for p in S.prove(s, S.compile_modules(s))}
        self.assertFalse(proofs["gate"].ok)
        self.assertTrue(proofs["sensor"].ok and proofs["safety"].ok)

    def test_clamp_bool_and_int(self):
        from ganglion.network import Network
        from ganglion.parser import parse
        prog = parse("ganglion o\ninput x : int[-5..5]\noutput b : bool\noutput n : int[-2..3]\n")
        raw = Network.from_dict({"format": "ganglion-net/0.1", "inputs": ["x"], "outputs": ["b", "n"],
                                 "layers": [{"W": [[7], [-3]], "b": [1, 2], "relu": False}]})
        g = S.guard(prog, raw)
        for x in range(-5, 6):
            b, n = (int(v) for v in g.forward([x]))
            self.assertEqual(b, min(max(7 * x + 1, 0), 1))
            self.assertEqual(n, min(max(-3 * x + 2, -2), 3))

    def test_assert_errors(self):
        body = ("system s\nuse a\nuse b\ninput x : int[0..9]\nwire x -> a.x\nwire a.y -> b.v\nwire a.mode -> b.m\n"
                "output z = b.z\n")
        for bad in ("assert q: nothere", "assert q: z == 3"):
            with self.assertRaises(GangError):
                S.parse_system(_write(self.d, {"a.gn": A, "b.gn": B, "s.gns": body + bad + "\n"}))
        open_no_net = "ganglion o\ninput p : bool\noutput q : bool\n"
        with self.assertRaises(GangError) as cm:
            S.parse_system(_write(self.d, {"o.gn": open_no_net, "s.gns": "system s\nuse o\ninput p : bool\n"
                                           "wire p -> o.p\noutput q = o.q\n"}))
        self.assertIn("weights must be given", str(cm.exception))

    @unittest.skipUnless(os.path.exists(HOST_GCC) or shutil.which(HOST_GCC), "no host gcc")
    def test_reflex_c(self):
        rng = random.Random(4)
        s = S.parse_system(REFLEX, nets={"brain": os.path.join(ROOT, "examples", "reflex", "brain_bad.json")})
        nets = S.compile_modules(s)
        ticks = [{"adc": rng.randint(0, 255), "setpoint": rng.randint(15, 30), "reset": rng.random() < .2}
                 for _ in range(400)]
        st, want = S.initial_states(s), []
        for e in ticks:
            o, st, _ = S.tick(s, S.rules_engine(s), e, st)
            want.append(S.encode_system_outputs(s, o))
        net_rows, rule_rows = S.run_c(s, nets, ticks, gcc=HOST_GCC)
        self.assertEqual(net_rows, want)
        self.assertEqual(rule_rows, want)


class TestTableBuild(unittest.TestCase):
    """One C build, logic loaded as weight tables at run time: swap the brain without rebuilding."""

    @classmethod
    def setUpClass(cls):
        from ganglion.network import Network
        from ganglion.table import to_table
        cls.to_table, cls.Network = staticmethod(to_table), Network
        cls.tmp = tempfile.mkdtemp()
        cls.s = S.parse_system(REFLEX)
        cls.nets = S.compile_modules(cls.s)
        cls.exe = S.build_c(cls.s, cls.nets, gcc=HOST_GCC, table=True, workdir=cls.tmp)
        cls.paths = {}
        for m, b in S.module_tables(cls.s, cls.nets).items():
            cls.paths[m] = cls._put(f"{m}.gnt", b)
        rng = random.Random(5)
        cls.ticks = [{"adc": rng.randint(0, 255), "setpoint": rng.randint(15, 30), "reset": rng.random() < .1}
                     for _ in range(300)]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def _put(cls, name, data):
        p = os.path.join(cls.tmp, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def _want(self, s):
        st, want = S.initial_states(s), []
        for e in self.ticks:
            o, st, _ = S.tick(s, S.rules_engine(s), e, st)
            want.append(S.encode_system_outputs(s, o))
        return want

    def test_tables_equal_rules(self):
        net_rows, rule_rows = S.run_exe(self.s, self.exe, self.ticks, self.paths)
        want = self._want(self.s)
        self.assertEqual(net_rows, want)
        self.assertEqual(rule_rows, want)

    def test_swap_brain_without_rebuild(self):
        for name in ("brain_bad.json", "brain_codex.json"):
            src = os.path.join(ROOT, "examples", "reflex", name)
            p = self._put(name + ".gnt", self.to_table(self.Network.load(src)))
            net_rows, _ = S.run_exe(self.s, self.exe, self.ticks, {**self.paths, "brain": p})
            # the same as a system built with that brain baked in
            self.assertEqual(net_rows, self._want(S.parse_system(REFLEX, nets={"brain": src})), name)

    def test_any_brain_table_keeps_safety(self):
        """Random tables - huge weights, overflowing sums, any shape - cannot break the asserts proved for ANY
        weights: the clamp is in the fixed C code, not in the table."""
        rng = random.Random(6)
        for i in range(25):
            big = rng.choice([9, 10 ** 6, 2 ** 40, 2 ** 62])
            widths = [2] + [rng.randint(1, 12) for _ in range(rng.randint(0, 3))] + [1]
            layers = [{"W": [[rng.randint(-big, big) for _ in range(a)] for _ in range(b)],
                       "b": [rng.randint(-big, big) for _ in range(b)], "relu": k < len(widths) - 2}
                      for k, (a, b) in enumerate(zip(widths, widths[1:]))]
            net = self.Network.from_dict({"format": "ganglion-net/0.1", "inputs": ["temp", "setpoint"],
                                          "outputs": ["power"], "layers": layers})
            p = self._put(f"rand{i}.gnt", self.to_table(net, elem=8))
            net_rows, _ = S.run_exe(self.s, self.exe, self.ticks, {**self.paths, "brain": p})
            for e, row in zip(self.ticks, net_rows):
                o = S.decode_system_outputs(self.s, row)  # every output inside its type
                env = {**e, **o}
                for a in self.s.asserts:
                    if a.name in SAFETY:
                        self.assertTrue(S.eval_cond(a.cond, env), (i, a.name, env))

    def test_wrong_tables_refused(self):
        with self.assertRaisesRegex(RuntimeError, "REFUSED brain -10"):  # a sensor table in the brain slot
            S.run_exe(self.s, self.exe, self.ticks[:3], {**self.paths, "brain": self.paths["sensor"]})
        with open(self.paths["gate"], "rb") as f:
            bad = bytearray(f.read())
        bad[30] ^= 1
        with self.assertRaisesRegex(RuntimeError, "REFUSED gate -6"):  # corrupt: CRC
            S.run_exe(self.s, self.exe, self.ticks[:3], {**self.paths, "gate": self._put("bad.gnt", bytes(bad))})
        with self.assertRaisesRegex(RuntimeError, "REFUSED nosuch -20"):
            S.run_exe(self.s, self.exe, self.ticks[:3], {"nosuch": self.paths["gate"]})


BMS = os.path.join(ROOT, "examples", "bms", "bms.gns")
BMS_SAFETY = {"no_overvoltage_charge", "no_cold_charge", "no_hot_charge", "warm_charge_limited", "fault_stops_charge",
              "uv_stops_discharge", "oc_stops_charge", "oc_stops_discharge", "near_full_limited"}


class TestBMS(unittest.TestCase):
    """The battery manager: 13 modules; the safety asserts need several modules opened together (the prover grows
    the opened set until the abstraction fits), the brain's own requirement needs the open module itself."""

    def test_modules_and_asserts(self):
        s = S.parse_system(BMS)
        nets = S.compile_modules(s)
        self.assertTrue(all(p.ok for p in S.prove(s, nets)))
        for a in s.asserts:
            r = S.prove_assert(s, a)
            self.assertTrue(r.ok, a.name)
            uses_brain = "charger" in r.opened
            self.assertEqual(uses_brain, a.name not in BMS_SAFETY, a.name)  # safety: for ANY charger weights

    def test_useless_brain_fails_only_its_own_requirement(self):
        tmp = tempfile.mkdtemp()
        try:
            from ganglion.network import Layer, Network
            import numpy as np
            idle = Network(["vmax", "temp"], ["req"], [Layer(np.zeros((1, 2), dtype=np.int64),
                                                             np.zeros(1, dtype=np.int64), False)])
            p = os.path.join(tmp, "idle.json")
            idle.save(p)
            s = S.parse_system(BMS, nets={"charger": p})
            failed = {a.name for a in s.asserts if not S.prove_assert(s, a).ok}
            self.assertEqual(failed, {"charges_when_empty"})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


ELEV = os.path.join(ROOT, "examples", "elevator")


class TestElevator(unittest.TestCase):
    """Written by Codex from problem.md (round 2: after the starvation counterexample); checked by hidden acceptance
    asserts and a closed-loop simulation that the author never saw.  The checks must also catch deliberately broken
    variants of round 1 (round1/mutants/)."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, ELEV)
        import acceptance_sim
        cls.sim = acceptance_sim

    def _variant(self, mutant):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        r1 = os.path.join(ELEV, "round1")
        for f in os.listdir(r1):
            if f.endswith((".gn", ".gns")):
                shutil.copy(os.path.join(r1, f), tmp)
        shutil.copy(os.path.join(r1, "mutants", mutant), os.path.join(tmp, mutant.split("_", 1)[1]))
        return tmp

    def test_acceptance_asserts(self):
        s = S.parse_system(os.path.join(ELEV, "acceptance.gns"))
        self.assertTrue(all(p.ok for p in S.prove(s, S.compile_modules(s))))
        self.assertEqual([a.name for a in s.asserts if not S.prove_assert(s, a).ok], [])

    def test_closed_loop(self):
        problems, mismatches = self.sim.run(os.path.join(ELEV, "elevator.gns"), ticks=1500, quiet=True)
        self.assertEqual((problems, mismatches), ([], 0))

    def test_mutants_are_caught(self):
        for mutant in sorted(os.listdir(os.path.join(ELEV, "round1", "mutants"))):
            problems, _ = self.sim.run(os.path.join(self._variant(mutant), "elevator.gns"), ticks=1500, quiet=True)
            self.assertTrue(problems, mutant)


if __name__ == "__main__":
    unittest.main()
