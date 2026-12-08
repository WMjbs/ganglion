import itertools
import os
import unittest

import numpy as np

from ganglion import GangError, compile_program, initial_state, parse, parse_file, step, verify
from ganglion.compiler import Builder
from ganglion.network import Network

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def example(name):
    return parse_file(os.path.join(EXAMPLES, name))


class TestParser(unittest.TestCase):
    def test_parses_examples(self):
        for f in os.listdir(EXAMPLES):
            if f.endswith(".gn"):
                with self.subTest(f=f):
                    example(f)

    def test_errors_have_line_numbers(self):
        bad = [
            ("ganglion t\ninput x : bool\noutput y : bool\nrule z -> y = true", "unknown name z"),
            ("ganglion t\ninput x : int[0..9]\noutput y : bool\nrule x -> y = true", "not bool"),
            ("ganglion t\ninput x : bool\noutput y : bool\nrule x -> x = true", "cannot assign to input"),
            ("ganglion t\ninput x : bool\noutput y : {a, b}\nrule x -> y = c", "not a value"),
            ("ganglion t\ninput x : {a, b}\noutput y : bool\nrule x < a -> y = true", "only == and !="),
            ("ganglion t\ninput x : bool\noutput y : bool\nelse -> y = true\nrule x -> y = false", "else"),
        ]
        for src, msg in bad:
            with self.subTest(msg=msg):
                with self.assertRaises(GangError) as cm:
                    parse(src)
                self.assertIn(msg, str(cm.exception))
                self.assertIsNotNone(cm.exception.line)


class TestInterpreter(unittest.TestCase):
    def test_grade(self):
        p = example("grade.gn")
        self.assertEqual(step(p, {"score": 95, "absent": False}, {})[0], {"grade": "A"})
        self.assertEqual(step(p, {"score": 95, "absent": True}, {})[0], {"grade": "F"})
        self.assertEqual(step(p, {"score": 60, "absent": False}, {})[0], {"grade": "D"})
        self.assertEqual(step(p, {"score": 59, "absent": False}, {})[0], {"grade": "F"})

    def test_unset_state_is_kept(self):
        p = example("thermostat.gn")
        out, nxt = step(p, {"temp": 19, "power": True}, {"mode": "heat"})
        self.assertEqual((out, nxt), ({"action": "heat_on"}, {"mode": "heat"}))

    def test_traffic_light_cycle(self):
        p = example("traffic_light.gn")
        s = initial_state(p)
        seen = []
        for _ in range(3):
            _, s = step(p, {"tick": True, "pedestrian": False, "emergency": False}, s)
            seen.append(s["light"])
        self.assertEqual(seen, ["green", "yellow", "red"])


class TestPrimitives(unittest.TestCase):
    def test_ge_exact_on_range(self):
        for lo, hi in [(0, 10), (-5, 5), (3, 3)]:
            for c in range(lo - 2, hi + 3):
                b = Builder(["x"], [(lo, hi)])
                net = b.finalize([b.GE(b.unit(0), c, lo, hi)], ["x"], ["ge"])
                for x in range(lo, hi + 1):
                    self.assertEqual(int(net.forward([x])[0]), int(x >= c), (lo, hi, c, x))

    def test_mulbit_mulclamp_and_negative_relay(self):
        # bit * v and bit * clamp(v, L, H), with v possibly negative and the bit made deeper
        # than v so that v's inputs must be relayed (ReLU(x - lo) + lo)
        for L, H in [(-2, 3), (0, 9), (-9, -1), (-20, 20)]:
            b = Builder(["x", "y", "g"], [(-4, 6), (0, 5), (0, 1)])
            x, y, g = b.unit(0), b.unit(1), b.unit(2)
            bit = b.AND([g, b.GE(y, 2, 0, 5)])  # level 2
            v = x * 2 - y + 1
            outs = [b.MULBIT(bit, v), b.MULCLAMP(bit, v, L, H), b.CLAMP(v, L, H), x]
            net = b.finalize(outs, ["x", "y", "g"], ["mul", "mulclamp", "clamp", "x"])
            for xv, yv, gv in itertools.product(range(-4, 7), range(0, 6), (0, 1)):
                bv = int(gv and yv >= 2)
                vv = 2 * xv - yv + 1
                cv = max(L, min(H, vv))
                self.assertEqual([int(t) for t in net.forward([xv, yv, gv])], [bv * vv, bv * cv, cv, xv],
                                 (L, H, xv, yv, gv))

    def test_and_or_truth_tables(self):
        for k in (2, 3):
            b = Builder([f"b{i}" for i in range(k)], [(0, 1)] * k)
            units = [b.unit(i) for i in range(k)]
            net = b.finalize([b.AND(units), b.OR(units)], [f"b{i}" for i in range(k)], ["and", "or"])
            for bits in itertools.product([0, 1], repeat=k):
                a, o = net.forward(list(bits))
                self.assertEqual((int(a), int(o)), (int(all(bits)), int(any(bits))))


class TestCompileAndVerify(unittest.TestCase):
    def test_examples_verify(self):
        for f in ("grade.gn", "traffic_light.gn", "thermostat.gn", "irrigation.gn"):
            with self.subTest(f=f):
                p = example(f)
                rep = verify(p, compile_program(p))
                self.assertTrue(rep.ok and rep.exhaustive, rep.summary())

    def test_negative_range_and_equality(self):
        p = parse("""
            ganglion t
            input x : int[-5..5]
            output y : int[-1..3] = -1
            rule x == 0 -> y = 0
            rule x != 3 && x <= -2 -> y = 1
            rule x > 3 || x < -4 -> y = 2
            rule x >= 3 -> y = 3
        """)
        rep = verify(p, compile_program(p))
        self.assertTrue(rep.ok and rep.exhaustive, rep.summary())

    def test_weights_are_integers_and_roundtrip(self):
        p = example("thermostat.gn")
        net = compile_program(p)
        again = Network.from_dict(net.to_dict())
        for a, b in zip(net.layers, again.layers):
            self.assertEqual(a.W.dtype, np.int64)
            np.testing.assert_array_equal(a.W, b.W)
            np.testing.assert_array_equal(a.b, b.b)

    def test_ai_designed_networks_verify_and_are_smaller(self):
        for name in ("grade", "traffic_light", "thermostat", "enemy_ai", "irrigation"):
            with self.subTest(name=name):
                p = example(f"{name}.gn")
                ai = Network.load(os.path.join(EXAMPLES, "ai_nets", f"{name}.json"))
                rep = verify(p, ai)
                self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
                self.assertLess(ai.neuron_count(), compile_program(p).neuron_count())

    def test_solver_found_networks_verify(self):
        d = os.path.join(EXAMPLES, "min_nets")
        for f in os.listdir(d):
            with self.subTest(f=f):
                p = example(f.replace(".json", ".gn"))
                rep = verify(p, Network.load(os.path.join(d, f)))
                self.assertTrue(rep.ok and rep.exhaustive, rep.summary())

    def test_verifier_catches_a_broken_network(self):
        p = example("grade.gn")
        net = compile_program(p)
        net.layers[0].b[0] += 1  # nudge one threshold by one point
        rep = verify(p, net)
        self.assertFalse(rep.ok)
        self.assertGreater(len(rep.examples), 0)

    def test_sampling_is_marked_as_not_exhaustive(self):
        p = parse("""
            ganglion big
            input a : int[0..9999]
            input b : int[0..9999]
            output y : bool
            rule a > 5000 && b < 10 -> y = true
        """)
        rep = verify(p, compile_program(p), limit=1000, samples=2000)
        self.assertTrue(rep.ok)
        self.assertFalse(rep.exhaustive)
        self.assertIn("TESTED ONLY", rep.summary())


if __name__ == "__main__":
    unittest.main()
