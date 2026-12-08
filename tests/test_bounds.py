import os
import random
import unittest
from fractions import Fraction

from ganglion import parse, parse_file
from ganglion.bounds import depth_advice, exact_check, min_kinks, one_layer_lower_bound, output_rank

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


class TestKinks(unittest.TestCase):
    def test_small_cases(self):
        self.assertEqual(min_kinks([[0, 1, 2, 3, 4]]), 0)      # straight line
        self.assertEqual(min_kinks([[2, 1, 0, 1, 2]]), 1)      # one V
        self.assertEqual(min_kinks([[0, 0, 0, 1, 1, 1]]), 2)   # integer step needs two
        self.assertEqual(min_kinks([[0, 0, 0, 1, 3, 3, 3]]), 2)

    def test_never_exceeds_a_real_network(self):
        """The bound must hold for every 1-hidden-layer ReLU sum: never above its neuron count."""
        rng = random.Random(7)
        for _ in range(3000):
            L, n = rng.randint(3, 10), rng.randint(1, 4)
            ks = [(rng.choice([-3, -1, 1, 2]), Fraction(rng.randint(-4, 4 * L), 4)) for _ in range(n)]
            cs = [rng.choice([-2, -1, 1, 3]) for _ in range(n)]
            seq = [sum(c * max(Fraction(0), a * (x - t)) for (a, t), c in zip(ks, cs)) for x in range(L)]
            self.assertLessEqual(min_kinks([seq]), n, (ks, cs, seq))


class TestPlan(unittest.TestCase):
    def test_example_bounds(self):
        expect = {"grade.gn": 8, "thermostat.gn": 4, "traffic_light.gn": 0}
        for f, lb in expect.items():
            with self.subTest(f=f):
                self.assertEqual(one_layer_lower_bound(parse_file(os.path.join(EXAMPLES, f))).neurons, lb)

    def test_ai_designs_meet_the_bound(self):
        # so the hand-designed grade (8) and thermostat (4) networks are optimal for 1 hidden layer
        from ganglion.network import Network
        for name, lb in (("grade", 8), ("thermostat", 4)):
            net = Network.load(os.path.join(EXAMPLES, "ai_nets", f"{name}.json"))
            self.assertEqual(net.neuron_count(), lb)

    def test_output_rank(self):
        # enemy_ai: 4 actions (rank 3); its 2-layer AI design has exactly 3 neurons in the last hidden layer
        from ganglion.network import Network
        p = parse_file(os.path.join(EXAMPLES, "enemy_ai.gn"))
        self.assertEqual(output_rank(p), 3)
        net = Network.load(os.path.join(EXAMPLES, "ai_nets", "enemy_ai.json"))
        self.assertEqual(net.hidden_sizes()[-1], 3)
        self.assertEqual(output_rank(parse_file(os.path.join(EXAMPLES, "grade.gn"))), 4)

    def test_exact_check_traffic_light(self):
        from ganglion import verify
        p = parse_file(os.path.join(EXAMPLES, "traffic_light.gn"))
        quiet = lambda *_: None
        self.assertEqual(exact_check(p, 3, 2, log=quiet)[0], "impossible")
        self.assertEqual(exact_check(p, 4, 1, log=quiet)[0], "impossible")
        status, net = exact_check(p, 4, 2, log=quiet)
        self.assertEqual(status, "found")
        self.assertTrue(verify(p, net).ok)
        self.assertEqual(net.neuron_count(), 4)

    def test_depth_advice(self):
        self.assertEqual(depth_advice(parse_file(os.path.join(EXAMPLES, "enemy_ai.gn"))).hidden_layers, 2)
        self.assertEqual(depth_advice(parse_file(os.path.join(EXAMPLES, "thermostat.gn"))).hidden_layers, 1)
        self.assertEqual(depth_advice(parse_file(os.path.join(EXAMPLES, "irrigation.gn"))).hidden_layers, 2)
        p = parse("ganglion t\ninput x : int[0..9]\ninput y : int[0..9]\noutput o : bool\n"
                  "rule x > 3 || y > 3 -> o = true")
        self.assertEqual(depth_advice(p).hidden_layers, 2)


if __name__ == "__main__":
    unittest.main()
