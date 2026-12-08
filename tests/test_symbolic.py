import copy
import os
import random
import unittest

from ganglion.compiler import compile_program
from ganglion.network import Network
from ganglion.parser import parse, parse_file
from ganglion.symbolic import symbolic_verify
from ganglion.verify import verify

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
SMALL = ("grade", "traffic_light", "thermostat", "enemy_ai", "irrigation")


def example(name):
    return parse_file(os.path.join(EXAMPLES, f"{name}.gn"))


def ai_net(name):
    return Network.load(os.path.join(EXAMPLES, "ai_nets", f"{name}.json"))


class TestSymbolic(unittest.TestCase):
    def test_examples_proved(self):
        for name in SMALL:
            p = example(name)
            for net in (compile_program(p), ai_net(name)):
                with self.subTest(name=name):
                    self.assertEqual(symbolic_verify(p, net).status, "proved")

    def test_agrees_with_exhaustive_on_mutants(self):
        # the symbolic verdict must equal the exhaustive verdict on randomly broken networks
        rng = random.Random(7)
        for name in SMALL:
            p = example(name)
            for _ in range(12):
                net = copy.deepcopy(ai_net(name))
                layer = rng.choice(net.layers)
                if rng.random() < 0.5:
                    i, j = rng.randrange(layer.W.shape[0]), rng.randrange(layer.W.shape[1])
                    layer.W[i, j] += rng.choice([-2, -1, 1, 2])
                else:
                    layer.b[rng.randrange(len(layer.b))] += rng.choice([-2, -1, 1, 2])
                with self.subTest(name=name):
                    self.assertEqual(symbolic_verify(p, net).ok, verify(p, net).ok)

    def test_enum_inputs_and_negative_ranges(self):
        p = parse("""
            ganglion t
            input x : int[-5..5]
            input m : {a, b, c}
            output y : int[-1..3] = -1
            rule x == 0 && m != b -> y = 0
            rule x != 3 && x <= -2 -> y = 1
            rule m == c || x > 3 -> y = 2
            rule !(x < 3) -> y = 3
        """)
        self.assertEqual(symbolic_verify(p, compile_program(p)).status, "proved")

    def test_ev_charger_all_backends_proved(self):
        # ~1.5e6 cases: plain compiler, optimizing compiler and Claude's hand design are all proved
        from ganglion.optimize import compile_optimized
        p = example("ev_charger")
        for net in (compile_program(p), compile_optimized(p), ai_net("ev_charger")):
            with self.subTest(neurons=net.neuron_count()):
                self.assertEqual(symbolic_verify(p, net).status, "proved")
        self.assertEqual(ai_net("ev_charger").neuron_count(), 15)
        # per-rule cube/telescoping forms + "1 - other one-hot members" reach the hand design
        self.assertLessEqual(compile_optimized(p).neuron_count(), 15)

    def test_large_space_proof_and_rare_bug(self):
        # ~4e8 cases: far beyond enumeration
        p = example("irrigation_fine")
        net = ai_net("irrigation_fine")
        r = symbolic_verify(p, net)
        self.assertEqual(r.status, "proved")
        self.assertGreater(r.space, 10 ** 8)
        net.layers[0].W[4, 4] = -850  # wrong only when moisture == 1000 while watering in a hot daytime
        r = symbolic_verify(p, net)
        self.assertEqual(r.status, "counterexample")
        self.assertEqual(r.example.inputs["moisture"], 1000)


if __name__ == "__main__":
    unittest.main()
