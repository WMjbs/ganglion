import importlib.util
import os
import unittest

from ganglion import compile_program, parse, parse_file, verify
from ganglion.network import Network
from ganglion.shrink import all_cases, pool_search, pool_search2, prune, search

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
HAS_ORTOOLS = importlib.util.find_spec("ortools") is not None


def quiet(*_):
    pass


class TestPrune(unittest.TestCase):
    def test_prune_keeps_correctness_and_never_grows(self):
        for f in ("grade.gn", "traffic_light.gn", "thermostat.gn"):
            with self.subTest(f=f):
                p = parse_file(os.path.join(EXAMPLES, f))
                net = compile_program(p)
                log = []
                small = prune(p, net, all_cases(p), log)
                self.assertTrue(verify(p, small).ok)
                self.assertLessEqual(small.neuron_count(), net.neuron_count())

    def test_prune_merges_a_linear_layer(self):
        # one rule on a bool input: every relay neuron is linear, so all hidden layers collapse
        p = parse("ganglion t\ninput a : bool\ninput b : bool\noutput y : bool\nrule a && b -> y = true")
        net = compile_program(p)
        small = prune(p, net, all_cases(p), [])
        self.assertTrue(verify(p, small).ok)
        self.assertEqual(small.neuron_count(), 1)


@unittest.skipUnless(HAS_ORTOOLS, "needs ortools (installed in .venv)")
class TestSearch(unittest.TestCase):
    def test_and_needs_one_neuron(self):
        p = parse("ganglion t\ninput a : bool\ninput b : bool\noutput y : bool\nrule a && b -> y = true")
        res = search(p, all_cases(p), max_neurons=3, max_weight=4, time_limit=20, log=quiet)
        self.assertIsNotNone(res.net)
        self.assertEqual(res.net.neuron_count(), 1)
        self.assertTrue(verify(p, res.net).ok)

    def test_threshold_needs_two_neurons_and_one_is_proven_impossible(self):
        # [x >= 5] on 0..9 is a step: one ReLU is unbounded on one side, so it cannot do it
        p = parse("ganglion t\ninput x : int[0..9]\noutput y : bool\nrule x >= 5 -> y = true")
        res = search(p, all_cases(p), max_neurons=3, max_weight=4, time_limit=20, log=quiet)
        self.assertEqual(res.net.neuron_count(), 2)
        self.assertEqual(res.steps[0].proven_M, 4)
        self.assertTrue(verify(p, res.net).ok)

    def test_pool_search_improves_on_the_ai_seed(self):
        p = parse_file(os.path.join(EXAMPLES, "traffic_light.gn"))
        ai = Network.load(os.path.join(EXAMPLES, "ai_nets", "traffic_light.json"))
        net = pool_search(p, all_cases(p), [ai], rounds=2, time_limit=60, log=quiet,
                          beat=ai.neuron_count())
        self.assertIsNotNone(net)
        self.assertLess(net.neuron_count(), ai.neuron_count())
        self.assertTrue(verify(p, net).ok)

    def test_two_layer_pool_search_on_two_integer_thresholds(self):
        p = parse("""
            ganglion t
            input x : int[0..9]
            input y : int[0..9]
            output o : bool
            rule x >= 5 && y <= 3 -> o = true
        """)
        cs = all_cases(p)
        start = prune(p, compile_program(p), cs, [])
        # the pruned compiler net is already small (4); the search must rediscover a network
        # of at most that size from its seeds, and must not claim anything smaller is impossible
        # unless it really is
        net = pool_search2(p, cs, [start], beat=start.neuron_count() + 1, time_limit=120, log=quiet)
        self.assertIsNotNone(net)
        self.assertEqual(len(net.hidden_sizes()), 2)
        self.assertLessEqual(net.neuron_count(), start.neuron_count())
        self.assertTrue(verify(p, net).ok)

    def test_shrink_cli_finds_four_neuron_traffic_light(self):
        import contextlib
        import io
        import tempfile

        from ganglion.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "min.json")
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                code = main(["shrink", os.path.join(EXAMPLES, "traffic_light.gn"), "--no-pool",
                             "--time-limit", "5", "-o", out])
            self.assertEqual(code, 0, buf.getvalue())
            self.assertIn("ANY real output weights", buf.getvalue())
            self.assertEqual(Network.load(out).neuron_count(), 4)


if __name__ == "__main__":
    unittest.main()
