"""The counterexample loop with scripted authors (no AI call): rounds, feedback, logging, stopping."""
import json
import os
import tempfile
import unittest

from ganglion import fixloop as F
from ganglion.optimize import compile_best

ROOT = os.path.join(os.path.dirname(__file__), "..")
REFLEX = os.path.join(ROOT, "examples", "reflex", "reflex.gns")
GRADE = os.path.join(ROOT, "examples", "grade.gn")


def _read(p):
    with open(os.path.join(ROOT, "examples", "reflex", p), encoding="utf-8") as f:
        return f.read()


def scripted(*answers):
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return answers[min(len(prompts), len(answers)) - 1]
    ask.label, ask.prompts = "scripted", prompts
    return ask


class TestFixLoop(unittest.TestCase):
    def setUp(self):
        self.wd = tempfile.mkdtemp()

    def test_open_module_fixed_on_second_round(self):
        target = F.SystemTarget(REFLEX, "brain")
        self.assertEqual(target.kind, "B")
        author = scripted(_read("brain_bad.json"), "Here you go:\n```json\n" + _read("brain.json") + "\n```")
        net, hist = F.run_loop(target, author, rounds=4, workdir=self.wd, log=lambda *_: None)
        self.assertIsNotNone(net)
        self.assertEqual([r.ok for r in hist], [False, True])
        # the second prompt carries the counterexample and the failing weights
        p2 = author.prompts[1]
        self.assertIn("no_overshoot", p2)
        self.assertIn("module brain got", p2)
        self.assertIn("Current weights", p2)
        self.assertTrue(os.path.exists(os.path.join(self.wd, "round2.json")))

    def test_invalid_answers_are_fed_back(self):
        target = F.ProgramTarget(GRADE)
        good = compile_best(target.prog).to_dict()
        author = scripted("I think the weights are W=3.", json.dumps(good))
        net, hist = F.run_loop(target, author, rounds=3, workdir=self.wd, log=lambda *_: None)
        self.assertIsNotNone(net)
        self.assertIn("invalid answer", hist[0].error)
        self.assertIn("could not be used", author.prompts[1])

    def test_wrong_rule_weights_give_counterexamples_and_stop_at_limit(self):
        target = F.ProgramTarget(GRADE)
        d = compile_best(target.prog).to_dict()
        d["layers"][-1]["b"][0] += 1  # off by one in the output
        author = scripted(json.dumps(d))
        net, hist = F.run_loop(target, author, rounds=2, workdir=self.wd, log=lambda *_: None)
        self.assertIsNone(net)
        self.assertEqual(len(hist), 2)
        self.assertIn("rules give", author.prompts[1])

    def test_start_weights_already_proved(self):
        target = F.SystemTarget(REFLEX, "gate")
        author = scripted("{}")
        net, hist = F.run_loop(target, author, start=target.mod.net, workdir=self.wd, log=lambda *_: None)
        self.assertIsNotNone(net)
        self.assertEqual(author.prompts, [])

    def test_labels_must_match(self):
        target = F.SystemTarget(REFLEX, "brain")
        with self.assertRaises(ValueError):
            target.network_from_text('{"inputs": ["setpoint", "temp"], "outputs": ["power"], '
                                     '"layers": [{"W": [[1, 0]], "b": [0], "relu": false}]}')


class TestCheckerTrouble(unittest.TestCase):
    def test_checker_crash_is_a_failed_round(self):
        target = F.ProgramTarget(GRADE)
        good = json.dumps(compile_best(target.prog).to_dict())
        calls = {"n": 0}
        real = target.check

        def flaky(net, max_examples=8):
            calls["n"] += 1
            if calls["n"] == 1:
                raise MemoryError("bad allocation")
            return real(net, max_examples)
        target.check = flaky
        author = scripted(good)
        net, hist = F.run_loop(target, author, rounds=3, workdir=tempfile.mkdtemp(), log=lambda *_: None)
        self.assertIsNotNone(net)
        self.assertEqual([r.ok for r in hist], [False, True])
        self.assertIn("could not handle these weights", author.prompts[1])


if __name__ == "__main__":
    unittest.main()
