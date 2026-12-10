import os
import shutil
import tempfile
import unittest

from ganglion import temporal as T
from ganglion.ast import GangError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELEV = os.path.join(ROOT, "examples", "elevator")


def run_all(path):
    h = T.parse_harness(path)
    loop = T.Loop(h)
    ex = loop.explore()
    return {p.name: T.prove_property(loop, ex, p) for p in h.props}


class TestOperators(unittest.TestCase):
    """A one-module system (y = x, a free bool); each operator checked against its definition."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self._w("echo.gn", "ganglion echo\ninput x : bool\nstate n : int[0..2] = 0\noutput y : bool = false\n"
                           "rule x -> y = true, n = n + 1\n")
        self._w("s.gns", "system s\nuse echo\ninput x : bool\nwire x -> echo.x\noutput y = echo.y\n")

    def _w(self, name, text):
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as f:
            f.write(text)

    def prove(self, *lines):
        self._w("h.gnv", "check s.gns\n" + "\n".join(lines) + "\n")
        return run_all(os.path.join(self.dir, "h.gnv"))

    def test_true_ones(self):
        r = self.prove("always same: !y || x",
                       "always prev_first: !prev(y) || once(2, x)",
                       "always held_now: !held(2, x) || (x && prev(x))",
                       "always once_window: !once(3, x) || x || prev(x) || prev(prev(x))",
                       "always since_def: !since(!x, y) || !x || y",
                       "always state_counts: echo.n <= 2",
                       "always reaches_two_only_after_two: echo.n < 2 || once(x)")
        self.assertTrue(all(p.ok for p in r.values()), {k: p.detail for k, p in r.items()})

    def test_false_ones_with_short_runs(self):
        r = self.prove("always never_twice: !held(2, x)", "always first_tick: !x")
        self.assertFalse(r["never_twice"].ok)
        self.assertEqual(len(r["never_twice"].trace), 2)
        self.assertEqual(len(r["first_tick"].trace), 1)

    def test_respond(self):
        r = self.prove("respond echoed: x ~> y", "respond quiet: !x ~> x")
        self.assertTrue(r["echoed"].ok)
        self.assertEqual(r["echoed"].bound, 0)
        self.assertFalse(r["quiet"].ok)  # x may stay false forever
        r = self.prove("respond quiet: !x ~> x unless !x")
        self.assertTrue(r["quiet"].ok)

    def test_errors(self):
        with self.assertRaises(GangError):
            self.prove("always bad: held(0, x)")
        with self.assertRaises(GangError):
            self.prove("always bad: nosuch")
        with self.assertRaises(GangError):
            self.prove("wire y -> x")  # a controller output cannot drive its own input without an env


class TestElevator(unittest.TestCase):
    def test_round2_loop(self):
        """Requirement 11 added after round 1 starved: every call served with no excuse but real disturbances."""
        r = run_all(os.path.join(ELEV, "loop.gnv"))
        self.assertTrue(all(p.ok for p in r.values()), {k: p.detail for k, p in r.items() if not p.ok})
        self.assertEqual([r[k].bound for k in ("serve0", "serve1", "serve2")], [22, 10, 22])
        self.assertGreaterEqual(len(r["serve0"].trace), 22)  # a run from the start that waits 22 counted ticks

    def test_round1_loop(self):
        r = run_all(os.path.join(ELEV, "round1", "loop.gnv"))
        self.assertTrue(all(p.ok for p in r.values()))
        self.assertEqual([r[k].bound for k in ("serve0", "serve1", "serve2")], [20, 8, 20])

    def test_round1_starvation(self):
        r = run_all(os.path.join(ELEV, "round1", "starvation.gnv"))["serve2"]
        self.assertFalse(r.ok)
        self.assertIn("forever", r.detail)

    def test_mutants_are_caught(self):
        for mutant in sorted(os.listdir(os.path.join(ELEV, "round1", "mutants"))):
            tmp = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, tmp, True)
            shutil.copytree(os.path.join(ELEV, "round1"), os.path.join(tmp, "round1"))
            for f in ("sensors.gn", "doorway.gn", "shaft.gn"):
                shutil.copy(os.path.join(ELEV, f), tmp)
            shutil.copy(os.path.join(ELEV, "round1", "mutants", mutant),
                        os.path.join(tmp, "round1", mutant.split("_", 1)[1]))
            r = run_all(os.path.join(tmp, "round1", "loop.gnv"))
            self.assertTrue([k for k, p in r.items() if not p.ok], mutant)


if __name__ == "__main__":
    unittest.main()
