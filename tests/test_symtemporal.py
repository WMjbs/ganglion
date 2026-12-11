"""The symbolic temporal checker (IC3/PDR) gives the same answers as the explicit one (temporal.py)."""
import os
import shutil
import sys
import tempfile
import unittest

from ganglion import symtemporal as Y
from ganglion import temporal as T
from ganglion.ast import GangError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELEV = os.path.join(ROOT, "examples", "elevator")
SCALE = os.path.join(ROOT, "benchmarks", "s3", "scale")


def explicit(path):
    h = T.parse_harness(path)
    loop = T.Loop(h)
    ex = loop.explore()
    return {p.name: T.prove_property(loop, ex, p) for p in h.props}


def symbolic(path, only=None):
    h = T.parse_harness(path)
    loop = Y.SymLoop(h)
    return {p.name: Y.prove_property(loop, p, timeout_s=120) for p in h.props if only is None or p.kind == only}


class TestOperators(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self._w("echo.gn", "ganglion echo\ninput x : bool\nstate n : int[0..2] = 0\noutput y : bool = false\n"
                           "rule x -> y = true, n = n + 1\n")
        self._w("s.gns", "system s\nuse echo\ninput x : bool\nwire x -> echo.x\noutput y = echo.y\n")

    def _w(self, name, text):
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as f:
            f.write(text)

    def both(self, *lines):
        self._w("h.gnv", "check s.gns\n" + "\n".join(lines) + "\n")
        p = os.path.join(self.dir, "h.gnv")
        return explicit(p), symbolic(p)

    def test_same_answers(self):
        e, s = self.both("always same: !y || x",
                         "always prev_first: !prev(y) || once(2, x)",
                         "always held_now: !held(2, x) || (x && prev(x))",
                         "always once_window: !once(3, x) || x || prev(x) || prev(prev(x))",
                         "always since_def: !since(!x, y) || !x || y",
                         "always state_counts: echo.n <= 2",
                         "always reaches_two_only_after_two: echo.n < 2 || once(x)",
                         "always never_twice: !held(2, x)",
                         "always first_tick: !x",
                         "respond echoed: x ~> y within 3",
                         "respond quiet: !x ~> x unless !x within 2")
        for k in e:
            self.assertEqual(e[k].ok, s[k].ok, (k, e[k].detail, s[k].detail))
            if not e[k].ok:  # both give a shortest counterexample
                self.assertEqual(len(e[k].trace), len(s[k].trace), k)
        self.assertEqual(s["echoed"].bound, 0)

    def test_respond_needs_within(self):
        self._w("h.gnv", "check s.gns\nrespond r: x ~> y\n")
        with self.assertRaises(GangError):
            symbolic(os.path.join(self.dir, "h.gnv"))


class TestElevatorAlways(unittest.TestCase):
    def test_round2(self):
        s = symbolic(os.path.join(ELEV, "loop.gnv"), only="always")
        self.assertTrue(all(p.ok for p in s.values()), {k: p.detail for k, p in s.items()})

    def test_mutants_same_verdicts(self):
        for mutant in sorted(os.listdir(os.path.join(ELEV, "round1", "mutants"))):
            tmp = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, tmp, True)
            shutil.copytree(os.path.join(ELEV, "round1"), os.path.join(tmp, "round1"))
            for f in ("sensors.gn", "doorway.gn", "shaft.gn"):
                shutil.copy(os.path.join(ELEV, f), tmp)
            shutil.copy(os.path.join(ELEV, "round1", "mutants", mutant),
                        os.path.join(tmp, "round1", mutant.split("_", 1)[1]))
            p = os.path.join(tmp, "round1", "loop.gnv")
            e = {k: v for k, v in explicit(p).items() if v.prop.kind == "always"}
            s = symbolic(p, only="always")
            self.assertEqual({k: v.ok for k, v in e.items()}, {k: v.ok for k, v in s.items()}, mutant)
            for k in e:
                if not e[k].ok:
                    self.assertEqual(len(e[k].trace), len(s[k].trace), (mutant, k))


class TestArbiter(unittest.TestCase):
    def test_worst_wait_matches_explicit(self):
        sys.path.insert(0, SCALE)
        import arbiter
        d = arbiter.gen(5)
        self.addCleanup(shutil.rmtree, d, True)
        self.addCleanup(lambda: os.path.exists(c := os.path.join(SCALE, "arbiter_5.c")) and os.remove(c))
        p = os.path.join(d, "arbiter.gnv")
        e, s = explicit(p), symbolic(p)
        self.assertEqual({k: v.bound for k, v in e.items()}, {k: v.bound for k, v in s.items()})
        self.assertEqual(s["serve0"].bound, 4)


class TestLazyTables(unittest.TestCase):
    def test_lazy_equals_table(self):
        """Modules too big to tabulate are computed when needed (vexec); same states, edges and verdicts."""
        h = T.parse_harness(os.path.join(ELEV, "loop.gnv"))
        out = []
        old = T.TABLE_MAX
        try:
            for lim in (old, 1):
                T.TABLE_MAX = lim
                loop = T.Loop(h)
                ex = loop.explore()
                out.append((ex[0].tolist(), ex[1].tolist(),
                            [T.prove_property(loop, ex, p).detail for p in h.props]))
        finally:
            T.TABLE_MAX = old
        self.assertEqual(out[0], out[1])


if __name__ == "__main__":
    unittest.main()
