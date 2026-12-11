import os
import tempfile
import unittest

import numpy as np

from ganglion import assertbox as AB
from ganglion import system as S

ROOT = os.path.join(os.path.dirname(__file__), "..")


class TestAssertBoxes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = S.parse_system(os.path.join(ROOT, "projects", "thermal_guard", "guard_system.gns"))
        cls.a = next(a for a in cls.s.asserts if a.name == "s4_sensor_off")
        cls.opened = ["sense", "guard", "heater"]
        cls.dir = tempfile.mkdtemp(prefix="gnabox_")
        cls.path = os.path.join(cls.dir, "s4.boxes.gz")
        cls.n = AB.certify_assert(cls.s, cls.a, cls.opened, cls.path)

    @classmethod
    def tearDownClass(cls):
        __import__("shutil").rmtree(cls.dir, True)

    def test_tree_covers_and_checks(self):
        self.assertIsNotNone(self.n)
        Sp = AB.AssertSpace(self.s, self.a, self.opened)
        lo, hi = AB.leaves(Sp, AB.read_tree(self.path))
        size = np.prod((hi - lo + 1).astype(object), axis=1).sum()
        self.assertEqual(size, np.prod((Sp.hi0 - Sp.lo0 + 1).astype(object)))  # 71,048,040 cases
        self.assertEqual(AB.check_leaves(Sp, lo, hi), 0)

    def test_boxes_agree_with_enumeration(self):
        # every assert small enough to enumerate: the box verdict matches the enumeration verdict
        for gns in ("examples/elevator/acceptance.gns", "projects/cmd_link/round1/link.gns"):
            s = S.parse_system(os.path.join(ROOT, gns))
            for a in s.asserts:
                r = S.prove_assert(s, a)
                if any(s.modules[m].open for m in r.opened):
                    continue
                tree, n, st = AB.search(AB.AssertSpace(s, a, r.opened))
                self.assertEqual(st, "ok", (gns, a.name))
                # and with one opened module cut, a false box is a real counterexample of that abstraction
                for m in r.opened:
                    sp = AB.AssertSpace(s, a, [x for x in r.opened if x != m])
                    _, _, st2 = AB.search(sp, max_leaves=200_000, time_limit=30)
                    if st2.startswith("false"):
                        ex, _ = S._check_assert(s, a, set(r.opened) - {m}, 10 ** 9)
                        self.assertIsNotNone(ex, (gns, a.name, m))

    def test_undecided_leaf_rejected(self):
        Sp = AB.AssertSpace(self.s, self.a, self.opened)
        whole = [-1]  # one leaf: the whole abstraction is not decided by intervals
        lo, hi = AB.leaves(Sp, whole)
        self.assertEqual(AB.check_leaves(Sp, lo, hi), 1)

    def test_false_assert_gives_counterexample(self):
        bad = S._parse_assert(self.s, "bad", "reading < 200 || duty == 0", 1, lambda ln, m: None)
        Sp = AB.AssertSpace(self.s, bad, self.opened)
        tree, n, st = AB.search(Sp)
        self.assertTrue(st.startswith("false at"))
        point = dict(zip(Sp.names(), Sp.false_point.tolist()))
        self.assertGreaterEqual(point["reading"], 200)


ENUM_SRC = """ganglion src
input  k : int[0..2]
output e : {a, b, c}
rule k == 0 -> e = a
rule k == 1 -> e = b
else        -> e = c
"""
ENUM_DST = """ganglion dst
input  e : {c, x, b, a}
output y : bool
rule e == a -> y = true
"""
ENUM_SYS = """system relabel
use src
use dst
input k : int[0..2]
wire k -> src.k
wire src.e -> dst.e
output y = dst.y
output e = src.e
assert good: k != 0 || y
assert bad: k != 2 || y
"""


class TestAssertBoxEnumWires(unittest.TestCase):
    def test_enum_values_matched_by_name(self):
        # a wire matches enum values by name: src's c (index 2) is dst's c (index 0), not dst's index 2 (b)
        d = tempfile.mkdtemp(prefix="gnrelabel_")
        self.addCleanup(__import__("shutil").rmtree, d, True)
        for name, text in (("src.gn", ENUM_SRC), ("dst.gn", ENUM_DST), ("relabel.gns", ENUM_SYS)):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(text)
        s = S.parse_system(os.path.join(d, "relabel.gns"))
        good, bad = s.asserts
        self.assertEqual(AB.search(AB.AssertSpace(s, good, ["src", "dst"]))[2], "ok")
        st = AB.search(AB.AssertSpace(s, bad, ["src", "dst"]))[2]
        self.assertTrue(st.startswith("false at"), st)
        # with src cut, its output e is free: the cut value c must still reach dst as c
        st = AB.search(AB.AssertSpace(s, good, ["dst"]))[2]
        self.assertTrue(st.startswith("false at"), st)  # k = 0 with e cut to anything but a


if __name__ == "__main__":
    unittest.main()
