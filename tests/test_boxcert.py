import os
import tempfile
import unittest

import numpy as np

from ganglion import boxcert as B
from ganglion import system as S

ROOT = os.path.join(os.path.dirname(__file__), "..")


class TestBoxCertificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = S.parse_system(os.path.join(ROOT, "projects", "thermal_guard", "guard_system.gns"))
        cls.prog = s.modules["hold_watch"].prog
        cls.net = S.compile_modules(s)["hold_watch"]
        cls.dir = tempfile.mkdtemp(prefix="gnbox_")
        cls.path = os.path.join(cls.dir, "hold_watch.boxes.gz")
        cls.n = B.certify_module(cls.prog, cls.net, cls.path)

    @classmethod
    def tearDownClass(cls):
        __import__("shutil").rmtree(cls.dir, True)

    def test_tree_round_trip_checks(self):
        self.assertIsNotNone(self.n)
        Sp = B.Space(self.prog, self.net)
        lo, hi = B.leaves(Sp, B.read_tree(self.path))
        self.assertEqual(lo.shape[0], self.n)
        # leaves cover the domain exactly: their sizes add up to the domain size
        size = np.prod((hi - lo + 1).astype(object), axis=1).sum()
        self.assertEqual(size, np.prod((Sp.hi0 - Sp.lo0 + 1).astype(object)))
        self.assertEqual(B.check_leaves_fast(Sp, lo, hi), 0)
        # the fast check agrees with the exact one on a sample
        k = np.random.default_rng(0).choice(lo.shape[0], 2000, replace=False)
        self.assertEqual(B.check_leaves(Sp, lo[k], hi[k]), 0)

    def test_wrong_net_rejected(self):
        from ganglion.network import Network
        bad = Network.from_dict(self.net.to_dict())
        bad.layers[0].b[0] += 1
        Sp = B.Space(self.prog, bad)
        lo, hi = B.leaves(Sp, B.read_tree(self.path))
        self.assertGreater(B.check_leaves_fast(Sp, lo, hi), 0)

    def test_malformed_tree_rejected(self):
        Sp = B.Space(self.prog, self.net)
        tree = list(B.read_tree(self.path))
        with self.assertRaises(ValueError):
            B.leaves(Sp, tree[:-1])
        with self.assertRaises(ValueError):
            B.leaves(Sp, tree + [-1])
        d = next(i for i, x in enumerate(tree) if x != -1)  # first split: push its value out of range
        bad = tree.copy()
        bad[d + 1] = int(Sp.hi0[tree[d]])
        with self.assertRaises(ValueError):
            B.leaves(Sp, bad)


if __name__ == "__main__":
    unittest.main()
