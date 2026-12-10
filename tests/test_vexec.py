import glob
import itertools
import os
import unittest

import numpy as np

from ganglion.ast import domain
from ganglion.interp import step
from ganglion.parser import parse_file
from ganglion.vexec import vec_step

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestVexec(unittest.TestCase):
    """vexec (numpy, used by the assert prover) = interp (the reference) on every case of every example program."""

    def test_examples(self):
        files = sorted(glob.glob(os.path.join(ROOT, "examples", "**", "*.gn"), recursive=True))
        checked = 0
        for f in files:
            prog = parse_file(f)
            if not prog.rules:
                continue
            vs = list(prog.inputs) + list(prog.states)
            doms = [domain(v.type) for v in vs]
            n = int(np.prod([len(d) for d in doms])) if doms else 1
            if n > 60_000:
                continue
            combos = list(itertools.product(*doms))
            cols = {v.name: np.array([c[i] for c in combos]) for i, v in enumerate(vs)}
            k = len(prog.inputs)
            outs, nxt = vec_step(prog, {v.name: cols[v.name] for v in vs[:k]},
                                 {v.name: cols[v.name] for v in vs[k:]}, n)
            for j, c in enumerate(combos):
                o, s = step(prog, {v.name: x for v, x in zip(vs[:k], c[:k])}, {v.name: x for v, x in zip(vs[k:], c[k:])})
                got_o = {name: outs[name][j].item() for name in o}
                got_s = {name: nxt[name][j].item() for name in s}
                self.assertEqual((got_o, got_s), (o, s), f"{os.path.relpath(f, ROOT)} case {c}")
            checked += 1
        self.assertGreater(checked, 20)


if __name__ == "__main__":
    unittest.main()
