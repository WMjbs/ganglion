import json
import os
import unittest

from ganglion import interp
from ganglion import temporal as T
from ganglion.parser import parse_file

ROOT = os.path.join(os.path.dirname(__file__), "..")
CONF = os.path.join(os.path.dirname(__file__), "conformance")


class TestConformance(unittest.TestCase):
    def test_step(self):
        d = os.path.join(CONF, "step")
        for f in sorted(os.listdir(d)):
            if not f.endswith(".cases.json"):
                continue
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                spec = json.load(fh)
            p = parse_file(os.path.join(d, spec["program"]))
            for i, c in enumerate(spec["cases"]):
                with self.subTest(f=f, case=i, why=c["why"]):
                    out, nxt = interp.step(p, c["in"], c["state"])
                    self.assertEqual(out, c["out"])
                    self.assertEqual(nxt, c["next"])

    def test_loop(self):
        with open(os.path.join(CONF, "loop", "expected.json"), encoding="utf-8") as fh:
            spec = json.load(fh)
        for hc in spec["harnesses"]:
            h = T.parse_harness(os.path.join(ROOT, hc["path"]))
            loop = T.Loop(h)
            explored = loop.explore()
            for p in h.props:
                if p.name not in hc["props"]:
                    continue
                want = hc["props"][p.name]
                r = T.prove_property(loop, explored, p)
                with self.subTest(h=hc["path"], prop=p.name):
                    self.assertEqual(r.ok, want["holds"])
                    if "worst" in want:
                        self.assertEqual(r.bound if r.ok or r.bound is not None else None, want["worst"])


if __name__ == "__main__":
    unittest.main()
