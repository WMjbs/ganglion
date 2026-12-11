import gzip
import json
import os
import sys
import tempfile
import unittest

from ganglion import system as S
from ganglion.cert import certify

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCALE = os.path.join(ROOT, "benchmarks", "s3", "scale")


def _nodes(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        head = f.readline().strip().split(",")
        return head, [list(map(int, ln.split(","))) for ln in f if ln.strip()]


class TestCertificate(unittest.TestCase):
    def test_arbiter_certificate(self):
        sys.path.insert(0, SCALE)
        import arbiter
        d = arbiter.gen(3)
        self.addCleanup(lambda: os.path.exists(c := os.path.join(SCALE, "arbiter_3.c")) and os.remove(c))
        out = tempfile.mkdtemp(prefix="gncert_")
        self.addCleanup(__import__("shutil").rmtree, out, True)
        with open(certify(os.path.join(d, "arbiter.gnv"), out, log=lambda *a: None), encoding="utf-8") as fh:
            cert = json.load(fh)
        self.assertEqual(cert["format"], "ganglion-cert/2")
        self.assertEqual(cert["unproved"], [])
        resp = [c for c in cert["claims"] if c["kind"] == "respond"]
        self.assertTrue(resp)
        for c in resp:
            self.assertTrue(c["holds"])
            head, rows = _nodes(os.path.join(out, c["nodes"]))
            self.assertEqual(head[-3:], ["pend", "cnt", "rank"])
            cnt = [r for r in rows if r[-2] == 1]
            self.assertEqual(max(r[-1] for r in cnt), c["worst"])
            self.assertTrue(all(1 <= r[-1] for r in cnt))
            self.assertEqual(len({tuple(r[:-1]) for r in rows}), len(rows))  # no node twice
        for f, h in cert["files"].items():
            self.assertEqual(len(h), 64, f)

    def test_big_assert_by_boxes(self):
        s = S.parse_system(os.path.join(ROOT, "projects", "thermal_guard", "guard_system.gns"))
        a = next(a for a in s.asserts if a.name == "s4_sensor_off")
        r = S.prove_assert(s, a)
        self.assertTrue(r.ok)
        self.assertEqual(r.method, "boxes")  # 71 million cases: interval boxes instead of enumeration
        self.assertEqual(r.opened, ["sense", "guard", "heater"])
        # Z3 (the last resort) agrees on the same abstraction
        self.assertEqual(S._check_assert_z3(s, a, {"sense", "guard", "heater"})[0], "proved")
        # and a false assert is not proved, with a concrete case
        bad = S._parse_assert(s, "bad", "reading < 200 || duty == 0", 1, lambda ln, m: None)
        r = S.prove_assert(s, bad)
        self.assertFalse(r.ok)
        self.assertGreaterEqual(r.example["free"]["input.reading"], 200)


if __name__ == "__main__":
    unittest.main()


class TestIndependentChecker(unittest.TestCase):
    def test_checker_accepts_and_rejects(self):
        """The independent checker (checker/gncheck.py, written from the spec only) accepts what certify writes,
        and rejects it once a node is removed."""
        import shutil
        import subprocess
        sys.path.insert(0, SCALE)
        import arbiter
        d = arbiter.gen(3)
        self.addCleanup(lambda: os.path.exists(c := os.path.join(SCALE, "arbiter_3.c")) and os.remove(c))
        out = os.path.join(d, "cert")
        shutil.rmtree(out, ignore_errors=True)
        cert = certify(os.path.join(d, "arbiter.gnv"), out, log=lambda *a: None)
        check = os.path.join(ROOT, "checker", "gncheck.py")
        r = subprocess.run([sys.executable, check, cert], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("CERTIFICATE ACCEPTED", r.stdout)
        # tamper: drop the last node of a respond invariant, and fix the hash so only the evidence is wrong
        with open(cert, encoding="utf-8") as fh:
            c = json.load(fh)
        resp = next(x for x in c["claims"] if x["kind"] == "respond")
        p = os.path.join(out, resp["nodes"])
        head, rows = _nodes(p)
        with gzip.open(p, "wt", encoding="utf-8", newline="\n") as f:
            f.write(",".join(head) + "\n" + "".join(",".join(map(str, r)) + "\n" for r in rows[:-1]))
        from ganglion.build import file_digest
        c["files"][resp["nodes"]] = file_digest(p)
        with open(cert, "w", encoding="utf-8") as fh:
            json.dump(c, fh)
        r = subprocess.run([sys.executable, check, cert], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("CERTIFICATE REJECTED", r.stdout)
