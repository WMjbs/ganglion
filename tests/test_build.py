"""ganglion build / recheck: proved outputs + certificate, and a re-check that catches any changed file."""
import argparse
import json
import os
import shutil
import sys
import tempfile
import unittest

from ganglion.build import BuildError, build, recheck
from ganglion.optimize import compile_best
from ganglion.parser import parse_file

ROOT = os.path.join(os.path.dirname(__file__), "..")
THERMO = os.path.join(ROOT, "examples", "thermostat.gn")
REFLEX = os.path.join(ROOT, "examples", "reflex", "reflex.gns")
quiet = lambda *_: None  # noqa: E731


def _args(file, out, **kw):
    a = dict(file=file, output=out, author="compiler", model=None, effort=None, rounds=3, net=None, table=False,
             limit=1_000_000, time_limit=60.0, assert_limit=300_000)
    a.update(kw)
    return argparse.Namespace(**a)


class TestBuildProgram(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_build_and_recheck(self):
        cert = build(_args(THERMO, os.path.join(self.tmp, "t"), table=True), log=quiet)
        with open(cert, encoding="utf-8") as f:
            c = json.load(f)
        self.assertEqual(c["modules"]["thermostat"]["proof"]["method"], "exhaustive")
        self.assertTrue(c["modules"]["thermostat"]["proof"]["ok"])
        self.assertIn("thermostat.gnt", c["outputs"])
        self.assertTrue(recheck(cert, log=quiet))

    def test_recheck_catches_changes(self):
        out = os.path.join(self.tmp, "t")
        cert = build(_args(THERMO, out), log=quiet)
        for name, change in (("thermostat.c", lambda s: s.replace("return", "return ", 1) + "/* x */\n"),
                             ("thermostat.json", lambda s: s + " ")):  # even a space is another file
            p = os.path.join(out, name)
            with open(p, encoding="utf-8") as f:
                orig = f.read()
            with open(p, "w", encoding="utf-8") as f:
                f.write(change(orig))
            self.assertFalse(recheck(cert, log=quiet), name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(orig)
            self.assertTrue(recheck(cert, log=quiet), name)

    def test_wrong_weights_are_refused(self):
        net = compile_best(parse_file(THERMO))
        net.layers[-1].b[0] += 1
        bad = os.path.join(self.tmp, "bad.json")
        net.save(bad)
        out = os.path.join(self.tmp, "t")
        build(_args(THERMO, out), log=quiet)  # an earlier good build in the same directory
        with self.assertRaises(BuildError):
            build(_args(THERMO, out, net=[bad]), log=quiet)
        self.assertFalse(os.path.exists(os.path.join(out, "thermostat.cert.json")))

    def test_ai_author_path(self):
        # a stand-in author: answers every prompt with weights the compiler wrote
        good = os.path.join(self.tmp, "good.json")
        compile_best(parse_file(THERMO)).save(good)
        cmd = f'cmd:"{sys.executable}" -c "import sys; sys.stdin.read(); print(open(sys.argv[1]).read())" "{good}"'
        cert = build(_args(THERMO, os.path.join(self.tmp, "t"), author=cmd), log=quiet)
        with open(cert, encoding="utf-8") as f:
            c = json.load(f)
        self.assertTrue(c["modules"]["thermostat"]["origin"].startswith("ai:cmd"))
        self.assertEqual(c["modules"]["thermostat"]["rounds"], 1)
        self.assertTrue(recheck(cert, log=quiet))


class TestBuildSystem(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_system_build_and_recheck(self):
        cert = build(_args(REFLEX, os.path.join(self.tmp, "r"), table=True), log=quiet)
        with open(cert, encoding="utf-8") as f:
            c = json.load(f)
        self.assertEqual(len(c["asserts"]), 5)
        self.assertTrue(all(a["ok"] for a in c["asserts"]))
        self.assertEqual(c["modules"]["brain"]["proof"]["method"], "clamp")
        self.assertTrue(recheck(cert, log=quiet))

    def test_failing_assert_writes_no_certificate(self):
        bad = os.path.join(ROOT, "examples", "reflex", "brain_bad.json")
        out = os.path.join(self.tmp, "r")
        with self.assertRaises(BuildError):
            build(_args(REFLEX, out, net=[f"brain={bad}"]), log=quiet)
        self.assertFalse(os.path.exists(os.path.join(out, "reflex.cert.json")))


if __name__ == "__main__":
    unittest.main()
