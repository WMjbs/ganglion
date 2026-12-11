"""Exporting a closed loop for NuSMV and Kind 2 (benchmarks/compare). The tools run only if their Docker images exist."""
import os
import re
import shutil
import subprocess
import tempfile
import unittest

from ganglion import tsexport as X


def _image(name):
    if not shutil.which("docker"):
        return False
    r = subprocess.run(["docker", "image", "inspect", name], capture_output=True)
    return r.returncode == 0


class TestExport(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self._w("echo.gn", "ganglion echo\ninput x : bool\nstate n : int[0..5] = 0\noutput y : bool = false\n"
                           "rule x && n < 5 -> y = true, n = n + 1\nrule x -> y = true\n")
        self._w("s.gns", "system s\nuse echo\ninput x : bool\nwire x -> echo.x\noutput y = echo.y\n")
        self._w("h.gnv", "check s.gns\n"
                         "always counts: echo.n <= 5\n"
                         "always wrong: echo.n <= 3\n"
                         "respond echoed: x ~> y within 3\n")
        self.gnv = os.path.join(self.dir, "h.gnv")

    def _w(self, name, text):
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as f:
            f.write(text)

    def test_text(self):
        ts = X.TS(self.gnv, "counts")
        smv, lus = X.to_smv(ts), X.to_lustre(ts)
        self.assertIn("MODULE main", smv)
        self.assertIn("INVARSPEC", smv)
        self.assertRegex(smv, r"v_echo__n : 0\.\.5;")
        self.assertIn("--%PROPERTY", lus)
        self.assertIn("--%MAIN", lus)
        self.assertIn("pre(", lus)

    def test_respond_needs_bound(self):
        with self.assertRaises(ValueError):
            X.TS(self.gnv, "echoed")

    @unittest.skipUnless(_image("ganglion-nusmv"), "NuSMV image not built (benchmarks/tools/nusmv.Dockerfile)")
    def test_nusmv_verdicts(self):
        cases = [("counts", None, True), ("wrong", None, False), ("echoed", 0, True)]  # worst wait 0 (explicit checker)
        for prop, bound, holds in cases:
            path = os.path.join(self.dir, f"{prop}_{bound}.smv")
            with open(path, "w") as f:
                f.write(X.to_smv(X.TS(self.gnv, prop, bound)))
            r = subprocess.run(["docker", "run", "--rm", "-v", f"{self.dir}:/m", "ganglion-nusmv", "NuSMV",
                                f"/m/{os.path.basename(path)}"], capture_output=True, text=True,
                               env={**os.environ, "MSYS_NO_PATHCONV": "1"}, timeout=120)
            m = re.search(r"invariant .* is (true|false)", r.stdout)
            self.assertIsNotNone(m, r.stdout + r.stderr)
            self.assertEqual(m.group(1) == "true", holds, (prop, bound))


if __name__ == "__main__":
    unittest.main()
