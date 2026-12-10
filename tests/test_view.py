"""ganglion view: the page's engine (pure JS) must compute exactly what Ganglion computes, tick for tick -
both the proved networks (BigInt forward pass) and the rules (the interpreter port)."""
import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest

from ganglion import system as S
from ganglion.ast import BoolT, IntT
from ganglion.codec import decode, encode
from ganglion.interp import initial_state, step
from ganglion.compiler import compile_program
from ganglion.optimize import compile_best
from ganglion.parser import parse_file
from ganglion.view import ENGINE, build_view, program_data, system_data

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
NODE = shutil.which("node")

DRIVER = r"""
const GN = require(process.argv[2]);
const D = JSON.parse(require("fs").readFileSync(process.argv[3], "utf8"));
const ticks = JSON.parse(require("fs").readFileSync(process.argv[4], "utf8"));
const out = {};
for (const mode of ["net", "rules"]) {
  let st = GN.initial(D);
  out[mode] = ticks.map(ext => { const t = GN.tick(D, ext, st, mode); st = t.next; return [t.outputs, t.modOuts, t.next]; });
}
console.log(JSON.stringify(out));
"""


def _rand(t, rng):
    if isinstance(t, BoolT):
        return rng.random() < 0.5
    if isinstance(t, IntT):
        return rng.choice([t.lo, t.hi, rng.randint(t.lo, t.hi), rng.randint(t.lo, t.hi)])
    return rng.choice(t.values)


@unittest.skipUnless(NODE, "node is not installed")
class TestViewEngine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.engine = os.path.join(self.tmp, "engine.js")
        with open(self.engine, "w", encoding="utf-8") as f:
            f.write(ENGINE)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _js(self, data, ticks):
        dp, tp, drv = (os.path.join(self.tmp, n) for n in ("d.json", "t.json", "drv.js"))
        for p, x in ((dp, data), (tp, ticks)):
            with open(p, "w", encoding="utf-8") as f:
                json.dump(x, f)
        with open(drv, "w", encoding="utf-8") as f:
            f.write(DRIVER)
        r = subprocess.run([NODE, drv, self.engine, dp, tp], capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def _system(self, rel, n=250, seed=1):
        s = S.parse_system(os.path.join(ROOT, rel))
        nets = S.compile_modules(s)
        rng = random.Random(seed)
        ticks = [{v.name: _rand(v.type, rng) for v in s.inputs} for _ in range(n)]
        js = self._js(system_data(s, nets), ticks)
        for mode, engine in (("net", S.net_engine(s, nets)), ("rules", S.rules_engine(s))):
            st = S.initial_states(s)
            for k, ext in enumerate(ticks):
                outs, st, mods = S.tick(s, engine, ext, st)
                self.assertEqual(js[mode][k], [outs, mods, st], f"{rel} {mode} tick {k}")

    def test_bms(self):
        self._system("examples/bms/bms.gns")

    def test_reflex_open_modules(self):
        self._system("examples/reflex/reflex.gns")

    def test_heater(self):
        self._system("examples/heater/heater.gns")

    def _program(self, rel, n=400, seed=2, plain=False):
        prog = parse_file(os.path.join(ROOT, rel))
        net = (compile_program if plain else compile_best)(prog)  # the optimizing compiler is slow on big arithmetic
        rng = random.Random(seed)
        ticks = [{v.name: _rand(v.type, rng) for v in prog.inputs} for _ in range(n)]
        js = self._js(program_data(os.path.join(ROOT, rel), prog, net), ticks)
        st_r = st_n = initial_state(prog)
        for k, ext in enumerate(ticks):
            o_r, st_r = step(prog, ext, st_r)
            o_n, st_n = decode(prog, net.forward(np.array(encode(prog, ext, st_n), dtype=np.int64)))
            self.assertEqual(js["rules"][k][0], o_r, f"{rel} rules tick {k}")
            self.assertEqual(js["net"][k][0], o_n, f"{rel} net tick {k}")

    def test_thermostat(self):
        self._program("examples/thermostat.gn")

    def test_arithmetic_with_negative_floor_division_and_products(self):
        self._program("benchmarks/ai/ladder/arith_l5.gn", n=600, plain=True)

    def test_page_builds(self):
        html = build_view(os.path.join(ROOT, "examples", "bms", "bms.gns"),
                          world=os.path.join(ROOT, "examples", "bms", "pack_world.js"), prove=False, log=lambda *_: None)
        self.assertIn("const WORLD", html)
        self.assertIn('"name": "bms"', html)
        self.assertNotIn("__DATA__", html)


if __name__ == "__main__":
    unittest.main()
