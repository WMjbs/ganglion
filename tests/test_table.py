"""Weight tables and the fixed C executor: same results as the reference forward pass, corrupt tables refused."""
import os
import random
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from ganglion import table as T
from ganglion.network import Layer, Network
from ganglion.parser import parse_file

ROOT = os.path.join(os.path.dirname(__file__), "..")
RT = os.path.join(ROOT, "ganglion", "runtime")
HOST_GCC = os.environ.get("GANGLION_GCC") or shutil.which("gcc") or r"D:/develop/HW/RP2040/Tools/mingw32/bin/gcc.exe"
HAVE_GCC = os.path.exists(HOST_GCC) or shutil.which(HOST_GCC) is not None


def random_net(rng, n_in, n_out, depth, wmax):
    sizes = [n_in] + [rng.randint(1, 8) for _ in range(depth)] + [n_out]
    layers = [Layer(np.array([[rng.randint(-wmax, wmax) for _ in range(a)] for _ in range(b)], dtype=np.int64),
                    np.array([rng.randint(-wmax, wmax) for _ in range(b)], dtype=np.int64), i < depth)
              for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]
    return Network([f"i{k}" for k in range(n_in)], [f"o{k}" for k in range(n_out)], layers)


class TestTableFormat(unittest.TestCase):
    def test_roundtrip_and_elem_choice(self):
        rng = random.Random(0)
        for wmax in (5, 3_000_000_000):
            net = random_net(rng, 3, 2, 2, wmax)
            d = T.to_table(net)
            self.assertEqual(d[5], 4 if wmax < 2**31 else 8)
            back = T.from_table(d, net.input_labels, net.output_labels)
            for a, b in zip(net.layers, back.layers):
                self.assertTrue((a.W == b.W).all() and (a.b == b.b).all() and a.relu == b.relu)

    def test_interface_mismatch(self):
        net = random_net(random.Random(1), 2, 1, 1, 3)
        with self.assertRaises(ValueError):
            T.from_table(T.to_table(net), ["x", "y"], ["o0"])


@unittest.skipUnless(HAVE_GCC, "no host gcc")
class TestExecutor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.exe = os.path.join(cls.d, "gn_cli.exe")
        r = subprocess.run([HOST_GCC, "-O2", "-Wall", "-Wextra", "-o", cls.exe, os.path.join(RT, "gn_exec.c"),
                            os.path.join(RT, "gn_cli.c")], capture_output=True, text=True)
        assert r.returncode == 0 and "warning" not in r.stderr, r.stderr

    def run_table(self, data, rows):
        p = os.path.join(self.d, "t.gnt")
        with open(p, "wb") as f:
            f.write(data)
        stdin = "\n".join(" ".join(map(str, r)) for r in rows) + "\n"
        r = subprocess.run([self.exe, p], input=stdin, capture_output=True, text=True)
        return r.returncode, r.stdout

    def check_same(self, net, rows, data=None):
        code, out = self.run_table(data or T.to_table(net), rows)
        self.assertEqual(code, 0, out)
        got = [[int(v) for v in line.split()] for line in out.strip().splitlines()]
        want = net.forward(np.array(rows, dtype=np.int64)).tolist()
        self.assertEqual(got, want)

    def test_random_networks(self):
        rng = random.Random(2)
        for i in range(30):
            net = random_net(rng, rng.randint(1, 5), rng.randint(1, 4), rng.randint(0, 4), rng.choice([3, 50, 70000]))
            rows = [[rng.randint(-100, 100) for _ in net.input_labels] for _ in range(40)]
            self.check_same(net, rows)
            sp = T.to_table(net, sparse=True)
            self.check_same(net, rows, sp)
            self.assertTrue(all((a.W == b.W).all() and (a.b == b.b).all() for a, b in
                                zip(net.layers, T.from_table(sp, net.input_labels, net.output_labels).layers)))

    def test_wraparound_partial_sums(self):
        # partial sums leave int64, the final value does not: still exact
        big = (1 << 62)
        net = Network(["a", "b"], ["o"], [Layer(np.array([[big, big]], dtype=object).astype(np.int64),
                                                np.array([0], dtype=np.int64), False)])
        net.layers[0].W = np.array([[4611686018427387904, 4611686018427387904]], dtype=np.int64)
        net.layers[0].b = np.array([-4611686018427387904], dtype=np.int64)
        code, out = self.run_table(T.to_table(net), [[1, 1]])  # 2^62 + 2^62 - 2^62 = 2^62
        self.assertEqual(int(out.split()[0]), 1 << 62)

    def test_codex_and_compiled_networks(self):
        from ganglion.optimize import compile_best
        from ganglion.verify import _cases
        from ganglion.codec import encode
        for gn, js in [("examples/parking.gn", "examples/ai_nets/codex/parking.json"),
                       ("benchmarks/problems/stage_lighting/stage_lighting.gn", "examples/ai_nets/codex/stage_lighting.json"),
                       ("examples/thermostat.gn", None)]:
            prog = parse_file(os.path.join(ROOT, gn))
            net = Network.load(os.path.join(ROOT, js)) if js else compile_best(prog)
            n_in = len(prog.inputs)
            rows = [encode(prog, {v.name: x for v, x in zip(prog.inputs, c[:n_in])},
                           {v.name: x for v, x in zip(prog.states, c[n_in:])})
                    for c in _cases(prog, 1_000_000, 0, 0)[2]]
            self.check_same(net, rows)  # every case
            t32 = T.best_table(prog, net)
            self.assertTrue(t32[5] & T.ACC32, gn)  # these fit int32: 32-bit accumulation
            self.check_same(net, rows, t32)

    def test_acc32_wraparound(self):
        # partial sums leave int32, the final value does not: still exact in 32-bit accumulation
        net = Network(["a", "b"], ["o"], [Layer(np.array([[1 << 30, 1 << 30]], dtype=np.int64),
                                                np.array([-(1 << 30)], dtype=np.int64), False)])
        code, out = self.run_table(T.to_table(net, elem=4, acc32=True), [[1, 1]])
        self.assertEqual(int(out.split()[0]), 1 << 30)
        with self.assertRaises(ValueError):
            T.to_table(net, elem=8, acc32=True)

    def test_corrupt_tables_refused(self):
        net = random_net(random.Random(3), 3, 2, 2, 9)
        good = T.to_table(net)
        bad = {
            "flipped byte": good[:30] + bytes([good[30] ^ 1]) + good[31:],
            "truncated": good[:-7],
            "magic": b"XNT1" + good[4:],
            "empty": b"",
        }
        for name, data in bad.items():
            code, out = self.run_table(data, [[0, 0, 0]])
            self.assertEqual(code, 3, name)
            self.assertIn("REFUSED", out, name)
        rng = random.Random(4)
        for _ in range(200):  # random damage never runs
            d = bytearray(good)
            for _ in range(rng.randint(1, 4)):
                d[rng.randrange(len(d))] = rng.randrange(256)
            if bytes(d) == good:
                continue
            code, out = self.run_table(bytes(d), [[0, 0, 0]])
            self.assertEqual(code, 3)

    def test_structure_checked_even_with_valid_crc(self):
        """Damage with the CRC recomputed: the structural checks must refuse it or run it safely - never crash."""
        import struct
        import zlib
        rng = random.Random(5)
        net = random_net(rng, 4, 3, 2, 9)
        for L in net.layers:  # make it sparse (about half the weights zero)
            L.W[np.array([[rng.random() < 0.5 for _ in range(L.W.shape[1])] for _ in range(L.W.shape[0])])] = 0
        good = T.to_table(net, sparse=True)

        def fix(d):
            d = bytes(d[:-4])
            return d + struct.pack("<I", zlib.crc32(d) & 0xFFFFFFFF)

        # a column index pointing past the layer's inputs
        d = bytearray(good)
        n_in = len(net.input_labels)
        off = 20 + 8 + 4 * net.layers[0].W.shape[0]  # first layer: biases, then row 0
        n = struct.unpack("<I", d[off:off + 4])[0]
        if n:
            ci = off + 4 + 4 * n
            d[ci:ci + 2] = struct.pack("<H", n_in + 5)
            code, out = self.run_table(fix(d), [[0] * n_in])
            self.assertEqual(code, 3)
            self.assertIn("-12", out)
        for _ in range(300):
            d = bytearray(good)
            for _ in range(rng.randint(1, 3)):
                d[rng.randrange(20, len(d) - 4)] = rng.randrange(256)
            code, out = self.run_table(fix(d), [[rng.randint(-9, 9) for _ in range(n_in)]])
            self.assertIn(code, (0, 3), out)


if __name__ == "__main__":
    unittest.main()
