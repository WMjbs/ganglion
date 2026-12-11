import copy
import glob
import os
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib

from ganglion import codec, interp
from ganglion import ruletable as R
from ganglion.ast import domain
from ganglion.parser import parse_file
from ganglion.table import interface_hash

ROOT = os.path.join(os.path.dirname(__file__), "..")
FILES = sorted(glob.glob(os.path.join(ROOT, "projects", "thermal_guard", "*.gn"))) + \
    [os.path.join(ROOT, "examples", f) for f in ("thermostat.gn", "parking.gn")]


class TestRuleTable(unittest.TestCase):
    def test_matches_interpreter(self):
        rng = random.Random(0)
        for f in FILES:
            p = parse_file(f)
            rp = R.compile_rules(p)
            with self.subTest(f=os.path.basename(f)):
                for _ in range(2000):
                    inp = {v.name: rng.choice(domain(v.type)) for v in p.inputs}
                    st = {v.name: rng.choice(domain(v.type)) for v in p.states}
                    out, nxt = interp.step(p, inp, st)
                    self.assertEqual(R.run(rp, codec.encode(p, inp, st)), codec.encode_outputs(p, out, nxt))

    def test_proved(self):
        for f in FILES:
            p = parse_file(f)
            self.assertEqual(R.prove(p, R.compile_rules(p), 60)["status"], "proved", f)

    def test_wrong_program_caught(self):
        p = parse_file(os.path.join(ROOT, "projects", "thermal_guard", "sense.gn"))
        rp = copy.deepcopy(R.compile_rules(p))
        i = next(i for i, c in enumerate(rp.code) if R.OPS[c[0]] == "CONST" and rp.consts[c[2]] == 290)
        rp.consts.append(289)
        rp.code[i] = (rp.code[i][0], rp.code[i][1], len(rp.consts) - 1, 0)
        res = R.prove(p, rp, 60)
        self.assertEqual(res["status"], "counterexample")
        self.assertEqual(res["case"]["reading"], "289")

    def test_unwritten_scratch_register_not_proved(self):
        # the interpreter does not clear its scratch: an output read from a register nobody writes is not proved,
        # even when the stale value would happen to be right (here the output is the bool "hot", 0 on most inputs)
        p = parse_file(os.path.join(ROOT, "projects", "thermal_guard", "sense.gn"))
        rp = copy.deepcopy(R.compile_rules(p))
        rp.n_regs += 1
        rp.out[1] = rp.n_regs - 1
        self.assertNotEqual(R.prove(p, rp, 60)["status"], "proved")

    def test_exact_division(self):
        for d in (2, 3, 7, 25, 100):
            o, M, s = R._magic(d, -300, 300)
            for x in range(-300, 301):
                self.assertEqual(((x + o) * M >> s) - o // d, x // d)

    def test_straight_c_mentions_every_output(self):
        p = parse_file(FILES[0])
        rp = R.compile_rules(p)
        c = R.c_straight(rp, "f")
        for i in range(len(rp.out)):
            self.assertIn(f"y[{i}] =", c)



def _refix_crc(data: bytes) -> bytes:
    return data[:-4] + struct.pack("<I", zlib.crc32(data[:-4]) & 0xFFFFFFFF)


def _iface(prog) -> str:
    return f"{interface_hash(codec.input_labels(prog), codec.output_labels(prog)):08x}"


class TestRuleTableFormat(unittest.TestCase):
    def test_roundtrip(self):
        for f in FILES:
            p = parse_file(f)
            rp = R.compile_rules(p)
            back = R.from_rtable(R.to_rtable(rp, p), p)
            self.assertEqual((back.n_in, back.n_regs, back.code, back.consts, back.out),
                             (rp.n_in, rp.n_regs, [tuple(c) for c in rp.code], rp.consts, rp.out))

    def test_refused(self):
        heater = parse_file(os.path.join(ROOT, "projects", "thermal_guard", "heater.gn"))
        sense = parse_file(os.path.join(ROOT, "projects", "thermal_guard", "sense.gn"))
        data = R.to_rtable(R.compile_rules(heater), heater)
        with self.assertRaisesRegex(ValueError, "another module"):
            R.from_rtable(data, sense)
        bad = bytearray(data)
        bad[30] ^= 1
        with self.assertRaisesRegex(ValueError, "CRC"):
            R.from_rtable(bytes(bad), heater)
        with self.assertRaises(ValueError):
            R.from_rtable(data[:-8], heater)
        bad = bytearray(data)
        bad[24 + 2:24 + 4] = struct.pack("<h", 30000)  # first op writes register 30000: index out of range
        with self.assertRaisesRegex(ValueError, "out of range"):
            R.from_rtable(_refix_crc(bytes(bad)), heater)


HOST_GCC = os.environ.get("GANGLION_GCC") or shutil.which("gcc") or r"D:/develop/HW/RP2040/Tools/mingw32/bin/gcc.exe"
RT = os.path.join(ROOT, "ganglion", "runtime")


@unittest.skipUnless(os.path.exists(HOST_GCC) or shutil.which(HOST_GCC), "no host gcc")
class TestRuleInterpreterC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.exe = os.path.join(cls.d, "gn_rcli.exe")
        r = subprocess.run([HOST_GCC, "-O2", "-Wall", "-Wextra", "-o", cls.exe, os.path.join(RT, "gn_rules.c"),
                            os.path.join(RT, "gn_rcli.c")], capture_output=True, text=True)
        assert r.returncode == 0 and "warning" not in r.stderr, r.stderr

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, True)

    def run_table(self, data, iface, rows):
        path = os.path.join(self.d, "t.gnr")
        with open(path, "wb") as f:
            f.write(data)
        stdin = "\n".join(" ".join(map(str, r)) for r in rows) + "\n"
        r = subprocess.run([self.exe, path, iface], input=stdin, capture_output=True, text=True)
        return r.returncode, r.stdout

    def test_same_as_rules(self):
        rng = random.Random(3)
        for f in FILES:
            p = parse_file(f)
            rp = R.compile_rules(p)
            rows, want = [], []
            for _ in range(300):
                inp = {v.name: rng.choice(domain(v.type)) for v in p.inputs}
                st = {v.name: rng.choice(domain(v.type)) for v in p.states}
                x = codec.encode(p, inp, st)
                rows.append(x)
                out, nxt = interp.step(p, inp, st)
                want.append(codec.encode_outputs(p, out, nxt))
            code, out = self.run_table(R.to_rtable(rp, p), _iface(p), rows)
            self.assertEqual(code, 0, out)
            self.assertEqual([[int(v) for v in ln.split()] for ln in out.strip().splitlines()], want, f)

    def test_refused_by_the_loader(self):
        p = parse_file(os.path.join(ROOT, "projects", "thermal_guard", "heater.gn"))
        rp = R.compile_rules(p)
        data = R.to_rtable(rp, p)
        cases = {"-6": (data, "12345678")}  # another slot's interface
        bad = bytearray(data)
        bad[40] ^= 4
        cases["-5"] = (bytes(bad), _iface(p))  # corrupt byte
        bad = bytearray(data)
        bad[24 + 2:24 + 4] = struct.pack("<h", 30000)
        cases["-8"] = (_refix_crc(bytes(bad)), _iface(p))  # register out of range (CRC fixed)
        bad = bytearray(data)
        bad[10:12] = struct.pack("<H", 5000)
        cases["-7"] = (_refix_crc(bytes(bad)), _iface(p))  # more registers than the slot's scratch
        for want, (d, iface) in cases.items():
            code, out = self.run_table(d, iface, [[0] * rp.n_in])
            self.assertEqual(code, 3, want)
            self.assertIn(f"REFUSED {want}", out)

    def test_any_well_formed_program_runs(self):
        # garbage programs: valid indices, any constants - wrong values allowed, a crash is not
        rng = random.Random(4)
        p = parse_file(os.path.join(ROOT, "projects", "thermal_guard", "heater.gn"))
        rp = R.compile_rules(p)
        for _ in range(20):
            q = copy.deepcopy(rp)
            q.consts = [rng.choice([0, 1, 31, -1, 2**31 - 1, -2**31, rng.randint(-2**31, 2**31 - 1)])
                        for _ in q.consts]
            for i, (op, d, a, b) in enumerate(q.code):
                if R.OPS[op] == "DIVF":
                    q.consts[b + 2] = rng.randint(0, 31)
            self.assertTrue(R.well_formed(q))
            rows = [[rng.randint(-2**31, 2**31 - 1) for _ in range(q.n_in)] for _ in range(50)]
            code, out = self.run_table(R.to_rtable(q, p), _iface(p), rows)
            self.assertEqual(code, 0, out)
            self.assertEqual(len(out.strip().splitlines()), 50)


if __name__ == "__main__":
    unittest.main()
