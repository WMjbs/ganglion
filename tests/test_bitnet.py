"""Bit network (ganglion/bitnet.py, experimental output form): its mirror ReLU network is proved equal to the
rules, and the generated C agrees with the interpreter on an emulated Cortex-M0+ (skipped without the toolchain)."""
import os
import sys
import unittest

from ganglion import bitnet
from ganglion.parser import parse, parse_file
from ganglion.verify import verify

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "mcu"))


def _have_arm():
    try:
        import unicorn, capstone, elftools  # noqa: F401
    except ImportError:
        return False
    from ganglion.mcubench import ARM_GCC
    return os.path.exists(ARM_GCC)


class TestBitnet(unittest.TestCase):
    def test_mirror_is_exact(self):
        for f in ["examples/parking.gn", "examples/traffic_light.gn"]:
            p = parse_file(os.path.join(ROOT, f))
            inner, keys, T = bitnet.prepare(p, prove=False)
            self.assertTrue(verify(inner, bitnet.mirror(T)).ok, f)

    @unittest.skipUnless(_have_arm(), "arm-none-eabi-gcc / unicorn not installed")
    def test_c_agrees_on_m0plus(self):
        from ganglion import mcubench
        from many_rules import make
        for p in [parse_file(os.path.join(ROOT, "examples/parking.gn")), parse(make(8))]:
            r = mcubench.run(p, source=bitnet.module_c(p), n=300)
            self.assertEqual(r["net"]["bad"], 0, p.name)
            self.assertEqual(r["net"]["mean"], r["net"]["max"], "bit network must be constant time")


if __name__ == "__main__":
    unittest.main()
