"""C export: the generated C (network and if/else) must match the interpreter, on the host compiler and on an
emulated Cortex-M0+.  Skipped when the toolchains are not installed."""
import os
import shutil
import unittest

from ganglion.compiler import compile_program
from ganglion.parser import parse_file

ROOT = os.path.join(os.path.dirname(__file__), "..")
HOST_GCC = os.environ.get("GANGLION_GCC") or shutil.which("gcc") or r"D:/develop/HW/RP2040/Tools/mingw32/bin/gcc.exe"


def _have_host():
    return os.path.exists(HOST_GCC) or shutil.which(HOST_GCC or "") is not None


def _have_arm():
    try:
        import unicorn, capstone, elftools  # noqa: F401
    except ImportError:
        return False
    from ganglion.mcubench import ARM_GCC
    return os.path.exists(ARM_GCC)


FILES = ["examples/parking.gn", "examples/traffic_light.gn",
         "benchmarks/problems/cold_storage_fee/cold_storage_fee.gn",          # x*y*z, rounding-up division
         "benchmarks/problems/margin_collateral/margin_collateral_v3.gn"]     # product into rounding division


class TestExport(unittest.TestCase):
    def test_deep_bit_network_is_refused_not_overflowed(self):
        # interval arithmetic cannot bound the bit-by-bit product network inside int64: export must refuse
        from ganglion import cexport
        p = parse_file(os.path.join(ROOT, "benchmarks/problems/textile_roll_invoice/textile_roll_invoice.gn"))
        with self.assertRaises(ValueError):
            cexport.module_c(p, compile_program(p))

    def test_hybrid_refuses_an_unproved_inner_network(self):
        from ganglion import cexport
        p = parse_file(os.path.join(ROOT, "examples/parking.gn"))
        inner, keys, net = cexport.hybrid(p)
        import ganglion.optimize as opt
        real = opt.compile_best
        try:
            def broken(q, search=0.0):
                n = real(q)
                n.layers[-1].b[0] += 1
                return n
            opt.compile_best = broken
            with self.assertRaises(ValueError):
                cexport.hybrid(p)
        finally:
            opt.compile_best = real

    @unittest.skipUnless(_have_host(), "no host C compiler")
    def test_host_c_matches_interpreter(self):
        from ganglion import cbench, cexport
        for f in FILES:
            with self.subTest(f=f):
                p = parse_file(os.path.join(ROOT, f))
                r = cbench.run(p, None, gcc=HOST_GCC, reps=1, hybrid_parts=cexport.hybrid(p))
                self.assertEqual(r["code"], 0, r["out"])
                self.assertIn("bad_net 0 bad_rules 0", r["out"])

    @unittest.skipUnless(_have_arm(), "no arm-none-eabi-gcc / unicorn")
    def test_cortex_m0plus_matches_interpreter(self):
        from ganglion import cexport, mcubench
        for f in FILES:
            with self.subTest(f=f):
                p = parse_file(os.path.join(ROOT, f))
                r = mcubench.run(p, hybrid_parts=cexport.hybrid(p), n=300)
                self.assertEqual(r["net"]["bad"], 0)
                self.assertEqual(r["rules"]["bad"], 0)
                # branch-free: the network takes the same cycles on every input without library calls
                if not r["helpers"]:
                    self.assertEqual(r["net"]["min"], r["net"]["max"])


if __name__ == "__main__":
    unittest.main()
