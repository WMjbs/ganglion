"""Cycles per BMS tick on an emulated Cortex-M0+ (the RP2040 core, unicorn + cycle model, arm-none-eabi-gcc -O2):
every module's proved network baked into C, against the same rules as if/else.  min == max means the time does
not depend on the input - the tick takes the same time for a full, empty, hot or faulty pack.

    python examples/bms/m0_cycles.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

import numpy as np  # noqa: E402

from ganglion import mcubench  # noqa: E402
from ganglion import system as S  # noqa: E402


def main() -> int:
    s = S.parse_system(os.path.join(HERE, "bms.gns"))
    nets = S.compile_modules(s)
    tot = {"net_min": 0, "net_max": 0, "rules_min": 0, "rules_max": 0, "bytes": 0}
    print(f"{'module':<9} {'neurons':>7} {'network cycles':>15} {'if/else cycles':>15} {'net bytes':>9}  checked")
    bad = 0
    for m in s.order:
        prog, net = s.modules[m].prog, nets[m]
        vecs = None
        if s.modules[m].open:  # no rules: the expected outputs are the clamped network's own
            X, _ = mcubench.vectors(prog, n=300)
            vecs = (X, [list(map(int, y)) for y in net.forward(np.array(X, dtype=np.int64))])
        r = mcubench.run(prog, net, n=300, vecs=vecs)
        bad += r["net"]["bad"] + (0 if s.modules[m].open else r["rules"]["bad"])
        rules = "-" if s.modules[m].open else f"{r['rules']['min']}..{r['rules']['max']}"
        print(f"{m:<9} {net.neuron_count():>7} {r['net']['min']:>7}..{r['net']['max']:<7} {rules:>15} "
              f"{r['net']['bytes']:>9}  {r['vectors']} inputs, {r['net']['bad']} wrong")
        tot["net_min"] += r["net"]["min"]
        tot["net_max"] += r["net"]["max"]
        if not s.modules[m].open:
            tot["rules_min"] += r["rules"]["min"]
            tot["rules_max"] += r["rules"]["max"]
        tot["bytes"] += r["net"]["bytes"]
    print(f"{'total':<9} {sum(n.neuron_count() for n in nets.values()):>7} "
          f"{tot['net_min']:>7}..{tot['net_max']:<7} {tot['rules_min']:>7}..{tot['rules_max']:<7} {tot['bytes']:>9}")
    us = tot["net_max"] / 133
    print(f"\none tick at 133 MHz: {us:.1f} us for the networks (every module), "
          f"{'the same for every input' if tot['net_min'] == tot['net_max'] else 'input-dependent'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
