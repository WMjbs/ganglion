"""The fixed executor on an emulated Cortex-M0+ (RP2040 core): cycles per step for the same network run
(1) baked into C (cexport.net_c), (2) as a weight table through gn_run, against (3) the if/else rules.
Every output is checked against the interpreter; min == max cycles shows the time does not depend on input.

    python benchmarks/mcu/table_m0.py        # writes benchmarks/mcu/table_m0.jsonl and prints a table"""
import json
import os
import re
import sys

G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, G)
from ganglion import mcubench  # noqa: E402
from ganglion import system as S  # noqa: E402
from ganglion.cexport import _cident, io_type, module_c  # noqa: E402
from ganglion.network import Network  # noqa: E402
from ganglion.optimize import compile_best  # noqa: E402
from ganglion.parser import parse_file  # noqa: E402
from ganglion.table import best_table, c_array, to_table  # noqa: E402

RT = os.path.join(G, "ganglion", "runtime")


def table_source(prog, net, table: bytes) -> str:
    """module_c with its baked network renamed, plus the executor and a `_net` that runs the table."""
    name = _cident(prog.name)
    t = io_type(prog)
    base = re.sub(rf"\b{name}_net\b", f"{name}_baked", module_c(prog, net, name))
    with open(os.path.join(RT, "gn_exec.h"), encoding="utf-8") as f:
        head = f.read()
    with open(os.path.join(RT, "gn_exec.c"), encoding="utf-8") as f:
        ex = f.read().replace('#include "gn_exec.h"', "")
    widths = [L.W.shape[0] for L in net.layers]
    maxw = max([len(net.input_labels)] + widths)
    nx, ny = len(net.input_labels), len(net.output_labels)
    import struct
    _, word, nl, ni, no, total, iface = struct.unpack("<BBHHHII", table[4:20])
    return "\n".join([base, head, ex, c_array("tab", table),
                      f"static const gn_table T = {{tab, {total}, {nl}, {ni}, {no}, {maxw}, {word & 15}, {iface}u, "
                      f"{1 if word & 0x10 else 0}}};",
                      f"static int64_t scratch[{2 * maxw}];",
                      f"void {name}_net(const {t} *x, {t} *y) {{",
                      f"    int64_t xi[{nx}], yi[{ny}];",
                      f"    for (int i = 0; i < {nx}; i++) xi[i] = x[i];",
                      "    gn_run(&T, xi, yi, scratch);",
                      f"    for (int i = 0; i < {ny}; i++) y[i] = ({t})yi[i];", "}", ""])


def cases():
    for f in ["examples/thermostat.gn", "examples/parking.gn",
              "benchmarks/problems/stage_lighting/stage_lighting.gn",
              "benchmarks/problems/stock_reservation/stock_reservation.gn"]:
        p = parse_file(os.path.join(G, f))
        yield p.name, p, compile_best(p)
    for f in ["parking", "stage_lighting", "stock_reservation"]:
        p = parse_file(os.path.join(G, "examples/parking.gn" if f == "parking" else
                                    f"benchmarks/problems/{f}/{f}.gn"))
        yield p.name + " (codex net)", p, Network.load(os.path.join(G, f"examples/ai_nets/codex/{f}.json"))
    s = S.parse_system(os.path.join(G, "examples/reflex/reflex.gns"))
    nets = S.compile_modules(s)
    for m in s.order:
        if not s.modules[m].open:
            yield f"reflex.{m}", s.modules[m].prog, nets[m]


def main() -> int:
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table_m0.jsonl")
    rows = []
    with open(out, "w", encoding="utf-8") as fo:
        for label, prog, net in cases():
            tab = to_table(net)  # 64-bit accumulation
            t32 = best_table(prog, net)
            baked = mcubench.run(prog, net, n=500)
            table = mcubench.run(prog, net, n=500, source=table_source(prog, net, tab))
            table32 = mcubench.run(prog, net, n=500, source=table_source(prog, net, t32)) \
                if t32[5] & 0x10 else None
            row = {"program": label, "neurons": net.neuron_count(), "layers": len(net.layers),
                   "table_bytes": len(tab), "elem": tab[5], "vectors": baked["vectors"],
                   "baked": baked["net"], "table": table["net"], "rules": baked["rules"],
                   "table32": table32["net"] if table32 else None,
                   "table_helpers": table["helpers"]}
            rows.append(row)
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            t3 = f"{table32['net']['min']:>6}..{table32['net']['max']:<6}" if table32 else f"{'-':<14}"
            bad = baked['net']['bad'] + table['net']['bad'] + baked['rules']['bad'] + \
                (table32['net']['bad'] if table32 else 0)
            print(f"{label:<30} {row['neurons']:>4}n  baked {baked['net']['mean']:>6.0f}  "
                  f"table64 {table['net']['min']:>7}..{table['net']['max']:<7} table32 {t3} "
                  f"rules {baked['rules']['mean']:>4.0f}  bad {bad}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
