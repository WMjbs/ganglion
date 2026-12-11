"""B experiment: one module, three deployments on an emulated Cortex-M0+ (RP2040 core).

  (1) rules  - the rules baked into if/else C (cexport `{name}_rules`)
  (1') straight - the same rules baked into branch-free straight-line C (constant time, nothing swappable)
  (2) ruletab - the rules as data for one fixed interpreter (ruletable.py + runtime/gn_rules.c)
  (3) weights - the compiled ReLU network as a weight table for one fixed executor (table.py + runtime/gn_exec.c)

Every output is checked against the interpreter's vectors.  Prints cycles (min..max), code bytes of the fixed
part (interpreter / executor), and bytes of the swappable data (program / table).

    PYTHONPATH=. python benchmarks/b_exp/three_way.py [module.gn ...]"""
import glob
import json
import os
import sys

G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, G)
sys.path.insert(0, os.path.join(G, "benchmarks", "mcu"))
from ganglion import mcubench  # noqa: E402
from ganglion.cexport import _cident, io_type, module_c  # noqa: E402
from ganglion.optimize import compile_best  # noqa: E402
from ganglion.parser import parse_file  # noqa: E402
from ganglion.ruletable import c_program, c_straight, compile_rules  # noqa: E402
from ganglion.table import best_table  # noqa: E402
from table_m0 import table_source  # noqa: E402

RT = os.path.join(G, "ganglion", "runtime")


def rules_source(prog, net, rp) -> str:
    name = _cident(prog.name)
    t = io_type(prog)
    base = module_c(prog, net, name).replace(f"{name}_net", f"{name}_baked")
    with open(os.path.join(RT, "gn_rules.h"), encoding="utf-8") as f:
        head = f.read()
    with open(os.path.join(RT, "gn_rules.c"), encoding="utf-8") as f:
        body = f.read().replace('#include "gn_rules.h"', "")
    return "\n".join([base, head, body, c_program(rp, "P"),
                      f"static int32_t regs[{rp.n_regs}];",
                      f"void {name}_net(const {t} *x, {t} *y) {{",
                      f"    int32_t xi[{rp.n_in}], yi[{len(rp.out)}];",
                      f"    for (int i = 0; i < {rp.n_in}; i++) xi[i] = (int32_t)x[i];",
                      "    gn_rules_run(&P, xi, yi, regs);",
                      f"    for (int i = 0; i < {len(rp.out)}; i++) y[i] = ({t})yi[i];", "}", ""])


def straight_source(prog, net, rp) -> str:
    name = _cident(prog.name)
    t = io_type(prog)
    base = module_c(prog, net, name).replace(f"{name}_net", f"{name}_baked")
    return "\n".join([base, c_straight(rp, "straight"),
                      f"void {name}_net(const {t} *x, {t} *y) {{",
                      f"    int32_t xi[{rp.n_in}], yi[{len(rp.out)}];",
                      f"    for (int i = 0; i < {rp.n_in}; i++) xi[i] = (int32_t)x[i];",
                      "    straight(xi, yi);",
                      f"    for (int i = 0; i < {len(rp.out)}; i++) y[i] = ({t})yi[i];", "}", ""])


def code_bytes(res, fn):
    syms = mcubench._symbols(os.path.join(res["dir"], "m.elf"))
    return syms[fn][1] if fn in syms else None


def measure(path, n=1000):
    prog = parse_file(path)
    net = compile_best(prog)
    rp = compile_rules(prog)
    tab = best_table(prog, net)
    vecs = mcubench.vectors(prog, n=n)
    a = mcubench.run(prog, net, vecs=vecs)
    b = mcubench.run(prog, net, vecs=vecs, source=rules_source(prog, net, rp))
    c = mcubench.run(prog, net, vecs=vecs, source=table_source(prog, net, tab))
    s = mcubench.run(prog, net, vecs=vecs, source=straight_source(prog, net, rp))
    return {"module": prog.name, "vectors": a["vectors"],
            "if_else": a["rules"], "straight": s["net"], "straight_code": code_bytes(s, "straight"), "ruletab": b["net"], "weights": c["net"],
            "ruletab_data": rp.size_bytes(), "interp_code": code_bytes(b, "gn_rules_run"),
            "exec_code": code_bytes(c, "gn_run"), "ruletab_ops": len(rp.code),
            "weights_data": len(tab), "neurons": net.neuron_count(),
            "bad": a["rules"]["bad"] + s["net"]["bad"] + b["net"]["bad"] + c["net"]["bad"],
            "helpers": {"ruletab": b["helpers"], "weights": c["helpers"]}}


def main(paths):
    for p in paths:
        r = measure(p)
        f = lambda m: f"{r[m]['min']:>5}..{r[m]['max']:<5}"  # noqa: E731
        print(f"{r['module']:<11} if/else {f('if_else')} straight {f('straight')} ({r['straight_code']} B)  ruletab {f('ruletab')} ({r['ruletab_ops']} ops, "
              f"{r['ruletab_data']} B + {r['interp_code']} B)  weights {f('weights')} ({r['neurons']} n, {r['weights_data']} B + {r['exec_code']} B)  "
              f"bad {r['bad']}", flush=True)
        print(json.dumps(r), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob(os.path.join(G, "projects", "thermal_guard", "*.gn"))))
