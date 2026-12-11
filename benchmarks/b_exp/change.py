"""B experiment, requirement changes: what each deployment has to rebuild and re-check.

  C1 (constant): R3's window 20 -> 15 ticks (rise_watch: timer int[0..14], timer >= 14)
  C2 (structure): new sensor fault, a jump of more than 15 degrees in one tick (sense gets a state)

For each changed module: the rules-level module proof (the same work whatever the deployment), then per deployment
the artifact that changes and the check that the artifact is the rules:
  if/else C / straight C - new firmware code (a rebuild and reflash); equivalence of C and rules (CBMC or tests)
  rule table             - new program data only; Z3 proof that program = rules (ruletable.prove)
  weight table           - new network (compile) and table only; proof that network = rules (verify / symbolic)

    PYTHONPATH=. python benchmarks/b_exp/change.py"""
import json
import os
import sys
import time

G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, G)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ganglion.parser import parse as parse_text  # noqa: E402
from ganglion.optimize import compile_best  # noqa: E402
from ganglion import ruletable as R  # noqa: E402
from ganglion.symbolic import _space, symbolic_verify  # noqa: E402
from ganglion.table import best_table  # noqa: E402
from ganglion.verify import verify  # noqa: E402

TG = os.path.join(G, "projects", "thermal_guard")


def src(name):
    with open(os.path.join(TG, name + ".gn"), encoding="utf-8") as f:
        return f.read()


C1 = src("rise_watch").replace("int[0..19] = 0", "int[0..14] = 0").replace("timer >= 19", "timer >= 14")
C2 = src("sense").replace("output sensor_bad : bool", "state  last       : int[0..300] = 20\noutput sensor_bad : bool") \
    .replace("rule reading < 5 || reading > 295 -> sensor_bad = true",
             "rule reading < 5 || reading > 295 -> sensor_bad = true, last = reading\n"
             "rule reading - last > 15 || last - reading > 15 -> sensor_bad = true, last = reading") \
    .replace("rule reading >= 290               -> hot = true",
             "rule reading >= 290               -> hot = true, last = reading\nelse -> last = reading")


def timed(f, *a, **k):
    t = time.time()
    out = f(*a, **k)
    return out, round(time.time() - t, 2)


def net_proof(p, net):
    if _space(p) <= 10 ** 6:
        rep = verify(p, net)
        return "proved" if rep.ok and rep.exhaustive else rep.summary()
    return symbolic_verify(p, net).status


def measure(label, text, before):
    p = parse_text(text)
    p0 = parse_text(before)
    rp0, rp = R.compile_rules(p0), R.compile_rules(p)
    rp_proof, t_rp = timed(R.prove, p, rp)
    net0 = compile_best(p0)
    net, t_net = timed(compile_best, p)
    tab0, tab = best_table(p0, net0), best_table(p, net)
    net_ok, t_net_proof = timed(net_proof, p, net)
    d0, d1 = R.c_program(rp0, "P").encode(), R.c_program(rp, "P").encode()
    row = {"change": label, "module": p.name,
           "ruletab": {"ops": [len(rp0.code), len(rp.code)], "bytes": [rp0.size_bytes(), rp.size_bytes()],
                       "same_layout": rp0.n_in == rp.n_in and len(rp0.out) == len(rp.out),
                       "proof": rp_proof["status"], "proof_s": rp_proof["seconds"]},
           "weights": {"neurons": [net0.neuron_count(), net.neuron_count()], "bytes": [len(tab0), len(tab)],
                       "compile_s": t_net, "proof": net_ok, "proof_s": t_net_proof},
           "changed_data": d0 != d1}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


if __name__ == "__main__":
    measure("C1 window 20->15", C1, src("rise_watch"))
    measure("C2 jump fault", C2, src("sense"))
