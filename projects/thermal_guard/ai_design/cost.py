"""M0+ cost of the accepted designs: rules as if/else C, straight C and rule table; weights as the weight table.
    PYTHONPATH=../../.. python cost.py"""
import itertools
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, G)
sys.path.insert(0, os.path.join(G, "benchmarks", "b_exp"))
sys.path.insert(0, os.path.join(G, "benchmarks", "mcu"))
from ganglion import mcubench, system as S  # noqa: E402
from ganglion.optimize import compile_best  # noqa: E402
from ganglion.parser import parse_file  # noqa: E402
from ganglion.ruletable import compile_rules  # noqa: E402
from ganglion.table import best_table  # noqa: E402
from table_m0 import table_source  # noqa: E402
from three_way import rules_source, straight_source  # noqa: E402


def vecs_for(net, n=1000):
    rng = random.Random(0)
    X = [[rng.randint(0, 300), rng.choice([0] + list(range(150, 281))), rng.randint(0, 1), rng.randint(0, 20)]
         for _ in range(n)]
    Y = [[int(v) for v in net.forward(x)] for x in X]
    return X, Y


rows = []
for d in sorted(os.listdir(os.path.join(HERE, "runs"))):
    rd = os.path.join(HERE, "runs", d)
    if os.path.exists(os.path.join(rd, "heater.gn")):
        p = parse_file(os.path.join(rd, "heater.gn"))
        net = compile_best(p)
        rp = compile_rules(p)
        vecs = vecs_for(net)
        a = mcubench.run(p, net, vecs=vecs)
        s = mcubench.run(p, net, vecs=vecs, source=straight_source(p, net, rp))
        b = mcubench.run(p, net, vecs=vecs, source=rules_source(p, net, rp))
        row = {"run": d, "if_else": a["rules"], "straight": s["net"], "ruletab": b["net"],
               "ruletab_bytes": rp.size_bytes(), "compiled_net": net.neuron_count()}
    else:
        p = parse_file(os.path.join(HERE, "heater_open.gn"))
        raw = S.Network.load(os.path.join(rd, "heater.json")) if hasattr(S, "Network") else None
        from ganglion.network import Network
        raw = Network.load(os.path.join(rd, "heater.json"))
        net = S.guard(p, raw)
        tab = best_table(p, net)
        vecs = vecs_for(net)
        c = mcubench.run(p, net, vecs=vecs, source=table_source(p, net, tab))
        row = {"run": d, "weights": c["net"], "table_bytes": len(tab), "neurons": raw.neuron_count(),
               "neurons_with_clamp": net.neuron_count()}
    rows.append(row)
    print(json.dumps(row), flush=True)
with open(os.path.join(HERE, "cost.jsonl"), "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
