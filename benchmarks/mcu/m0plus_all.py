import glob, os, re, sys, json
G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path.insert(0, G)
from ganglion.parser import parse_file
from ganglion import mcubench, cexport
files = sorted(glob.glob(G + "/examples/*.gn")) + sorted(glob.glob(G + "/benchmarks/problems/*/*.gn"))
for f in files:
    if not re.search(r"(?m)^[ \t]*ganglion[ \t]", open(f, encoding="utf-8").read()):
        continue
    p = parse_file(f)
    row = dict(p=os.path.basename(f)[:-3])
    try:
        h = cexport.hybrid(p)
        row.update(inner_neurons=h[2].neuron_count(), inner_params=h[2].param_count(), terms=len(h[1]))
        r = mcubench.run(p, hybrid_parts=h, n=500)
        row.update(vectors=r["vectors"], net=r["net"], rules=r["rules"])
    except Exception as e:
        row["error"] = repr(e)[:300]
    print(json.dumps(row), flush=True)
