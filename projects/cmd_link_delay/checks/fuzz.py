"""Random runs over the full command range 0..3 (checks/app.gn), a cheap extra check next to the proof,
which uses commands 1..2 only (checks/app2.gn) to keep the state space small.  Finding nothing proves nothing.

    PYTHONPATH=. python projects/cmd_link_delay/checks/fuzz.py ROUND_DIR [runs] [ticks] [seeds]"""
import os
import sys
import tempfile

from ganglion import temporal as T

rnd = os.path.abspath(sys.argv[1])
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
ticks = int(sys.argv[3]) if len(sys.argv) > 3 else 400
seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 5
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "loop.gnv.in"), encoding="utf-8").read()
src = src.replace("../checks/app2.gn", "../checks/app.gn").replace("../checks/", here.replace(os.sep, "/") + "/")
fd, path = tempfile.mkstemp(suffix=".gnv", dir=rnd)
os.close(fd)
try:
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    h = T.parse_harness(path)
    loop = T.Loop(h)
    found = {}
    for seed in range(seeds):
        for k, tr in T.falsify(loop, [p for p in h.props if p.name not in found], runs, ticks, seed).items():
            found[k] = (seed, len(tr))
    for p in h.props:
        print(f"  {'BROKEN' if p.name in found else 'no counterexample'}  {p.name}"
              + (f"  (seed {found[p.name][0]}, {found[p.name][1]} ticks)" if p.name in found else ""))
finally:
    os.remove(path)
