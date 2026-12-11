"""The if/else C (modules.h) against Ganglion's rule interpreter: every (input, state) of one tick -
2^8 * 3 inputs x 2*2*2*4*4*3 states = 294,912 cases - so the CBMC comparison is about the same logic.
Usage: python diff_test.py <diff_driver.exe>"""
import itertools, os, subprocess, sys
G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, G)
from ganglion.system import parse_system, rules_engine, tick, initial_states

s = parse_system(os.path.join(G, "examples", "elevator", "elevator.gns"))
eng = rules_engine(s)
SERVED, DIR, DOOR = ["none", "floor0", "floor1", "floor2"], ["stop", "up", "down"], ["open", "close"]
cases = list(itertools.product((0, 1), (0, 1), (0, 1), range(4), range(4), range(3),
                               (0, 1), (0, 1), (0, 1), (0, 1), range(3), (0, 1), (0, 1), (0, 1), (0, 1)))
inp = "\n".join(" ".join(map(str, c)) for c in cases) + "\n"
out = subprocess.run([sys.argv[1]], input=inp, capture_output=True, text=True).stdout.split("\n")
bad = 0
for c, line in zip(cases, out):
    st = initial_states(s)
    st["request"] = dict(st["request"], pending0=c[0], pending1=c[1], pending2=c[2], served_floor=SERVED[c[3]])
    st["doors"] = dict(st["doors"], open_ticks=c[4])
    st["drive"] = dict(st["drive"], direction=DIR[c[5]])
    names = ["call0", "call1", "call2", "at_floor", "floor", "door_closed", "obstruct", "overload", "estop"]
    ext = {n: (v if n == "floor" else bool(v)) for n, v in zip(names, c[6:])}
    y, nxt, _ = tick(s, eng, ext, st)
    want = [DIR.index(y["motor"]), DOOR.index(y["door"]), int(y["alarm"]),
            nxt["request"]["pending0"], nxt["request"]["pending1"], nxt["request"]["pending2"],
            SERVED.index(nxt["request"]["served_floor"]), nxt["doors"]["open_ticks"], DIR.index(nxt["drive"]["direction"])]
    got = list(map(int, line.split()))
    if got != want:
        bad += 1
        if bad <= 5:
            print("DIFF", c, "C:", got, "rules:", want)
print(f"{len(cases):,} cases, {bad} differ")
