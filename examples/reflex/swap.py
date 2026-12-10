"""One build, many brains: the reflex system compiled ONCE for the fixed executor, then the brain swapped as
a weight table (.gnt) at start-up - no recompiling.  Each brain drives the simulated room in a closed loop.

    python examples/reflex/swap.py

Brains: the good one, the one with a sign error, Codex's, and random garbage tables (huge weights, any
shape).  The safety asserts were proved for ANY brain weights and the brain's clamp is in the fixed C code,
so no table can break them - only the brain's own goal (no_overshoot) depends on the table.  A corrupt table
and a table for another module are refused at load time."""
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from ganglion import system as S  # noqa: E402
from ganglion.network import Network  # noqa: E402
from ganglion.table import to_table  # noqa: E402

sys.path.insert(0, HERE)
from simulate import adc_of  # noqa: E402

SAFETY = ["trip_cuts_heat", "hot_cuts_heat", "fault_cuts_heat", "alarm_fan"]


def random_brain(rng) -> Network:
    big = rng.choice([10 ** 3, 10 ** 9, 2 ** 62])
    widths = [2] + [rng.randint(1, 16) for _ in range(rng.randint(0, 3))] + [1]
    layers = [{"W": [[rng.randint(-big, big) for _ in range(a)] for _ in range(b)],
               "b": [rng.randint(-big, big) for _ in range(b)], "relu": k < len(widths) - 2}
              for k, (a, b) in enumerate(zip(widths, widths[1:]))]
    return Network.from_dict({"format": "ganglion-net/0.1", "inputs": ["temp", "setpoint"], "outputs": ["power"],
                              "layers": layers})


def closed_loop(s, exe, tables, ticks=240):
    """Drive the built system tick by tick from the room simulation (the same scenario as simulate.py)."""
    p = subprocess.Popen([exe] + [f"{m}={f}" for m, f in tables.items()], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    room, outside, setpoint = 14.0, 8.0, 20
    stats = {"peak": room, "overshoot": 0, "violations": 0, "heat_ticks": 0}
    try:
        for t in range(ticks):
            sun = 1.0 if 20 <= t < 32 else 0.0
            if t == 60:
                setpoint = 24
            ext = {"adc": 0 if t >= 210 else adc_of(room), "setpoint": setpoint, "reset": t in (150, 151, 152)}
            p.stdin.write(" ".join(map(str, S.encode_system_inputs(s, ext))) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if line.startswith("REFUSED") or not line:
                return line.strip() or f"exit {p.wait()}"
            o = S.decode_system_outputs(s, [int(x) for x in line.split("|")[0].split()])
            env = {**ext, **o}
            stats["violations"] += sum(not S.eval_cond(a.cond, env) for a in s.asserts if a.name in SAFETY)
            stats["overshoot"] += o["heat"] > 0 and o["temp"] > setpoint + 1
            stats["heat_ticks"] += o["heat"] > 0
            fan_k = {"off": 0.02, "low": 0.03, "high": 0.10}[o["fan"]]
            room += 0.2 * o["heat"] + sun - fan_k * (room - outside)
            stats["peak"] = max(stats["peak"], room)
    finally:
        p.stdin.close()
        p.wait()
    return stats


def main() -> int:
    wd = tempfile.mkdtemp(prefix="gn_swap_")
    s = S.parse_system(os.path.join(HERE, "reflex.gns"))
    nets = S.compile_modules(s)
    assert all(p.ok for p in S.prove(s, nets)), "modules not proved"
    exe = S.build_c(s, nets, table=True, workdir=wd)
    print(f"built once: {exe}")

    def put(name, data):
        path = os.path.join(wd, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    base = {m: put(f"{m}.gnt", b) for m, b in S.module_tables(s, nets).items()}
    brains = {n: put(n.replace(".json", ".gnt"), to_table(Network.load(os.path.join(HERE, n))))
              for n in ("brain.json", "brain_bad.json", "brain_codex.json")}
    rng = random.Random(2026)
    for i in range(5):
        brains[f"random #{i}"] = put(f"random{i}.gnt", to_table(random_brain(rng), elem=8))
    with open(brains["brain.json"], "rb") as f:
        corrupt = bytearray(f.read())
    corrupt[25] ^= 0x40
    brains["brain.gnt, one bit flipped"] = put("corrupt.gnt", bytes(corrupt))
    brains["sensor.gnt in the brain slot"] = base["sensor"]

    print(f"\n{'brain table':<30} {'peak room':>9} {'heating':>8} {'overshoot':>9} {'safety violations':>18}")
    bad = 0
    for name, path in brains.items():
        r = closed_loop(s, exe, {**base, "brain": path})
        if isinstance(r, str):
            print(f"{name:<30} {r}")
            continue
        bad += r["violations"]
        print(f"{name:<30} {r['peak']:8.1f}C {r['heat_ticks']:>8} {r['overshoot']:>9} {r['violations']:>18}")
    print(f"\nsafety violations over all brains: {bad} (the asserts hold for ANY brain table)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
