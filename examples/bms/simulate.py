"""A 4-cell Li-ion pack, closed loop: the BMS (12 small networks) drives a simulated pack through a day.

    python examples/bms/simulate.py                 # Codex's charging strategy, rules and networks side by side
    python examples/bms/simulate.py --brain charger_reckless.json
    python examples/bms/simulate.py --swap          # one C build, every brain swapped in as a weight table

The pack: four cells with slightly different capacities and starting charge (so one cell fills first), an
open-circuit-voltage curve, internal resistance, I^2 R heating and an ambient temperature.  The day:
charge at 25 C -> unplug, 8 A load, a short circuit, reset -> drained to under-voltage -> plugged in in a
freezing garage -> left in the sun (over-temperature) -> cooled, reset, charged again.

Every tick the system runs twice, as the rules (if/else) and as the proved networks; they must agree.  The
safety asserts are also checked on the actual trace, and the true cell voltages are watched."""
import argparse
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

DT = 10.0  # seconds per tick
TICKS = 1800  # 5 hours
SAFETY = ["no_overvoltage_charge", "near_full_limited", "no_cold_charge", "no_hot_charge", "warm_charge_limited",
          "fault_stops_charge", "uv_stops_discharge", "oc_stops_charge", "oc_stops_discharge"]
OCV = [(0.0, 2.70), (0.05, 3.25), (0.10, 3.45), (0.50, 3.70), (0.90, 4.05), (1.00, 4.20)]


def ocv(soc: float) -> float:
    if soc >= 1.0:
        return 4.20 + (soc - 1.0) * 4.0  # overcharge: the voltage climbs fast
    if soc <= 0.0:
        return 2.70 + soc * 4.0
    for (s0, v0), (s1, v1) in zip(OCV, OCV[1:]):
        if soc <= s1:
            return v0 + (v1 - v0) * (soc - s0) / (s1 - s0)


class Pack:
    def __init__(self):
        self.cap = [2.50, 2.42, 2.55, 2.47]  # Ah
        self.soc = [0.12, 0.15, 0.10, 0.13]
        self.r = 0.025  # ohm per cell
        self.temp = 25.0

    def volts(self, i: float) -> list:
        return [ocv(s) + i * self.r for s in self.soc]

    def step(self, i: float, ambient: float) -> None:
        for k in range(4):
            self.soc[k] += i * DT / 3600 / self.cap[k]
        self.temp += (0.0002 * i * i - 0.0015 * (self.temp - ambient)) * DT


def day(t: int) -> dict:
    """What the world does at tick t: plug (charger connected), load (A), ambient (C), reset, event text."""
    m = t * DT / 60  # minutes
    at = lambda x: x <= m < x + DT / 60  # noqa: E731  (the tick at minute x)
    w = {"plug": True, "load": 0.0, "ambient": 25.0, "reset": False, "short": False, "event": ""}
    if at(0):
        w["event"] = "plugged in at 25 C"
    if 60 <= m < 130:
        w["plug"], w["load"] = False, 8.0
        if at(60):
            w["event"] = "unplugged, 8 A load"
    if at(70):
        w["short"], w["event"] = True, "SHORT CIRCUIT (one sample of -40 A)"
    if at(75):
        w["reset"], w["event"] = True, "reset pressed"
    if 100 <= m < 160:
        w["ambient"] = -8.0
        if at(100):
            w["event"] = "moved to a freezing garage (-8 C)"
    if 100 <= m < 130:
        w["plug"], w["load"] = False, 0.0
    if at(130):
        w["event"] = "plugged in, in the garage"
    if 160 <= m < 220 and at(160):
        w["event"] = "garage heater on (15 C)"
    if 160 <= m < 220:
        w["ambient"] = 15.0
    if 220 <= m < 250:
        w["ambient"] = 75.0
        if at(220):
            w["event"] = "left in the sun (75 C)"
    if at(250):
        w["event"] = "back inside (25 C)"
    if at(270):
        w["reset"], w["event"] = True, "reset pressed"
    return w


def sense(pack: Pack, i: float, w: dict, t: int) -> dict:
    vs = [max(250, min(430, round(v * 100))) for v in pack.volts(i)]
    cur = -40 if w["short"] else i
    return {"v1": vs[0], "v2": vs[1], "v3": vs[2], "v4": vs[3], "temp": max(-20, min(80, round(pack.temp))),
            "current": max(-30, min(30, round(cur))), "reset": w["reset"]}


def run(step, verbose=True, label="") -> dict:
    """Closed loop; step(ext) -> outputs dict (or a string = refused)."""
    pack = Pack()
    i = 0.0
    st = {"violations": 0, "v_peak": 0.0, "charged_ah": 0.0, "first_full": None, "events": []}
    for t in range(TICKS):
        w = day(t)
        ext = sense(pack, i, w, t)
        o = step(ext)
        if isinstance(o, str):
            return o
        env = {**ext, **o}
        bad = [a.name for a in SYS.asserts if a.name in SAFETY and not S.eval_cond(a.cond, env)]
        prev = st.get("fault", "none")
        st["fault"] = o["fault"]
        st["violations"] += len(bad)
        charge = o["ichg"] * 0.5 if w["plug"] else 0.0
        load = w["load"] if o["dsg"] else 0.0
        i = charge - load
        pack.step(i, w["ambient"])
        st["v_peak"] = max(st["v_peak"], max(ocv(x) for x in pack.soc))  # open-circuit: the real overcharge measure
        st["charged_ah"] += charge * DT / 3600
        if st["first_full"] is None and t * DT < 3600 and max(pack.soc) >= 0.98:
            st["first_full"] = t
        if verbose and (t % 60 == 0 or w["event"] or bad or (t and o["fault"] != prev)):
            soc = " ".join(f"{100 * s:3.0f}" for s in pack.soc)
            print(f"{t * DT / 60:5.0f} min {w['event'] or ('fault -> ' + o['fault'] if t and o['fault'] != prev else ''):<34.34} cells[{soc}]% vmax {o['vmax'] / 100:.2f} "
                  f"vmin {o['vmin'] / 100:.2f} {pack.temp:5.1f}C  I {i:+5.1f}A  chg {o['ichg']:2d} "
                  f"dsg {'on ' if o['dsg'] else 'off'} {o['fault']:<4} {'VIOLATES ' + ','.join(bad) if bad else ''}")
    return st


def python_step(s, nets):
    """Rules and networks side by side; returns the rules' outputs and counts disagreements."""
    st_r, st_n = S.initial_states(s), S.initial_states(s)
    ref, eng = S.rules_engine(s), S.net_engine(s, nets)
    count = {"mismatch": 0}

    def step(ext):
        nonlocal st_r, st_n
        out_r, st_r, _ = S.tick(s, ref, ext, st_r)
        out_n, st_n, _ = S.tick(s, eng, ext, st_n)
        count["mismatch"] += (out_n, st_n) != (out_r, st_r)
        return out_r
    return step, count


def c_step(s, exe, tables):
    p = subprocess.Popen([exe] + [f"{m}={f}" for m, f in tables.items()], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)

    def step(ext):
        p.stdin.write(" ".join(map(str, S.encode_system_inputs(s, ext))) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if line.startswith("REFUSED") or not line:
            return line.strip() or "no output"
        return S.decode_system_outputs(s, [int(x) for x in line.split("|")[0].split()])
    return step, p


def random_brain(rng) -> Network:
    big = rng.choice([10 ** 3, 10 ** 9, 2 ** 62])
    widths = [2] + [rng.randint(1, 16) for _ in range(rng.randint(0, 3))] + [1]
    layers = [{"W": [[rng.randint(-big, big) for _ in range(a)] for _ in range(b)],
               "b": [rng.randint(-big, big) for _ in range(b)], "relu": k < len(widths) - 2}
              for k, (a, b) in enumerate(zip(widths, widths[1:]))]
    return Network.from_dict({"format": "ganglion-net/0.1", "inputs": ["vmax", "temp"], "outputs": ["req"],
                              "layers": layers})


def swap(gcc: str) -> int:
    """One C build (fixed table executor); every brain is a weight table loaded at start-up."""
    global SYS
    wd = tempfile.mkdtemp(prefix="gn_bms_")
    s = SYS = S.parse_system(os.path.join(HERE, "bms.gns"))
    nets = S.compile_modules(s)
    exe = S.build_c(s, nets, gcc=gcc, table=True, workdir=wd)
    print(f"built once: {exe}\n")

    def put(name, data):
        path = os.path.join(wd, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    base = {m: put(f"{m}.gnt", b) for m, b in S.module_tables(s, nets).items()}
    jsons = {n: os.path.join(HERE, n) for n in ("charger_codex.json", "charger_hand.json", "charger_reckless.json")}
    rng = random.Random(7)
    for k in range(5):
        jsons[f"random #{k}"] = os.path.join(wd, f"random{k}.json")
        random_brain(rng).save(jsons[f"random #{k}"])
    brains = {n: put(f"brain{k}.gnt", to_table(Network.load(j), elem=8)) for k, (n, j) in enumerate(jsons.items())}
    job = next(a for a in s.asserts if a.name == "charges_when_empty")

    def does_its_job(path):  # the brain's own requirement, proved for this brain (build refuses it otherwise)
        sb = S.parse_system(os.path.join(HERE, "bms.gns"), nets={"charger": path})
        return S.prove_assert(sb, next(a for a in sb.asserts if a.name == job.name)).ok
    print(f"{'brain table':<24} {'charged':>8} {'full at':>8} {'peak OCV':>9} {'safety violations':>18} "
          f"{'does its job (proof)':>21}")
    total = 0
    for name, path in brains.items():
        step, p = c_step(s, exe, {**base, "charger": path})
        try:
            r = run(step, verbose=False)
        finally:
            p.stdin.close()
            p.wait()
        if isinstance(r, str):
            print(f"{name:<24} {r}")
            continue
        total += r["violations"]
        full = f"{r['first_full'] * DT / 60:.0f} min" if r["first_full"] is not None else "-"
        job_ok = "proved" if does_its_job(jsons[name]) else "NO (build refuses)"
        print(f"{name:<24} {r['charged_ah']:6.2f}Ah {full:>8} {r['v_peak']:8.3f}V {r['violations']:>18} {job_ok:>21}")
    print(f"\nsafety violations over all brains: {total} (proved for ANY charger weights)")
    return 0 if total == 0 else 1


SYS = None


def main() -> int:
    global SYS
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default="charger.json")
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--gcc", default="gcc")
    a = ap.parse_args()
    if a.swap:
        return swap(a.gcc)
    s = SYS = S.parse_system(os.path.join(HERE, "bms.gns"), nets={"charger": os.path.join(HERE, a.brain)})
    nets = S.compile_modules(s)
    proofs = S.prove(s, nets)
    print(f"charging strategy: {a.brain}; modules: "
          f"{sum(p.ok for p in proofs)}/{len(proofs)} proved, {sum(p.neurons for p in proofs)} neurons in all")
    step, count = python_step(s, nets)
    r = run(step)
    full = f"{r['first_full'] * DT / 60:.0f} min" if r["first_full"] is not None else "never"
    print(f"\ncharged {r['charged_ah']:.2f} Ah, first cell full at {full}, peak true cell voltage "
          f"{r['v_peak']:.3f} V (open-circuit)")
    print(f"{TICKS} ticks: networks vs rules mismatches = {count['mismatch']}, "
          f"safety violations on the trace = {r['violations']}")
    return 0 if count["mismatch"] == 0 and r["violations"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
