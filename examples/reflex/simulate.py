"""Closed loop on the PC: brain (AI-written weights) + proven reflexes control a simulated room.

    python examples/reflex/simulate.py                         # brain.json
    python examples/reflex/simulate.py --brain brain_bad.json  # the brain with a sign error
    add --c to also run the trace through the generated C (network and if/else wiring)

First the system is proved (modules + asserts), then run tick by tick through the specification (rules) and
the networks side by side."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from ganglion import system as S  # noqa: E402


def adc_of(temp: float) -> int:
    return max(0, min(255, round((temp + 10) * 4)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default="brain.json")
    ap.add_argument("--ticks", type=int, default=240)
    ap.add_argument("--c", action="store_true")
    ap.add_argument("--gcc", default="gcc")
    a = ap.parse_args()

    s = S.parse_system(os.path.join(HERE, "reflex.gns"), nets={"brain": os.path.join(HERE, a.brain)})
    nets = S.compile_modules(s)
    print(f"brain weights: {a.brain}")
    mods = S.prove(s, nets)
    print("modules: " + ", ".join(f"{p.module} {'OK' if p.ok else 'FAIL'}" for p in mods))
    for x in s.asserts:
        r = S.prove_assert(s, x)
        dep = [m for m in r.opened if s.modules[m].open]
        how = "any brain" if r.ok and not dep else "this brain" if r.ok else "FAILS"
        print(f"  assert {x.name:<16} {'PROVED' if r.ok else 'NOT PROVED':<10} ({how})")

    room, outside = 14.0, 8.0
    st_r, st_n = S.initial_states(s), S.initial_states(s)
    ref, eng = S.rules_engine(s), S.net_engine(s, nets)
    ticks, outs, mismatches, violations = [], [], 0, 0
    setpoint = 20
    for t in range(a.ticks):
        event = ""
        sun = 1.0 if 20 <= t < 32 else 0.0
        if t == 20:
            event = "sunshine through the window (+heat for 12 ticks)"
        if t == 60:
            setpoint, event = 24, "setpoint 20 -> 24"
        reset = t in (150, 151, 152)
        if t == 150:
            event = "reset pressed"
        adc = adc_of(room)
        if t >= 210:
            adc = 0
            if t == 210:
                event = "sensor wire broken"
        ext = {"adc": adc, "setpoint": setpoint, "reset": reset}
        out_r, st_r, _ = S.tick(s, ref, ext, st_r)
        out_n, st_n, _ = S.tick(s, eng, ext, st_n)
        mismatches += (out_n, st_n) != (out_r, st_r)
        ticks.append(ext)
        outs.append(out_r)
        o = out_r
        # the safety asserts, checked on the real trace too
        violations += (o["alarm"] and o["heat"]) or (o["temp"] >= 45 and o["heat"]) or (o["fault"] and o["heat"])

        fan_k = {"off": 0.02, "low": 0.03, "high": 0.10}[o["fan"]]
        room += 0.2 * o["heat"] + sun - fan_k * (room - outside)
        if t % 10 == 0 or event or (o["alarm"] and not outs[-2]["alarm"] if len(outs) > 1 else False):
            bar = "#" * max(0, int(room - 5))
            print(f"t={t:3d} room {room:5.1f}C sensed {o['temp']:3d} set {setpoint} heat {o['heat']:2d} "
                  f"fan {o['fan']:<4} {'ALARM' if o['alarm'] else '     '} |{bar:<45}| {event}")

    print(f"\n{len(ticks)} ticks: network vs specification mismatches = {mismatches}, "
          f"safety violations on the trace = {violations}")
    if a.c:
        net_rows, rule_rows = S.run_c(s, nets, ticks, gcc=a.gcc)
        want = [S.encode_system_outputs(s, x) for x in outs]
        print(f"C build: network {'==' if net_rows == want else '!='} specification, "
              f"if/else wiring {'==' if rule_rows == want else '!='} specification, {len(ticks)} ticks")
        mismatches += (net_rows != want) + (rule_rows != want)
    return 0 if mismatches == 0 and violations == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
