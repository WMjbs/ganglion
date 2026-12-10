"""Closed loop on the PC: the heater system (three ganglia) controls a simulated room.

Every tick the room's temperature goes through an 8-bit ADC into the system; the system's heater and fan
outputs drive the room.  The same tick runs through the wired rules (reference) and the wired networks; at the
end the whole trace is also run through the generated C (network and if/else) and compared.

Events: setpoint change, an outside heat source (heater fault in the room) that overheats it, a reset,
a broken sensor wire.

    python examples/heater/simulate.py [--c] [--ticks 260]
"""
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
    ap.add_argument("--ticks", type=int, default=260)
    ap.add_argument("--c", action="store_true", help="also run the trace through the generated C (needs gcc)")
    ap.add_argument("--gcc", default="gcc")
    a = ap.parse_args()

    s = S.parse_system(os.path.join(HERE, "heater.gns"))
    nets = S.compile_modules(s)
    proofs = S.prove(s, nets)
    print("proof: " + ", ".join(f"{p.module} {p.neurons} neurons {'OK' if p.ok else 'FAIL'}" for p in proofs))

    room, outside = 12.0, 8.0
    st_r, st_n = S.initial_states(s), S.initial_states(s)
    ref, eng = S.rules_engine(s), S.net_engine(s, nets)
    ticks, outs, mismatches = [], [], 0
    setpoint = 21
    for t in range(a.ticks):
        event = ""
        if t == 70:
            setpoint, event = 25, "setpoint 21 -> 25"
        leak = 0.0
        if 110 <= t < 150:
            leak = 2.0
            if t == 110:
                event = "outside heat source on (room overheats)"
        if t == 150:
            event = "heat source off"
        reset = t in (185, 186, 187)
        if t == 185:
            event = "reset pressed"
        adc = adc_of(room)
        if t >= 230:
            adc = 0
            if t == 230:
                event = "sensor wire broken"
        ext = {"adc": adc, "setpoint": setpoint, "reset": reset}
        out_r, st_r, _ = S.tick(s, ref, ext, st_r)
        out_n, st_n, _ = S.tick(s, eng, ext, st_n)
        if (out_n, st_n) != (out_r, st_r):
            mismatches += 1
        ticks.append(ext)
        outs.append(out_r)

        # room physics: heater adds heat, losses to outside, fan cools
        fan_k = {"off": 0.02, "low": 0.03, "high": 0.10}[out_r["fan"]]
        room += (0.6 if out_r["heater"] else 0.0) + leak - fan_k * (room - outside)

        if t % 10 == 0 or event:
            bar = "#" * max(0, int(room - 5))
            print(f"t={t:3d} room {room:5.1f}C sensed {out_r['temp']:3d}  set {setpoint}  "
                  f"heater {'ON ' if out_r['heater'] else 'off'} fan {out_r['fan']:<4} "
                  f"{'ALARM' if out_r['alarm'] else '     '} |{bar:<45}| {event}")

    print(f"\n{len(ticks)} ticks: network system vs rule system mismatches = {mismatches}")
    if a.c:
        net_rows, rule_rows = S.run_c(s, nets, ticks, gcc=a.gcc)
        want = [S.encode_system_outputs(s, o) for o in outs]
        print(f"C build: network {'== rules' if net_rows == want else '!= rules'}, "
              f"if/else {'== rules' if rule_rows == want else '!= rules'} on all {len(ticks)} ticks")
        mismatches += (net_rows != want) + (rule_rows != want)
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
