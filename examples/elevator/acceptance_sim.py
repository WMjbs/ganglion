"""Checker's closed-loop acceptance (written from the problem statement, before seeing the author's answer).

A shaft of 3 floors in half-steps (pos 0..4, even = at a floor), a door that takes one tick to open or close
and cannot close while obstructed.  Random passengers press buttons; sometimes obstruction, overload, estop.
Checks over many ticks, running the system as rules AND as networks (they must agree):
  - every call is served (car stops at that floor with the door open) within LIMIT ticks of normal operation
  - the car never moves with the door not fully closed, never leaves the shaft
  - each stop with the door opening keeps it open at least 3 ticks
Usage: python acceptance_sim.py SYSTEM.gns"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from ganglion import system as S  # noqa: E402

LIMIT = 40


def run(path, ticks=4000, seed=1, quiet=False):
    s = S.parse_system(path)
    nets = S.compile_modules(s)
    ref, eng = S.rules_engine(s), S.net_engine(s, nets)
    st_r, st_n = S.initial_states(s), S.initial_states(s)
    rng = random.Random(seed)
    pos, door_open_level = 0, 0  # door: 0 closed, 1 open
    pending = {}  # floor -> tick of the first press not yet served
    problems, mismatches, served, waits, open_run = [], 0, 0, [], 0
    disturb = 0
    for t in range(ticks):
        calls = [rng.random() < 0.04 for _ in range(3)]
        for f in range(3):
            if calls[f] and f not in pending:
                pending[f] = t
        if disturb == 0 and rng.random() < 0.01:
            disturb = rng.choice([("obstruct", 4), ("overload", 6), ("estop", 5)])
        kind = disturb[0] if disturb else None
        at_floor = pos % 2 == 0
        ext = {"call0": calls[0], "call1": calls[1], "call2": calls[2], "at_floor": at_floor, "floor": pos // 2,
               "door_closed": door_open_level == 0, "obstruct": kind == "obstruct" and door_open_level > 0,
               "overload": kind == "overload", "estop": kind == "estop"}
        if disturb:
            disturb = (disturb[0], disturb[1] - 1) if disturb[1] > 1 else 0
        out_r, st_r, _ = S.tick(s, ref, ext, st_r)
        try:
            out_n, st_n, _ = S.tick(s, eng, ext, st_n)
            mismatches += (out_n, st_n) != (out_r, st_r)
        except Exception as e:  # noqa: BLE001
            mismatches += 1
        o = out_r
        # physics
        if o["motor"] != "stop":
            if door_open_level:
                problems.append(f"t={t}: moves with the door open")
            pos += 1 if o["motor"] == "up" else -1
            if not 0 <= pos <= 4:
                problems.append(f"t={t}: left the shaft (pos {pos})")
                pos = max(0, min(4, pos))
        if o["door"] == "open":
            door_open_level = 1
        elif not ext["obstruct"]:
            if door_open_level and open_run < 3 and at_floor:
                problems.append(f"t={t}: door closed after {open_run} ticks open")
            door_open_level = 0
        open_run = open_run + 1 if door_open_level else 0
        if at_floor and door_open_level and o["motor"] == "stop" and (pos // 2) in pending:
            waits.append(t - pending.pop(pos // 2))
            served += 1
        for f, t0 in pending.items():
            if t - t0 == LIMIT:
                problems.append(f"t={t}: call to floor {f} waiting {LIMIT} ticks (pos {pos}, door {door_open_level})")
    if not quiet:
        print(f"{ticks} ticks: served {served} calls, longest wait {max(waits) if waits else '-'} ticks, "
              f"networks vs rules mismatches {mismatches}, problems {len(problems)}")
        for p in problems[:12]:
            print("  " + p)
    return problems, mismatches


if __name__ == "__main__":
    probs, mm = run(sys.argv[1])
    sys.exit(0 if not probs and not mm else 1)
