"""Reproduce the claims of docs/report/report.md.

    python docs/report/reproduce.py                 # quick tier, about 20 minutes, < 8 GB of memory
    python docs/report/reproduce.py --tier full     # + the slow runs, about 3 hours, < 12 GB
    python docs/report/reproduce.py --only C3 C5    # some claims
    python docs/report/reproduce.py --list

Every check runs a ganglion command (or a checker) from the repository root and compares its output with what the
report states: each `expect` pattern must appear, each `forbid` pattern must not, and the exit code must match.
Checks that need Docker (CBMC, NuSMV, Kind 2) or the ARM toolchain are listed with --list and run only with
--with docker / --with arm.  Results go to build/reproduce/results.json; the log of each run sits beside it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "build", "reproduce")
PY = sys.executable
G = [PY, "-m", "ganglion"]


def proved(name):
    return rf"\n\s*PROVED\s+{name}:"


def failed(name):
    return rf"NOT PROVED\s+{name}:"


def worst(name, w):
    return rf"PROVED\s+{name}:[^\n]*\n\s*worst wait {w} counted tick"


CHECKS = [
    # ---- C1: module = rules, safety for any output of an unconstrained module
    dict(id="C1", tier="quick", minutes=1,
         what="reflex: safety asserts hold for ANY weights of the open 'brain' module",
         cmd=G + ["system", "prove", "examples/reflex/reflex.gns"],
         expect=[proved("hot_cuts_heat"), r"hot_cuts_heat[^\n]*\n[^\n]*for ANY weights of brain",
                 proved("fault_cuts_heat"), proved("no_overshoot")],
         forbid=[r"NOT PROVED"]),
    # ---- C2: temporal properties for all time, exact worst waits; a lasso where waits are unbounded
    dict(id="C2a", tier="quick", minutes=3,
         what="elevator, round 2: every property proved; exact worst waits 22 / 10 / 22 ticks",
         cmd=G + ["loop", "examples/elevator/loop.gnv"],
         expect=[worst("serve0", 22), worst("serve1", 10), worst("serve2", 22), proved("door_dwell")],
         forbid=[r"NOT PROVED"]),
    dict(id="C2b", tier="quick", minutes=3,
         what="elevator, round 1 (Codex's first answer): starvation, shown as a repeating cycle",
         cmd=G + ["loop", "examples/elevator/round1/starvation.gnv"],
         expect=[failed("serve2"), r"can wait forever: the last 8 ticks below repeat a 4-tick cycle"], code=1),
    # ---- C3: a practical controller with arithmetic plant
    dict(id="C3", tier="quick", minutes=3,
         what="thermal guard: T1-T4 proved, worst 21 and 20 ticks, over 426,566 reachable states",
         cmd=G + ["loop", "projects/thermal_guard/loop.gnv"],
         expect=[r"426,566 reachable states", worst("t1_dead_heater", 21), worst("t2_probe_off", 20),
                 proved("t3_no_false_alarm"), proved("t4_latched")],
         forbid=[r"NOT PROVED"]),
    # ---- C4: regression after a changed link assumption
    dict(id="C4a", tier="quick", minutes=3,
         what="cmd_link_delay: the old reference design breaks on the delaying link (p2)",
         cmd=G + ["loop", "projects/cmd_link_delay/old_ref/loop.gnv"],
         expect=[failed("p2_no_silence")], code=1),
    dict(id="C4b", tier="quick", minutes=5,
         what="cmd_link_delay: the old Codex design breaks (p3, applies one command twice)",
         cmd=G + ["loop", "projects/cmd_link_delay/old_codex/loop.gnv"],
         expect=[failed("p3_apply_once")], code=1),
    dict(id="C4c", tier="quick", minutes=8,
         what="cmd_link_delay: Codex's repair from one counterexample proves all 10; worst 12 / 10",
         cmd=G + ["loop", "projects/cmd_link_delay/maint/loop.gnv"],
         expect=[worst("r1_host_finishes", 12), worst("r2_delivered", 10), proved("p3_apply_once")],
         forbid=[r"NOT PROVED"]),
    dict(id="C4d", tier="full", minutes=10,
         what="cmd_link_delay mutant 'nowin': p4 fails and r2 has a cycle (missed by random testing on r2)",
         cmd=G + ["loop", "projects/cmd_link_delay/mutants/nowin/loop.gnv"],
         expect=[failed("p4_ok_means_applied"), failed("r2_delivered"), r"can wait forever"], code=1),
    dict(id="C4e", tier="full", minutes=70,
         what="cmd_link_delay, command values 0..3: 3,742,960 states x 128 free values, all 10 proved",
         cmd=G + ["loop", "projects/cmd_link_delay/round1/loop_full.gnv"],
         expect=[r"3,742,960 reachable states", worst("r1_host_finishes", 12), worst("r2_delivered", 10)],
         forbid=[r"NOT PROVED"]),
    # ---- C5: certificates and the independent checker
    dict(id="C5a", tier="quick", minutes=3,
         what="elevator: certificate written, accepted by the independent checker",
         cmd=G + ["certify", "examples/elevator/loop.gnv", "-o", "build/reproduce/cert_elevator"],
         then=[PY, "checker/gncheck.py", "build/reproduce/cert_elevator/cert.json"],
         expect=[r"CERTIFICATE ACCEPTED"], forbid=[r"REJECTED"]),
    dict(id="C5b", tier="quick", minutes=2,
         what="the checker rejects a tampered certificate (a node removed from an invariant)",
         cmd=[PY, "-m", "unittest", "tests.test_cert.TestIndependentChecker"],
         expect=[r"\nOK"]),
    dict(id="C5c", tier="full", minutes=15,
         what="cmd_link: 25 claims (modules, asserts, temporal) certified and all checked independently",
         cmd=G + ["certify", "projects/cmd_link/round1/loop.gnv", "-o", "build/reproduce/cert_cmdlink"],
         then=[PY, "checker/gncheck.py", "build/reproduce/cert_cmdlink/cert.json"],
         expect=[r"CERTIFICATE ACCEPTED"], forbid=[r"REJECTED", r"NOT CHECKED"]),
    # ---- the whole test suite
    dict(id="T", tier="full", minutes=40,
         what="the test suite (179 tests)",
         cmd=[PY, "-m", "unittest", "discover", "-s", "tests"],
         expect=[r"\nOK"]),
    # ---- optional: other tools
    dict(id="X1", tier="docker", minutes=1,
         what="CBMC 6.11 proves the reflex safety asserts on the if/else C, brain output nondeterministic",
         cmd=["docker", "run", "--rm", "-v", os.path.join(ROOT, "benchmarks", "s3") + ":/work", "ganglion-cbmc",
              "cbmc", "reflex/safety_harness.c"],
         expect=[r"VERIFICATION SUCCESSFUL"]),
    dict(id="X2", tier="docker", minutes=60,
         what="NuSMV 2.6 and Kind 2 on the same transition systems: 50 checks, no disagreement",
         cmd=[PY, "benchmarks/compare/run.py"], expect=[]),
    dict(id="X3", tier="arm", minutes=20,
         what="Cortex-M0+ cycles of four deployment forms (thermal guard modules)",
         cmd=[PY, "benchmarks/b_exp/three_way.py"], expect=[]),
]


def run(c, log):
    env = dict(os.environ, PYTHONPATH=ROOT, MSYS_NO_PATHCONV="1", PYTHONIOENCODING="utf-8")
    out, code = "", 0
    for cmd in [c["cmd"]] + ([c["then"]] if "then" in c else []):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env, encoding="utf-8",
                           errors="replace")
        out += r.stdout + r.stderr
        code = code or r.returncode
        if r.returncode and "then" in c:
            break
    with open(log, "w", encoding="utf-8") as f:
        f.write(out)
    bad = [f"missing /{p}/" for p in c.get("expect", []) if not re.search(p, out)]
    bad += [f"found /{p}/" for p in c.get("forbid", []) if re.search(p, out)]
    if code != c.get("code", 0):
        bad.append(f"exit code {code}, expected {c.get('code', 0)}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=["quick", "full"], default="quick")
    ap.add_argument("--with", dest="extra", action="append", default=[], choices=["docker", "arm"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    tiers = {"quick"} | ({"full"} if a.tier == "full" else set()) | set(a.extra)
    if a.list:
        for c in CHECKS:
            print(f"{c['id']:<4} {c['tier']:<6} ~{c['minutes']:>3} min  {c['what']}")
        return 0
    todo = [c for c in CHECKS if (c["id"] in a.only if a.only else c["tier"] in tiers)]
    if any(c["tier"] == "docker" for c in todo) and not shutil.which("docker"):
        print("docker not found: skipping the docker checks")
        todo = [c for c in todo if c["tier"] != "docker"]
    os.makedirs(OUT, exist_ok=True)
    print(f"{len(todo)} checks, about {sum(c['minutes'] for c in todo)} minutes")
    results, ok = [], True
    for c in todo:
        t = time.time()
        bad = run(c, os.path.join(OUT, f"{c['id']}.log"))
        s = time.time() - t
        ok &= not bad
        print(f"{'PASS' if not bad else 'FAIL'}  {c['id']:<4} {s:7.1f}s  {c['what']}", flush=True)
        for b in bad:
            print(f"        {b}  (log: build/reproduce/{c['id']}.log)")
        results.append(dict(id=c["id"], what=c["what"], ok=not bad, seconds=round(s, 1), problems=bad))
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(python=sys.version.split()[0], platform=sys.platform, results=results), f, indent=1)
    print("ALL CLAIMS REPRODUCED" if ok else "SOME CLAIMS NOT REPRODUCED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
