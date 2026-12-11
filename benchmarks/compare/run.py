"""Ganglion's closed-loop checker against two established model checkers on the same models.

Every property is exported (ganglion/tsexport.py: the very transition system Ganglion's symbolic checker proves)
to NuSMV 2.6.0 (BDD invariant checking, `-dynamic`) and Kind 2 v3 (SMT: BMC, k-induction and IC3 in parallel),
each in Docker (benchmarks/tools/nusmv.Dockerfile, image kind2/kind2:dev).

Each check asks "is bad unreachable?" and has an expected answer from Ganglion's explicit checker:
  - always P               bad = !P                                expected: Ganglion's verdict
  - respond P, worst W      bad = a counted run longer than W        expected: unreachable (the bound holds)
                            bad = a counted run longer than W - 1    expected: reachable  (W is exact)
  - respond P that fails    bad = a counted run longer than B        expected: reachable
A tool agrees when it gives the expected answer; "timeout" and "unknown" are neither agreement nor disagreement.

    PYTHONPATH=. python benchmarks/compare/run.py [model ...]      -> benchmarks/compare/results.jsonl
Times are wall clock including about 2 s of Docker start-up per tool run."""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, G)
sys.path.insert(0, os.path.join(G, "benchmarks", "s3", "scale"))
from ganglion import tsexport as X  # noqa: E402

TIMEOUT = 300
WORK = os.path.join(G, "build", "compare")
MODELS = {
    "thermal_guard": "projects/thermal_guard/loop.gnv",
    "thermal_guard_bad": "benchmarks/compare/models/thermal_guard_bad/loop.gnv",
    "elevator": "examples/elevator/loop.gnv",
    "cmd_link": "projects/cmd_link/round1/loop.gnv",
}
ARBITERS = [8, 12, 16, 24]


def ganglion_explicit(gnv: str) -> dict:
    """Run `ganglion loop` and read each property's verdict, worst wait and time."""
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "ganglion", "loop", gnv], cwd=G, capture_output=True, text=True,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"}, encoding="utf-8")
    wall = time.perf_counter() - t0
    props, cur = {}, None
    explore = re.search(r"closed loop: .*?([\d,]+) reachable states.*?; ([\d.]+)s", r.stdout)
    for line in r.stdout.splitlines():
        m = re.match(r"\s+(PROVED|NOT PROVED)\s+(\w+):", line)
        if m:
            cur = m.group(2)
            props[cur] = {"holds": m.group(1) == "PROVED"}
            continue
        if cur and "seconds" not in props[cur]:
            w = re.search(r"worst wait (\d+)", line)
            if w:
                props[cur]["worst"] = int(w.group(1))
            s = re.search(r"; ([\d.]+)s\s*$", line)
            if s:
                props[cur]["seconds"] = float(s.group(1))
    return {"props": props, "wall": wall, "states": explore and int(explore.group(1).replace(",", "")),
            "explore_s": explore and float(explore.group(2))}


def docker(args, mount: str) -> tuple:
    env = {**os.environ, "MSYS_NO_PATHCONV": "1"}
    t0 = time.perf_counter()
    try:
        r = subprocess.run(["docker", "run", "--rm", "-v", f"{mount}:/m"] + args, capture_output=True, text=True,
                           timeout=TIMEOUT + 60, env=env, encoding="utf-8", errors="replace")
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        out = "TIMEOUT"
    return out, time.perf_counter() - t0


def nusmv(path: str) -> tuple:
    out, s = docker(["ganglion-nusmv", "timeout", str(TIMEOUT), "NuSMV", "-dynamic", f"/m/{os.path.basename(path)}"],
                    os.path.dirname(path))
    if re.search(r"invariant .* is true", out):
        return "unreachable", s
    if re.search(r"invariant .* is false", out):
        return "reachable", s
    return ("timeout" if s >= TIMEOUT or out == "TIMEOUT" else "error: " + out[-300:].strip()), s


def kind2(path: str) -> tuple:
    out, s = docker(["kind2/kind2:dev", "--color", "false", "--timeout", str(TIMEOUT), f"/m/{os.path.basename(path)}"],
                    os.path.dirname(path))
    if re.search(r"<Success> Property \S+ is valid", out):
        return "unreachable", s
    if re.search(r"<Failure> Property \S+ is invalid", out):
        return "reachable", s
    if "timeout" in out.lower() or "unknown" in out.lower() or out == "TIMEOUT":
        return "timeout", s
    return "error: " + out[-300:].strip(), s


def checks(name: str, gnv: str, gang: dict) -> list:
    """(prop, bound, expected) for every property of the model."""
    from ganglion.temporal import parse_harness
    out = []
    for p in parse_harness(os.path.join(G, gnv)).props:
        g = gang["props"][p.name]
        if p.kind == "always":
            out.append((p.name, None, "unreachable" if g["holds"] else "reachable"))
        elif g["holds"]:
            out.append((p.name, g["worst"], "unreachable"))
            if g["worst"] >= 1:
                out.append((p.name, g["worst"] - 1, "reachable"))
        else:
            out.append((p.name, p.within if p.within is not None else 50, "reachable"))
    return out


def run_model(name: str, gnv: str, gang: dict, log) -> list:
    rows = []
    d = os.path.join(WORK, name)
    os.makedirs(d, exist_ok=True)
    for prop, bound, expected in checks(name, gnv, gang):
        tag = f"{prop}" + (f"_w{bound}" if bound is not None else "")
        ts = X.TS(os.path.join(G, gnv), prop, bound)
        smv, lus = os.path.join(d, tag + ".smv"), os.path.join(d, tag + ".lus")
        with open(smv, "w") as f:
            f.write(X.to_smv(ts))
        with open(lus, "w") as f:
            f.write(X.to_lustre(ts))
        row = {"model": name, "prop": prop, "bound": bound, "expected": expected,
               "ganglion_s": gang["props"].get(prop, {}).get("seconds")}
        for tool, fn, path in (("nusmv", nusmv, smv), ("kind2", kind2, lus)):
            v, s = fn(path)
            row[tool] = v
            row[tool + "_s"] = round(s, 2)
        rows.append(row)
        log(json.dumps(row))
    return rows


def main(argv):
    import arbiter
    want = set(argv)
    res_path = os.path.join(HERE, "results.jsonl")
    log = lambda line: (print(line, flush=True), open(res_path, "a", encoding="utf-8").write(line + "\n"))  # noqa
    for name, gnv in MODELS.items():
        if want and name not in want:
            continue
        gang = ganglion_explicit(gnv)
        log(json.dumps({"model": name, "ganglion_wall": round(gang["wall"], 1), "states": gang["states"],
                        "explore_s": gang["explore_s"]}))
        run_model(name, gnv, gang, log)
    for k in ARBITERS:
        name = f"arbiter_{k}"
        if want and name not in want:
            continue
        d = arbiter.gen(k)
        gnv = os.path.relpath(os.path.join(d, "arbiter.gnv"), G)
        # worst wait k - 1 for both properties (benchmarks/s3/README.md §3; Ganglion's explicit checker
        # stops near k = 10, so the Ganglion times for arbiters are taken from that table)
        gang = {"props": {f"serve{i}": {"holds": True, "worst": k - 1} for i in (0, k - 1)}}
        run_model(name, gnv, gang, log)


if __name__ == "__main__":
    main(sys.argv[1:])
