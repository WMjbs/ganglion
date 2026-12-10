"""How often is an AI author wrong?  Each problem is given to the author from scratch N times; every round is
classified (proved / wrong with a counterexample / undecided / invalid answer) by Ganglion's checkers.

    python benchmarks/ai/reliability.py              # run the missing jobs (3 at a time), then summarize
    python benchmarks/ai/reliability.py --summary    # only rewrite RELIABILITY.md from results/
    python benchmarks/ai/reliability.py --set ladder # the difficulty ladder (ladder_gen.py) -> LADDER.md
Results: benchmarks/ai/results[_ladder]/<problem>_<k>.json (one per run), logs of every round under fix_runs/."""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)

PROBLEMS = {  # name -> (file, module or None, kind of problem)
    "parking": ("examples/parking.gn", None, "arithmetic + state"),
    "stage_lighting": ("benchmarks/problems/stage_lighting/stage_lighting.gn", None, "24 rules, logic"),
    "stock_reservation": ("benchmarks/problems/stock_reservation/stock_reservation.gn", None, "arithmetic"),
    "cold_chain_handoff": ("benchmarks/problems/cold_chain_handoff/cold_chain_handoff.gn", None,
                           "state + arithmetic"),
    "invoice_late_interest": ("benchmarks/problems/invoice_late_interest/invoice_late_interest.gn", None,
                              "product + division (symbolic proof)"),
    "reflex_brain": ("examples/reflex/reflex.gns", "brain", "open module, judged by asserts"),
}
RUNS, ROUNDS, PROOF_SECONDS, PARALLEL = 3, 4, 300.0, 3
RESULTS = os.path.join(HERE, "results")
SET, REPORT, TITLE = "base", "RELIABILITY.md", "AI author reliability (Codex, from scratch)"
FLAGS = {}  # problem -> its index entry: division_note / recipe = what the prompt states (ladder experiments)
INDEXED = {  # set -> (index in ladder/, report, title)
    "followup": ("followup.json", "LADDER_FOLLOWUP.md", "Difficulty ladder follow-up: hidden traps, stated division (Codex)"),
    "recipe": ("recipe.json", "LADDER_RECIPE.md", "Difficulty ladder: a first-rule construction in the prompt (Codex)"),
}


def use_set(name: str) -> None:
    global PROBLEMS, RESULTS, SET, REPORT, TITLE, RUNS
    SET = name
    if name == "ladder":
        with open(os.path.join(HERE, "ladder", "index.json"), encoding="utf-8") as f:
            idx = json.load(f)
        PROBLEMS = {n: (d["file"], None, d["kind"]) for n, d in idx.items()}
        RESULTS = os.path.join(HERE, "results_ladder")
        REPORT, TITLE, RUNS = "LADDER.md", "Difficulty ladder: where does the AI author go wrong? (Codex)", 2
    if name in INDEXED:
        index, REPORT, TITLE = INDEXED[name]
        with open(os.path.join(HERE, "ladder", index), encoding="utf-8") as f:
            idx = json.load(f)
        PROBLEMS = {n: (d["file"], None, d["kind"]) for n, d in idx.items()}
        FLAGS.update({n: d for n, d in idx.items()})
        RESULTS = os.path.join(HERE, "results_" + name)
        RUNS = 2


def one(name: str, k: int) -> dict:
    from ganglion import fixloop as F
    F.SYMBOLIC_SECONDS = PROOF_SECONDS
    if SET != "base":  # ladder experiments: the first run's prompt plus what the index entry states
        F.SPEC_DIVISION = FLAGS.get(name, {}).get("division_note", False)
        F.SPEC_RECIPE = FLAGS.get(name, {}).get("recipe", False)
    else:  # the base set's recorded results predate both notes
        F.SPEC_DIVISION = F.SPEC_RECIPE = False
    file, module, _ = PROBLEMS[name]
    path = os.path.join(ROOT, file)
    target = F.SystemTarget(path, module) if module else F.ProgramTarget(path)
    wd = os.path.join(ROOT, "fix_runs", "rel" if SET == "base" else SET, f"{name}_{k}")
    t0 = time.time()
    net, hist = F.run_loop(target, F.make_author("codex"), rounds=ROUNDS, workdir=wd, log=lambda *_: None)
    return {"problem": name, "run": k, "proved": net is not None, "seconds": round(time.time() - t0, 1),
            "neurons": net.neuron_count() if net is not None else None,
            "layers": len(net.hidden_sizes()) if net is not None else None,
            "rounds": [{"n": r.n, "status": r.status, "summary": r.summary[:300], "neurons": r.neurons,
                        "wrong_cases": r.wrong_cases, "space": r.space, "tools": r.tools,
                        "author_seconds": round(r.author_seconds, 1), "error": r.error[:300]} for r in hist]}


def run_job(name, k):
    out = os.path.join(RESULTS, f"{name}_{k}.json")
    r = subprocess.run([sys.executable, __file__, "--set", SET, "--one", name, str(k)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=ROOT)
    if r.returncode or not os.path.exists(out):
        return f"{name}_{k}: FAILED {r.stderr[-500:]}"
    d = json.load(open(out, encoding="utf-8"))
    return f"{name}_{k}: {'proved' if d['proved'] else 'not proved'} " \
           f"[{', '.join(x['status'] for x in d['rounds'])}] {d['seconds']}s"


def compiler_size(file, module):
    from ganglion.optimize import compile_best
    from ganglion.parser import parse_file
    if module or SET != "base":  # the ladder's big logic programs take the compiler up to an hour each
        return None
    net = compile_best(parse_file(os.path.join(ROOT, file)))
    return net.neuron_count(), len(net.hidden_sizes())


def ladder_table(rows) -> list:
    """Per problem: size of the problem and the first answer of every run (wrong: share of the cases it gets wrong)."""
    with open(os.path.join(HERE, "ladder", "index.json" if SET == "ladder" else INDEXED[SET][0]), encoding="utf-8") as f:
        idx = json.load(f)
    L = ["## By level", "", "| problem | rules (live) | cases | first answers | wrong rounds | ended proved |",
         "|---|---|---|---|---|---|"]
    for name, d in idx.items():
        rs = [r for r in rows if r["problem"] == name]
        if not rs:
            continue
        firsts = []
        for r in rs:
            x = r["rounds"][0] if r["rounds"] else None
            if x is None:
                firsts.append("—")
            elif x["status"] == "wrong" and x["wrong_cases"]:
                firsts.append(f"**wrong** ({x['wrong_cases']:,}/{x['space']:,})")
            else:
                firsts.append(x["status"] if x["status"] != "wrong" else "**wrong**")
        wrong = sum(1 for r in rs for x in r["rounds"] if x["status"] == "wrong")
        n = sum(len(r["rounds"]) for r in rs)
        L.append(f"| {name} | {d['rules']} ({d['live_rules']:.0%}) | {d['space']:,} | {', '.join(firsts)} | "
                 f"{wrong}/{n} | {sum(r['proved'] for r in rs)}/{len(rs)} |")
    return L + [""]


def summarize():
    rows = []
    for f in sorted(os.listdir(RESULTS)):
        if f.endswith(".json"):
            rows.append(json.load(open(os.path.join(RESULTS, f), encoding="utf-8")))
    firsts = [r["rounds"][0]["status"] for r in rows if r["rounds"]]
    all_rounds = [x for r in rows for x in r["rounds"]]
    cnt = lambda xs, s: sum(1 for x in xs if x == s)  # noqa: E731
    L = [f"# {TITLE}", "",
         f"Generated by [reliability.py](reliability.py).  {len(rows)} runs, up to {ROUNDS} rounds each, "
         f"symbolic proofs limited to {PROOF_SECONDS:.0f} s per stage.", "",
         "Every answer is judged by Ganglion's checkers: **proved**, **wrong** (a counterexample exists), "
         "**undecided** (no proof either way), **invalid** (not a usable network).", "",
         "## First answers", "",
         f"| proved | wrong | undecided | invalid | author error | total |", "|---|---|---|---|---|---|",
         f"| {cnt(firsts, 'proved')} | {cnt(firsts, 'wrong')} | {cnt(firsts, 'undecided')} | "
         f"{cnt(firsts, 'invalid')} | {cnt(firsts, 'author_error')} | {len(firsts)} |", "",
         f"All rounds: {len(all_rounds)} answers, {cnt([x['status'] for x in all_rounds], 'wrong')} wrong, "
         f"{cnt([x['status'] for x in all_rounds], 'undecided')} undecided, "
         f"{cnt([x['status'] for x in all_rounds], 'invalid')} invalid.  "
         f"Runs ending proved: {sum(r['proved'] for r in rows)} of {len(rows)}.  "
         f"Answers where the author used tools: {sum(1 for x in all_rounds if x['tools'])}.", "",
         *(ladder_table(rows) if SET != "base" else []),
         "## Per problem", "",
         "| problem | kind | run | rounds (status) | final neurons / layers | compiler | time |",
         "|---|---|---|---|---|---|---|"]
    sizes = {}
    for r in rows:
        file, module, kind = PROBLEMS[r["problem"]]
        if r["problem"] not in sizes:
            sizes[r["problem"]] = compiler_size(file, module)
        c = sizes[r["problem"]]
        st = " → ".join(x["status"] + (f" ({x['wrong_cases']}/{x['space']} cases)" if x["status"] == "wrong"
                                        and x["wrong_cases"] else "") for x in r["rounds"])
        fin = f"{r['neurons']} / {r['layers']}" if r["proved"] else "—"
        L.append(f"| {r['problem']} | {kind} | {r['run']} | {st} | {fin} | "
                 f"{f'{c[0]} / {c[1]}' if c else '—'} | {r['seconds']:.0f} s |")
    L += ["", "## Answers that were not proved (what the checker said)", ""]
    for r in rows:
        for x in r["rounds"]:
            if x["status"] in ("wrong", "undecided", "invalid"):
                L.append(f"- {r['problem']} run {r['run']} round {x['n']} ({x['status']}): "
                         f"{(x['error'] or x['summary'])[:220]}")
    with open(os.path.join(HERE, REPORT), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:14]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=2)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--set", default="base", choices=["base", "ladder", *INDEXED])
    a = ap.parse_args()
    use_set(a.set)
    os.makedirs(RESULTS, exist_ok=True)
    if a.one:
        name, k = a.one[0], int(a.one[1])
        d = one(name, k)
        with open(os.path.join(RESULTS, f"{name}_{k}.json"), "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        return
    if not a.summary:
        jobs = [(n, k) for k in range(1, RUNS + 1) for n in PROBLEMS
                if not os.path.exists(os.path.join(RESULTS, f"{n}_{k}.json"))]
        print(f"{len(jobs)} jobs, {PARALLEL} at a time", flush=True)
        with cf.ThreadPoolExecutor(PARALLEL) as ex:
            for msg in ex.map(lambda j: run_job(*j), jobs):
                print(time.strftime("%H:%M ") + msg, flush=True)
    summarize()


if __name__ == "__main__":
    main()
