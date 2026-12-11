"""Review proxy: can a fresh reviewer (Codex, no tools needed) predict what an accepted design does?
It gets only the artifact (rules or weights), the interface and the semantics, and must give duty and mem' for
QUERIES.  Truth comes from running the artifact exactly (rules: the interpreter; weights: the clamped network).

    PYTHONPATH=../../.. python review.py runs/rules1 runs/weights1 ..."""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from ganglion import interp  # noqa: E402
from ganglion import system as S  # noqa: E402
from ganglion.fixloop import NET_RULES, codex_author  # noqa: E402
from ganglion.network import Network  # noqa: E402
from ganglion.parser import parse_file  # noqa: E402
from run import G, read  # noqa: E402

QUERIES = [(150, 200, 0, 0), (196, 200, 0, 0), (200, 200, 0, 7), (233, 240, 0, 12), (240, 240, 0, 20),
           (120, 240, 1, 3), (291, 280, 0, 0), (60, 200, 0, 20), (238, 240, 0, 0), (270, 280, 0, 10)]


def truth(run_dir):
    if os.path.exists(os.path.join(run_dir, "heater.gn")):
        p = parse_file(os.path.join(run_dir, "heater.gn"))
        out = []
        for r, t, a, m in QUERIES:
            o, n = interp.step(p, {"reading": r, "target": t, "alarm": bool(a)}, {"mem": m})
            out.append([o["duty"], n["mem"]])
        return "rules", read(os.path.join(run_dir, "heater.gn")), out
    p = parse_file(os.path.join(HERE, "heater_open.gn"))
    raw = Network.load(os.path.join(run_dir, "heater.json"))
    net = S.guard(p, raw)
    out = [[int(v) for v in net.forward([r, t, a, m])] for r, t, a, m in QUERIES]
    return "weights", read(os.path.join(run_dir, "heater.json")), out


def prompt(kind, artifact):
    sem = ("The module is written in Ganglion rules: the first rule whose condition holds fires; outputs it does "
           "not set take their default; states it does not set keep their value; int assignments saturate at the "
           "declared range; / is floor division." if kind == "rules" else
           "The module is an integer ReLU network; inputs [reading, target, alarm, mem], outputs [duty, mem']. "
           "After the network, each output is clamped to its declared range (duty 0..10, mem' 0..20).\n" + NET_RULES)
    qs = "\n".join(f"{i + 1}. reading={r}, target={t}, alarm={'true' if a else 'false'}, mem={m}"
                   for i, (r, t, a, m) in enumerate(QUERIES))
    return (f"You are reviewing the heater-control module of a 3D printer hotend guard.\n{sem}\n\n"
            f"Artifact:\n```\n{artifact}\n```\n\nFor each case give the module's outputs duty and next mem.\n{qs}\n\n"
            "Answer with ONLY a JSON list of [duty, mem] pairs in order, then one line starting with 'SUMMARY:' "
            "that says in plain words what the controller does.")


def main(dirs):
    author = codex_author()
    rows = []
    for d in dirs:
        kind, art, want = truth(d)
        import time
        t = time.time()
        ans = author(prompt(kind, art))
        secs = round(time.time() - t, 1)
        m = re.search(r"\[\s*\[.*?\]\s*\]", ans, re.S)
        got = json.loads(m.group(0)) if m else []
        right = sum(1 for g, w in zip(got, want) if list(g) == w)
        summ = next((ln for ln in ans.splitlines() if ln.startswith("SUMMARY:")), "")
        row = {"run": os.path.basename(d), "kind": kind, "right": right, "of": len(QUERIES), "seconds": secs,
               "want": want, "got": got, "summary": summ}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(os.path.join(HERE, "review.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


if __name__ == "__main__":
    main(sys.argv[1:])
