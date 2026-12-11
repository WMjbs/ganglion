"""AI design experiment: the same requirements and acceptance, the AI (Codex) designs the heater module either as
rules (.gn) or as weights (an open module's network).  Up to ROUNDS rounds per trial, each failed round gets the
checker's output back.  Acceptance = `system prove` (asserts s1-s4) and `loop` (t1-t4), both PROVED.

    PYTHONPATH=../../.. python run.py rules 1      # arm, trial number
    PYTHONPATH=../../.. python run.py weights 1
Writes runs/<arm><n>/: round<k>.prompt.txt, .answer.txt, .check.txt, and result.json."""
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TG = os.path.dirname(HERE)
G = os.path.dirname(os.path.dirname(TG))
sys.path.insert(0, G)
from ganglion.codec import input_labels, output_labels  # noqa: E402
from ganglion.fixloop import NET_RULES, codex_author  # noqa: E402
from ganglion.network import Network  # noqa: E402
from ganglion.parser import parse_file  # noqa: E402

ROUNDS = 3
ASSERT_LIMIT = "100000000"
PY = os.path.join(G, ".venv", "Scripts", "python.exe")


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def write(p, s):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


def arm_text(arm: str) -> str:
    if arm == "rules":
        return ("## What to answer: the module as Ganglion rules\n\n"
                "Answer with ONLY the complete `heater` .gn file (the interface above, unchanged, then your rules), "
                "in one ```gn block.  The language reference follows.\n\n" + read(os.path.join(G, "docs", "spec.md")))
    prog = parse_file(os.path.join(HERE, "heater_open.gn"))
    return ("## What to answer: the module as network weights\n\n"
            "`heater` is an OPEN module: it has no rules, its behaviour is the network you write "
            "(`use heater = heater_open.gn net heater.json`).  Ganglion appends an exact clamp to each output and "
            "next state (cut to its declared range), whatever the weights.\n\n"
            f"Input vector: {input_labels(prog)} (bool alarm is 0 or 1; mem is the current state).\n"
            f"Output vector: {output_labels(prog)} (mem' is the next state).\n\n" + NET_RULES)


def install(arm: str, answer: str, wd: str) -> str:
    """Write the design into a fresh copy of the system; returns '' or an error to send back."""
    if os.path.exists(wd):
        shutil.rmtree(wd)
    os.makedirs(wd)
    for f in os.listdir(TG):
        if f.endswith((".gn", ".gns", ".gnv")) and f != "heater.gn":
            shutil.copy(os.path.join(TG, f), wd)
    if arm == "rules":
        m = re.search(r"```(?:gn)?\s*\n(.*?)```", answer, re.S)
        write(os.path.join(wd, "heater.gn"), m.group(1) if m else answer)
        return ""
    shutil.copy(os.path.join(HERE, "heater_open.gn"), wd)
    s = read(os.path.join(wd, "guard_system.gns")).replace("use heater\n",
                                                           "use heater = heater_open.gn net heater.json\n")
    write(os.path.join(wd, "guard_system.gns"), s)
    prog = parse_file(os.path.join(HERE, "heater_open.gn"))
    try:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", answer, re.S)
        raw = m.group(1) if m else answer[answer.find("{"): answer.rfind("}") + 1]
        d = json.loads(raw)
        d.setdefault("format", "ganglion-net/0.1")
        d.setdefault("inputs", input_labels(prog))
        d.setdefault("outputs", output_labels(prog))
        net = Network.from_dict(d)
    except Exception as e:  # noqa: BLE001 - any malformed answer goes back to the author
        return f"the answer is not a valid network: {e}"
    if net.input_labels != input_labels(prog) or net.output_labels != output_labels(prog):
        return f"inputs/outputs must be exactly {input_labels(prog)} / {output_labels(prog)}"
    net.save(os.path.join(wd, "heater.json"))
    return ""


def run(cmd, timeout=3600):
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, env={**os.environ, "PYTHONPATH": G})
        out, code = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        out, code = f"timed out after {timeout}s", -1
    return code, out, round(time.time() - t, 1)


def check(wd: str) -> dict:
    c1, o1, t1 = run([PY, "-m", "ganglion", "system", "prove", os.path.join(wd, "guard_system.gns"),
                      "--assert-limit", ASSERT_LIMIT])
    c2, o2, t2 = (run([PY, "-m", "ganglion", "loop", os.path.join(wd, "loop.gnv")]) if c1 == 0
                  else (None, "(not run: the system checks failed first)", 0))
    return {"ok": c1 == 0 and c2 == 0, "system": o1, "loop": o2, "seconds": [t1, t2]}


def feedback(c: dict) -> str:
    """The checker's verdicts and counterexamples, without the long proof details."""
    keep = []
    for part in (c["system"], c["loop"]):
        for line in part.splitlines():
            if len(keep) < 80 and ("NOT PROVED" in line or "counterexample" in line or "free values" in line
                                   or "->" in line or "Error" in line or "error" in line or line.startswith("  t")
                                   or re.match(r"\s+tick", line) or "PROVED" in line):
                keep.append(line.rstrip())
    return "\n".join(keep) or (c["system"][-3000:] + c["loop"][-3000:])


def main(arm: str, n: int) -> None:
    out = os.path.join(HERE, "runs", f"{arm}{n}")
    os.makedirs(out, exist_ok=True)
    author = codex_author()
    base = read(os.path.join(HERE, "task.md")) + "\n\n" + arm_text(arm)
    rounds, last_answer, fb = [], None, None
    for k in range(1, ROUNDS + 1):
        prompt = base
        if last_answer is not None:
            prompt += ("\n\n## Your previous answer failed the checks\n\nPrevious answer:\n" + last_answer
                       + "\n\nChecker output (exact proofs; a counterexample is a real run or case):\n" + fb
                       + "\n\nFix the design and answer again in the same format.")
        write(os.path.join(out, f"round{k}.prompt.txt"), prompt)
        t = time.time()
        try:
            answer = author(prompt)
        except Exception as e:  # noqa: BLE001
            rounds.append({"round": k, "author_error": str(e)[:500]})
            break
        a_s = round(time.time() - t, 1)
        write(os.path.join(out, f"round{k}.answer.txt"), answer)
        if getattr(author, "last_trace", None):
            write(os.path.join(out, f"round{k}.trace.jsonl"), author.last_trace)
        wd = os.path.join(G, "build", "ai_design", f"{arm}{n}")
        err = install(arm, answer, wd)
        c = {"ok": False, "system": err, "loop": "", "seconds": [0, 0]} if err else check(wd)
        write(os.path.join(out, f"round{k}.check.txt"), c["system"] + "\n\n" + c["loop"])
        rounds.append({"round": k, "ok": c["ok"], "author_s": a_s, "check_s": c["seconds"],
                       "invalid": bool(err)})
        print(f"{arm}{n} round {k}: {'ACCEPTED' if c['ok'] else 'failed'} (author {a_s}s, check {c['seconds']})",
              flush=True)
        if c["ok"]:
            for f in ("heater.gn", "heater.json"):
                if os.path.exists(os.path.join(wd, f)) and not (arm == "weights" and f == "heater.gn"):
                    shutil.copy(os.path.join(wd, f), os.path.join(out, f))
            break
        last_answer, fb = answer, (err or feedback(c))
    write(os.path.join(out, "result.json"), json.dumps({"arm": arm, "trial": n, "rounds": rounds,
                                                        "accepted": any(r.get("ok") for r in rounds)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
