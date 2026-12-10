"""Difficulty ladder for the AI author: where does it start writing wrong networks?

    python benchmarks/ai/ladder_gen.py     # writes benchmarks/ai/ladder/*.gn and index.json

Families (fixed seeds, so the files are reproducible):
  logic_L1..L5  random first-match rule programs, 4 -> 64 rules, more inputs and outputs per level
  arith_L1..L5  int states and linear arithmetic, more states / larger ranges / products and division
  trap_*        hand-written edge cases: saturation, floor division of negatives, output defaults, shadowed rules
Every program parses and its case space is counted; the ladder keeps most levels exhaustively checkable."""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from ganglion.parser import parse  # noqa: E402
from ganglion.symbolic import _space  # noqa: E402

OUT = os.path.join(HERE, "ladder")


def logic(level: int, rng) -> str:
    n_rules = [4, 8, 16, 32, 64][level - 1]
    n_int, n_bool = 1 + (level + 1) // 2, 1 + level // 2
    ints = [(f"x{i}", 0, rng.choice([5, 7, 9])) for i in range(n_int)]
    bools = [f"b{i}" for i in range(n_bool)]
    L = [f"ganglion logic_l{level}"]
    L += [f"input  {n} : int[{lo}..{hi}]" for n, lo, hi in ints]
    L += [f"input  {b} : bool" for b in bools]
    L.append("input  e : {p, q, r}")
    L.append("state  m : {idle, run, hold} = idle")
    outs = [("o", "enum")] + ([("flag", "bool")] if level >= 2 else []) + ([("lvl", "int")] if level >= 3 else [])
    L.append("output o : {A, B, C, D} = A")
    if level >= 2:
        L.append("output flag : bool = false")
    if level >= 3:
        L.append("output lvl : int[0..9] = 0")

    def atom():
        k = rng.random()
        if k < 0.5:
            n, lo, hi = rng.choice(ints)
            op = rng.choice(["<", "<=", ">", ">=", "==", "!="])
            return f"{n} {op} {rng.randint(lo + 1, hi - 1)}"
        if k < 0.7:
            b = rng.choice(bools)
            return b if rng.random() < 0.6 else f"!{b}"
        if k < 0.85:
            return f"e {rng.choice(['==', '!='])} {rng.choice('pqr')}"
        return f"m {rng.choice(['==', '!='])} {rng.choice(['idle', 'run', 'hold'])}"

    def cond():
        # a conjunction of k parts (more parts at higher levels, so each of many rules covers a small region);
        # a part is an atom, an OR of two atoms, or a negated AND
        k = rng.randint(1, 2) + level // 2
        parts = []
        for _ in range(k):
            r = rng.random()
            if r < 0.2:
                parts.append(f"({atom()} || {atom()})")
            elif r < 0.27:
                parts.append(f"!({atom()} && {atom()})")
            else:
                parts.append(atom())
        return " && ".join(parts)

    def assigns():
        a = []
        for name, kind in outs:
            if rng.random() < 0.7:
                v = rng.choice("ABCD") if kind == "enum" else rng.choice(["true", "false"]) if kind == "bool" \
                    else str(rng.randint(0, 9))
                a.append(f"{name} = {v}")
        if rng.random() < 0.4:
            a.append(f"m = {rng.choice(['idle', 'run', 'hold'])}")
        return ", ".join(a) or "o = B"

    for _ in range(n_rules):
        L.append(f"rule {cond()} -> {assigns()}")
    if rng.random() < 0.5:
        L.append(f"else -> {assigns()}")
    return "\n".join(L) + "\n"


def arith(level: int, rng) -> str:
    hi = [9, 9, 12, 12, 12][level - 1]
    n_state = [1, 1, 2, 2, 2][level - 1]
    n_rules = [3, 5, 6, 8, 10][level - 1]
    ins = [("a", 0, hi), ("b", 0, hi // 2)] + ([("c", -3, 3)] if level >= 2 else [])
    sts = [(f"s{i}", 0, hi) for i in range(n_state)]
    L = [f"ganglion arith_l{level}", "input  go : bool"]
    L += [f"input  {n} : int[{lo}..{h}]" for n, lo, h in ins]
    L += [f"state  {n} : int[{lo}..{h}] = 0" for n, lo, h in sts]
    L.append(f"output y : int[-{hi}..{2 * hi}] = 0")
    L.append("output alarm : bool = false")
    vars_ = ins + sts

    def lin(k=2):
        terms = []
        for n, _, _ in rng.sample(vars_, min(k, len(vars_))):
            c = rng.choice([1, 1, 1, 2, -1, 3]) if level >= 2 else rng.choice([1, 1, -1])
            terms.append(f"{'-' if c < 0 else '+'} {abs(c)}*{n}" if abs(c) != 1 else f"{'-' if c < 0 else '+'} {n}")
        s = " ".join(terms).lstrip("+ ").strip()
        if level >= 4 and rng.random() < 0.3:
            x, y = rng.sample([v[0] for v in vars_ if v[1] >= 0], 2)
            s += f" + {x}*{y}" if rng.random() < 0.5 else ""
        if level >= 4 and rng.random() < 0.35:
            s = f"({s}) / {rng.choice([2, 3, 4])}"
        return s

    def cond():
        k = rng.random()
        if k < 0.25:
            return "go" if rng.random() < 0.6 else "!go"
        c = f"{lin(rng.randint(1, 2))} {rng.choice(['<', '<=', '>', '>=', '!='])} {lin(1)} + {rng.randint(0, 4)}"
        if rng.random() < 0.3:
            c = f"({c} && {'go' if rng.random() < 0.5 else '!go'})"
        return c

    def assigns():
        a = []
        for n, _, _ in sts:
            if rng.random() < 0.6:
                a.append(f"{n} = {n} {rng.choice(['+', '-'])} {lin(1)}" if rng.random() < 0.7 else f"{n} = 0")
        if rng.random() < 0.8:
            a.append(f"y = {lin(2)}")
        if rng.random() < 0.4:
            a.append("alarm = true")
        return ", ".join(a) or "alarm = true"

    for _ in range(n_rules):
        L.append(f"rule {cond()} -> {assigns()}")
    L.append(f"else -> {assigns()}")
    return "\n".join(L) + "\n"


TRAPS = {
    "trap_saturate": """// Assignments saturate at the declared range: count stops at 0 and 20, net = a - b stops at 0.
ganglion trap_saturate
input  step : int[0..7]
input  down : bool
input  a    : int[0..12]
input  b    : int[0..12]
state  count : int[0..20] = 0
output net   : int[0..12] = 0
output full  : bool = false
rule down          -> count = count - step, net = a - b
rule count >= 18   -> count = count + step, net = a - b, full = true
else               -> count = count + step, net = b - a
""",
    "trap_floor": """// Floor division rounds toward minus infinity, also for negatives; ceiling written as (x + d - 1) / d.
ganglion trap_floor
input  a : int[-12..12]
input  b : int[-6..6]
input  up : bool
output q : int[-10..10] = 0
output r : int[-10..10] = 0
rule up && a > b  -> q = (a - b + 2) / 3, r = (a + b) / 4
rule up           -> q = (a - b) / 3, r = (2*a - b) / 5
else              -> q = (b - a) / 2, r = (a + 1) / 2
""",
    "trap_default": """// An output not assigned by the chosen rule takes its DEFAULT (not its last value);
// a state not assigned keeps its value; with no rule true (no else) nothing is assigned.
ganglion trap_default
input  x    : int[0..9]
input  sel  : {s1, s2, s3}
state  keep : int[0..9] = 4
state  mode : {off, on, wait} = wait
output lvl  : int[0..9] = 5
output tag  : {red, green, blue} = blue
output ok   : bool = true
rule sel == s1 && x > keep -> keep = x, lvl = x, mode = on
rule sel == s2 && mode == on -> tag = red, ok = false, mode = off
rule sel == s2 && x < 3    -> lvl = keep, keep = 0
rule sel == s3 && mode != wait -> tag = green, mode = wait
""",
    "trap_shadow": """// First true rule wins: later rules are partly shadowed; only boundary cases reach them.
ganglion trap_shadow
input  t : int[0..30]
input  h : int[0..30]
input  manual : bool
output act : {none, heat, cool, fan, lock} = none
output lvl : int[0..3] = 0
rule t <= 10 || h >= 28          -> act = heat, lvl = 3
rule t >= 25 && !manual          -> act = cool, lvl = 2
rule t <= 12 && h <= 5           -> act = lock, lvl = 3
rule manual && t >= 25 && h < 28 -> act = fan, lvl = 1
rule t + h >= 45                 -> act = cool, lvl = 1
rule t == 11 || t == 12          -> act = fan
rule h > t                       -> lvl = 1
""",
}


def reachable(p, n=20000, seed=0) -> float:
    """Share of the rules that are the first true rule for some sampled case (dead rules make a level easy)."""
    from ganglion.interp import eval_cond
    from ganglion.verify import _cases
    hit = set()
    for case in _cases(p, 0, n, seed)[2] if _space(p) > n else _cases(p, n, 0, 0)[2]:
        env = dict(zip([v.name for v in p.inputs + p.states], case))
        for i, r in enumerate(p.rules):
            if r.cond is None or eval_cond(r.cond, env):
                hit.add(i)
                break
    return len(hit) / len(p.rules)


def main():
    os.makedirs(OUT, exist_ok=True)
    index = {}
    progs = {}
    for level in range(1, 6):
        for fam, gen in (("logic", logic), ("arith", arith)):
            for attempt in range(400):
                text = gen(level, random.Random(1000 * level + attempt + (0 if fam == "logic" else 500)))
                try:
                    p = parse(text)
                except Exception:  # noqa: BLE001  (random program hit a language error: draw again)
                    continue
                if fam == "logic" and len(p.rules) < [4, 8, 16, 32, 64][level - 1]:
                    continue
                if _space(p) > 1_000_000 or reachable(p) < 0.7:  # exhaustively checkable, few dead rules
                    continue
                break
            else:
                raise RuntimeError(f"no valid {fam} L{level}")
            progs[f"{fam}_l{level}"] = (text, f"{fam} level {level}")
    for name, text in TRAPS.items():
        parse(text)
        progs[name] = (text, "trap: " + text.splitlines()[0].lstrip("/ ")[:70])
    for name, (text, kind) in progs.items():
        path = os.path.join(OUT, name + ".gn")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        p = parse(text)
        live = reachable(p)
        index[name] = {"file": f"benchmarks/ai/ladder/{name}.gn", "kind": kind, "space": _space(p),
                       "rules": len(p.rules), "live_rules": round(live, 2)}
        print(f"{name:<16} rules {len(p.rules):>3} (live {live:.0%})  cases {_space(p):>10,}  {kind[:50]}")
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)


def followup():
    """Follow-up set (ladder/followup.json), after the first ladder run:
    - the traps WITHOUT the comment that described them (the first run showed it to the author);
    - arith_l3..l5 with floor division stated in the prompt (division_note), the cause of their wrong answers;
    - logic_l4 again, its failed run having ended on a Codex approval error."""
    d = os.path.join(OUT, "followup")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(OUT, "index.json"), encoding="utf-8") as f:
        base = json.load(f)
    index = {}
    for name, text in TRAPS.items():
        bare = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("//")) + "\n"
        parse(bare)
        with open(os.path.join(d, name + ".gn"), "w", encoding="utf-8") as f:
            f.write(bare)
        index[name + "_bare"] = {**base[name], "file": f"benchmarks/ai/ladder/followup/{name}.gn",
                                 "kind": base[name]["kind"] + " (no comment)", "division_note": False}
    for name in ("arith_l3", "arith_l4", "arith_l5"):
        index[name + "_div"] = {**base[name], "kind": base[name]["kind"] + " + floor division stated",
                                "division_note": True}
    index["logic_l4_again"] = {**base["logic_l4"], "kind": "logic level 4 (approval fixed)", "division_note": False}
    with open(os.path.join(OUT, "followup.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print("\n".join(index))


def recipe():
    """Recipe set (ladder/recipe.json): the problems whose wrong answers were not one-hot or out of range, and
    arith_l4 as a control, with the first-rule construction (fixloop.RECIPE) in the prompt; floor division stated."""
    with open(os.path.join(OUT, "index.json"), encoding="utf-8") as f:
        base = json.load(f)
    with open(os.path.join(OUT, "followup.json"), encoding="utf-8") as f:
        fol = json.load(f)
    index = {}
    for name in ("logic_l3", "logic_l4", "logic_l5", "arith_l4"):
        index[name + "_recipe"] = {**base[name], "kind": base[name]["kind"] + " + construction",
                                   "division_note": True, "recipe": True}
    index["trap_default_recipe"] = {**fol["trap_default_bare"], "kind": "trap default (no comment) + construction",
                                    "division_note": True, "recipe": True}
    with open(os.path.join(OUT, "recipe.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print("\n".join(index))


if __name__ == "__main__":
    import sys
    recipe() if "--recipe" in sys.argv else followup() if "--followup" in sys.argv else main()
