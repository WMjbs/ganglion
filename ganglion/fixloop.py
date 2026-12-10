"""The counterexample loop: an AI writes a module's weights, Ganglion checks them, the failures go back to the AI.

    spec (rules or asserts) --> AI writes weights --> prove --> done
                                    ^                   |
                                    +-- counterexamples-+

The AI is an untrusted author: nothing it says is believed, only what the checker proves.  The checker is the
same as `ganglion verify` / `ganglion system prove`:
  - rule module (A): the network must equal the module's rules on the whole declared domain;
  - open module (B): the network is clamped to its declared types, and every system assert must hold.

Authors (who writes the weights):
  - "codex" (default): the local Codex CLI (`codex exec`, read-only sandbox, ephemeral session), using its
    signed-in account.  Found via $GANGLION_CODEX, then `codex` on PATH, then the VS Code extension's binary.
  - "claude-code": the local Claude Code CLI (`claude -p`, no tools), using the signed-in account.  Found via
    $GANGLION_CLAUDE, then `claude` on PATH, then the VS Code extension's bundled binary.
  - "api": the Anthropic Python SDK (`pip install anthropic`; credentials from the environment or
    `ant auth login`).
  - "cmd:COMMAND": any command; the prompt goes to its stdin, the answer is read from its stdout.
  - a Python callable prompt -> text (tests).
Every round is logged to a work directory: the prompt, the answer, the weights, the check result."""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np

from .ast import BoolT, EnumT, IntT, fmt_value
from .codec import input_labels, output_labels
from .network import Network

# ------------------------------------------------------------------ authors


def find_claude() -> str:
    exe = os.environ.get("GANGLION_CLAUDE") or shutil.which("claude")
    if exe:
        return exe
    pats = [os.path.expanduser("~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude*")]
    hits = sorted(h for p in pats for h in glob.glob(p) if os.path.isfile(h))
    if not hits:
        raise RuntimeError("Claude Code CLI not found: set GANGLION_CLAUDE to the claude executable")
    return hits[-1]


def find_codex() -> str:
    exe = os.environ.get("GANGLION_CODEX") or shutil.which("codex")
    if exe:
        return exe
    pat = os.path.expanduser("~/.vscode/extensions/openai.chatgpt-*/bin/*/codex*")
    hits = sorted(h for h in glob.glob(pat) if os.path.basename(h).lower() in ("codex", "codex.exe"))
    if not hits:
        raise RuntimeError("Codex CLI not found: set GANGLION_CODEX to the codex executable")
    return hits[-1]


def codex_author(model: str = None, effort: str = None, timeout: float = 1800.0):
    """`codex exec` in a read-only sandbox in a scratch directory; the agent's last message is the answer."""
    import tempfile
    exe = find_codex()

    def ask(prompt: str) -> str:
        wd = tempfile.mkdtemp(prefix="gn_codex_")
        out = os.path.join(wd, "last_message.txt")
        cmd = [exe, "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral", "--json",
               "-c", "approval_policy=never",  # non-interactive: a saved "ask a human" policy made exec fail
               "-C", wd, "-o", out]
        if model:
            cmd += ["-m", model]
        if effort:
            cmd += ["-c", f"model_reasoning_effort={effort}"]
        cmd.append("-")  # prompt from stdin
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        if r.returncode:
            raise RuntimeError(f"codex exec failed ({r.returncode}): {(r.stderr or r.stdout)[-2000:]}")
        ask.last_trace = r.stdout  # JSONL events: what the agent did (commands it ran, files it read)
        if not os.path.exists(out):
            raise RuntimeError(f"codex exec wrote no answer: {(r.stderr or r.stdout)[-2000:]}")
        with open(out, encoding="utf-8", errors="replace") as f:
            return f.read()
    ask.label = f"codex{' ' + model if model else ''}"
    return ask


def claude_code_author(model: str = None, effort: str = None, timeout: float = 900.0):
    exe = find_claude()

    def ask(prompt: str) -> str:
        cmd = [exe, "-p", "--output-format", "json", "--tools", "", "--no-session-persistence"]
        if model:
            cmd += ["--model", model]
        if effort:
            cmd += ["--effort", effort]
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                           timeout=timeout, env=env)
        if r.returncode:
            raise RuntimeError(f"claude -p failed ({r.returncode}): {(r.stderr or r.stdout)[-2000:]}")
        try:
            d = json.loads(r.stdout)
        except json.JSONDecodeError:
            return r.stdout
        if d.get("is_error"):
            raise RuntimeError(f"claude -p error: {d.get('result')}")
        ask.cost_usd = getattr(ask, "cost_usd", 0.0) + float(d.get("total_cost_usd") or 0.0)
        return d.get("result", "")
    ask.label = f"claude-code{' ' + model if model else ''}"
    return ask


def api_author(model: str = "claude-opus-5-5", effort: str = "high"):
    import anthropic  # optional dependency
    client = anthropic.Anthropic()

    def ask(prompt: str) -> str:
        # Server-side refusal fallback (beta): on a policy decline the API re-runs the request on a fallback model.
        resp = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": effort},
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"the model declined: {resp.stop_details}")
        return "".join(b.text for b in resp.content if b.type == "text")
    ask.label = f"api {model}"
    return ask


def cmd_author(command: str):
    def ask(prompt: str) -> str:
        r = subprocess.run(command, shell=True, input=prompt, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            raise RuntimeError(f"{command!r} failed ({r.returncode}): {r.stderr[-2000:]}")
        return r.stdout
    ask.label = f"cmd {command}"
    return ask


def make_author(spec: str, model: str = None, effort: str = None):
    if spec == "codex":
        return codex_author(model, effort)
    if spec == "claude-code":
        return claude_code_author(model, effort)
    if spec == "api":
        return api_author(model or "claude-opus-5-5", effort or "high")
    if spec.startswith("cmd:"):
        return cmd_author(spec[4:])
    raise ValueError(f"unknown author {spec!r} (codex | claude-code | api | cmd:COMMAND)")


# ------------------------------------------------------------------ targets

@dataclass
class Check:
    ok: bool
    summary: str  # one line
    failures: list = field(default_factory=list)  # human/AI-readable lines
    status: str = ""  # "proved" | "wrong" (a counterexample) | "undecided" (no proof either way)
    wrong_cases: int = 0  # exhaustive checks: how many cases differ
    space: int = 0

    def __post_init__(self):
        if not self.status:
            self.status = "proved" if self.ok else "wrong"


def _type_text(t) -> str:
    if isinstance(t, BoolT):
        return "bool (unit is 0 or 1)"
    if isinstance(t, IntT):
        return f"int {t.lo}..{t.hi} (unit holds the integer)"
    return f"one of {{{', '.join(t.values)}}} (one-hot: one unit per value, exactly one is 1)"


class Target:
    """What is being written: one module, its spec, its checker."""
    kind = "A"  # "A" rule module | "B" open module

    def interface(self) -> str:
        prog = self.prog
        lines = ["Input vector (in this order):"]
        for v in prog.inputs + prog.states:
            lines.append(f"  {v.name}: {_type_text(v.type)}" + ("  [current state]" if v in prog.states else ""))
        lines.append(f"  units: {input_labels(prog)}")
        lines.append("Output vector (in this order):")
        for v in prog.outputs + prog.states:
            nxt = "  [next state]" if v in prog.states else ""
            lines.append(f"  {v.name}{chr(39) if nxt else ''}: {_type_text(v.type)}{nxt}")
        lines.append(f"  units: {output_labels(prog)}")
        return "\n".join(lines)

    def network_from_text(self, text: str) -> Network:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
        raw = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
        if not raw:
            raise ValueError("no JSON object in the answer")
        d = json.loads(raw)
        d.setdefault("format", "ganglion-net/0.1")
        d.setdefault("inputs", input_labels(self.prog))
        d.setdefault("outputs", output_labels(self.prog))
        net = Network.from_dict(d)
        if net.input_labels != input_labels(self.prog) or net.output_labels != output_labels(self.prog):
            raise ValueError(f"inputs/outputs must be exactly {input_labels(self.prog)} / {output_labels(self.prog)}")
        return net


class ProgramTarget(Target):
    """A single .gn rule program (kind A, outside any system)."""

    def __init__(self, path: str):
        from .parser import parse_file
        self.path = path
        self.prog = parse_file(path)
        self.name = self.prog.name
        if not self.prog.rules:
            raise ValueError(f"{path} has no rules: an open module needs a system (.gns) and its asserts")

    def spec(self) -> str:
        with open(self.path, encoding="utf-8") as f:
            src = f.read()
        return ("The network must compute EXACTLY what these rules compute, for every combination of inputs and "
                "states in their declared ranges (first rule whose condition holds fires; outputs it does not set "
                "take their default; states it does not set keep their value; int assignments saturate at the "
                "declared range" + (DIVISION_NOTE if SPEC_DIVISION else "") + "):\n\n" + src
                + (RECIPE if SPEC_RECIPE else ""))

    def check(self, net: Network, max_examples: int = 8) -> Check:
        return _check_rules(self.prog, net, max_examples)


# Integer division in rules: floor (toward minus infinity), as in Python.  Stated in the prompt since the ladder
# follow-up (docs/design.md 6.8): left out, Codex truncated toward zero on 4 of 4 runs of arith_l4/l5; stated, 0 of 6
# wrong.  False reproduces the prompt of the first ladder run.
SPEC_DIVISION = True
DIVISION_NOTE = "; a / d is floor division, rounding toward minus infinity also for negatives: (-5) / 3 = -2"

# A construction for rule programs that makes enum outputs one-hot by design (the remaining failure of the ladder:
# docs/design.md 6.8).  With it: 0 semantic errors on enums/ranges in 10 runs (before: 3 runs of 6), all 10 runs
# proved; but 2 shape errors (array lengths) on the 64-rule problem.  False reproduces the earlier prompts.
SPEC_RECIPE = True
RECIPE = """

A construction that always works (use it, or anything else that is exact):
1. c_i = a 0/1 unit for the condition of rule i (comparisons on integers: step(x >= k) = relu(x-k+1) - relu(x-k);
   AND of 0/1 units: relu(a+b+...-(n-1)); OR: 1 - AND of the negations; NOT a = 1 - a).
2. f_i = 1 exactly when rule i is the FIRST true rule: f_i = relu(c_i - c_1 - ... - c_(i-1)).
   f_none = 1 - (f_1 + ... + f_n) is 1 when no rule fires (for an else rule, f_else = f_none).
   Exactly one of f_1..f_n, f_none is 1 for every input.
3. Enum output (or next state) X, unit X=v: the sum over ALL f_j (including f_none) of
   - f_j, if rule j sets X to the constant v;
   - f_j, if rule j does not set X and the default of output X is v;
   - relu(f_j + [X=v now] - 1), if rule j does not set state X (it keeps its value).
   Every f_j lands in exactly one value of X, so X is one-hot by construction.  Check that for each enum.
4. Int output Y = sum over j of gate(f_j, y_j), y_j = what rule j assigns (or the default / current value),
   with y_j in [lo..hi]: gate(f, y) = relu(y - lo - (hi-lo)*(1-f)) + lo*f  (= y when f = 1, 0 when f = 0);
   then saturate to the declared range: clamp(y, lo, hi).
   Bool outputs are 0/1 ints: the same gate with lo=0, hi=1 is relu(f + y - 1).
Carry units that a later layer needs forward with relu(x) (x >= 0) or relu(x) - relu(-x)."""

SYMBOLIC_SECONDS = 300.0  # time limit of one symbolic proof (per stage); `ganglion fix --proof-seconds`
MAX_BITS = 60  # the symbolic verifier works with bounds below 2^60


def _magnitude_hint(prog, net) -> str:
    """A hint when plain interval arithmetic bounds the values above 2^MAX_BITS.  Only a hint: interval bounds of
    deep networks are loose, and networks far over it are still proved with lemmas (claims)."""
    from .cexport import net_bounds
    worst, per_layer = net_bounds(prog, net)
    if worst < (1 << MAX_BITS):
        return ""
    where = ""
    for li, units in enumerate(per_layer):
        big = [j for j, (lo, hi) in enumerate(units) if max(abs(lo), abs(hi)) >= (1 << MAX_BITS)]
        if big:
            where = f" (first in layer {li}, units {big[:6]})"
            break
    return (f"Interval arithmetic over the declared input ranges lets a value or partial sum reach about "
            f"2^{worst.bit_length() - 1}{where}; values that provably stay small (below 2^{MAX_BITS}) are much "
            f"easier to prove.")


def _check_rules(prog, net, max_examples) -> Check:
    from .codec import fmt_assign
    from .symbolic import _space
    from .verify import DEFAULT_LIMIT, verify
    wrong_cases = 0
    if _space(prog) <= DEFAULT_LIMIT:
        rep = verify(prog, net, max_examples=max_examples)
        exs, ok, summary = rep.examples, rep.ok and rep.exhaustive, rep.summary()
        wrong_cases = rep.failures
        if not rep.ok:
            summary = f"wrong on {rep.failures} of {rep.space} cases"
    else:
        from .symbolic import symbolic_verify
        sr = symbolic_verify(prog, net, time_limit=SYMBOLIC_SECONDS)
        exs, ok, summary = ([sr.example] if sr.example else []), sr.ok, sr.summary()
        if not ok and not exs:  # undecided: say why, so the author can make the network easier to prove
            return Check(False, summary, status="undecided", failures=[f"the proof could not decide: {summary}.  Prefer smaller weights and "
                                          f"fewer layers; hidden values with tight, obvious bounds are easier.  "
                                          + _magnitude_hint(prog, net)], space=_space(prog))
    lines = []
    for ce in exs:
        got = ce.got if isinstance(ce.got, str) else f"{fmt_assign(ce.got[0])} | next {fmt_assign(ce.got[1])}"
        lines.append(f"inputs [{fmt_assign(ce.inputs)}] state [{fmt_assign(ce.state)}]: "
                     f"rules give {fmt_assign(ce.expected[0])} | next {fmt_assign(ce.expected[1])}; "
                     f"your network gives {got}")
    return Check(ok, summary, lines, wrong_cases=wrong_cases, space=_space(prog))


class SystemTarget(Target):
    """One module of a .gns system: kind A (rule module) or B (open module, judged by the system asserts)."""

    def __init__(self, path: str, module: str, nets: dict = None):
        from . import system as S
        self.S = S
        self.path = path
        self.sys = S.parse_system(path, nets=nets)
        if module not in self.sys.modules:
            raise ValueError(f"no module {module} in {path} (modules: {', '.join(self.sys.order)})")
        self.name = module
        self.mod = self.sys.modules[module]
        self.prog = self.mod.prog
        self.kind = "B" if self.mod.open else "A"
        self.nets = S.compile_modules(self.sys)  # the other modules' networks, compiled once

    def spec(self) -> str:
        texts = []
        with open(self.path, encoding="utf-8") as f:
            texts.append(f"=== system {os.path.basename(self.path)} ===\n{f.read()}")
        for m in self.sys.order:
            with open(self.sys.modules[m].path, encoding="utf-8") as f:
                texts.append(f"=== module {m} ({os.path.basename(self.sys.modules[m].path)}) ===\n{f.read()}")
        ctx = "\n\n".join(texts)
        if self.kind == "A":
            return (f"You are writing the weights of module `{self.name}`, a rule module.  Its network must compute "
                    f"EXACTLY what its rules compute on every input/state in the declared ranges.  The whole system "
                    f"is shown for context.\n\n{ctx}")
        asserts = "\n".join(f"  {a.name}: {a.text}" for a in self.sys.asserts)
        return (f"You are writing the weights of module `{self.name}`, an OPEN module: it has no rules, so how it "
                f"behaves is your design.  Ganglion appends an exact clamp to its outputs (each output is cut to its "
                f"declared range), then requires every assert of the system to hold on every tick, for every value "
                f"the other modules can produce.  The other modules run their rules exactly.\n\nAsserts:\n{asserts}"
                f"\n\n{ctx}")

    def install(self, net: Network) -> Network:
        """The network as the system runs it (open modules: clamped)."""
        run = self.S.guard(self.prog, net) if self.mod.open else net
        self.mod.net = run
        self.nets[self.name] = run
        return run

    def check(self, net: Network, max_examples: int = 8) -> Check:
        run = self.install(net)
        if self.kind == "A":
            c = _check_rules(self.prog, run, max_examples)
            if not c.ok:
                return c
        else:
            proofs = self.S.prove(self.sys, {**self.nets})
            p = next(p for p in proofs if p.module == self.name)
            if not p.ok:
                return Check(False, p.detail, [p.detail])
        bad, lines, undecided = [], [], 0
        for a in self.sys.asserts:
            r = self.S.prove_assert(self.sys, a, max_examples=max_examples)
            if r.ok:
                continue
            bad.append(a.name)
            if not r.example:
                undecided += 1
                lines.append(f"assert {a.name} ({a.text}): could not be decided ({r.note})")
                continue
            for ex in r.example.get("all", [r.example]):
                ins = ex["opened inputs"].get(self.name)
                outs = ex["opened outputs"].get(self.name)
                where = (f"; module {self.name} got [{_fmt(ins)}] and output [{_fmt(outs)}]" if ins is not None
                         else "")
                lines.append(f"assert {a.name} ({a.text}) fails: {_fmt(ex['property values'])}{where}")
        if bad:
            st = "undecided" if undecided == len(bad) else "wrong"
            return Check(False, f"asserts failing: {', '.join(bad)}", lines, status=st)
        return Check(True, f"module proved, all {len(self.sys.asserts)} asserts proved", [])


def _fmt(d) -> str:
    return ", ".join(f"{k}={fmt_value(v)}" for k, v in (d or {}).items())


def tool_summary(trace: str) -> str:
    """Commands/tools the author ran, from a Codex --json event stream ('' if none)."""
    cmds = []
    for line in trace.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = ev.get("item") or {}
        if ev.get("type") == "item.completed" and item.get("type") not in (None, "agent_message", "reasoning"):
            c = item.get("command") or item.get("type")
            cmds.append(str(c)[:120])
    return f"{len(cmds)} ({'; '.join(cmds[:5])}{' ...' if len(cmds) > 5 else ''})" if cmds else ""


# ------------------------------------------------------------------ the loop

NET_RULES = """Network format (Ganglion integer ReLU network):
- All weights and biases are integers (no fractions).  All arithmetic is exact integer arithmetic.
- h0 = the input vector.  For each layer: h = W @ h_prev + b; if "relu" is true, h = max(h, 0).
- W has one row per unit of the layer and one column per unit of the previous layer.
- The last layer must have "relu": false and exactly one row per output unit.
- bool outputs must be exactly 0 or 1, enum outputs exactly one-hot, int outputs the integer itself (no rounding).
Useful exact building blocks on integers: step(x >= k) = relu(x-k+1) - relu(x-k); min(x,c) = x - relu(x-c);
AND of 0/1 values a,b = relu(a+b-1); clamp(y,lo,hi) = lo + relu(y-lo) - relu(y-hi).
Large networks: build the JSON with a short script you run (do not type long arrays by hand), and check the shapes
before answering: every layer has len(b) == rows of W, and each W row has as many entries as the previous layer has units.
Answer with ONLY one JSON object, no prose:
{"inputs": [...], "outputs": [...], "layers": [{"W": [[...]], "b": [...], "relu": true}, ..., {"W": [[...]], "b": [...], "relu": false}]}"""


@dataclass
class Round:
    n: int
    ok: bool
    summary: str
    neurons: int = 0
    seconds: float = 0.0
    error: str = ""
    status: str = ""  # proved | wrong | undecided | invalid | author_error
    wrong_cases: int = 0
    space: int = 0
    tools: str = ""  # tools the author used (Codex trace)
    author_seconds: float = 0.0


def build_prompt(target: Target, current: Network = None, history: list = None, last: Check = None,
                 note: str = "") -> str:
    parts = [f"You write the weights of a small exact neural network for Ganglion (module `{target.name}`).",
             target.spec(), target.interface(), NET_RULES]
    if current is not None:
        parts.append("Current weights (they fail the checks below; fix them or replace them):\n"
                     + json.dumps({"inputs": current.input_labels, "outputs": current.output_labels,
                                   "layers": [{"W": L.W.tolist(), "b": L.b.tolist(), "relu": L.relu}
                                              for L in current.layers]}))
    if last is not None and not last.ok:
        parts.append("The checker found these counterexamples (exact, not samples):\n"
                     + "\n".join(f"- {x}" for x in last.failures[:12]))
    if note:
        parts.append(note)
    if history:
        parts.append("Earlier attempts in this loop:\n" + "\n".join(
            f"- round {r.n}: {'ok' if r.ok else 'failed'}: {r.error or r.summary}" for r in history))
    if target.kind == "A":
        parts.append("Smaller is better (fewer ReLU units), but exactness comes first.")
    return "\n\n".join(parts)


def run_loop(target: Target, author, rounds: int = 5, start: Network = None, workdir: str = None,
             log=print) -> tuple:
    """Returns (network or None, list of Round).  The network returned is proved."""
    workdir = workdir or os.path.join(os.getcwd(), f"fix_{target.name}")
    os.makedirs(workdir, exist_ok=True)
    history, current, last = [], start, None
    if start is not None:
        last = target.check(start)
        log(f"start: {last.summary}")
        if last.ok:
            return start, history
    note = ""
    for n in range(1, rounds + 1):
        prompt = build_prompt(target, current, history, last, note)
        with open(os.path.join(workdir, f"round{n}.prompt.txt"), "w", encoding="utf-8") as f:
            f.write(prompt)
        t0 = time.perf_counter()
        try:
            answer = author(prompt)
        except Exception as e:  # noqa: BLE001 - a failed call ends the loop, it is not the AI's fault
            log(f"round {n}: author failed: {e}")
            history.append(Round(n, False, "author failed", error=str(e), status="author_error"))
            break
        author_s = time.perf_counter() - t0
        with open(os.path.join(workdir, f"round{n}.answer.txt"), "w", encoding="utf-8") as f:
            f.write(answer)
        tools = ""
        trace = getattr(author, "last_trace", None)
        if trace:
            with open(os.path.join(workdir, f"round{n}.trace.jsonl"), "w", encoding="utf-8") as f:
                f.write(trace)
            tools = tool_summary(trace)
            if tools:
                log(f"round {n}: the author used tools: {tools}")
        try:
            net = target.network_from_text(answer)
        except (ValueError, KeyError, TypeError) as e:
            r = Round(n, False, "invalid answer", seconds=time.perf_counter() - t0, error=f"invalid answer: {e}",
                      status="invalid", tools=tools, author_seconds=author_s)
            history.append(r)
            log(f"round {n}: {r.error}")
            note = f"Your previous answer could not be used: {e}.  Answer with one valid JSON object only."
            continue
        net.save(os.path.join(workdir, f"round{n}.json"))
        try:
            last = target.check(net)
        except Exception as e:  # noqa: BLE001 - a checker crash on these weights is a failed round, not the end
            last = Check(False, f"checker failed: {type(e).__name__}", status="undecided", failures=
                         [f"the checker could not handle these weights ({type(e).__name__}: {str(e)[:200]}); "
                          f"keep weights and hidden values small.  " + _magnitude_hint(target.prog, net)])
        r = Round(n, last.ok, last.summary, net.neuron_count(), time.perf_counter() - t0, status=last.status,
                  wrong_cases=last.wrong_cases, space=last.space, tools=tools, author_seconds=author_s)
        history.append(r)
        log(f"round {n}: {net.neuron_count()} neurons, {'PROVED' if last.ok else 'FAILED'}: {last.summary}")
        for x in last.failures[:3]:
            log(f"    {x}")
        with open(os.path.join(workdir, "log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"round": n, "ok": last.ok, "status": last.status, "summary": last.summary,
                                "neurons": net.neuron_count(), "failures": last.failures[:12]},
                               ensure_ascii=False) + "\n")
        if last.ok:
            return net, history
        current, note = net, ""
    return None, history
