"""Properties over time, proved on every reachable state of the closed loop (.gnv files).

A system's `assert` is a property of ONE tick, proved with module states taken as any value of their type.  Many
requirements are about time instead: "the door stays open at least 3 ticks", "every call is served".  Those need
(1) the states the system can actually reach, and (2) a model of the world that answers the controller.

    check   := "check" PATH.gns  stmt*
    stmt    := "env" IDENT ("=" PATH)?                the world: a rule module (.gn), used only for checking
             | "wire" SRC "->" DST                     SRC: system input/output, MOD.output, ENV.state
                                                       DST: ENV.input, or a system input (the world drives it)
             | "always" IDENT ":" COND                 COND holds on every tick of every run
             | "respond" IDENT ":" COND "~>" COND ("unless" COND)? ("within" INT)?
                                                       every trigger is followed by the goal; ticks where
                                                       "unless" holds restart the clock (a disturbance);
                                                       the worst wait is computed exactly and reported
    COND: a .gn condition over system inputs and outputs and MOD.PORT (any input, output or state of a module or
    env), plus past-time operators (each one a small monitor that runs alongside):
        prev(c)        c held on the previous tick (false on the first)
        held(N, c)     c held on each of the last N ticks, this one included
        once(N, c)     c held on at least one of the last N ticks, this one included
        once(c)        c held on some tick so far
        since(a, b)    b held on some tick, and a on every tick after it

One tick of the closed loop:
  1. envs that do not read the controller ("before" envs: sensors) run, in wire order; their outputs drive
     system inputs;
  2. the controller modules run (as their rules: the module proofs make the networks equal to them);
  3. envs that read the controller ("after" envs: the plant) run and update their states.
  Every system input not driven by an env, and every env input not wired, is free: any value of its type, chosen
  anew on each tick (buttons, disturbances).  Env states are read as their value at the start of the tick.

The proof is exhaustive: starting from the initial states, every free value is tried on every reachable state,
until no new state appears.  `always` fails at the first reachable tick where COND is false; the counterexample
is a shortest run.  `respond` adds two monitor bits (a trigger is pending; this tick counts) and finds the
longest chain of counted ticks: a cycle of counted ticks means some run waits forever (a lasso is shown);
otherwise the longest chain is the exact worst case, and a run that reaches it is shown."""
from __future__ import annotations

import itertools
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .ast import BoolT, EnumT, GangError, IntT, domain, fmt_value
from .interp import eval_cond, initial_state, step as rules_step
from .parser import parse, parse_file
from . import system as S
from .vexec import vec_net_step, vec_step

TABLE_MAX = 4_000_000  # module cases (inputs x states) tabulated up front; past it, computed when needed
CHUNK = 1 << 20        # (state, free) edges computed per step call: bounds the memory of one pass

_ID = r"[A-Za-z_][A-Za-z0-9_]*"
_TEMPORAL = ("prev", "held", "once", "since")


@dataclass
class Prop:
    kind: str  # always | respond
    name: str
    text: str
    conds: dict  # always: {"ok": c}; respond: {"trigger", "goal", "unless"?}
    within: int = None
    line: int = 0


@dataclass
class Harness:
    path: str
    sys: object  # System
    envs: dict = field(default_factory=dict)  # name -> Program
    wires: list = field(default_factory=list)  # (src key, dst key, line)
    props: list = field(default_factory=list)
    before: list = field(default_factory=list)
    after: list = field(default_factory=list)


# ------------------------------------------------------------------ parsing

def parse_harness(path: str, nets: dict = None) -> Harness:
    with open(path, encoding="utf-8") as f:
        src = f.read()
    base = os.path.dirname(os.path.abspath(path))
    h = None
    raw_props = []

    def err(ln, msg):
        raise GangError(f"{path}:{ln}: {msg}")

    for ln, raw in enumerate(S._strip_comments(src).split("\n"), 1):
        text = raw.strip()
        if not text:
            continue
        if m := re.fullmatch(r"check\s+(\S+)", text):
            if h is not None:
                err(ln, "a second 'check' line")
            p = m.group(1) if os.path.isabs(m.group(1)) else os.path.join(base, m.group(1))
            h = Harness(path, S.parse_system(p, nets=nets))
            continue
        if h is None:
            err(ln, "expected 'check SYSTEM.gns' first")
        if m := re.fullmatch(rf"env\s+({_ID})(?:\s*=\s*(\S+))?", text):
            name = m.group(1)
            if name in h.envs or name in h.sys.modules:
                err(ln, f"{name} is already declared")
            p = m.group(2) or name + ".gn"
            p = p if os.path.isabs(p) else os.path.join(base, p)
            try:
                h.envs[name] = parse_file(p)
            except GangError as e:
                err(ln, f"env {name}: {e}")
        elif m := re.fullmatch(rf"wire\s+({_ID}(?:\.{_ID})?)\s*->\s*({_ID}(?:\.{_ID})?)", text):
            h.wires.append((m.group(1), m.group(2), ln))
        elif m := re.fullmatch(rf"always\s+({_ID})\s*:\s*(.+)", text):
            raw_props.append(("always", m.group(1), m.group(2), ln))
        elif m := re.fullmatch(rf"respond\s+({_ID})\s*:\s*(.+)", text):
            raw_props.append(("respond", m.group(1), m.group(2), ln))
        else:
            err(ln, f"cannot read: {text!r}")
    if h is None:
        raise GangError(f"{path}: empty (expected 'check SYSTEM.gns')")
    _check_wires(h, err)
    for kind, name, text, ln in raw_props:
        if any(p.name == name for p in h.props):
            err(ln, f"{name} is already declared")
        if kind == "always":
            h.props.append(Prop(kind, name, text, {"ok": text}, line=ln))
            continue
        m = re.fullmatch(r"(.+?)\s*~>\s*(.+?)(?:\s+unless\s+(.+?))?(?:\s+within\s+(\d+))?", text)
        if not m:
            err(ln, "respond: expected TRIGGER ~> GOAL [unless COND] [within N]")
        conds = {"trigger": m.group(1), "goal": m.group(2)}
        if m.group(3):
            conds["unless"] = m.group(3)
        h.props.append(Prop(kind, name, text, conds, int(m.group(4)) if m.group(4) else None, ln))
    return h


def _vars(prog, kinds=("inputs", "outputs", "states")):
    for k in kinds:
        for v in getattr(prog, k):
            yield k, v


def _check_wires(h: Harness, err) -> None:
    s = h.sys
    seen = {}
    for src, dst, ln in h.wires:
        st = signal_type(h, src)
        if st is None:
            err(ln, f"{src}: no such signal (system input/output, MODULE.port or ENV.port/state)")
        if "." in dst:
            mod, port = dst.split(".")
            if mod not in h.envs:
                err(ln, f"{dst}: only env inputs (or system inputs) can be wired here")
            v = S._var(h.envs[mod].inputs, port)
            if v is None:
                err(ln, f"env {mod} has no input {port}")
        else:
            v = s.input_var(dst)
            if v is None:
                err(ln, f"{dst} is not a system input")
            if "." not in src or src.split(".")[0] not in h.envs:
                err(ln, f"{src} -> {dst}: a system input can only be driven by an env (output or state)")
        if dst in seen:
            err(ln, f"{dst} is already wired (line {seen[dst]})")
        seen[dst] = ln
        if not S.fits(st, v.type):
            err(ln, f"type mismatch: {src} is {st}, which does not fit {dst} : {v.type}")
    # phase of each env: "after" if it (transitively) reads the controller
    reads = {e: [src for src, dst, _ in h.wires if dst.startswith(e + ".")] for e in h.envs}
    ctrl_outs = {o for o, _, _ in s.outputs}

    def touches_ctrl(src):
        if "." in src:
            m, p = src.split(".")
            if m in s.modules:
                return True
            return m in h.envs and S._var(h.envs[m].outputs, p) is not None and m in after
        return src in ctrl_outs

    after = set()
    changed = True
    while changed:
        changed = False
        for e in h.envs:
            if e not in after and any(touches_ctrl(x) for x in reads[e]):
                after.add(e)
                changed = True
    for src, dst, ln in h.wires:
        if "." not in dst and "." in src:
            m, p = src.split(".")
            if m in after and S._var(h.envs[m].outputs, p) is not None:
                err(ln, f"{src} -> {dst}: env {m} reads the controller, so its outputs come too late to drive a "
                        f"system input; drive it from a state of {m} (read at the start of the tick) instead")

    wired_src = {dst: src for src, dst, _ in h.wires}

    def deps(e):
        """envs whose outputs e reads in the same tick (states are read as they were: no ordering needed)"""
        out = set()
        for x in reads[e]:
            if "." not in x:
                x = wired_src.get(x, "")
            if "." in x:
                m, p = x.split(".")
                if m in h.envs and S._var(h.envs[m].outputs, p) is not None:
                    out.add(m)
        return out

    for phase, names in (("before", [e for e in h.envs if e not in after]), ("after", [e for e in h.envs if e in after])):
        order = []
        while len(order) < len(names):
            ready = [e for e in names if e not in order and (deps(e) & set(names)) <= set(order)]
            if not ready:
                err(1, f"env wires form a cycle among {', '.join(e for e in names if e not in order)}")
            order.append(ready[0])
        setattr(h, phase, order)


def signal_type(h: Harness, key: str):
    s = h.sys
    if "." in key:
        m, p = key.split(".")
        prog = s.modules[m].prog if m in s.modules else h.envs.get(m)
        if prog is None:
            return None
        v = next((v for _, v in _vars(prog) if v.name == p), None)
        return v.type if v else None
    v = s.input_var(key)
    if v:
        return v.type
    src = next((src for o, src, _ in s.outputs if o == key), None)
    return s.output_type(src) if src else None


# ------------------------------------------------------------------ the closed loop as tables

def _radix(t) -> int:
    return len(domain(t))


def _conv(src_t, dst_t) -> np.ndarray:
    dd = domain(dst_t)
    return np.array([dd.index(v) for v in domain(src_t)], dtype=np.int64)


class _Table:
    """One module's step over its whole domain: (inputs x states) index -> output / next-state value indices."""

    def __init__(self, prog, run):
        self.prog = prog
        self.keys = [v for _, v in _vars(prog, ("inputs", "states"))]
        self.radix = [_radix(v.type) for v in self.keys]
        n = int(np.prod(self.radix, dtype=np.int64)) if self.radix else 1
        if n > TABLE_MAX:
            raise GangError(f"module {prog.name}: {n:,} cases are too many to tabulate")
        n_in = len(prog.inputs)
        outs = {v.name: np.zeros(n, dtype=np.int64) for v in prog.outputs}
        nxt = {v.name: np.zeros(n, dtype=np.int64) for v in prog.states}
        doms = [domain(v.type) for v in self.keys]
        odom = {v.name: domain(v.type) for v in list(prog.outputs) + list(prog.states)}
        for i, combo in enumerate(itertools.product(*doms)):
            ins = {v.name: x for v, x in zip(self.keys[:n_in], combo)}
            st = {v.name: x for v, x in zip(self.keys[n_in:], combo[n_in:])}
            o, ns = run(ins, st)
            for k, x in o.items():
                outs[k][i] = odom[k].index(x)
            for k, x in ns.items():
                nxt[k][i] = odom[k].index(x)
        self.outs, self.nxt = outs, nxt
        self.stride = []
        acc = 1
        for r in reversed(self.radix):
            self.stride.insert(0, acc)
            acc *= r

    def index(self, arrays: list) -> np.ndarray:
        idx = 0
        for a, st in zip(arrays, self.stride):
            idx = idx + a * st
        return idx

    def apply(self, cols: list) -> tuple:
        """Value-index columns of (inputs, states) -> (outputs, next states) as value-index columns."""
        i = self.index(cols)
        return {k: a[i] for k, a in self.outs.items()}, {k: a[i] for k, a in self.nxt.items()}


def _to_values(t, idx: np.ndarray) -> np.ndarray:
    if isinstance(t, BoolT):
        return idx.astype(bool)
    if isinstance(t, IntT):
        return t.lo + idx
    return np.array(t.values)[idx]


def _to_index(t, vals) -> np.ndarray:
    vals = np.asarray(vals)
    if isinstance(t, BoolT):
        return vals.astype(np.int64)
    if isinstance(t, IntT):
        return vals.astype(np.int64) - t.lo
    order = np.argsort(np.array(t.values))
    srt = np.array(t.values)[order]
    return order[np.searchsorted(srt, vals)].astype(np.int64)


class _LazyTable:
    """A module too big to tabulate: each needed case is computed when asked, batched (vexec), with the same
    semantics as the table (rules by vec_step, open modules by their network)."""

    def __init__(self, prog, vrun):
        self.prog, self.vrun = prog, vrun

    def apply(self, cols: list) -> tuple:
        p = self.prog
        n = len(cols[0]) if cols else 1
        ins = {v.name: _to_values(v.type, c) for v, c in zip(p.inputs, cols)}
        st = {v.name: _to_values(v.type, c) for v, c in zip(p.states, cols[len(p.inputs):])}
        outs, nxt = self.vrun(ins, st, n)
        return ({v.name: _to_index(v.type, np.broadcast_to(outs[v.name], (n,))) for v in p.outputs},
                {v.name: _to_index(v.type, np.broadcast_to(nxt[v.name], (n,))) for v in p.states})


def _table(prog, run, vrun):
    n = int(np.prod([_radix(v.type) for _, v in _vars(prog, ("inputs", "states"))], dtype=np.int64))
    return _Table(prog, run) if n <= TABLE_MAX else _LazyTable(prog, vrun)


class Loop:
    """The closed loop: packed state = every controller and env state; free values per tick."""

    def __init__(self, h: Harness):
        self.h = h
        s = h.sys
        self.tables = {}
        for m in s.order:
            mod = s.modules[m]
            run = (lambda ins, st, mod=mod: S._net_step(mod.prog, mod.net, ins, st)) if mod.open else \
                  (lambda ins, st, prog=mod.prog: rules_step(prog, ins, st))
            vrun = (lambda ins, st, n, mod=mod: vec_net_step(mod.prog, mod.net, ins, st, n)) if mod.open else \
                   (lambda ins, st, n, prog=mod.prog: vec_step(prog, ins, st, n))
            self.tables[m] = _table(mod.prog, run, vrun)
        for e, prog in h.envs.items():
            self.tables[e] = _table(prog, lambda ins, st, prog=prog: rules_step(prog, ins, st),
                                    lambda ins, st, n, prog=prog: vec_step(prog, ins, st, n))
        self.state_vars = []  # (module, Var)
        for m in list(s.order) + h.before + h.after:
            prog = s.modules[m].prog if m in s.modules else h.envs[m]
            self.state_vars += [(m, v) for v in prog.states]
        self.radix = [_radix(v.type) for _, v in self.state_vars]
        self.n_states = int(np.prod([float(r) for r in self.radix])) if self.radix else 1
        if self.n_states > 2 ** 62:
            raise GangError("the closed loop has too many states to pack")
        self.init = [domain(v.type).index(initial_state_value(v)) for _, v in self.state_vars]
        wired = {dst: src for src, dst, _ in h.wires}
        self.wired = wired
        self.free = [(v.name, v.type) for v in s.inputs if v.name not in wired]
        for e in h.before + h.after:
            self.free += [(f"{e}.{v.name}", v.type) for v in h.envs[e].inputs if f"{e}.{v.name}" not in wired]
        self.free_radix = [_radix(t) for _, t in self.free]
        self.F = int(np.prod(self.free_radix, dtype=np.int64)) if self.free else 1
        if self.F > 1_000_000:
            raise GangError(f"{self.F:,} free value combinations per tick are too many")
        self.free_idx = list(np.unravel_index(np.arange(self.F), self.free_radix)) if self.free else []
        self.types = {}  # signal key -> type
        for v in s.inputs:
            self.types[v.name] = v.type
        for o, src, _ in s.outputs:
            self.types[o] = s.output_type(src)
        for m in list(s.order) + list(h.envs):
            prog = s.modules[m].prog if m in s.modules else h.envs[m]
            for _, v in _vars(prog):
                self.types[f"{m}.{v.name}"] = v.type

    def pack(self, cols: list) -> np.ndarray:
        key = np.zeros(len(cols[0]) if cols else 1, dtype=np.int64)
        for c, r in zip(cols, self.radix):
            key = key * r + c
        return key

    def unpack(self, keys: np.ndarray) -> list:
        cols = []
        k = keys.copy()
        for r in reversed(self.radix):
            cols.insert(0, k % r)
            k //= r
        return cols

    def step(self, states: list, free: list):
        """states/free: value-index columns (same length).  Returns (signals, next state columns)."""
        h, s = self.h, self.h.sys
        sig = {}
        cur = {f"{m}.{v.name}": c for (m, v), c in zip(self.state_vars, states)}
        nxt = dict(cur)
        for (k, _), c in zip(self.free, free):
            sig[k] = c

        def value(src, dst_t):
            if src not in sig and src in self.wired and "." not in src:  # a system input driven by an env
                sig[src] = value(self.wired[src], self.types[src])
            if src in sig:
                a = sig[src]
            elif src in cur:
                a = cur[src]
            else:
                raise KeyError(src)
            return _conv(self.types[src], dst_t)[a]

        def run(m, prog, wire_of):
            t = self.tables[m]
            cols = []
            for v in prog.inputs:
                k = f"{m}.{v.name}"
                if k not in sig:
                    sig[k] = value(wire_of(v.name), v.type)
                cols.append(sig[k])
            for v in prog.states:
                sig[f"{m}.{v.name}"] = cur[f"{m}.{v.name}"]
                cols.append(cur[f"{m}.{v.name}"])
            outs, ns = t.apply(cols)
            for v in prog.outputs:
                sig[f"{m}.{v.name}"] = outs[v.name]
            for v in prog.states:
                nxt[f"{m}.{v.name}"] = ns[v.name]

        for e in h.before:
            run(e, h.envs[e], lambda p, e=e: self.wired[f"{e}.{p}"])
        for v in s.inputs:
            if v.name in self.wired:
                sig[v.name] = value(self.wired[v.name], v.type)
        for m in s.order:
            def wire_of(p, m=m):
                src = s.wire_into(m, p).src
                return src[1] if src[0] is None else f"{src[0]}.{src[1]}"
            run(m, s.modules[m].prog, wire_of)
        for o, src, _ in s.outputs:
            sig[o] = sig[f"{src[0]}.{src[1]}"]
        for e in h.after:
            run(e, h.envs[e], lambda p, e=e: self.wired[f"{e}.{p}"])
        for (m, v) in self.state_vars:  # env states not stepped yet keep their value
            sig.setdefault(f"{m}.{v.name}", cur[f"{m}.{v.name}"])
        value = run = None  # `value` calls itself: break the cycle so the columns are freed now, not by the gc
        return sig, [nxt[f"{m}.{v.name}"] for m, v in self.state_vars]

    def step_keys(self, keys: np.ndarray, want=()):
        """Step every (state, free) edge out of packed states `keys`, CHUNK edges at a time.
        Yields (first state position, next packed keys [n*F], {signal: column} for the signals in `want`)."""
        F = self.F
        per = max(1, CHUNK // F)
        for i in range(0, keys.size, per):
            k = keys[i:i + per]
            cols = [np.repeat(c, F) for c in self.unpack(k)]
            free = [np.tile(c, k.size) for c in self.free_idx]
            sig, nx = self.step(cols, free)
            yield i, self.pack(nx) if nx else np.zeros(k.size * F, dtype=np.int64), {w: sig[w] for w in want}

    def explore(self, max_states: int = 5_000_000):
        """Every reachable state.  Returns (sorted keys, next index [S, F], signals per (state, free) edge).
        The signals are an _EdgeSignals: computed again when asked, not stored (memory: S*F per signal read)."""
        F = self.F
        visited = self.pack([np.array([x]) for x in self.init])
        frontier = visited
        while frontier.size:
            parts = [np.unique(nk) for _, nk, _ in self.step_keys(frontier)]
            keys = np.unique(np.concatenate(parts))
            new = keys[~np.isin(keys, visited, assume_unique=True)]
            visited = np.union1d(visited, new)
            frontier = new
            if visited.size > max_states:
                raise GangError(f"more than {max_states:,} reachable states")
        it = np.int32 if visited.size < 2 ** 31 else np.int64
        nxt = np.empty((visited.size, F), dtype=it)
        for i, nk, _ in self.step_keys(visited):
            n = nk.size // F
            nxt[i:i + n] = np.searchsorted(visited, nk).reshape(n, F)
        return visited, nxt, _EdgeSignals(self, visited)


class _EdgeSignals:
    """Signals of the (state, free) edges, edge e = state position * F + free index.  Columns are made when first
    asked for, in the smallest integer type that holds their value indices, and kept; `at` recomputes all."""

    def __init__(self, loop: Loop, R: np.ndarray):
        self.loop, self.R, self.cols = loop, R, {}

    def columns(self, keys) -> dict:
        miss = [k for k in dict.fromkeys(keys) if k not in self.cols]
        if miss:
            n = self.R.size * self.loop.F
            out = {k: np.empty(n, dtype=np.min_scalar_type(max(_radix(self.loop.types[k]) - 1, 1))) for k in miss}
            for i, _, sig in self.loop.step_keys(self.R, miss):
                for k in miss:
                    c = sig[k]
                    out[k][i * self.loop.F:i * self.loop.F + c.size] = c
            self.cols.update(out)
        return {k: self.cols[k] for k in keys}

    def at(self, e) -> dict:
        e = np.asarray(e, dtype=np.int64).reshape(-1)
        F = self.loop.F
        cols = self.loop.unpack(self.R[e // F])
        free = [c[e % F] for c in self.loop.free_idx]
        return self.loop.step(cols, free)[0]

    def __getitem__(self, key):  # sig[key][e], as when the signals were stored
        return self.columns([key])[key]


def initial_state_value(v):
    return v.default


# ------------------------------------------------------------------ conditions and monitors

def _split_args(text: str) -> list:
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    out.append(cur.strip())
    return out


class Monitors:
    """Past-time operators turned into small state machines, and every condition into a lookup table."""

    def __init__(self, loop: Loop):
        self.loop = loop
        self.ops = []  # (kind, N, [cond ids])
        self.conds = []  # (refs, table, strides)
        self.radix = []  # monitor state radix per op

    def cond(self, text: str) -> int:
        """Rewrite temporal calls into fresh bools, then tabulate the condition over what it reads."""
        text = self._rewrite(text)
        if text.strip() in ("true", "false"):
            self.conds.append(([], np.array([text.strip() == "true"]), []))
            return len(self.conds) - 1
        names = sorted(set(re.findall(rf"\b{_ID}(?:\.{_ID})?\b", text)))
        types = {}
        for n in names:
            if n in self.loop.types:
                types[n] = self.loop.types[n]
            elif re.fullmatch(r"_t\d+", n):
                types[n] = BoolT()
        mangled = lambda n: n.replace(".", "__")  # noqa: E731
        decls = "\n".join(f"input {mangled(n)} : {t}" for n, t in types.items())
        src = f"ganglion cond\n{decls}\noutput ok : bool\nrule " + \
              re.sub(rf"\b({_ID})\.({_ID})\b", r"\1__\2", text) + " -> ok = true\n"
        try:
            prog = parse(src)
        except GangError as e:
            raise GangError(f"condition {text!r}: {e}") from None
        c = prog.rules[0].cond
        refs = sorted(S._cond_refs(c))
        back = {mangled(n): n for n in types}
        rtypes = [types[back[r]] for r in refs]
        doms = [domain(t) for t in rtypes]
        n = int(np.prod([len(d) for d in doms], dtype=np.int64)) if doms else 1
        if n > 2_000_000:
            raise GangError(f"condition {text!r} reads too many values ({n:,} combinations)")
        table = np.array([eval_cond(c, dict(zip(refs, combo))) for combo in itertools.product(*doms)], dtype=bool)
        strides, acc = [], 1
        for d in reversed(doms):
            strides.insert(0, acc)
            acc *= len(d)
        self.conds.append(([back[r] for r in refs], table, strides))
        return len(self.conds) - 1

    def _rewrite(self, text: str) -> str:
        while True:
            m = None
            for mm in re.finditer(rf"\b({'|'.join(_TEMPORAL)})\s*\(", text):
                m = mm
                break
            if not m:
                return text
            start, depth, i = m.end(), 1, m.end()
            while depth:
                if i >= len(text):
                    raise GangError(f"unbalanced parentheses in {text!r}")
                depth += text[i] == "("
                depth -= text[i] == ")"
                i += 1
            args = _split_args(text[start:i - 1])
            kind = m.group(1)
            if kind in ("held", "once") and len(args) == 2:
                if not args[0].isdigit() or int(args[0]) < 1:
                    raise GangError(f"{kind}(N, c): N must be a positive integer, got {args[0]!r}")
                op = (kind, int(args[0]), [self.cond(args[1])])
            elif kind == "once" and len(args) == 1:
                op = ("since", 0, [self.cond("true"), self.cond(args[0])])
            elif kind == "prev" and len(args) == 1:
                op = ("prev", 0, [self.cond(args[0])])
            elif kind == "since" and len(args) == 2:
                op = ("since", 0, [self.cond(args[0]), self.cond(args[1])])
            else:
                raise GangError(f"{kind}(...) with {len(args)} argument(s)")
            self.ops.append(op)
            self.radix.append(op[1] + 1 if op[0] in ("held", "once") else 2)
            text = text[:m.start()] + f" _t{len(self.ops)} " + text[i:]

    def init(self) -> list:
        return [op[1] if op[0] == "once" else 0 for op in self.ops]

    def eval(self, sig: dict, mstate: list):
        """Vectorized: monitor outputs and next monitor states, then any condition id -> bool column."""
        vals = dict(sig)
        nxt = []
        cache = {}

        def c(i):
            if i not in cache:
                refs, table, strides = self.conds[i]
                idx = 0
                for r, st in zip(refs, strides):
                    idx = idx + vals[r].astype(np.int64) * st
                cache[i] = table[idx] if refs else np.full(len(next(iter(sig.values()))), table[0])
            return cache[i]

        for k, ((kind, N, args), m) in enumerate(zip(self.ops, mstate), 1):
            if kind == "prev":
                out, nm = m.astype(bool), c(args[0]).astype(np.int64)
            elif kind == "held":
                nm = np.where(c(args[0]), np.minimum(m + 1, N), 0)
                out = nm >= N
            elif kind == "once":
                nm = np.where(c(args[0]), 0, np.minimum(m + 1, N))
                out = nm < N
            else:  # since
                o = c(args[1]) | (c(args[0]) & m.astype(bool))
                out, nm = o, o.astype(np.int64)
            vals[f"_t{k}"] = out.astype(np.int64)
            nxt.append(nm)
        return c, nxt


# ------------------------------------------------------------------ proving

@dataclass
class TemporalProof:
    prop: Prop
    ok: bool
    detail: str
    trace: list = None  # [(tick dict of free values, chosen signal values)]
    bound: int = None
    nodes: int = 0
    seconds: float = 0.0
    evidence: dict = None  # what a certificate needs (cert.py): the explored product, ranks, a lasso's parts


def _product(loop: Loop, R, nxt, sig, mon: Monitors, extra):
    """BFS over (reachable state, monitor state).  extra.step(cond, extra cols) adds bits and returns
    (more next-state columns, violation column or None); extra.edge_mask(extra cols, more), if there, picks the
    edges to keep for later (else none are kept).  Yields everything needed for traces."""
    F = loop.F
    radix = mon.radix + extra.radix
    init_m = mon.init() + extra.init
    nm_ = len(mon.radix)

    def pack(cols):
        k = np.zeros(len(cols[0]) if cols else 1, dtype=np.int64)
        for c, r in zip(cols, radix):
            k = k * r + c
        return k

    def unpack(keys):
        cols, k = [], keys.copy()
        for r in reversed(radix):
            cols.insert(0, k % r)
            k //= r
        return cols

    M = int(np.prod(radix, dtype=np.int64)) if radix else 1
    reads = sorted({r for refs, _, _ in mon.conds for r in refs if r in loop.types})  # not the _tN monitor outputs
    scols = sig.columns(reads)
    flat = nxt.reshape(-1)
    start_s = int(np.searchsorted(R, loop.pack([np.array([x]) for x in loop.init])[0]))
    start = start_s * M + (int(pack([np.array([x]) for x in init_m])[0]) if radix else 0)
    seen = np.array([start], dtype=np.int64)
    frontier = seen
    all_nodes = [frontier]
    par = [(frontier, np.array([-1], dtype=np.int64), np.array([-1], dtype=np.int64))]  # (node, parent, edge)
    edges = []  # (src node, edge index into sig, dst node), only those extra.edge_mask keeps
    keep = getattr(extra, "edge_mask", None)
    NM = R.size * M  # node ids are below NM
    pair_ok = NM < 3_000_000_000  # NM * NM fits int64
    per = max(1, CHUNK // F)
    while frontier.size:
        found = []
        for i in range(0, frontier.size, per):
            fr = frontier[i:i + per]
            s_idx, m_key = fr // M, fr % M
            e = np.repeat(s_idx, F) * F + np.tile(np.arange(F), fr.size)
            src = np.repeat(fr, F)
            esig = {k: c[e] for k, c in scols.items()} or {"": np.zeros(e.size, dtype=np.int8)}
            mcols = unpack(np.repeat(m_key, F)) if radix else []
            cond, nm = mon.eval(esig, mcols[:nm_])
            more, bad = extra.step(cond, mcols[nm_:])
            dst = flat[e].astype(np.int64) * M + (pack(nm + more) if radix else 0)
            if bad is not None and bad.any():
                j = int(np.argmax(bad))
                return {"violation": (int(src[j]), int(e[j])), "parent": _Parents(par), "M": M}
            if keep is not None:
                k = keep(mcols[nm_:], more)
                ks, ke, kd = src[k], e[k], dst[k]
                if pair_ok:  # many free values lead to the same node: one edge per (src, dst) is enough
                    _, j = np.unique(ks * NM + kd, return_index=True)
                    ks, ke, kd = ks[j], ke[j], kd[j]
                edges.append((ks, ke, kd))
            new, first = np.unique(dst, return_index=True)
            found.append((new, src[first], e[first]))
        new = np.concatenate([f[0] for f in found])
        new, first = np.unique(new, return_index=True)  # the same node from two chunks: the first one wins
        psrc = np.concatenate([f[1] for f in found])[first]
        pe = np.concatenate([f[2] for f in found])[first]
        fresh = ~np.isin(new, seen, assume_unique=True)
        frontier = new[fresh]
        par.append((frontier, psrc[fresh], pe[fresh]))
        seen = np.union1d(seen, frontier)
        all_nodes.append(frontier)
    return {"nodes": np.concatenate(all_nodes), "edges": edges, "parent": _Parents(par), "M": M, "unpack": unpack}


class _Parents:
    """BFS tree: for each node, the node and edge it was first reached by (-1 for the start)."""

    def __init__(self, parts):
        n = np.concatenate([p[0] for p in parts])
        o = np.argsort(n, kind="stable")
        self.n = n[o]
        self.src = np.concatenate([p[1] for p in parts])[o]
        self.e = np.concatenate([p[2] for p in parts])[o]

    def path_to(self, node: int) -> list:
        out = []
        while True:
            i = int(np.searchsorted(self.n, node))
            if self.src[i] < 0:
                break
            out.append(int(self.e[i]))
            node = int(self.src[i])
        out.reverse()
        return out


def _path_to(parent, node):
    return parent.path_to(node)


class _NoExtra:
    radix, init = [], []

    def __init__(self, ok_id):
        self.ok_id = ok_id

    def step(self, cond, cols):
        return [], ~cond(self.ok_id)


class _Respond:
    """Two bits: pending (a trigger not yet answered by the goal) and counted (pending, and no disturbance)."""
    radix, init = [2, 2], [0, 0]

    def __init__(self, ids):
        self.ids = ids

    def step(self, cond, cols):
        pend = (cols[0].astype(bool) | cond(self.ids["trigger"])) & ~cond(self.ids["goal"])
        counted = pend & ~cond(self.ids["unless"]) if "unless" in self.ids else pend
        return [pend.astype(np.int64), counted.astype(np.int64)], None

    @staticmethod
    def edge_mask(cols, more):
        """Only edges between counted nodes matter for the worst wait (prove_property)."""
        return cols[1].astype(bool) & more[1].astype(bool)


def falsify(loop: Loop, props: list, runs: int = 2000, ticks: int = 300, seed: int = 0) -> dict:
    """Random runs, many at once (no state listing): a cheap search for counterexamples before a proof.
    Real inputs change now and then, so each run has its own chance per tick that a free value is drawn anew
    (50 %, 10 %, 2 %, 0.5 %, by run); otherwise it keeps its value.  Returns {prop name: trace} for each property some run breaks
    (`respond`: a wait past `within`); the trace is that run from tick 0, one dict per tick.  Finding nothing
    proves nothing."""
    rng = np.random.default_rng(seed)
    st = [np.full(runs, x, dtype=np.int64) for x in loop.init]
    checks = []
    for p in props:
        if p.kind == "respond" and p.within is None:
            continue
        mon = Monitors(loop)
        ids = {k: mon.cond(v) for k, v in p.conds.items()}
        extra = _NoExtra(ids["ok"]) if p.kind == "always" else _Respond(ids)
        checks.append([p, mon, extra, [np.full(runs, x, dtype=np.int64) for x in mon.init()],
                       [np.full(runs, x, dtype=np.int64) for x in extra.init], np.zeros(runs, dtype=np.int64)])
    found, history = {}, []
    rate = np.array([0.5, 0.1, 0.02, 0.005])[np.arange(runs) % 4]
    free = [rng.integers(0, r, runs) for r in loop.free_radix]
    for t in range(ticks):
        if not checks:
            break
        if t:
            free = [np.where(rng.random(runs) < rate, rng.integers(0, r, runs), f)
                    for f, r in zip(free, loop.free_radix)]
        history.append(free)
        sig, st = loop.step(st, free)
        for c in list(checks):
            p, mon, extra, mst, est, wait = c
            cond, nm = mon.eval(sig, mst)
            more, bad = extra.step(cond, est)
            if p.kind == "respond":
                wait = np.where(more[1].astype(bool), wait + 1, 0)
                bad = wait > p.within
            c[3], c[4], c[5] = nm, more, wait
            if bad is not None and bad.any():
                found[p.name] = _replay(loop, [[f[int(np.argmax(bad))] for f in h] for h in history])
                checks.remove(c)
    return found


def _replay(loop: Loop, frees: list) -> list:
    s = loop.h.sys
    st = [np.array([x], dtype=np.int64) for x in loop.init]
    shown = [k for k, _ in loop.free] + [v.name for v in s.inputs if v.name in loop.wired] + \
            [o for o, _, _ in s.outputs] + [f"{m}.{v.name}" for m, v in loop.state_vars if m in loop.h.envs]
    rows = []
    for f in frees:
        sig, st = loop.step(st, [np.array([x], dtype=np.int64) for x in f])
        rows.append({k: domain(loop.types[k])[int(sig[k][0])] for k in shown})
    return rows


def prove_property(loop: Loop, explored, prop: Prop) -> TemporalProof:
    t0 = time.time()
    R, nxt, sig = explored
    mon = Monitors(loop)
    ids = {k: mon.cond(v) for k, v in prop.conds.items()}
    if prop.kind == "always":
        r = _product(loop, R, nxt, sig, mon, _NoExtra(ids["ok"]))
        if "violation" in r:
            src, e = r["violation"]
            trace = _path_to(r["parent"], src) + [e]
            return TemporalProof(prop, False, f"fails on tick {len(trace) - 1} of the run below", trace,
                                 seconds=time.time() - t0)
        return TemporalProof(prop, True, f"holds on every tick ({r['nodes'].size:,} reachable states x "
                                         f"{loop.F:,} free values)", nodes=r["nodes"].size, seconds=time.time() - t0,
                             evidence={"r": r, "mon": mon})
    r = _product(loop, R, nxt, sig, mon, _Respond(ids))
    nodes, M, unpack = r["nodes"], r["M"], r["unpack"]
    counted = unpack(nodes % M)[-1].astype(bool)
    cn = np.sort(nodes[counted])
    src = np.concatenate([e[0] for e in r["edges"]] + [np.zeros(0, dtype=np.int64)])
    dst = np.concatenate([e[2] for e in r["edges"]] + [np.zeros(0, dtype=np.int64)])
    eid = np.concatenate([e[1] for e in r["edges"]] + [np.zeros(0, dtype=np.int64)])
    si, di = np.searchsorted(cn, src), np.searchsorted(cn, dst)
    # peel sinks: height[v] = longest chain of counted ticks starting at v
    alive = np.ones(cn.size, dtype=bool)
    height = np.zeros(cn.size, dtype=np.int64)
    level = 0
    while alive.any():
        live_e = alive[si] & alive[di]
        outdeg = np.bincount(si[live_e], minlength=cn.size)
        sinks = alive & (outdeg == 0)
        if not sinks.any():
            break
        level += 1
        height[sinks] = level
        alive &= ~sinks
    if alive.any():  # a cycle of counted ticks: walk it
        live_e = alive[si] & alive[di]
        succ = {}
        for a, b, e in zip(si[live_e], di[live_e], eid[live_e]):
            succ.setdefault(int(a), (int(b), int(e)))
        v = int(np.argmax(alive))
        seen, loop_edges = {}, []
        while v not in seen:
            seen[v] = len(loop_edges)
            b, e = succ[v]
            loop_edges.append(e)
            v = b
        start = loop_edges[:seen[v]]
        cyc = loop_edges[seen[v]:]
        node = int(cn[int(np.argmax(alive))])
        trace = _path_to(r["parent"], node) + start + cyc + cyc
        return TemporalProof(prop, False, f"can wait forever: the last {2 * len(cyc)} ticks below repeat a "
                                          f"{len(cyc)}-tick cycle with no disturbance", trace,
                             nodes=nodes.size, seconds=time.time() - t0,
                             evidence={"mon": mon, "prefix": _path_to(r["parent"], node) + start, "cycle": cyc})
    bound = int(height.max()) if cn.size else 0
    trace = None
    if cn.size:
        v = int(np.argmax(height))
        trace = _path_to(r["parent"], int(cn[v]))
        while height[v] > 1:
            j = np.flatnonzero((si == v) & (height[di] == height[v] - 1))[0]
            trace.append(int(eid[j]))
            v = int(di[j])
    ok = prop.within is None or bound <= prop.within
    what = f"worst wait {bound} counted tick(s)" + (f" (limit {prop.within})" if prop.within is not None else "")
    return TemporalProof(prop, ok, what + f"; {nodes.size:,} reachable states with the monitor", trace, bound,
                         nodes.size, time.time() - t0, evidence={"r": r, "mon": mon, "cn": cn, "height": height})


def fmt_trace(loop: Loop, explored, trace: list, show: list = None) -> list:
    """One line per tick: free values, then the system outputs and env states (or `show`)."""
    R, nxt, sig = explored
    s = loop.h.sys
    show = show or [o for o, _, _ in s.outputs] + [f"{m}.{v.name}" for m, v in loop.state_vars if m in loop.h.envs]
    lines = []
    for t, e in enumerate(trace):
        here = sig.at([e])

        def val(k):
            return fmt_value(domain(loop.types[k])[int(here[k][0])])
        free = ", ".join(f"{k}={val(k)}" for k, _ in loop.free if val(k) not in ("false", "0") or len(loop.free) < 4)
        lines.append(f"t={t:<3} {free or '-':<40} | " + ", ".join(f"{k}={val(k)}" for k in show))
    return lines


def check(path: str, nets: dict = None, log=print) -> bool:
    h = parse_harness(path, nets)
    s = h.sys
    t0 = time.time()
    compiled = S.compile_modules(s)
    proofs = S.prove(s, compiled)
    bad = [p.module for p in proofs if not p.ok]
    if bad:
        log(f"NOT PROVED: modules {', '.join(bad)} differ from their rules (run 'system prove')")
        return False
    log(f"modules: {len(proofs)} proved equal to their rules, so the rules below are what the networks do")
    loop = Loop(h)
    explored = loop.explore()
    log(f"closed loop: {', '.join(h.before + h.after) or 'no env (every system input free)'}; "
        f"{explored[0].size:,} reachable states, {loop.F:,} free value combinations per tick "
        f"({', '.join(k for k, _ in loop.free) or 'none'}); {time.time() - t0:.1f}s")
    ok = True
    for p in h.props:
        r = prove_property(loop, explored, p)
        ok &= r.ok
        log(f"  {'PROVED    ' if r.ok else 'NOT PROVED'}  {p.name}: {p.text}")
        log(f"              {r.detail}; {r.seconds:.2f}s")
        if r.trace and (not r.ok or p.kind == "respond"):
            label = "counterexample" if not r.ok else "a run with the worst wait"
            log(f"              {label}:")
            for line in fmt_trace(loop, explored, r.trace):
                log("                " + line)
    return ok
