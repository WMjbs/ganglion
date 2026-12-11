"""Systems: several ganglia (.gn modules) wired together by a .gns file.

    system   := "system" IDENT stmt*
    stmt     := "use" IDENT ("=" PATH)? ("net" JSON)?  module; PATH defaults to IDENT.gn next to the .gns file;
                                                     "net" gives the module's weights (written by an AI or by hand)
              | "input" IDENT ":" type               external input of the whole system
              | "wire" SRC "->" IDENT "." IDENT      SRC = system input, or module.output
              | "output" IDENT "=" IDENT "." IDENT   expose a module output
              | "assert" (IDENT ":")? COND           a property of every tick (COND: .gn condition over the
                                                     system's inputs and outputs)
    (one statement per line; // and /* */ comments)

Two kinds of module:
  A. rule module: the .gn has rules.  Its network (compiled, or written by an AI with "net") must equal the rules
     on the whole declared domain.
  B. open module: the .gn only declares inputs, outputs and states (bool/int); the weights come from "net"
     and nothing says what they must compute, except the system's asserts.  An exact clamp (ReLU) is appended to
     its network so every output and next state stays inside its declared type, whatever the weights are.

One tick: modules run in wire order (a module runs after every module it reads from), each doing one step of
its own rules, so a value travels through the whole chain in the same tick.  Feedback goes through a module's
state, never through a wire: a wire cycle is an error.

Why proving each module is enough (compositional proof):
  1. every module input is wired exactly once, and the source's type fits inside the target's type
     (bool->bool, int[a..b] inside int[c..d], enum values a subset, matched by name);
  2. every module's network is proved exact on its *whole* declared domain (inputs x states);
  3. so, tick by tick, every network only ever sees values inside its proved domain: system inputs are checked
     at the boundary, module outputs are exactly the rules' outputs (2), which lie in the declared output
     type, which fits the next input (1); states start at their declared initial value and are only ever
     replaced by exact next-state outputs.
  By induction over ticks and over the module order, the wired networks produce exactly what the wired rules
  produce, forever.  The proof costs the *sum* of the module spaces, not their product.  (An open module's
  outputs are inside their types by the clamp, which is all step 3 needs.)

Asserts (prove_assert): the property is checked on an abstraction: some modules are "opened" (evaluated: rule
modules by their rules - equal to their networks by the module proofs -, open modules by their networks); every
other value is "cut": it ranges over its whole declared type, and so do the states of opened modules.  Every
real tick is one of those cases, so if the property holds on all of them it holds on every tick.  Modules are
opened one at a time (rule modules first, latest in the run order first) until the property holds or nothing
small enough is left; then opened modules are dropped again while the proof still holds, so the report says
which modules the property really depends on.  A property that needs no open module holds *for any weights*
of the open modules."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .ast import And, BoolT, Cmp, EnumT, GangError, IntT, LinCmp, Not, Or, Ref, Var, domain, domain_size, fmt_value, \
    term_names
from .codec import decode, encode, encode_value, input_labels, output_labels, parse_value
from .interp import eval_cond, initial_state, step as rules_step
from .network import Layer, Network
from .parser import _Parser, parse, parse_file, tokenize
from .table import interface_hash

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_PORT = rf"({_IDENT})\.({_IDENT})"


@dataclass
class Module:
    name: str
    path: str
    prog: object  # Program
    net_path: str = None  # weights given in the .gns ("net FILE.json")
    net: object = None  # the loaded Network (open modules: with the clamp already appended)
    raw_net: object = None  # the loaded Network as given (open modules: without the clamp)

    @property
    def open(self) -> bool:
        return not self.prog.rules


@dataclass
class Assert:
    name: str
    text: str
    cond: object
    refs: set  # system input/output names it reads
    line: int


@dataclass
class Wire:
    src: tuple  # (None, system input) or (module, output)
    dst: tuple  # (module, input)
    line: int


@dataclass
class System:
    name: str
    path: str
    modules: dict = field(default_factory=dict)  # name -> Module, declaration order
    inputs: list = field(default_factory=list)  # Var
    wires: list = field(default_factory=list)
    outputs: list = field(default_factory=list)  # (name, (module, output), line)
    order: list = field(default_factory=list)  # module names, sources first
    asserts: list = field(default_factory=list)

    def input_var(self, name):
        return next((v for v in self.inputs if v.name == name), None)

    def source_type(self, src):
        mod, port = src
        if mod is None:
            return self.input_var(port).type
        return _var(self.modules[mod].prog.outputs, port).type

    def wire_into(self, mod, port) -> Wire:
        return next(w for w in self.wires if w.dst == (mod, port))

    def output_type(self, src):
        return self.source_type(src)


def _var(vars_, name):
    return next((v for v in vars_ if v.name == name), None)


def fits(src, dst) -> bool:
    """Every value of type src is a value of type dst."""
    if isinstance(src, BoolT):
        return isinstance(dst, BoolT)
    if isinstance(src, IntT):
        return isinstance(dst, IntT) and dst.lo <= src.lo and src.hi <= dst.hi
    return isinstance(dst, EnumT) and set(src.values) <= set(dst.values)


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def parse_system(path: str, nets: dict = None) -> System:
    """nets: module name -> network JSON path, overriding (or adding) the .gns "net" of that module."""
    with open(path, encoding="utf-8") as f:
        src = f.read()
    base = os.path.dirname(os.path.abspath(path))
    sys_ = None
    raw_asserts = []

    def err(line, msg):
        raise GangError(f"{path}:{line}: {msg}")

    for ln, raw in enumerate(_strip_comments(src).split("\n"), 1):
        text = raw.strip()
        if not text:
            continue
        m = re.fullmatch(rf"system\s+({_IDENT})", text)
        if m:
            if sys_ is not None:
                err(ln, "a second 'system' line")
            sys_ = System(m.group(1), path)
            continue
        if sys_ is None:
            err(ln, "expected 'system NAME' first")
        if m := re.fullmatch(rf"use\s+({_IDENT})(?:\s*=\s*(\S+?))?(?:\s+net\s+(\S+))?", text):
            name, file = m.group(1), m.group(2) or m.group(1) + ".gn"
            if name in sys_.modules or sys_.input_var(name):
                err(ln, f"{name} is already declared")
            p = file if os.path.isabs(file) else os.path.join(base, file)
            try:
                prog = parse_file(p)
            except GangError as e:
                err(ln, f"module {name}: {e}")
            np_ = m.group(3)
            if np_ and not os.path.isabs(np_):
                np_ = os.path.join(base, np_)
            sys_.modules[name] = Module(name, p, prog, np_)
        elif m := re.fullmatch(rf"input\s+({_IDENT})\s*:\s*(.+)", text):
            name = m.group(1)
            if name in sys_.modules or sys_.input_var(name):
                err(ln, f"{name} is already declared")
            try:
                t = _Parser(tokenize(m.group(2))).type_()
            except GangError as e:
                err(ln, f"bad type: {e}")
            sys_.inputs.append(Var("input", name, t, None, ln))
        elif m := re.fullmatch(rf"wire\s+(?:{_PORT}|({_IDENT}))\s*->\s*{_PORT}", text):
            src = (m.group(1), m.group(2)) if m.group(1) else (None, m.group(3))
            sys_.wires.append(Wire(src, (m.group(4), m.group(5)), ln))
        elif m := re.fullmatch(rf"output\s+({_IDENT})\s*=\s*{_PORT}", text):
            if any(o[0] == m.group(1) for o in sys_.outputs):
                err(ln, f"output {m.group(1)} is already declared")
            sys_.outputs.append((m.group(1), (m.group(2), m.group(3)), ln))
        elif m := re.fullmatch(rf"assert\s+(?:({_IDENT})\s*:\s*)?(.+)", text):
            raw_asserts.append((m.group(1) or f"assert{len(raw_asserts) + 1}", m.group(2), ln))
        else:
            err(ln, f"cannot read: {text!r}")
    if sys_ is None:
        raise GangError(f"{path}: empty system")
    for name, file in (nets or {}).items():
        if name not in sys_.modules:
            raise GangError(f"--net {name}: no such module")
        sys_.modules[name].net_path = file
    _check(sys_, err)
    _load_nets(sys_, err)
    for name, text, ln in raw_asserts:
        if any(a.name == name for a in sys_.asserts):
            err(ln, f"assert {name} is already declared")
        sys_.asserts.append(_parse_assert(sys_, name, text, ln, err))
    return sys_


def _cond_refs(e) -> set:
    if isinstance(e, (Ref, Cmp)):
        return {e.name}
    if isinstance(e, LinCmp):
        return set(term_names(e.terms))
    if isinstance(e, Not):
        return _cond_refs(e.expr)
    if isinstance(e, (And, Or)):
        return set().union(*(_cond_refs(x) for x in e.items))
    raise AssertionError(e)


def _parse_assert(s: System, name: str, text: str, ln: int, err) -> Assert:
    """The condition is checked by the .gn checker, as the only rule of a program whose inputs are the system's
    inputs and outputs."""
    decls = [f"input {v.name} : {v.type}" for v in s.inputs]
    decls += [f"input {o} : {s.output_type(src)}" for o, src, _ in s.outputs]
    src = f"ganglion assert_{name}\n" + "\n".join(decls) + f"\noutput ok : bool\nrule {text} -> ok = true\n"
    try:
        prog = parse(src)
    except GangError as e:
        err(ln, f"assert {name}: {e}")
    cond = prog.rules[0].cond
    return Assert(name, text, cond, _cond_refs(cond), ln)


def guard(prog, net: Network) -> Network:
    """Append an exact clamp to every output and next state: y -> lo + relu(y - lo) - relu(y - hi), so whatever
    the weights, each one is inside its declared type (bool: [0, 1]).  It reuses the last (linear) layer as the input of
    one new ReLU layer, so the network gets one layer deeper, no more."""
    last = net.layers[-1]
    rows_W, rows_b, out_W, out_b = [], [], [], []
    k = 0
    n_units = 2 * (len(prog.outputs) + len(prog.states))
    for v in prog.outputs + prog.states:
        lo, hi = (0, 1) if isinstance(v.type, BoolT) else (v.type.lo, v.type.hi)
        rows_W += [last.W[k], last.W[k]]
        rows_b += [last.b[k] - lo, last.b[k] - hi]
        row = [0] * n_units
        row[2 * k], row[2 * k + 1] = 1, -1
        out_W.append(row)
        out_b.append(lo)
        k += 1
    layers = list(net.layers[:-1]) + [
        Layer(np.array(rows_W, dtype=np.int64).reshape(n_units, -1), np.array(rows_b, dtype=np.int64), True),
        Layer(np.array(out_W, dtype=np.int64), np.array(out_b, dtype=np.int64), False)]
    return Network(list(net.input_labels), list(net.output_labels), layers)


def _load_nets(s: System, err) -> None:
    for m in s.modules.values():
        if m.open:
            if not m.net_path:
                err(1, f"module {m.name} has no rules, so its weights must be given: use {m.name} = FILE.gn net FILE.json")
            if any(isinstance(v.type, EnumT) for v in m.prog.outputs + m.prog.states):
                err(1, f"open module {m.name}: only bool/int outputs and states are supported (no clamp for enums yet)")
        if not m.net_path:
            continue
        try:
            net = Network.load(m.net_path)
        except (OSError, ValueError, KeyError) as e:
            err(1, f"module {m.name}: cannot load {m.net_path}: {e}")
        if net.input_labels != input_labels(m.prog) or net.output_labels != output_labels(m.prog):
            err(1, f"module {m.name}: {os.path.basename(m.net_path)} has inputs {net.input_labels} / outputs "
                   f"{net.output_labels}, the module needs {input_labels(m.prog)} / {output_labels(m.prog)}")
        m.raw_net = net
        m.net = guard(m.prog, net) if m.open else net


def _check(s: System, err) -> None:
    if not s.modules:
        err(1, "no modules ('use NAME')")
    if not s.outputs:
        err(1, "no outputs")

    def check_src(src, ln):
        mod, port = src
        if mod is None:
            if not s.input_var(port):
                err(ln, f"{port} is not a system input")
        elif mod not in s.modules:
            err(ln, f"unknown module {mod}")
        elif not _var(s.modules[mod].prog.outputs, port):
            err(ln, f"{mod} has no output {port}")

    seen = {}
    for w in s.wires:
        check_src(w.src, w.line)
        mod, port = w.dst
        if mod not in s.modules:
            err(w.line, f"unknown module {mod}")
        dv = _var(s.modules[mod].prog.inputs, port)
        if dv is None:
            err(w.line, f"{mod} has no input {port}")
        if w.dst in seen:
            err(w.line, f"{mod}.{port} is already wired (line {seen[w.dst]})")
        seen[w.dst] = w.line
        if w.src[0] == mod:
            err(w.line, f"{mod} reads its own output: feed it back through a state instead")
        st = s.source_type(w.src)
        if not fits(st, dv.type):
            what = w.src[1] if w.src[0] is None else f"{w.src[0]}.{w.src[1]}"
            err(w.line, f"type mismatch: {what} is {st}, which does not fit {mod}.{port} : {dv.type}")
    for m in s.modules.values():
        for v in m.prog.inputs:
            if (m.name, v.name) not in seen:
                err(1, f"{m.name}.{v.name} is not wired")
    for name, src, ln in s.outputs:
        if s.input_var(name):
            err(ln, f"output {name} has the name of a system input")
        if src[0] not in s.modules:
            err(ln, f"unknown module {src[0]}")
        check_src(src, ln)

    # topological order (Kahn, declaration order among ready modules)
    deps = {m: {w.src[0] for w in s.wires if w.dst[0] == m and w.src[0]} for m in s.modules}
    order = []
    while len(order) < len(deps):
        ready = [m for m in deps if m not in order and deps[m] <= set(order)]
        if not ready:
            cyc = [m for m in deps if m not in order]
            err(1, f"wires form a cycle among {', '.join(cyc)}: feed back through a state instead")
        order.append(ready[0])
    s.order = order


# ------------------------------------------------------------------ running

def initial_states(s: System) -> dict:
    return {m: initial_state(s.modules[m].prog) for m in s.order}


def _net_step(prog, net, inputs, state):
    y = net.forward(np.array(encode(prog, inputs, state), dtype=np.int64))
    return decode(prog, y)  # raises DecodeError on a non-encoding output


def rules_engine(s: System):
    """The specification: rule modules by their rules; open modules have only their weights."""
    def run(mod, inputs, state):
        m = s.modules[mod]
        return _net_step(m.prog, m.net, inputs, state) if m.open else rules_step(m.prog, inputs, state)
    return run


def net_engine(s: System, nets: dict):
    return lambda mod, inputs, state: _net_step(s.modules[mod].prog, nets[mod], inputs, state)


def check_inputs(s: System, ext: dict) -> None:
    for v in s.inputs:
        if v.name not in ext:
            raise ValueError(f"missing system input {v.name}")
        x = ext[v.name]
        ok = (isinstance(v.type, BoolT) and isinstance(x, bool)) or \
             (isinstance(v.type, IntT) and not isinstance(x, bool) and v.type.lo <= x <= v.type.hi) or \
             (isinstance(v.type, EnumT) and x in v.type.values)
        if not ok:
            raise ValueError(f"{v.name} = {x!r} is outside {v.type}")


def tick(s: System, engine, ext: dict, states: dict):
    """One tick.  Returns (system outputs, next states, per-module outputs)."""
    check_inputs(s, ext)
    outs, nxt = {}, {}
    for m in s.order:
        prog = s.modules[m].prog
        ins = {}
        for v in prog.inputs:
            src = s.wire_into(m, v.name).src
            ins[v.name] = ext[src[1]] if src[0] is None else outs[src[0]][src[1]]
        outs[m], nxt[m] = engine(m, ins, states[m])
    return {name: outs[src[0]][src[1]] for name, src, _ in s.outputs}, nxt, outs


def parse_tick(s: System, text: str, prev: dict = None) -> dict:
    """'adc=150, setpoint=22': unnamed inputs keep their previous value (or their type's first value)."""
    from .ast import first_value
    vals = dict(prev) if prev else {v.name: first_value(v.type) for v in s.inputs}
    for part in filter(None, (p.strip() for p in text.split(","))):
        if "=" not in part:
            raise ValueError(f"expected name=value, got {part!r}")
        name, raw = (x.strip() for x in part.split("=", 1))
        v = s.input_var(name)
        if v is None:
            raise ValueError(f"{name} is not a system input")
        vals[name] = parse_value(v.type, raw)
    return vals


def read_scenario(s: System, lines) -> list:
    """One tick per line; 'line * N' repeats it; '#' starts a comment.  Inputs not named keep their value."""
    ticks, prev = [], None
    for raw in lines:
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        n = 1
        if m := re.fullmatch(r"(.*?)\s*\*\s*(\d+)", text):
            text, n = m.group(1), int(m.group(2))
        prev = parse_tick(s, text, prev)
        ticks += [prev] * n
    return ticks


# ------------------------------------------------------------------ compiling and proving

def compile_modules(s: System, plain: bool = False) -> dict:
    """The network of every module: the given weights ("net"), else compiled from the rules."""
    from .compiler import compile_program
    from .optimize import compile_best
    return {m: s.modules[m].net if s.modules[m].net is not None
            else (compile_program if plain else compile_best)(s.modules[m].prog) for m in s.order}


@dataclass
class ModuleProof:
    module: str
    space: int
    method: str  # "exhaustive" | "symbolic" | "clamp"
    ok: bool
    detail: str
    seconds: float
    neurons: int
    source: str = ""  # "compiled" | "given" (weights from the .gns / --net) | "open"


def prove(s: System, nets: dict, limit: int = None, time_limit: float = 300.0) -> list:
    from .symbolic import _space
    from .verify import DEFAULT_LIMIT, verify
    limit = limit or DEFAULT_LIMIT
    out = []
    for m in s.order:
        mod = s.modules[m]
        prog, net = mod.prog, nets[m]
        t0 = time.perf_counter()
        space = _space(prog)
        source = "open" if mod.open else "given" if mod.net is not None else "compiled"
        if mod.open:
            # nothing to be equal to; the appended clamp keeps every output inside its type for any weights.
            # On small domains also run every input through it (a check of the clamp itself).
            ok, detail = True, "outputs clamped to their declared types"
            if space <= limit:
                from .verify import _cases
                rows = [encode(prog, {v.name: x for v, x in zip(prog.inputs, c)}, {})
                        for c in _cases(prog, limit, 0, 0)[2]]
                Y = net.forward(np.array(rows, dtype=np.int64))
                try:
                    for y in Y:
                        decode(prog, y)
                    detail += f"; checked on all {space:,} inputs"
                except Exception as e:  # noqa: BLE001
                    ok, detail = False, f"clamp failed: {e}"
            out.append(ModuleProof(m, space, "clamp", ok, detail, time.perf_counter() - t0, net.neuron_count(), source))
            continue
        if space <= limit:
            rep = verify(prog, net, limit=limit)
            ok, method, detail = rep.ok and rep.exhaustive, "exhaustive", rep.summary()
        else:
            from .symbolic import symbolic_verify
            sr = symbolic_verify(prog, net, time_limit=time_limit)
            ok, method, detail = sr.ok, "symbolic", sr.summary()
        out.append(ModuleProof(m, space, method, ok, detail, time.perf_counter() - t0, net.neuron_count(), source))
    return out


def joint_space(s: System) -> int:
    """Cases a whole-system check would have to cover: system inputs x every module state."""
    n = 1
    for v in s.inputs:
        n *= domain_size(v.type)
    for m in s.modules.values():
        for v in m.prog.states:
            n *= domain_size(v.type)
    return n


# ------------------------------------------------------------------ asserts

@dataclass
class AssertProof:
    name: str
    ok: bool
    opened: list  # modules evaluated (in run order)
    cut: list  # modules whose outputs were taken as any value of their type
    cases: int
    seconds: float
    example: dict = None  # a failing case: the free values and what the opened modules output
    note: str = ""
    method: str = "exhaustive"  # "exhaustive" (every case) | "boxes" (interval boxes) | "symbolic" (Z3); rule modules


class _TooBig(Exception):
    pass


def _abstraction(s: System, a: Assert, opened: set, limit: int):
    """Free values (key -> type) of the abstraction with these modules opened."""
    out_src = {o: src for o, src, _ in s.outputs}
    order = [m for m in s.order if m in opened]
    free = {}

    def need(src):
        if src[0] is None or src[0] not in opened:
            free.setdefault(src, s.source_type(src))

    for m in order:
        prog = s.modules[m].prog
        for v in prog.inputs:
            need(s.wire_into(m, v.name).src)
        for v in prog.states:
            free[("state", m, v.name)] = v.type
    for r in sorted(a.refs):
        need(out_src[r] if r in out_src else (None, r))
    n = 1
    for t in free.values():
        n *= domain_size(t)
        if n > limit:
            raise _TooBig(n)
    return order, free, n


def _check_assert(s: System, a: Assert, opened: set, limit: int, max_examples: int = 1, chunk: int = 1 << 18):
    """None if the property holds on the abstraction, else a failing case (with up to max_examples cases in
    ex["all"]).  The cases are evaluated in numpy batches (vexec: the rules column by column); a failing case is
    then re-run through the scalar interpreter, which builds the example."""
    from .vexec import vec_cond, vec_net_step, vec_step
    order, free, n = _abstraction(s, a, opened, limit)
    keys = list(free)
    doms = [np.array(domain(free[k])) for k in keys]
    radix = [len(d) for d in doms]
    out_src = {o: src for o, src, _ in s.outputs}
    bad = []
    for lo in range(0, n, chunk):
        m_ = min(chunk, n - lo)
        idx = np.unravel_index(np.arange(lo, lo + m_), radix) if keys else ()
        vals = {k: d[i] for k, d, i in zip(keys, doms, idx)}
        outs = {}
        for m in order:
            mod = s.modules[m]
            ins = {}
            for v in mod.prog.inputs:
                src = s.wire_into(m, v.name).src
                ins[v.name] = vals[src] if src in vals else outs[src[0]][src[1]]
            st = {v.name: vals[("state", m, v.name)] for v in mod.prog.states}
            outs[m], _ = (vec_net_step(mod.prog, mod.net, ins, st, m_) if mod.open else
                          vec_step(mod.prog, ins, st, m_))
        env = {}
        for r in a.refs:
            src = out_src.get(r, (None, r))
            env[r] = vals[src] if src in vals else outs[src[0]][src[1]]
        ok = vec_cond(a.cond, env, m_)
        if not ok.all():
            bad += [lo + int(i) for i in np.flatnonzero(~ok)[:max_examples - len(bad)]]
            if len(bad) >= max_examples:
                break
    if not bad:
        return None, n
    found = [_example(s, a, order, keys, [free[k] for k in keys], radix, i) for i in bad]
    found[0]["all"] = found
    return found[0], n


def _example(s: System, a: Assert, order, keys, types, radix, i) -> dict:
    combo = [domain(t)[int(j)] for t, j in zip(types, np.unravel_index(i, radix))] if keys else []
    return _example_of(s, a, order, dict(zip(keys, combo)))


def _example_of(s: System, a: Assert, order, vals: dict) -> dict:
    engine = rules_engine(s)
    out_src = {o: src for o, src, _ in s.outputs}
    outs, mins = {}, {}
    for m in order:
        prog = s.modules[m].prog
        ins = {}
        for v in prog.inputs:
            src = s.wire_into(m, v.name).src
            ins[v.name] = vals[src] if src in vals else outs[src[0]][src[1]]
        st = {v.name: vals[("state", m, v.name)] for v in prog.states}
        mins[m] = {**ins, **st}
        outs[m], _ = engine(m, ins, st)
    env = {}
    for r in a.refs:
        src = out_src.get(r, (None, r))
        env[r] = vals[src] if src in vals else outs[src[0]][src[1]]
    if eval_cond(a.cond, env):  # the vectorized and the scalar interpreter disagree: never hide that
        raise AssertionError(f"assert {a.name}: vexec and interp disagree on case {vals}")
    ex = {"property values": env}
    ex["free"] = {(k[0] if k[0] is not None else "input") + "." + k[1] if k[0] != "state"
                  else f"{k[1]}.state.{k[2]}": v for k, v in vals.items()}
    ex["opened inputs"] = mins
    ex["opened outputs"] = {m: outs[m] for m in order}
    return ex


def _check_assert_z3(s: System, a: Assert, opened: set, timeout_s: float = 120.0):
    """The same abstraction as _check_assert, asked of Z3 instead of enumerated (rule modules only).
    Returns ("proved", None) | ("counterexample", example) | ("unknown", None)."""
    import z3
    from .symtemporal import Encoder
    order, free, _ = _abstraction(s, a, opened, 1 << 200)
    enc = Encoder()
    z = {}
    dom = []
    for k, t in free.items():
        x = enc.var("|" + "/".join(str(p) for p in k) + "|", t)
        z[k] = x
        dom.append(enc.dom(x, t))
    outs = {}
    for m in order:
        prog = s.modules[m].prog
        ins = {}
        for v in prog.inputs:
            src = s.wire_into(m, v.name).src
            ins[v.name] = z[src] if src in z else outs[src[0]][src[1]]
        st = {v.name: z[("state", m, v.name)] for v in prog.states}
        outs[m], _ = enc.step(prog, ins, st)
    out_src = {o: src for o, src, _ in s.outputs}
    env, types = {}, {}
    for r in a.refs:
        src = out_src.get(r, (None, r))
        env[r] = z[src] if src in z else outs[src[0]][src[1]]
        types[r] = s.source_type(src)
    solver = z3.Solver()
    solver.set("timeout", int(timeout_s * 1000))
    solver.add(dom + [z3.Not(enc.cond(a.cond, env, types))])
    res = solver.check()
    if res == z3.unsat:
        return "proved", None
    if res != z3.sat:
        return "unknown", None
    mdl = solver.model()
    inv = {i: n for n, i in enc.ids.items()}

    def back(k, t):
        v = mdl.eval(z[k], model_completion=True)
        if isinstance(t, BoolT):
            return z3.is_true(v)
        n = v.as_long()
        return n if isinstance(t, IntT) else inv.get(n, t.values[0])
    vals = {k: back(k, t) for k, t in free.items()}
    return "counterexample", _example_of(s, a, order, vals)


def _prove_assert_z3(s: System, a: Assert, t0: float, total: int):
    """Fallback when enumeration is too big: open every rule module, ask Z3, then drop modules it does not need."""
    opened = {m for m in s.order if not s.modules[m].open}
    if not opened or any(s.modules[m].open for m in opened):
        return None
    st, ex = _check_assert_z3(s, a, opened)
    if st != "proved":
        return None
    for m in sorted(opened, key=lambda m: s.order.index(m)):
        if _check_assert_z3(s, a, opened - {m})[0] == "proved":
            opened.discard(m)
    return AssertProof(a.name, True, [m for m in s.order if m in opened], [m for m in s.order if m not in opened],
                       total, time.perf_counter() - t0, note="symbolic (Z3): too many cases to enumerate",
                       method="symbolic")


def _check_assert_boxes(s: System, a: Assert, opened: set, time_limit: float = 60.0,
                        max_leaves: int = 2_000_000):
    """The abstraction decided by interval boxes (assertbox) instead of enumeration.  (None, leaves) if proved,
    (example, 0) if a box is false (a counterexample of the abstraction), ({"too big": True}, 0) if undecided."""
    from .assertbox import AssertSpace, search
    if any(s.modules[m].open for m in opened):
        return {"too big": True}, 0
    try:
        sp = AssertSpace(s, a, opened)
    except ValueError:
        return {"too big": True}, 0
    tree, n, st = search(sp, max_leaves=max_leaves, time_limit=time_limit)
    if st == "ok":
        return None, n
    if st.startswith("false at"):
        point = {k: _from_index(t_, x) for k, t_, x in zip(sp.keys, sp.types, sp.false_point.tolist())}
        return _example_of(s, a, sp.order, point), 0
    return {"too big": True}, 0


def _from_index(t, x):
    if isinstance(t, BoolT):
        return bool(x)
    if isinstance(t, EnumT):
        return t.values[int(x)]
    return int(x)


def _check_any(s: System, a: Assert, opened: set, limit: int):
    """(example or None, cases, method): enumerate when the abstraction fits the limit, else boxes."""
    try:
        ex, n = _check_assert(s, a, opened, limit)
        return ex, n, "exhaustive"
    except _TooBig:
        ex, n = _check_assert_boxes(s, a, opened)
        return ex, n, "boxes"


def _space_of(s: System, a: Assert, opened: set) -> int:
    return _abstraction(s, a, opened, 1 << 200)[2]


def _next_step(s: System, a: Assert, opened: set, cands: list, limit: int, depth: int = 8):
    """Modules to open next: the first candidate whose abstraction fits the limit; else, from each candidate,
    add the producer that shrinks the space most until it fits (at most `depth` modules)."""
    for m in cands:
        if _space_of(s, a, opened | {m}) <= limit:
            return {m}
    for m in cands:
        cur = opened | {m}
        for _ in range(depth):
            size = _space_of(s, a, cur)
            if size <= limit:
                return cur - opened
            _, free, _ = _abstraction(s, a, cur, 1 << 200)
            prods = {k[0] for k in free if k[0] not in (None, "state")}
            best = min(prods, key=lambda p: _space_of(s, a, cur | {p}), default=None)
            if best is None or _space_of(s, a, cur | {best}) >= size:
                break
            cur = cur | {best}
    return None


ASSERT_LIMIT = 5_000_000  # cases per assert abstraction; vectorized (vexec), ~1 s per 4 M


def prove_assert(s: System, a: Assert, limit: int = ASSERT_LIMIT, max_examples: int = 1) -> AssertProof:
    t0 = time.perf_counter()
    opened, total = set(), 0
    while True:
        ex, n, method = _check_any(s, a, opened, limit)
        total += n
        if ex is None:
            break
        # open one more module: one that produces a value the abstraction cut, rule modules first,
        # latest in the run order first, preferring a step whose abstraction can be enumerated
        _, free, _ = _abstraction(s, a, opened, 1 << 200)
        cands = {k[0] for k in free if k[0] not in (None, "state")}
        cands = sorted(cands, key=lambda m: (s.modules[m].open, -s.order.index(m)))
        # one more module; if each alone passes the limit, grow from it: opening a module whose inputs are cut
        # can enlarge the space, while also opening the modules that produce those inputs shrinks it again.
        # Past the limit the abstraction is decided by interval boxes, so the first candidate will do.
        step = _next_step(s, a, opened, cands, limit) or set(cands[:1])
        if step:
            opened |= step
            continue
        if "too big" in ex:  # every producer is open and the boxes did not decide it: ask Z3
            z = _prove_assert_z3(s, a, t0, total)
            if z is not None:
                return z
            note = "neither enumeration, interval boxes nor Z3 decided the abstraction"
            ex = None
        else:
            if max_examples > 1 and method == "exhaustive":
                ex, _ = _check_assert(s, a, opened, limit, max_examples)
            note = "cut values and states here range over their whole types, so the case may be unreachable"
        return AssertProof(a.name, False, [m for m in s.order if m in opened],
                           [m for m in s.order if m not in opened], total, time.perf_counter() - t0, ex, note)
    # drop opened modules the proof does not need (open modules first)
    leaves = n if method == "boxes" else 0
    for m in sorted(opened, key=lambda m: (not s.modules[m].open, s.order.index(m))):
        # closing a module can grow the space (its output becomes free while its inputs stay needed)
        ex, k, how = _check_any(s, a, opened - {m}, limit)
        if ex is None:
            opened.discard(m)
            method = how
            leaves = k if how == "boxes" else 0
            total += 0 if how == "boxes" else k
    note = f"interval boxes: {leaves:,} leaves" if method == "boxes" else ""
    return AssertProof(a.name, True, [m for m in s.order if m in opened],
                       [m for m in s.order if m not in opened], total, time.perf_counter() - t0, note=note,
                       method=method)


# ------------------------------------------------------------------ C export

def _units(t) -> int:
    return len(t.values) if isinstance(t, EnumT) else 1


def _layout(vars_) -> dict:
    """name -> first unit index, in codec order."""
    pos, i = {}, 0
    for v in vars_:
        pos[v.name] = i
        i += _units(v.type)
    return pos


def _convert(src_t, src_exprs: list, dst_t) -> list:
    """C expressions for the dst units, from the src units (enum: by value name)."""
    if isinstance(dst_t, EnumT):
        return [src_exprs[src_t.values.index(v)] if v in src_t.values else "0" for v in dst_t.values]
    return list(src_exprs)


def system_c(s: System, nets: dict, hybrid: bool = False, with_main: bool = False, table: bool = False) -> str:
    """One C file: every module as a network function and as if/else, plus
    `{sys}_step_net` / `{sys}_step_rules` that wire them, and an optional stdin/stdout main for testing.

    Vectors: system input = system inputs in order (enum one-hot), system output = outputs in order.
    State: one struct per system, each module's state units in codec order.

    table=True: `{sys}_step_net` runs every module from a weight table (.gnt) through the fixed executor
    (ganglion/runtime/gn_exec.c), loaded at run time with `{sys}_load(module, buf, len)` - logic swaps without a rebuild.
    The load checks the table and its interface hash (a table only fits its own module's slot).  Open modules
    are clamped to their declared output types in this fixed code, not in the table, so the asserts proved
    "for ANY weights" hold for any table loaded into them.  A module with no table outputs zeros (clamped)."""
    from . import cexport as cx
    sn = cx._cident(s.name)
    t = "int64_t" if any(cx.io_type(s.modules[m].prog) == "int64_t" for m in s.order) else "int32_t"
    common = ["#include <stdint.h>", "typedef char gn_arith_shift_check[(-2 >> 1) == -1 ? 1 : -1];", cx._FDIV]
    parts = ["\n".join([f"/* generated by ganglion system export ({s.name}) - do not edit */"] + common) + "\n"]
    if with_main:  # MinGW: C99 printf/scanf (%lld)
        parts[0] = "#define __USE_MINGW_ANSI_STDIO 1\n" + parts[0]
    if table:
        parts.append(_TABLE_HEAD)
    for m in s.order:
        prog = s.modules[m].prog
        name = f"{sn}_{cx._cident(m)}"
        if s.modules[m].open:  # only weights: the "rules" version is the same network
            body = cx.net_c(prog, nets[m], name, t)
            if f"void {name}_net(const {t} *x" not in body:
                raise ValueError(f"open module {m} needs wider integers than the system's {t}")
            parts.append(f"/* ---- open module {m} ({os.path.basename(s.modules[m].net_path)}, clamped) ---- */\n"
                         + body + f"void {name}_rules(const {t} *x, {t} *y) {{ {name}_net(x, y); }}\n")
            if table:
                parts.append(_table_wrapper(prog, name, t, clamp=True))
            continue
        hp = cx.hybrid(prog) if hybrid else None
        mc = cx.module_c(prog, nets[m], name, hybrid_parts=hp)
        # module_c starts with its own one-line comment and the same common header: drop both
        first, rest = mc.split("\n", 1)
        prefix = "\n".join(common) + "\n"
        assert first.startswith("/*") and rest.startswith(prefix), "cexport header changed"
        body = rest[len(prefix):]
        if cx.io_type(prog) != t:
            raise ValueError(f"module {m} uses {cx.io_type(prog)} vectors, the system {t}")
        parts.append(f"/* ---- module {m} ({os.path.basename(s.modules[m].path)}) ---- */\n" + body)
        if table:
            parts.append(_table_wrapper(prog, name, t, clamp=False))

    in_pos = _layout(s.inputs)
    n_in = sum(_units(v.type) for v in s.inputs)
    n_out = sum(_units(s.output_type(src)) for _, src, _ in s.outputs)
    st_fields = []
    for m in s.order:
        n = sum(_units(v.type) for v in s.modules[m].prog.states)
        st_fields.append(f"    {t} {cx._cident(m)}[{max(n, 1)}];")
    parts.append(f"typedef struct {{\n" + "\n".join(st_fields) + f"\n}} {sn}_state;\n")
    parts.append(f"enum {{ {sn.upper()}_N_IN = {n_in}, {sn.upper()}_N_OUT = {n_out} }};\n")

    init = [f"void {sn}_init({sn}_state *s) {{"]
    for m in s.order:
        prog = s.modules[m].prog
        i = 0
        for v in prog.states:
            for u in encode_value(v.type, v.default):
                init.append(f"    s->{cx._cident(m)}[{i}] = {u};")
                i += 1
    init.append("}")
    parts.append("\n".join(init) + "\n")

    if table:
        L = [f"/* Load a weight table into a module's slot.  buf must stay alive while it is used.\n"
             f"   Returns GN_OK, or a negative code (gn_strerror / {sn}_strerror) and leaves the slot unchanged. */",
             f"int {sn}_load(const char *module, const uint8_t *buf, uint32_t len) {{",
             "    gn_table t;",
             "    int r = gn_open(&t, buf, len);",
             "    if (r != GN_OK) return r;",
             "    if (t.max_width > GN_SCRATCH) return GN_E_SCRATCH;"]
        for m in s.order:
            prog = s.modules[m].prog
            name = f"{sn}_{cx._cident(m)}"
            h = interface_hash(input_labels(prog), output_labels(prog))
            L += [f'    if (strcmp(module, "{m}") == 0) {{',
                  f"        if (t.iface != 0x{h:08x}u || t.n_in != {len(input_labels(prog))} || "
                  f"t.n_out != {len(output_labels(prog))}) return GN_E_IFACE;",
                  f"        {name}_t = t; {name}_t_ok = 1; return GN_OK;", "    }"]
        L += ["    return GN_E_MODULE;", "}",
              f"const char *{sn}_strerror(int code) {{",
              '    if (code == GN_E_MODULE) return "no module of that name";',
              '    if (code == GN_E_SCRATCH) return "table wider than GN_SCRATCH";',
              "    return gn_strerror(code);", "}"]
        parts.append("\n".join(L) + "\n")

    for kind in ("net", "rules"):
        L = [f"void {sn}_step_{kind}(const {t} *in, {t} *out, {sn}_state *s) {{"]
        fn = "tnet" if table and kind == "net" else kind
        for m in s.order:
            prog = s.modules[m].prog
            cm = cx._cident(m)
            nx = sum(_units(v.type) for v in prog.inputs + prog.states)
            ny = sum(_units(v.type) for v in prog.outputs + prog.states)
            L.append(f"    {t} x_{cm}[{nx}], y_{cm}[{ny}];")
            k = 0
            for v in prog.inputs:
                src = s.wire_into(m, v.name).src
                st = s.source_type(src)
                if src[0] is None:
                    p0 = in_pos[src[1]]
                    exprs = [f"in[{p0 + j}]" for j in range(_units(st))]
                else:
                    p0 = _layout(s.modules[src[0]].prog.outputs)[src[1]]
                    exprs = [f"y_{cx._cident(src[0])}[{p0 + j}]" for j in range(_units(st))]
                for e in _convert(st, exprs, v.type):
                    L.append(f"    x_{cm}[{k}] = {e};")
                    k += 1
            for j in range(nx - k):
                L.append(f"    x_{cm}[{k + j}] = s->{cm}[{j}];")
            L.append(f"    {sn}_{cm}_{fn}(x_{cm}, y_{cm});")
            n_o = sum(_units(v.type) for v in prog.outputs)
            for j in range(ny - n_o):
                L.append(f"    s->{cm}[{j}] = y_{cm}[{n_o + j}];")
        k = 0
        for name, src, _ in s.outputs:
            p0 = _layout(s.modules[src[0]].prog.outputs)[src[1]]
            for j in range(_units(s.output_type(src))):
                L.append(f"    out[{k}] = y_{cx._cident(src[0])}[{p0 + j}];")
                k += 1
        L.append("}")
        parts.append("\n".join(L) + "\n")

    if with_main and table:
        parts.append(_table_main(s, sn, t, n_in, n_out))
    elif with_main:
        parts.append(f"""#include <stdio.h>
/* stdin: one tick per line, {n_in} integers (the system input vector).
   stdout: per tick the {n_out} output integers of the network system, ' | ', the same for the if/else system. */
int main(void) {{
    {sn}_state sn_, sr_;
    {t} in[{n_in}], on[{n_out}], orr[{n_out}];
    {sn}_init(&sn_); {sn}_init(&sr_);
    for (;;) {{
        for (int i = 0; i < {n_in}; i++) {{
            long long v;
            if (scanf("%lld", &v) != 1) return 0;
            in[i] = ({t})v;
        }}
        {sn}_step_net(in, on, &sn_);
        {sn}_step_rules(in, orr, &sr_);
        for (int i = 0; i < {n_out}; i++) printf("%lld ", (long long)on[i]);
        printf("|");
        for (int i = 0; i < {n_out}; i++) printf(" %lld", (long long)orr[i]);
        printf("\\n");
    }}
}}
""")
    return "\n".join(parts)


_TABLE_HEAD = """#include <string.h>
#include "gn_exec.h"
#ifndef GN_SCRATCH
#define GN_SCRATCH 256  /* widest table layer this build accepts */
#endif
enum { GN_E_MODULE = -20, GN_E_SCRATCH = -21 };
static int64_t gn_scratch_[2 * GN_SCRATCH];
"""


def _table_wrapper(prog, name: str, t: str, clamp: bool) -> str:
    """`{name}_tnet`: the module run from its loaded table (zeros when none is loaded); open modules clamp here."""
    nx, ny = len(input_labels(prog)), len(output_labels(prog))
    L = [f"static gn_table {name}_t;", f"static int {name}_t_ok;",
         f"void {name}_tnet(const {t} *x, {t} *y) {{",
         f"    int64_t xi[{nx}], yi[{ny}];",
         f"    for (int i = 0; i < {nx}; i++) xi[i] = x[i];",
         f"    if ({name}_t_ok) gn_run(&{name}_t, xi, yi, gn_scratch_);",
         f"    else for (int i = 0; i < {ny}; i++) yi[i] = 0;"]
    if clamp:
        L.append("    /* fixed clamp: whatever table is loaded, each output stays inside its declared type */")
        for k, v in enumerate(prog.outputs):
            lo, hi = (0, 1) if isinstance(v.type, BoolT) else (v.type.lo, v.type.hi)
            L.append(f"    yi[{k}] = yi[{k}] < {lo} ? {lo} : yi[{k}] > {hi} ? {hi} : yi[{k}];  /* {v.name} */")
    L += [f"    for (int i = 0; i < {ny}; i++) y[i] = ({t})yi[i];", "}"]
    return "\n".join(L) + "\n"


def _table_main(s: System, sn: str, t: str, n_in: int, n_out: int) -> str:
    return f"""#include <stdio.h>
#include <stdlib.h>
/* usage: prog MODULE=FILE.gnt ...   (a refused table: "REFUSED module code message", exit 3)
   stdin: one tick per line, {n_in} integers.  stdout: per tick the {n_out} outputs of the table system, ' | ',
   the same for the if/else system. */
int main(int argc, char **argv) {{
    for (int a = 1; a < argc; a++) {{
        char *eq = strchr(argv[a], '=');
        if (!eq) {{ fprintf(stderr, "expected MODULE=FILE.gnt\\n"); return 2; }}
        *eq = 0;
        FILE *f = fopen(eq + 1, "rb");
        if (!f) {{ fprintf(stderr, "cannot open %s\\n", eq + 1); return 2; }}
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        uint8_t *buf = malloc(n > 0 ? (size_t)n : 1);
        if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {{ fprintf(stderr, "cannot read %s\\n", eq + 1); return 2; }}
        fclose(f);
        int r = {sn}_load(argv[a], buf, (uint32_t)n);
        if (r != GN_OK) {{ printf("REFUSED %s %d %s\\n", argv[a], r, {sn}_strerror(r)); return 3; }}
    }}
    {sn}_state sn_, sr_;
    {t} in[{n_in}], on[{n_out}], orr[{n_out}];
    {sn}_init(&sn_); {sn}_init(&sr_);
    for (;;) {{
        for (int i = 0; i < {n_in}; i++) {{
            long long v;
            if (scanf("%lld", &v) != 1) return 0;
            in[i] = ({t})v;
        }}
        {sn}_step_net(in, on, &sn_);
        {sn}_step_rules(in, orr, &sr_);
        for (int i = 0; i < {n_out}; i++) printf("%lld ", (long long)on[i]);
        printf("|");
        for (int i = 0; i < {n_out}; i++) printf(" %lld", (long long)orr[i]);
        printf("\\n");
        fflush(stdout);  /* line by line, so a simulator can drive it in a closed loop */
    }}
}}
"""


def module_tables(s: System, nets: dict) -> dict:
    """Weight-table bytes per module: rule modules from their (proved) network, open modules from the weights
    as given - their clamp is in the fixed C code, not in the table."""
    from .table import best_table
    return {m: best_table(s.modules[m].prog, s.modules[m].raw_net if s.modules[m].open else nets[m])
            for m in s.order}


def encode_system_inputs(s: System, ext: dict) -> list:
    vec = []
    for v in s.inputs:
        vec += encode_value(v.type, ext[v.name])
    return vec


def encode_system_outputs(s: System, outs: dict) -> list:
    vec = []
    for name, src, _ in s.outputs:
        vec += encode_value(s.output_type(src), outs[name])
    return vec


RUNTIME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")  # package data


def build_c(s: System, nets: dict, gcc: str = "gcc", hybrid: bool = False, table: bool = False,
            workdir: str = None) -> str:
    """Build the system C (with its test main) with gcc; returns the executable's path."""
    import subprocess
    import tempfile
    wd = workdir or tempfile.mkdtemp(prefix="gn_sys_")
    src = os.path.join(wd, f"{s.name}.c")
    exe = os.path.join(wd, f"{s.name}.exe")
    with open(src, "w", encoding="utf-8") as f:
        f.write(system_c(s, nets, hybrid=hybrid, with_main=True, table=table))
    cmd = [gcc, "-O2", "-o", exe, src]
    if table:
        cmd += ["-I", RUNTIME, os.path.join(RUNTIME, "gn_exec.c")]
    c = subprocess.run(cmd, capture_output=True, text=True)
    if c.returncode:
        raise RuntimeError(f"gcc failed:\n{c.stderr}")
    return exe


def decode_system_outputs(s: System, vec) -> dict:
    """Output vector -> {output name: value} (raises DecodeError when a unit is outside its type)."""
    from .codec import _decode_value
    out, k = {}, 0
    for name, src, _ in s.outputs:
        t = s.output_type(src)
        n = _units(t)
        out[name] = _decode_value(name, t, list(vec[k:k + n]))
        k += n
    return out


def run_exe(s: System, exe: str, ticks: list, tables: dict = None):
    """Run ticks through a built system.  tables = {module: .gnt path} for a table build.
    Returns (network output vectors, if/else output vectors), or raises RuntimeError("REFUSED ...")."""
    import subprocess
    stdin = "\n".join(" ".join(map(str, encode_system_inputs(s, e))) for e in ticks) + "\n"
    args = [exe] + [f"{m}={p}" for m, p in (tables or {}).items()]
    r = subprocess.run(args, input=stdin, capture_output=True, text=True)
    if r.returncode == 3:
        raise RuntimeError(r.stdout.strip())
    if r.returncode:
        raise RuntimeError(f"{exe} failed ({r.returncode}): {r.stderr}")
    net_rows, rule_rows = [], []
    for line in r.stdout.strip().splitlines():
        a, b = line.split("|")
        net_rows.append([int(x) for x in a.split()])
        rule_rows.append([int(x) for x in b.split()])
    return net_rows, rule_rows


def run_c(s: System, nets: dict, ticks: list, gcc: str = "gcc", hybrid: bool = False, workdir: str = None):
    """Build the system C with gcc and run the ticks through it.
    Returns (network output vectors, if/else output vectors), one per tick."""
    return run_exe(s, build_c(s, nets, gcc=gcc, hybrid=hybrid, workdir=workdir), ticks)


def fmt_vals(d: dict) -> str:
    return ", ".join(f"{k}={fmt_value(v)}" for k, v in d.items())
