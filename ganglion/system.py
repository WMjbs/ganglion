"""Systems: several ganglia (.gn modules) wired together by a .gns file.

    system   := "system" IDENT stmt*
    stmt     := "use" IDENT ("=" PATH)?             module; PATH defaults to IDENT.gn next to the .gns file
              | "input" IDENT ":" type               external input of the whole system
              | "wire" SRC "->" IDENT "." IDENT      SRC = system input, or module.output
              | "output" IDENT "=" IDENT "." IDENT   expose a module output
    (one statement per line; // and /* */ comments)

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
  produce, forever.  The proof costs the *sum* of the module spaces, not their product."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .ast import BoolT, EnumT, GangError, IntT, Var, domain_size, fmt_value
from .codec import decode, encode, encode_value, parse_value
from .interp import initial_state, step as rules_step
from .parser import _Parser, parse_file, tokenize

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_PORT = rf"({_IDENT})\.({_IDENT})"


@dataclass
class Module:
    name: str
    path: str
    prog: object  # Program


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


def parse_system(path: str) -> System:
    with open(path, encoding="utf-8") as f:
        src = f.read()
    base = os.path.dirname(os.path.abspath(path))
    sys_ = None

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
        if m := re.fullmatch(rf"use\s+({_IDENT})(?:\s*=\s*(\S+))?", text):
            name, file = m.group(1), m.group(2) or m.group(1) + ".gn"
            if name in sys_.modules or sys_.input_var(name):
                err(ln, f"{name} is already declared")
            p = file if os.path.isabs(file) else os.path.join(base, file)
            try:
                prog = parse_file(p)
            except GangError as e:
                err(ln, f"module {name}: {e}")
            sys_.modules[name] = Module(name, p, prog)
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
        else:
            err(ln, f"cannot read: {text!r}")
    if sys_ is None:
        raise GangError(f"{path}: empty system")
    _check(sys_, err)
    return sys_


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


def rules_engine(s: System):
    return lambda mod, inputs, state: rules_step(s.modules[mod].prog, inputs, state)


def net_engine(s: System, nets: dict):
    def run(mod, inputs, state):
        prog = s.modules[mod].prog
        y = nets[mod].forward(np.array(encode(prog, inputs, state), dtype=np.int64))
        return decode(prog, y)  # raises DecodeError on a non-encoding output
    return run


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
    from .compiler import compile_program
    from .optimize import compile_best
    return {m: (compile_program if plain else compile_best)(s.modules[m].prog) for m in s.order}


@dataclass
class ModuleProof:
    module: str
    space: int
    method: str  # "exhaustive" | "symbolic"
    ok: bool
    detail: str
    seconds: float
    neurons: int


def prove(s: System, nets: dict, limit: int = None, time_limit: float = 300.0) -> list:
    from .symbolic import _space
    from .verify import DEFAULT_LIMIT, verify
    limit = limit or DEFAULT_LIMIT
    out = []
    for m in s.order:
        prog, net = s.modules[m].prog, nets[m]
        t0 = time.perf_counter()
        space = _space(prog)
        if space <= limit:
            rep = verify(prog, net, limit=limit)
            ok, method, detail = rep.ok and rep.exhaustive, "exhaustive", rep.summary()
        else:
            from .symbolic import symbolic_verify
            sr = symbolic_verify(prog, net, time_limit=time_limit)
            ok, method, detail = sr.ok, "symbolic", sr.summary()
        out.append(ModuleProof(m, space, method, ok, detail, time.perf_counter() - t0, net.neuron_count()))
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


def system_c(s: System, nets: dict, hybrid: bool = False, with_main: bool = False) -> str:
    """One C file: every module as a network function and as if/else, plus
    `{sys}_step_net` / `{sys}_step_rules` that wire them, and an optional stdin/stdout main for testing.

    Vectors: system input = system inputs in order (enum one-hot), system output = outputs in order.
    State: one struct per system, each module's state units in codec order."""
    from . import cexport as cx
    sn = cx._cident(s.name)
    t = "int64_t" if any(cx.io_type(s.modules[m].prog) == "int64_t" for m in s.order) else "int32_t"
    common = ["#include <stdint.h>", "typedef char gn_arith_shift_check[(-2 >> 1) == -1 ? 1 : -1];", cx._FDIV]
    parts = ["\n".join([f"/* generated by ganglion system export ({s.name}) - do not edit */"] + common) + "\n"]
    for m in s.order:
        prog = s.modules[m].prog
        name = f"{sn}_{cx._cident(m)}"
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

    for kind in ("net", "rules"):
        L = [f"void {sn}_step_{kind}(const {t} *in, {t} *out, {sn}_state *s) {{"]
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
            L.append(f"    {sn}_{cm}_{kind}(x_{cm}, y_{cm});")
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

    if with_main:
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


def run_c(s: System, nets: dict, ticks: list, gcc: str = "gcc", hybrid: bool = False, workdir: str = None):
    """Build the system C with gcc and run the ticks through it.
    Returns (network output vectors, if/else output vectors), one per tick."""
    import subprocess
    import tempfile
    wd = workdir or tempfile.mkdtemp(prefix="gn_sys_")
    src = os.path.join(wd, f"{s.name}.c")
    exe = os.path.join(wd, f"{s.name}.exe")
    with open(src, "w", encoding="utf-8") as f:
        f.write(system_c(s, nets, hybrid=hybrid, with_main=True))
    c = subprocess.run([gcc, "-O2", "-o", exe, src], capture_output=True, text=True)
    if c.returncode:
        raise RuntimeError(f"gcc failed:\n{c.stderr}")
    stdin = "\n".join(" ".join(map(str, encode_system_inputs(s, e))) for e in ticks) + "\n"
    r = subprocess.run([exe], input=stdin, capture_output=True, text=True, check=True)
    net_rows, rule_rows = [], []
    for line in r.stdout.strip().splitlines():
        a, b = line.split("|")
        net_rows.append([int(x) for x in a.split()])
        rule_rows.append([int(x) for x in b.split()])
    return net_rows, rule_rows


def fmt_vals(d: dict) -> str:
    return ", ".join(f"{k}={fmt_value(v)}" for k, v in d.items())
