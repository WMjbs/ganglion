"""Rules as data: a .gn program compiled to a short register program for one fixed, branch-free interpreter
(runtime/gn_rules.c).  The S3/B comparison's middle option, between baked if/else C and a weight table:
the logic is data (swappable without a rebuild, like a weight table) but stays the rules themselves.

Vectors are the codec ones (the same as a network's): x = inputs then states, y = outputs then next states;
enums one-hot, bools 0/1, ints as they are.

Constant time: every rule's condition and every assignment are computed on every step, and the first matching
rule is chosen arithmetically (fire_r = cond_r and no earlier rule fired; target = fire_r ? value : target).
Each operation is written with shifts and masks, not branches.  Division by a constant d is floor((x + o) * M >> s)
- o/d with o, M, s chosen so it is exact on the whole range of x (checked here), since the Cortex-M0+ has no divide
instruction and the library division takes a data-dependent time.

Program: instructions of four int16 (op, d, a, b); constants int32.  All values are int32."""
from __future__ import annotations

from dataclasses import dataclass, field

from .ast import And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Program, Ref, is_div, lin_range, term_range
from .codec import input_labels, output_labels

OPS = ["CONST", "ADD", "SUB", "MUL", "MULK", "DIVF", "GE", "EQ", "AND", "OR", "NOT", "SEL", "CLAMP", "MOV"]
OP = {n: i for i, n in enumerate(OPS)}
LIMIT = (1 << 30) - 1  # every value must stay in int32 with room for one subtraction


class RuleTableError(Exception):
    pass


@dataclass
class RuleProgram:
    n_in: int
    n_regs: int
    code: list = field(default_factory=list)  # (op, d, a, b)
    consts: list = field(default_factory=list)
    out: list = field(default_factory=list)  # register of each output unit

    def size_bytes(self) -> int:
        return 8 * len(self.code) + 4 * len(self.consts) + 2 * len(self.out)


def _magic(d: int, lo: int, hi: int):
    """(o, M, s): floor(x / d) == ((x + o) * M >> s) - o // d for every x in [lo, hi], all in int32."""
    o = 0 if lo >= 0 else ((-lo + d - 1) // d) * d
    top = hi + o
    for s in range(1, 31):
        M = -(-(1 << s) // d)  # ceil(2^s / d)
        if top * M > LIMIT:
            break
        if all(((x + o) * M >> s) - o // d == x // d for x in range(lo, hi + 1)):
            return o, M, s
    raise RuleTableError(f"no exact multiply-shift for floor division by {d} on [{lo}, {hi}]")


class _Compiler:
    def __init__(self, prog: Program):
        self.prog = prog
        self.types = {v.name: v.type for v in prog.inputs + prog.states + prog.outputs}
        self.p = RuleProgram(n_in=len(input_labels(prog)), n_regs=0)
        self.p.n_regs = self.p.n_in
        self.unit = {}  # input/state name -> register (int, bool) or {value: register} (enum)
        i = 0
        for v in prog.inputs + prog.states:
            if isinstance(v.type, EnumT):
                self.unit[v.name] = {val: i + k for k, val in enumerate(v.type.values)}
                i += len(v.type.values)
            else:
                self.unit[v.name] = i
                i += 1
        self.kreg = {}

    def emit(self, op, a=0, b=0, d=None):
        if d is None:
            d = self.p.n_regs
            self.p.n_regs += 1
        self.p.code.append((OP[op], d, a, b))
        return d

    def kidx(self, k: int) -> int:
        if abs(k) > LIMIT:
            raise RuleTableError(f"constant {k} does not fit")
        if k not in self.p.consts:
            self.p.consts.append(k)
        return self.p.consts.index(k)

    def const(self, k: int) -> int:
        if k not in self.kreg:
            self.kreg[k] = self.emit("CONST", self.kidx(k))
        return self.kreg[k]

    # ------------------------------------------------------------------ expressions
    def term(self, key):
        if isinstance(key, str):
            return self.unit[key]
        if is_div(key):
            _, terms, const, d = key
            x = self.lin(terms, const)
            lo, hi = lin_range(terms, const, self.types)
            o, M, sh = _magic(d, lo, hi)
            base = len(self.p.consts)  # DIVF reads four constants in a row: o, M, s, o // d
            self.p.consts += [o, M, sh, o // d]
            return self.emit("DIVF", x, base)
        r = None
        for n in key:
            r = self.unit[n] if r is None else self.emit("MUL", r, self.unit[n])
        return r

    def lin(self, terms, const: int):
        lo, hi = lin_range(terms, const, self.types)
        if max(abs(lo), abs(hi)) > LIMIT:
            raise RuleTableError("a linear expression leaves int32")
        acc = None
        for key, c in terms:
            lo_k, hi_k = term_range(key, self.types)
            if max(abs(lo_k), abs(hi_k)) * max(1, abs(c)) > LIMIT:
                raise RuleTableError("a term leaves int32")
            t = self.term(key)
            if c != 1:
                t = self.emit("MULK", t, self.kidx(c))
            acc = t if acc is None else self.emit("ADD", acc, t)
        if const or acc is None:
            acc = self.const(const) if acc is None else self.emit("ADD", acc, self.const(const))
        return acc

    def cmp(self, x, op: str, k: int):
        """0/1 register for x op k (k an int constant)."""
        if op == ">=":
            return self.emit("GE", x, self.const(k))
        if op == ">":
            return self.emit("GE", x, self.const(k + 1))
        if op == "<=":
            return self.emit("GE", self.const(k), x)
        if op == "<":
            return self.emit("GE", self.const(k - 1), x)
        e = self.emit("EQ", x, self.const(k))
        return e if op == "==" else self.emit("NOT", e)

    def cond(self, e):
        if isinstance(e, Ref):
            return self.unit[e.name]
        if isinstance(e, Cmp):
            t = self.types[e.name]
            if isinstance(t, EnumT):
                u = self.unit[e.name][e.value]
                return u if e.op == "==" else self.emit("NOT", u)
            if isinstance(t, BoolT):
                u = self.unit[e.name]
                return u if (e.op == "==") == bool(e.value) else self.emit("NOT", u)
            return self.cmp(self.unit[e.name], e.op, e.value)
        if isinstance(e, LinCmp):
            return self.cmp(self.lin(e.terms, 0), e.op, e.const)
        if isinstance(e, Not):
            return self.emit("NOT", self.cond(e.expr))
        if isinstance(e, (And, Or)):
            r = self.cond(e.items[0])
            for x in e.items[1:]:
                r = self.emit("AND" if isinstance(e, And) else "OR", r, self.cond(x))
            return r
        raise RuleTableError(f"condition {e!r}")

    # ------------------------------------------------------------------ the program
    def compile(self) -> RuleProgram:
        prog = self.prog
        fires, before = [], None
        for r in prog.rules:
            c = self.const(1) if r.cond is None else self.cond(r.cond)
            fire = c if before is None else self.emit("AND", c, self.emit("NOT", before))
            fires.append(fire)
            before = fire if before is None else self.emit("OR", before, fire)
            if r.cond is None:
                break
        for kind, vs in (("out", prog.outputs), ("state", prog.states)):
            for v in vs:
                for unit, start, value_of in self._targets(v, kind):
                    reg = self.emit("MOV", start)
                    for r, fire in zip(prog.rules, fires):
                        if v.name in r.assigns:
                            self.emit("SEL", fire, value_of(r.assigns[v.name]), d=reg)
                    self.p.out.append(reg)
        return self.p

    def _targets(self, v, kind):
        """(unit, start register, value -> register) per output unit of v."""
        if isinstance(v.type, EnumT):
            for val in v.type.values:
                start = self.unit[v.name][val] if kind == "state" else self.const(int(v.default == val))
                yield val, start, (lambda x, val=val: self.const(int(x == val)))
            return
        start = self.unit[v.name] if kind == "state" else self.const(int(v.default))

        def value_of(x, t=v.type):
            if isinstance(x, LinExpr):
                r = self.lin(x.terms, x.const)
                lo, hi = lin_range(x.terms, x.const, self.types)
                if lo < t.lo or hi > t.hi:
                    base = len(self.p.consts)
                    self.p.consts += [t.lo, t.hi]
                    r = self.emit("CLAMP", r, base)
                return r
            return self.const(int(x))
        yield v.name, start, value_of


def compile_rules(prog: Program) -> RuleProgram:
    p = _Compiler(prog).compile()
    if p.n_regs > 32767 or len(p.consts) > 32767:
        raise RuleTableError("program too large for int16 operands")
    if len(p.out) != len(output_labels(prog)):
        raise AssertionError("output units")
    return p


def run(p: RuleProgram, x: list) -> list:
    """The interpreter in Python, operation for operation as gn_rules.c (for tests)."""
    v = list(x) + [0] * (p.n_regs - len(x))
    K = p.consts
    for op, d, a, b in p.code:
        n = OPS[op]
        if n == "CONST":
            v[d] = K[a]
        elif n == "ADD":
            v[d] = v[a] + v[b]
        elif n == "SUB":
            v[d] = v[a] - v[b]
        elif n == "MUL":
            v[d] = v[a] * v[b]
        elif n == "MULK":
            v[d] = v[a] * K[b]
        elif n == "DIVF":
            v[d] = ((v[a] + K[b]) * K[b + 1] >> K[b + 2]) - K[b + 3]
        elif n == "GE":
            v[d] = int(v[a] >= v[b])
        elif n == "EQ":
            v[d] = int(v[a] == v[b])
        elif n == "AND":
            v[d] = v[a] & v[b]
        elif n == "OR":
            v[d] = v[a] | v[b]
        elif n == "NOT":
            v[d] = 1 - v[a]
        elif n == "SEL":
            v[d] = v[d] + v[a] * (v[b] - v[d])
        elif n == "CLAMP":
            v[d] = max(K[b], min(K[b + 1], v[a]))
        elif n == "MOV":
            v[d] = v[a]
        if abs(v[d]) > LIMIT:
            raise RuleTableError(f"value {v[d]} leaves int32")
    return [v[r] for r in p.out]



def c_program(p: RuleProgram, name: str) -> str:
    """The program as C data: `static const gn_rprog {name}`."""
    code = ", ".join(f"{{{op},{d},{a},{b}}}" for op, d, a, b in p.code)
    return "\n".join([
        f"static const gn_rop {name}_code[{len(p.code)}] = {{{code}}};",
        f"static const int32_t {name}_k[{max(1, len(p.consts))}] = {{{', '.join(map(str, p.consts)) or '0'}}};",
        f"static const int16_t {name}_out[{len(p.out)}] = {{{', '.join(map(str, p.out))}}};",
        f"static const gn_rprog {name} = {{{name}_code, {name}_k, {name}_out, {len(p.code)}, {len(p.consts)}, "
        f"{len(p.out)}, {p.n_in}, {p.n_regs}}};", ""])


def c_straight(p: RuleProgram, fname: str) -> str:
    """The program unrolled into branch-free straight-line C (no interpreter, no swappable data): the
    constant-time baseline that keeps the logic baked into code."""
    K = p.consts
    lines = [f"void {fname}(const int32_t *x, int32_t *y) {{"]
    lines += [f"    int32_t r{i} = x[{i}];" for i in range(p.n_in)]
    seen = set(range(p.n_in))
    for op, d, a, b in p.code:
        n = OPS[op]
        R = lambda i: f"r{i}"  # noqa: E731
        e = {"CONST": lambda: f"{K[a]}", "ADD": lambda: f"{R(a)} + {R(b)}", "SUB": lambda: f"{R(a)} - {R(b)}",
             "MUL": lambda: f"{R(a)} * {R(b)}", "MULK": lambda: f"{R(a)} * {K[b]}",
             "DIVF": lambda: f"(({R(a)} + {K[b]}) * {K[b + 1]} >> {K[b + 2]}) - {K[b + 3]}",
             "GE": lambda: f"(({R(a)} - {R(b)}) >> 31) + 1",
             "EQ": lambda: f"((({R(a)} - {R(b)}) | ({R(b)} - {R(a)})) >> 31) + 1",
             "AND": lambda: f"{R(a)} & {R(b)}", "OR": lambda: f"{R(a)} | {R(b)}", "NOT": lambda: f"1 - {R(a)}",
             "SEL": lambda: f"{R(d)} + {R(a)} * ({R(b)} - {R(d)})", "MOV": lambda: R(a)}
        if n == "CLAMP":
            lo, hi = K[b], K[b + 1]
            body = (f"{{ int32_t t = {R(a)} - {lo}, v = {R(a)} - (t & (t >> 31)); t = v - {hi}; "
                    f"r{d} = {hi} + (t & (t >> 31)); }}")
            lines.append(f"    {'int32_t ' + R(d) + '; ' if d not in seen else ''}{body}")
        else:
            lines.append(f"    {'int32_t ' if d not in seen else ''}r{d} = {e[n]()};")
        seen.add(d)
    lines += [f"    y[{i}] = r{r};" for i, r in enumerate(p.out)]
    return "\n".join(lines + ["}", ""])


def prove(prog: Program, p: RuleProgram, timeout_s: float = 300) -> dict:
    """Z3 proof that the program, run as gn_rules.c runs it, gives the rules' outputs and next states on every
    input and state in range, and that the C operations are exact there: every register stays in
    [-LIMIT, LIMIT] (so each subtraction and negation in the branch-free forms fits int32), every SEL picks with
    0 or 1, and every DIVF product (x + o) * M lies in [0, 2^31 - 1].
    Returns {"status": "proved" | "counterexample" | "unknown", "seconds", "case"?}."""
    import time

    import z3

    from .symtemporal import Encoder
    t0 = time.time()
    enc = Encoder()
    ins = {v.name: enc.var(v.name, v.type) for v in prog.inputs}
    st = {v.name: enc.var(v.name, v.type) for v in prog.states}
    dom = [enc.dom(x, v.type) for v, x in zip(prog.inputs + prog.states, list(ins.values()) + list(st.values()))]
    outs, nxt = enc.step(prog, ins, st)

    def units(v, x):
        if isinstance(v.type, BoolT):
            return [z3.If(x, 1, 0)]
        if isinstance(v.type, EnumT):
            return [z3.If(x == enc.eid(val), 1, 0) for val in v.type.values]
        return [x]
    xs = [u for v in prog.inputs + prog.states for u in units(v, {**ins, **st}[v.name])]
    want = [u for v in prog.outputs for u in units(v, outs[v.name])] + \
        [u for v in prog.states for u in units(v, nxt[v.name])]
    K = p.consts
    # scratch registers start with whatever the caller's buffer holds: any int32 (the interpreter does not clear
    # them), so a program that reads a register before writing it is not proved
    junk = [z3.Int(f"scratch{i}") for i in range(len(xs), p.n_regs)]
    dom += [z3.And(j >= -(1 << 31), j <= (1 << 31) - 1) for j in junk]
    r = xs + junk
    ok = []
    for op, d, a, b in p.code:
        n = OPS[op]
        if n == "CONST":
            v = z3.IntVal(K[a])
        elif n == "ADD":
            v = r[a] + r[b]
        elif n == "SUB":
            v = r[a] - r[b]
        elif n == "MUL":
            v = r[a] * r[b]
        elif n == "MULK":
            v = r[a] * K[b]
        elif n == "DIVF":
            prod = (r[a] + K[b]) * K[b + 1]
            ok.append(z3.And(prod >= 0, prod <= 2 ** 31 - 1))
            v = prod / (2 ** K[b + 2]) - K[b + 3]  # Int division by a positive constant is floor here
        elif n == "GE":
            v = z3.If(r[a] >= r[b], 1, 0)
        elif n == "EQ":
            v = z3.If(r[a] == r[b], 1, 0)
        elif n in ("AND", "OR"):  # operands are 0/1 (conditions); C's & and | agree with min/max there
            ok.append(z3.And(z3.Or(r[a] == 0, r[a] == 1), z3.Or(r[b] == 0, r[b] == 1)))
            v = z3.If(z3.And(r[a] == 1, r[b] == 1), 1, 0) if n == "AND" else \
                z3.If(z3.Or(r[a] == 1, r[b] == 1), 1, 0)
        elif n == "NOT":
            v = 1 - r[a]
        elif n == "SEL":
            ok.append(z3.Or(r[a] == 0, r[a] == 1))
            v = z3.If(r[a] == 1, r[b], r[d])
        elif n == "CLAMP":
            v = z3.If(r[a] < K[b], K[b], z3.If(r[a] > K[b + 1], K[b + 1], r[a]))
        else:
            v = r[a]
        v = z3.simplify(v)
        ok.append(z3.And(v >= -LIMIT, v <= LIMIT))
        r[d] = v
    got = [r[i] for i in p.out]
    s = z3.Solver()
    s.set("timeout", int(timeout_s * 1000))
    s.add(dom)
    s.add(z3.Not(z3.And(ok + [g == w for g, w in zip(got, want)])))
    res = s.check()
    out = {"seconds": round(time.time() - t0, 2)}
    if res == z3.unsat:
        out["status"] = "proved"
    elif res == z3.sat:
        m = s.model()
        out["status"] = "counterexample"
        out["case"] = {k: str(m.eval(x, model_completion=True)) for k, x in {**ins, **st}.items()}
    else:
        out["status"] = "unknown"
    return out


# ------------------------------------------------------------------ rule tables (.gnr): the program as loadable data

RMAGIC = b"GNR1"
RVERSION = 1


def to_rtable(p: RuleProgram, prog: Program) -> bytes:
    """The rule table bytes (layout in runtime/gn_rules.h).  The interface hash is the module's, as for a weight
    table, so a table only loads into its own module's slot."""
    import struct
    import zlib

    from .table import interface_hash
    if len(p.code) > 65535 or len(p.consts) > 65535 or p.n_regs > 65535:
        raise RuleTableError("program too large for a rule table")
    body = b"".join(struct.pack("<4h", *c) for c in p.code)
    body += b"".join(struct.pack("<i", k) for k in p.consts)
    outs = struct.pack(f"<{len(p.out)}h", *p.out)
    body += outs + bytes(-len(outs) % 4)
    total = 24 + len(body) + 4
    head = RMAGIC + struct.pack("<BBHHHHHII", RVERSION, 0, p.n_in, len(p.out), p.n_regs, len(p.code),
                                len(p.consts), total, interface_hash(input_labels(prog), output_labels(prog)))
    data = head + body
    return data + struct.pack("<I", zlib.crc32(data) & 0xFFFFFFFF)


def from_rtable(data: bytes, prog: Program) -> RuleProgram:
    """Read a rule table back for module `prog`, with the checks gn_rules_open makes (ValueError if refused)."""
    import struct
    import zlib

    from .table import interface_hash
    if len(data) < 28 or data[:4] != RMAGIC:
        raise ValueError("not a Ganglion rule table")
    version, zero, n_in, n_out, n_regs, n_code, n_k, total, iface = struct.unpack("<BBHHHHHII", data[4:24])
    if version != RVERSION or zero != 0 or total != len(data):
        raise ValueError("bad rule table header")
    if (zlib.crc32(data[:-4]) & 0xFFFFFFFF) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("CRC mismatch")
    if iface != interface_hash(input_labels(prog), output_labels(prog)):
        raise ValueError("rule table is for another module (interface mismatch)")
    off_k = 24 + 8 * n_code
    off_out = off_k + 4 * n_k
    if off_out + ((2 * n_out + 3) & ~3) + 4 != len(data) or n_regs < n_in:
        raise ValueError("bad rule table length")
    code = [struct.unpack("<4h", data[24 + 8 * i:32 + 8 * i]) for i in range(n_code)]
    consts = list(struct.unpack(f"<{n_k}i", data[off_k:off_out]))
    out = list(struct.unpack(f"<{n_out}h", data[off_out:off_out + 2 * n_out]))
    p = RuleProgram(n_in=n_in, n_regs=n_regs, code=[tuple(c) for c in code], consts=consts, out=out)
    if not well_formed(p):
        raise ValueError("rule table program has an index out of range")
    return p


def well_formed(p: RuleProgram) -> bool:
    """gn_rules_check in Python: every index in range, registers written above the inputs, shifts 0..31."""
    for op, d, a, b in p.code:
        if not (0 <= op < len(OPS)) or not (p.n_in <= d < p.n_regs):
            return False
        n = OPS[op]
        if not (0 <= a < (len(p.consts) if n == "CONST" else p.n_regs)):
            return False
        if n in ("CONST", "NOT", "MOV"):
            continue
        nb = {"DIVF": 4, "CLAMP": 2, "MULK": 1}.get(n)
        if nb:
            if not (0 <= b and b + nb <= len(p.consts)):
                return False
            if n == "DIVF" and not (0 <= p.consts[b + 2] <= 31):
                return False
        elif not (0 <= b < p.n_regs):
            return False
    return all(0 <= r < p.n_regs for r in p.out)
