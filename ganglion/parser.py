"""Tokenizer, parser and checker for the .gn rule language.

Grammar (newlines are not significant):

    program  := "ganglion" IDENT decl* rule* else?
    decl     := ("input" | "state" | "output") IDENT ":" type ("=" value)?
    type     := "bool" | "int" "[" INT ".." INT "]" | "{" IDENT ("," IDENT)* "}"
    rule     := "rule" expr "->" assigns
    else     := "else" "->" assigns
    assigns  := IDENT "=" rhs ("," IDENT "=" rhs)*
    rhs      := "true" | "false" | lin
    expr     := and ("||" and)*
    and      := unary ("&&" unary)*
    unary    := "!" unary | "(" expr ")" | lin CMP rhs | IDENT
    lin      := ("-" | "+")? term (("+" | "-") term)*
    term     := factor (("*" factor) | ("/" INT))*      factor := INT | IDENT | "(" lin ")"
                (names multiplied: x*y, x*y*z; "/" is floor division by a positive constant)
    value    := "true" | "false" | "-"? INT | IDENT

Arithmetic is over int variables; a term may multiply variables (x*y, 3*x*y*z).  A comparison between linear
expressions is normalized to sum(coef * var) >= / == / != const; assigning an
expression to an int target clamps the result to the target's declared range.
"""
from __future__ import annotations

import re
from math import gcd
from dataclasses import dataclass

from .ast import (
    And, BoolT, Cmp, EnumT, GangError, IntT, LinCmp, LinExpr, Not, Or, Program, Ref, Rule, Var,
    first_value, fmt_value, is_div, prod_key, term_names, term_sort_key, value_ok,
)

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>[ \t\r\n]+)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<num>\d+)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>->|\.\.|==|!=|<=|>=|&&|\|\||[<>!=:,\[\]{}()\-+*/])
    """,
    re.VERBOSE | re.DOTALL,
)

KEYWORDS = {"ganglion", "input", "state", "output", "rule", "else", "bool", "int", "true", "false"}
CMP_OPS = {"==", "!=", "<", "<=", ">", ">="}


@dataclass
class Tok:
    kind: str  # "num" | "ident" | "kw" | "op" | "eof"
    text: str
    line: int


def tokenize(src: str) -> list:
    toks, pos, line = [], 0, 1
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise GangError(f"unexpected character {src[pos]!r}", line)
        kind, text = m.lastgroup, m.group()
        if kind in ("num", "ident", "op"):
            if kind == "ident" and text in KEYWORDS:
                kind = "kw"
            toks.append(Tok(kind, text, line))
        line += text.count("\n")
        pos = m.end()
    toks.append(Tok("eof", "", line))
    return toks


class _Parser:
    def __init__(self, toks):
        self.toks, self.i = toks, 0

    # -- helpers
    def peek(self, k: int = 0) -> Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def next(self) -> Tok:
        t = self.toks[self.i]
        self.i += 1
        return t

    def at(self, text: str) -> bool:
        t = self.peek()
        return t.kind in ("kw", "op") and t.text == text

    def expect(self, text: str) -> Tok:
        t = self.next()
        if t.kind not in ("kw", "op") or t.text != text:
            raise GangError(f"expected {text!r}, got {t.text or 'end of file'!r}", t.line)
        return t

    def ident(self) -> Tok:
        t = self.next()
        if t.kind != "ident":
            raise GangError(f"expected a name, got {t.text or 'end of file'!r}", t.line)
        return t

    def int_lit(self) -> int:
        neg = False
        if self.at("-"):
            self.next()
            neg = True
        t = self.next()
        if t.kind != "num":
            raise GangError(f"expected a number, got {t.text!r}", t.line)
        return -int(t.text) if neg else int(t.text)

    # -- grammar
    def program(self) -> Program:
        self.expect("ganglion")
        prog = Program(self.ident().text)
        while self.peek().text in ("input", "state", "output") and self.peek().kind == "kw":
            self.decl(prog)
        while self.at("rule"):
            line = self.next().line
            cond = self.expr()
            self.expect("->")
            prog.rules.append(Rule(cond, self.assigns(), line))
        if self.at("else"):
            line = self.next().line
            self.expect("->")
            prog.rules.append(Rule(None, self.assigns(), line))
        t = self.peek()
        if t.kind != "eof":
            raise GangError(f"unexpected {t.text!r} (rules must come after declarations; `else` must be last)", t.line)
        return prog

    def decl(self, prog: Program) -> None:
        kind_tok = self.next()
        name = self.ident()
        self.expect(":")
        typ = self.type_()
        default = None
        if self.at("="):
            eq = self.next()
            if kind_tok.text == "input":
                raise GangError("inputs cannot have a default value", eq.line)
            default = self.value()
        if default is None:
            default = first_value(typ)
        elif not value_ok(typ, default):
            raise GangError(f"default {fmt_value(default)} is not a {typ}", name.line)
        var = Var(kind_tok.text, name.text, typ, default, name.line)
        {"input": prog.inputs, "state": prog.states, "output": prog.outputs}[kind_tok.text].append(var)

    def type_(self):
        t = self.peek()
        if self.at("bool"):
            self.next()
            return BoolT()
        if self.at("int"):
            self.next()
            self.expect("[")
            lo = self.int_lit()
            self.expect("..")
            hi = self.int_lit()
            self.expect("]")
            if lo > hi:
                raise GangError(f"empty range int[{lo}..{hi}]", t.line)
            return IntT(lo, hi)
        if self.at("{"):
            self.next()
            vals = [self.ident().text]
            while self.at(","):
                self.next()
                vals.append(self.ident().text)
            self.expect("}")
            if len(set(vals)) != len(vals):
                raise GangError("duplicate value in enum", t.line)
            return EnumT(tuple(vals))
        raise GangError(f"expected a type, got {t.text!r}", t.line)

    def value(self):
        t = self.peek()
        if self.at("true") or self.at("false"):
            return self.next().text == "true"
        if t.kind == "num" or self.at("-"):
            return self.int_lit()
        if t.kind == "ident":
            return self.next().text
        raise GangError(f"expected a value, got {t.text!r}", t.line)

    def assigns(self) -> dict:
        out = {}
        while True:
            name = self.ident()
            self.expect("=")
            if name.text in out:
                raise GangError(f"{name.text} assigned twice in one rule", name.line)
            out[name.text] = (self.rhs(), name.line)
            if not self.at(","):
                return out
            self.next()

    def expr(self):
        items = [self.and_()]
        while self.at("||"):
            self.next()
            items.append(self.and_())
        return items[0] if len(items) == 1 else Or(tuple(items))

    def and_(self):
        items = [self.unary()]
        while self.at("&&"):
            self.next()
            items.append(self.unary())
        return items[0] if len(items) == 1 else And(tuple(items))

    def unary(self):
        if self.at("!"):
            self.next()
            return Not(self.unary())
        if self.at("("):
            # a condition in parentheses, unless arithmetic follows: (a + 99) / 100 >= n
            save = self.i
            try:
                self.next()
                e = self.expr()
                self.expect(")")
                t = self.peek()
                if not (t.kind == "op" and (t.text in CMP_OPS or t.text in ("+", "-", "*", "/"))):
                    return e
            except GangError:
                pass
            self.i = save
        line = self.peek().line
        lhs = self.lin()
        t = self.peek()
        if t.kind == "op" and t.text in CMP_OPS:
            self.next()
            return _Located(_RawCmp(lhs, t.text, self.rhs()), line)
        if lhs.bare() is None:
            raise GangError(f"expected a comparison after an arithmetic expression, got {t.text!r}", t.line)
        return _Located(Ref(lhs.bare()), line)

    def rhs(self):
        if self.at("true") or self.at("false"):
            return self.next().text == "true"
        return self.lin()

    def lin(self) -> "_Lin":
        terms, const, sign = {}, 0, 1
        if self.at("-") or self.at("+"):
            sign = -1 if self.next().text == "-" else 1
        while True:
            t_terms, t_const = self.term()
            for k, c in t_terms.items():
                terms[k] = terms.get(k, 0) + sign * c
            const += sign * t_const
            if not (self.at("+") or self.at("-")):
                return _Lin(tuple((k, c) for k, c in terms.items() if c), const)
            sign = -1 if self.next().text == "-" else 1

    def factor(self):
        """A linear form ({key: coef}, const)."""
        t = self.next()
        if t.kind == "num":
            return {}, int(t.text)
        if t.kind == "ident":
            return {t.text: 1}, 0
        if t.kind == "op" and t.text == "(":
            inner = self.lin()
            self.expect(")")
            return dict(inner.terms), inner.const
        raise GangError(f"expected a number, a name or '(', got {t.text or 'end of file'!r}", t.line)

    def term(self):
        """factor (("*" factor) | ("/" INT))*  ->  ({key: coef}, const).
        key: a name, a sorted tuple of names (product x*y*...), or ("/", terms, const, d) = floor((terms + const) / d)."""
        terms, const = self.factor()
        while self.at("*") or self.at("/"):
            op = self.next()
            if op.text == "/":
                d = self.next()
                if d.kind != "num" or int(d.text) == 0:
                    raise GangError("can only divide by a positive whole number", d.line)
                d = int(d.text)
                if not terms:
                    const = const // d
                else:
                    key = ("/", tuple(sorted(terms.items(), key=term_sort_key)), const, d)
                    terms, const = {key: 1}, 0
                continue
            o_terms, o_const = self.factor()
            if not o_terms:
                terms, const = {k: c * o_const for k, c in terms.items()}, const * o_const
            elif not terms:
                terms, const = {k: c * const for k, c in o_terms.items()}, o_const * const
            elif (len(terms) == 1 and len(o_terms) == 1 and const == 0 and o_const == 0
                  and not any(is_div(k) for k in list(terms) + list(o_terms))):
                (a, ca), = terms.items()
                (b, cb), = o_terms.items()
                names = (a,) if isinstance(a, str) else a
                names += (b,) if isinstance(b, str) else b
                terms = {prod_key(names): ca * cb}
            else:
                raise GangError("only variables can be multiplied together (x*y, x*y*z; "
                                "no products of sums or of divisions)", op.line)
        return {k: c for k, c in terms.items() if c}, const


@dataclass(frozen=True)
class _Lin:
    """Parsed linear expression before type checking."""
    terms: tuple  # ((name, coef), ...) in source order, may repeat names
    const: int

    def bare(self):
        """The name if this is just a name, else None."""
        if self.const == 0 and len(self.terms) == 1 and self.terms[0][1] == 1 and isinstance(self.terms[0][0], str):
            return self.terms[0][0]
        return None


@dataclass(frozen=True)
class _RawCmp:
    lhs: _Lin
    op: str
    rhs: object  # _Lin or bool


@dataclass(frozen=True)
class _Located:
    """Temporary wrapper carrying a line number until checking is done."""
    node: object
    line: int


# ---------------------------------------------------------------- checking

def _int_terms(terms, prog: Program, line: int, what: str) -> dict:
    """Combine repeated names; every name must be a readable int variable."""
    out = {}
    for key, c in terms:
        for name in sorted(term_names([(key, 1)])):
            var = prog.var(name)
            if var is None:
                raise GangError(f"unknown name {name}", line)
            if var.kind == "output":
                raise GangError(f"{what} cannot read output {name}", line)
            if not isinstance(var.type, IntT):
                raise GangError(f"{name} is {var.type}; arithmetic works on int variables only", line)
        out[key] = out.get(key, 0) + c
    return {n: c for n, c in out.items() if c}


def _linear_cond(lhs, op: str, rhs, prog: Program, line: int):
    """lhs op rhs over int variables -> Cmp (one variable) or normalized LinCmp."""
    if isinstance(rhs, bool):
        raise GangError("arithmetic cannot be compared with true/false", line)
    terms = _int_terms(lhs.terms, prog, line, "conditions")
    for n, c in _int_terms(rhs.terms, prog, line, "conditions").items():
        terms[n] = terms.get(n, 0) - c
    terms = {n: c for n, c in terms.items() if c}
    k = rhs.const - lhs.const
    if not terms:
        raise GangError("comparison has no variables left (it is always true or always false)", line)
    if op in ("<=", "<"):
        terms, k, op = {n: -c for n, c in terms.items()}, -k, (">=" if op == "<=" else ">")
    if op == ">":
        k, op = k + 1, ">="
    g = 0
    for c in terms.values():
        g = gcd(g, abs(c))
    if op == ">=":
        k = -((-k) // g)  # ceil(k / g)
    else:
        if k % g:
            raise GangError("comparison can never be equal (coefficients and constant share no solution)", line)
        k //= g
        first = min(terms.items(), key=term_sort_key)[0]
        if terms[first] < 0:
            terms, k = {n: -c for n, c in terms.items()}, -k
    terms = {n: c // g for n, c in terms.items()}
    if len(terms) == 1 and isinstance(next(iter(terms)), str):
        (name, c), = terms.items()
        if op == ">=" and c < 0:
            return Cmp(name, "<=", -k)
        return Cmp(name, op, k * c)  # c is +1 here (== / != were sign-normalized)
    return LinCmp(tuple(sorted(terms.items(), key=term_sort_key)), op, k)


def _resolve_cmp(raw: _RawCmp, prog: Program, line: int):
    lhs, op, rhs = raw.lhs, raw.op, raw.rhs
    name = lhs.bare()
    var = prog.var(name) if name is not None else None
    if var is not None and not isinstance(var.type, IntT):
        if isinstance(rhs, bool):
            return Cmp(name, op, rhs)
        if isinstance(var.type, EnumT) and rhs.bare() is not None:
            return Cmp(name, op, rhs.bare())
        raise GangError(f"{name} is {var.type}; compare it with one of its values", line)
    if name is not None and (isinstance(rhs, bool) or not rhs.terms):
        return Cmp(name, op, rhs if isinstance(rhs, bool) else rhs.const)  # plain `x op value`, kept as written
    return _linear_cond(lhs, op, rhs, prog, line)


def _resolve_value(raw, var, prog: Program, line: int):
    """Assigned value: bool, enum member, int constant or LinExpr (int targets)."""
    if isinstance(raw, bool):
        return raw
    if isinstance(var.type, EnumT):
        if raw.bare() is None:
            raise GangError(f"{var.name} is an enum; assign one of its values", line)
        return raw.bare()
    if isinstance(var.type, BoolT):
        raise GangError(f"{var.name} is bool; assign true or false", line)
    if not raw.terms:
        return raw.const
    terms = _int_terms(raw.terms, prog, line, "assignments")
    if not terms:
        return raw.const
    return LinExpr(tuple(sorted(terms.items(), key=term_sort_key)), raw.const)


def _check_expr(e, prog: Program):
    if isinstance(e, _Located) and isinstance(e.node, _RawCmp):
        node = _resolve_cmp(e.node, prog, e.line)
        if not isinstance(node, Cmp):
            return node
        e = _Located(node, e.line)
    if isinstance(e, _Located):
        node, line = e.node, e.line
        var = prog.var(node.name)
        if var is None:
            raise GangError(f"unknown name {node.name}", line)
        if var.kind == "output":
            raise GangError(f"conditions cannot read output {node.name}", line)
        if isinstance(node, Ref):
            if not isinstance(var.type, BoolT):
                raise GangError(f"{node.name} is {var.type}, not bool; compare it with a value", line)
            return node
        if isinstance(var.type, EnumT) and node.op not in ("==", "!="):
            raise GangError(f"{node.name} is an enum; only == and != are allowed", line)
        if isinstance(var.type, BoolT) and node.op not in ("==", "!="):
            raise GangError(f"{node.name} is bool; only == and != are allowed", line)
        if isinstance(var.type, IntT):
            if not isinstance(node.value, int) or isinstance(node.value, bool):
                raise GangError(f"{node.name} is {var.type}; compare it with a number", line)
        elif not value_ok(var.type, node.value):
            raise GangError(f"{fmt_value(node.value)} is not a value of {node.name} : {var.type}", line)
        return node
    if isinstance(e, Not):
        return Not(_check_expr(e.expr, prog))
    if isinstance(e, And):
        return And(tuple(_check_expr(x, prog) for x in e.items))
    if isinstance(e, Or):
        return Or(tuple(_check_expr(x, prog) for x in e.items))
    raise AssertionError(e)


def check(prog: Program) -> Program:
    seen = set()
    for v in prog.inputs + prog.states + prog.outputs:
        if v.name in seen:
            raise GangError(f"{v.name} declared twice", v.line)
        seen.add(v.name)
    if not prog.outputs and not prog.states:
        raise GangError("program has no outputs or states")
    for r in prog.rules:
        if r.cond is not None:
            r.cond = _check_expr(r.cond, prog)
        clean = {}
        for name, (val, line) in r.assigns.items():
            var = prog.var(name)
            if var is None:
                raise GangError(f"unknown name {name}", line)
            if var.kind == "input":
                raise GangError(f"cannot assign to input {name}", line)
            val = _resolve_value(val, var, prog, line)
            if isinstance(val, LinExpr):
                clean[name] = val
                continue
            if not value_ok(var.type, val):
                raise GangError(f"{fmt_value(val)} is not a value of {name} : {var.type}", line)
            clean[name] = val
        r.assigns = clean
    return prog


def parse(src: str) -> Program:
    return check(_Parser(tokenize(src)).program())


def parse_file(path: str) -> Program:
    with open(path, encoding="utf-8") as f:
        return parse(f.read())
