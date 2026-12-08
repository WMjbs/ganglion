"""Tokenizer, parser and checker for the .gn rule language.

Grammar (newlines are not significant):

    program  := "ganglion" IDENT decl* rule* else?
    decl     := ("input" | "state" | "output") IDENT ":" type ("=" value)?
    type     := "bool" | "int" "[" INT ".." INT "]" | "{" IDENT ("," IDENT)* "}"
    rule     := "rule" expr "->" assigns
    else     := "else" "->" assigns
    assigns  := IDENT "=" value ("," IDENT "=" value)*
    expr     := and ("||" and)*
    and      := unary ("&&" unary)*
    unary    := "!" unary | "(" expr ")" | IDENT CMP value | IDENT
    value    := "true" | "false" | INT | IDENT
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .ast import (
    And, BoolT, Cmp, EnumT, GangError, IntT, Not, Or, Program, Ref, Rule, Var,
    first_value, fmt_value, value_ok,
)

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>[ \t\r\n]+)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<num>\d+)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>->|\.\.|==|!=|<=|>=|&&|\|\||[<>!=:,\[\]{}()\-])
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
            out[name.text] = (self.value(), name.line)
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
            self.next()
            e = self.expr()
            self.expect(")")
            return e
        name = self.ident()
        t = self.peek()
        if t.kind == "op" and t.text in CMP_OPS:
            self.next()
            return _Located(Cmp(name.text, t.text, self.value()), name.line)
        return _Located(Ref(name.text), name.line)


@dataclass(frozen=True)
class _Located:
    """Temporary wrapper carrying a line number until checking is done."""
    node: object
    line: int


# ---------------------------------------------------------------- checking

def _check_expr(e, prog: Program):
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
