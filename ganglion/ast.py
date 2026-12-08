"""Syntax tree and types for the .gn rule language."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union


class GangError(Exception):
    """Error in a .gn program (syntax or type), with an optional line number."""

    def __init__(self, msg: str, line: Optional[int] = None):
        self.msg = msg
        self.line = line
        super().__init__(f"line {line}: {msg}" if line is not None else msg)


# ---------------------------------------------------------------- types

@dataclass(frozen=True)
class BoolT:
    def __str__(self) -> str:
        return "bool"


@dataclass(frozen=True)
class IntT:
    lo: int
    hi: int

    def __str__(self) -> str:
        return f"int[{self.lo}..{self.hi}]"


@dataclass(frozen=True)
class EnumT:
    values: tuple

    def __str__(self) -> str:
        return "{" + ", ".join(self.values) + "}"


Type = Union[BoolT, IntT, EnumT]
Value = Union[bool, int, str]  # bool -> BoolT, int -> IntT, str -> EnumT member


def domain(t: Type) -> list:
    if isinstance(t, BoolT):
        return [False, True]
    if isinstance(t, IntT):
        return list(range(t.lo, t.hi + 1))
    return list(t.values)


def domain_size(t: Type) -> int:
    if isinstance(t, BoolT):
        return 2
    if isinstance(t, IntT):
        return t.hi - t.lo + 1
    return len(t.values)


def first_value(t: Type) -> Value:
    if isinstance(t, BoolT):
        return False
    if isinstance(t, IntT):
        return t.lo
    return t.values[0]


def value_ok(t: Type, v: Value) -> bool:
    if isinstance(t, BoolT):
        return isinstance(v, bool)
    if isinstance(t, IntT):
        return isinstance(v, int) and not isinstance(v, bool) and t.lo <= v <= t.hi
    return isinstance(v, str) and v in t.values


def fmt_value(v: Value) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


# ---------------------------------------------------------------- declarations

@dataclass
class Var:
    kind: str  # "input" | "state" | "output"
    name: str
    type: Type
    default: Value  # state: initial value; output: value when no rule sets it
    line: int


# ---------------------------------------------------------------- conditions

@dataclass(frozen=True)
class Ref:
    """A bool variable used directly as a condition."""
    name: str


@dataclass(frozen=True)
class Cmp:
    name: str
    op: str  # == != < <= > >=
    value: Value


@dataclass(frozen=True)
class Not:
    expr: "Expr"


@dataclass(frozen=True)
class And:
    items: tuple


@dataclass(frozen=True)
class Or:
    items: tuple


Expr = Union[Ref, Cmp, Not, And, Or]


@dataclass
class Rule:
    cond: Optional[Expr]  # None means `else`
    assigns: dict  # name -> Value
    line: int


@dataclass
class Program:
    name: str
    inputs: list = field(default_factory=list)
    states: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    rules: list = field(default_factory=list)

    def var(self, name: str) -> Optional[Var]:
        for v in self.inputs + self.states + self.outputs:
            if v.name == name:
                return v
        return None
