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


@dataclass(frozen=True)
class LinCmp:
    """sum(coef * var) op const over int variables, normalized: op is >=, == or !=,
    at least two terms, sorted by name, coefficients with gcd 1 (single-variable
    comparisons are always turned into Cmp)."""
    terms: tuple  # ((key, coef), ...); key = name, or (x, y) for the product x*y
    op: str
    const: int


@dataclass(frozen=True)
class LinExpr:
    """Assigned value sum(coef * var) + const; clamped to the target's range."""
    terms: tuple  # ((name, coef), ...), sorted by name
    const: int


Expr = Union[Ref, Cmp, LinCmp, Not, And, Or]


# A term key is a variable name, a sorted tuple of two or more names (x, y, ...) for the product x*y*...,
# or ("/", terms, const, d) for floor((sum coef*key + const) / d) with d > 0.

def is_div(key) -> bool:
    return isinstance(key, tuple) and len(key) == 4 and key[0] == "/"


def is_prod(key) -> bool:
    return isinstance(key, tuple) and not is_div(key)


def prod_key(names) -> "str | tuple":
    """The key of the product of these names: a name alone, or their sorted tuple."""
    names = tuple(sorted(names))
    return names[0] if len(names) == 1 else names


def prod_split(key, types: dict) -> tuple:
    """(x, y): y the factor name with the smallest range, x the product of the rest (a name or a product key).
    Products are built as bits of y times x, so x*y*z is (bits of the narrowest) times (the product of the others)."""
    y = min(reversed(key), key=lambda n: types[n].hi - types[n].lo)  # ties: the last name, as x*y always did
    rest = list(key)
    rest.remove(y)
    return prod_key(rest), y


def key_to_json(key):
    """Term key as JSON: "x", ["*", "x", "y"], or ["/", [[key, coef], ...], const, d]."""
    if isinstance(key, str):
        return key
    if is_div(key):
        return ["/", [[key_to_json(k), c] for k, c in key[1]], key[2], key[3]]
    return ["*", *key]


def key_from_json(j):
    if isinstance(j, str):
        return j
    if j[0] == "/":
        return ("/", tuple((key_from_json(k), int(c)) for k, c in j[1]), int(j[2]), int(j[3]))
    if j[0] == "*" and len(j) >= 3:
        return tuple(str(n) for n in j[1:])
    raise ValueError(f"bad term key {j!r}")


def term_value(key, env: dict) -> int:
    if isinstance(key, str):
        return env[key]
    if is_div(key):
        return lin_value(key[1], key[2], env) // key[3]
    out = 1
    for n in key:
        out *= env[n]
    return out


def term_range(key, types: dict) -> tuple:
    if isinstance(key, str):
        return types[key].lo, types[key].hi
    if is_div(key):
        lo, hi = lin_range(key[1], key[2], types)
        return lo // key[3], hi // key[3]
    if len(key) == 2 and key[0] == key[1]:  # x*x >= 0, smallest at the value nearest 0
        a = types[key[0]]
        z = 0 if a.lo <= 0 <= a.hi else min(abs(a.lo), abs(a.hi))
        return z * z, max(a.lo * a.lo, a.hi * a.hi)
    # interval product, factor by factor: exact for distinct names (each corner is reached);
    # a superset when a name repeats more than twice, which is still a true bound
    lo = hi = 1
    for n in key:
        t = types[n]
        corners = [lo * t.lo, lo * t.hi, hi * t.lo, hi * t.hi]
        lo, hi = min(corners), max(corners)
    return lo, hi


def term_names(terms) -> set:
    out = set()
    for k, _ in terms:
        if isinstance(k, str):
            out.add(k)
        elif is_div(k):
            out |= term_names(k[1])
        else:
            out |= set(k)
    return out


def has_products(terms) -> bool:
    return any(not isinstance(k, str) for k, _ in terms)


def term_sort_key(kv):
    k = kv[0]
    if isinstance(k, str):
        return (0, k, "")
    if is_div(k):
        return (2, repr(k), "")
    return (1,) + tuple(k)


def lin_value(terms, const: int, env: dict) -> int:
    return sum(c * term_value(n, env) for n, c in terms) + const


def clamp(v: int, t) -> int:
    return max(t.lo, min(t.hi, v))


def lin_range(terms, const: int, types: dict) -> tuple:
    """(min, max) of sum(coef * var) + const over the variables' ranges."""
    lo = hi = const
    for n, c in terms:
        tlo, thi = term_range(n, types)
        lo += min(c * tlo, c * thi)
        hi += max(c * tlo, c * thi)
    return lo, hi


def fmt_lin(terms, const: int = 0) -> str:
    out = ""
    for n, c in terms:
        n = n if isinstance(n, str) else (f"({fmt_lin(n[1], n[2])}) / {n[3]}" if is_div(n) else "*".join(n))
        sign = "-" if c < 0 else "+"
        mag = "" if abs(c) == 1 else f"{abs(c)}*"
        out += (("-" if c < 0 else "") if not out else f" {sign} ") + mag + n
    if const or not out:
        out += (str(const) if not out else f" {'-' if const < 0 else '+'} {abs(const)}")
    return out


@dataclass
class Rule:
    cond: Optional[Expr]  # None means `else`
    assigns: dict  # name -> Value or LinExpr (int targets only)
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
