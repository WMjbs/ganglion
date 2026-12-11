"""Independent checker for ganglion-cert/2, from Ganglion spec 1.0-draft."""

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import operator
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import zlib

import numpy as np


class Invalid(ValueError):
    pass


class Unchecked(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Invalid(message)


NAME = r"[A-Za-z_][A-Za-z0-9_]*"
SIGNAL = rf"{NAME}(?:\.{NAME})?"
DIGITS = r"[0-9]+"
KEYWORDS = set("ganglion input state output rule else bool int true false".split())
COMMENTS = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/|/\*")
TOKENS = re.compile(rf"\s+|{NAME}|{DIGITS}|->|\.\.|==|!=|<=|>=|&&|\|\||[.<>!=:,\[\]{{}}()+*/-]")
I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
BATCH = 32768


def uncomment(source):
    def blank(match):
        require(match[0] != "/*", "unterminated comment")
        return re.sub(r"[^\n]", " ", match[0])

    return COMMENTS.sub(blank, source)


def fits(lo, hi):
    return I64_MIN <= lo <= hi <= I64_MAX


@dataclass(frozen=True)
class Domain:
    kind: str
    lo: int
    hi: int
    labels: tuple = ()

    @property
    def size(self):
        return self.hi - self.lo + 1

    @property
    def dtype(self):
        return np.int64 if fits(self.lo, self.hi) else object

    def values(self):
        return range(self.lo, self.hi + 1)

    def contains(self, value):
        return type(value) is int and self.lo <= value <= self.hi


BOOL = Domain("bool", 0, 1)


def ints(lo, hi):
    require(lo <= hi, "reversed integer bounds")
    return Domain("int", lo, hi)


def column(domain, value, count):
    return np.broadcast_to(np.asarray(value, dtype=domain.dtype), (count,))


@dataclass(frozen=True)
class Integer:
    read: object
    lo: int
    hi: int
    interval: object


def number(value):
    return Integer(lambda _: value, value, value, lambda _: (value, value))


def variable(name, domain):
    get = operator.itemgetter(name)
    return Integer(get, domain.lo, domain.hi, get)


def arithmetic(op, lhs, rhs):
    if op is operator.add:
        lo, hi = lhs.lo + rhs.lo, lhs.hi + rhs.hi
    elif op is operator.sub:
        lo, hi = lhs.lo - rhs.hi, lhs.hi - rhs.lo
    elif op is operator.mul:
        edges = [a * b for a in (lhs.lo, lhs.hi) for b in (rhs.lo, rhs.hi)]
        lo, hi = min(edges), max(edges)
    else:
        lo, hi = lhs.lo // rhs.lo, lhs.hi // rhs.lo
    safe = fits(min(lo, lhs.lo, rhs.lo), max(hi, lhs.hi, rhs.hi))

    def interval(env):
        a, b = lhs.interval(env)
        c, d = rhs.interval(env)
        if not safe:
            a, b, c, d = (np.asarray(value, dtype=object) for value in (a, b, c, d))
        if op is operator.add:
            return a + c, b + d
        if op is operator.sub:
            return a - d, b - c
        if op is operator.floordiv:
            return a // c, b // c
        if lhs.lo == lhs.hi:
            return (a * c, a * d) if lhs.lo >= 0 else (a * d, a * c)
        ac, ad, bc, bd = a * c, a * d, b * c, b * d
        return np.minimum(np.minimum(ac, ad), np.minimum(bc, bd)), np.maximum(
            np.maximum(ac, ad), np.maximum(bc, bd))

    if safe:
        read = lambda env: op(lhs.read(env), rhs.read(env))
    else:
        read = lambda env: op(np.asarray(lhs.read(env), dtype=object),
                              np.asarray(rhs.read(env), dtype=object))
    return Integer(read, lo, hi, interval)


def linear(raw, scope, reduce_floors=True):
    """Return a constant and coefficient map over monomials and floor divisions."""
    op, *args = raw
    if op == "num":
        return args[0], {}
    if op == "var":
        name = args[0]
        require(name in scope and scope[name].kind == "int", f"expected int variable: {name}")
        return 0, {("product", (name,)): 1}
    if op == "*":
        coef, names = product(raw, scope)
        if names and coef:
            return 0, {("product", tuple(sorted(names))): coef}
        return (0 if names else coef), {}
    if op == "/":
        const, terms = linear(args[0], scope, reduce_floors)
        divisor = args[1]
        if not terms:
            return const // divisor, {}
        if reduce_floors:
            common = math.gcd(divisor, *terms.values())
            const, divisor = const // common, divisor // common
            terms = {term: coef // common for term, coef in terms.items()}
            if divisor == 1:
                return const, terms
        return 0, {("floor", const, tuple(sorted(terms.items())), divisor): 1}
    first, coefficients = linear(args[0], scope, reduce_floors)
    if op == "neg":
        return -first, {term: -coef for term, coef in coefficients.items()}
    if op == "pos":
        return first, coefficients
    second, other = linear(args[1], scope, reduce_floors)
    sign = 1 if op == "+" else -1
    for term, coef in other.items():
        coefficients[term] = coefficients.get(term, 0) + sign * coef
    return first + sign * second, {term: coef for term, coef in coefficients.items() if coef}


def product(raw, scope):
    op, *args = raw
    if op == "*":
        a, names_a = product(args[0], scope)
        b, names_b = product(args[1], scope)
        return a * b, names_a + names_b
    if op == "num":
        return args[0], []
    if op == "var":
        linear(raw, scope)
        return 1, args
    if op in ("pos", "neg"):
        coef, names = product(args[0], scope)
        return (coef if op == "pos" else -coef), names
    raise Invalid("cannot multiply a sum, difference or division")


def term_variables(terms):
    for term in terms:
        if term[0] == "product":
            yield from term[1]
        else:
            yield from term_variables(numerator for numerator, _ in term[2])


def integer_expression(const, terms, scope):
    result = number(const)
    for term, coef in terms.items():
        if term[0] == "product":
            value = number(coef)
            for name in term[1]:
                ref = variable(name, scope[name])
                value = ref if value.lo == value.hi == 1 else arithmetic(operator.mul, value, ref)
        else:
            _, offset, numerator, divisor = term
            value = arithmetic(operator.floordiv, integer_expression(offset, dict(numerator), scope),
                               number(divisor))
            if coef != 1:
                value = arithmetic(operator.mul, number(coef), value)
        result = value if result.lo == result.hi == 0 else arithmetic(operator.add, result, value)
    return result


COMPARE = {"==": operator.eq, "!=": operator.ne, ">=": operator.ge}
COMPARISONS = ("==", "!=", "<", "<=", ">", ">=")


@dataclass(frozen=True)
class Condition:
    read: object
    truth: object = None

    def __call__(self, env):
        return self.read(env)


def predicate(expr, op, threshold):
    safe = fits(min(expr.lo, threshold), max(expr.hi, threshold))
    compare = COMPARE[op]

    def truth(env):
        lo, hi = expr.interval(env)
        if not safe:
            lo, hi = np.asarray(lo, dtype=object), np.asarray(hi, dtype=object)
        if op == ">=":
            return np.where(lo >= threshold, 1, np.where(hi < threshold, -1, 0))
        equal = np.where((lo == threshold) & (hi == threshold), 1,
                         np.where((hi < threshold) | (lo > threshold), -1, 0))
        return equal if op == "==" else -equal

    if safe:
        read = lambda env: compare(expr.read(env), threshold)
    else:
        read = lambda env: compare(np.asarray(expr.read(env), dtype=object), threshold)
    return Condition(read, truth)


def lookup(scope, key, kind):
    require(isinstance(key, str) and key in scope, f"unknown {kind}: {key!r}")
    return scope[key]


class Parser:
    def __init__(self, source, scope=None, monitors=None):
        self.tokens = []
        position = 0
        while position < len(source):
            match = TOKENS.match(source, position)
            require(match is not None, f"invalid token near {source[position:position+24]!r}")
            if not match[0].isspace():
                self.tokens.append(match[0])
            position = match.end()
        self.index = 0
        self.scope = {} if scope is None else scope
        self.monitors = monitors
        self.references = set()

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else ""

    def pop(self):
        token = self.peek()
        require(token, "unexpected end of statement")
        self.index += 1
        return token

    def take(self, token):
        if self.peek() == token:
            self.index += 1
            return True
        return False

    def expect(self, token):
        require(self.take(token), f"expected {token!r}, got {self.peek()!r}")

    def end(self):
        require(not self.peek(), f"unexpected token {self.peek()!r}")

    def name(self):
        token = self.pop()
        require(re.fullmatch(NAME, token) and token not in KEYWORDS, f"invalid identifier: {token}")
        return token

    def natural(self):
        token = self.pop()
        require(re.fullmatch(DIGITS, token), f"expected unsigned integer, got {token!r}")
        return int(token)

    def signed(self):
        sign = -1 if self.take("-") else 1
        return sign * self.natural()

    def domain(self):
        if self.take("bool"):
            return BOOL
        if self.take("int"):
            self.expect("[")
            lo = self.signed()
            self.expect("..")
            hi = self.signed()
            self.expect("]")
            return ints(lo, hi)
        self.expect("{")
        labels = [self.name()]
        while self.take(","):
            labels.append(self.name())
        self.expect("}")
        require(len(set(labels)) == len(labels), "duplicate enum label")
        return Domain("enum", 0, len(labels) - 1, tuple(labels))

    def literal(self, domain):
        if domain.kind == "int":
            value = self.signed()
            require(domain.contains(value), f"default {value} outside declared range")
            return value
        return self.discrete(domain, self.pop())

    @staticmethod
    def discrete(domain, token):
        labels = ("false", "true") if domain.kind == "bool" else domain.labels
        require(token in labels, f"invalid {domain.kind} value {token!r}")
        return labels.index(token)

    def lin(self):
        sign = self.pop() if self.peek() in ("+", "-") else ""
        result = self.term()
        if sign:
            result = ("neg" if sign == "-" else "pos", result)
        while self.peek() in ("+", "-"):
            op = self.pop()
            result = (op, result, self.term())
        return result

    def term(self):
        result = self.factor()
        while self.peek() in ("*", "/"):
            op = self.pop()
            if op == "/":
                divisor = self.natural()
                require(divisor > 0, "division requires a positive denominator")
                result = (op, result, divisor)
            else:
                result = (op, result, self.factor())
        return result

    def factor(self):
        if self.take("("):
            result = self.lin()
            self.expect(")")
            return result
        if re.fullmatch(DIGITS, self.peek()):
            return ("num", self.natural())
        name = self.name()
        if self.monitors is not None and self.take("."):
            name += "." + self.name()
        return ("var", name)

    def condition(self):
        result = self.conjunction()
        while self.take("||"):
            rhs = self.conjunction()
            result = Condition(lambda env, a=result, b=rhs: np.logical_or(a(env), b(env)),
                               lambda env, a=result, b=rhs: np.maximum(a.truth(env), b.truth(env)))
        return result

    def conjunction(self):
        result = self.unary()
        while self.take("&&"):
            rhs = self.unary()
            result = Condition(lambda env, a=result, b=rhs: np.logical_and(a(env), b(env)),
                               lambda env, a=result, b=rhs: np.minimum(a.truth(env), b.truth(env)))
        return result

    def unary(self):
        if self.take("!"):
            child = self.unary()
            return Condition(lambda env: np.logical_not(child(env)), lambda env: -child.truth(env))
        if self.peek() == "(":
            start = self.index
            count = len(self.monitors) if self.monitors is not None else 0
            refs = self.references.copy()
            self.pop()
            try:
                grouped = self.condition()
                self.expect(")")
                if self.peek() not in (*COMPARISONS, "+", "-", "*", "/"):
                    return grouped
            except Invalid:
                pass
            self.index = start
            self.references = refs
            if self.monitors is not None:
                del self.monitors[count:]
        if self.monitors is not None:
            if self.peek() in ("true", "false"):
                value = self.pop() == "true"
                return Condition(lambda _: value)
            if (self.peek() in ("prev", "held", "once", "since")
                    and self.tokens[self.index+1:self.index+2] == ["("]):
                return self.monitor()
        return self.comparison()

    def comparison(self):
        lhs = self.lin()
        domain = self.scope.get(lhs[1]) if lhs[0] == "var" else None
        if self.peek() not in COMPARISONS:
            require(domain == BOOL, "bare condition requires a bool variable")
            self.references.add(lhs[1])
            return predicate(variable(lhs[1], domain), "==", 1)
        op = self.pop()
        if domain is not None and domain.kind != "int":
            require(op in ("==", "!="), "bool and enum comparisons require == or !=")
            value = self.discrete(domain, self.pop())
            self.references.add(lhs[1])
            return predicate(variable(lhs[1], domain), op, value)
        rhs = self.lin()
        if op in ("<", "<="):
            lhs, rhs = rhs, lhs
        const, terms = linear(("-", lhs, rhs), self.scope)
        require(terms, "arithmetic comparison has no variable terms")
        gcd = math.gcd(*terms.values())
        threshold = int(op in ("<", ">")) - const
        if op in ("==", "!="):
            require(threshold % gcd == 0, "arithmetic equality has no integer solution")
        threshold = -(-threshold // gcd)
        self.references.update(term_variables(terms))
        result = integer_expression(0, {term: coef // gcd for term, coef in terms.items()}, self.scope)
        return predicate(result, op if op in COMPARE else ">=", threshold)

    def monitor(self):
        kind = self.pop()
        self.expect("(")
        limit = 1
        if kind == "held" or (kind == "once" and self.tokens[self.index+1:self.index+2] == [","]):
            limit = self.natural()
            require(limit >= 1, f"{kind} requires a positive window")
            self.expect(",")
        elif kind == "once":
            kind = "ever"
        first = self.condition()
        second = None
        if kind == "since":
            self.expect(",")
            second = self.condition()
        self.expect(")")
        key = (len(self.monitors),)
        self.monitors.append(Monitor(key, kind, limit, first, second))
        return Condition(operator.itemgetter(key))


@dataclass
class Monitor:
    key: tuple
    kind: str
    limit: int
    first: object
    second: object

    @property
    def initial(self):
        return self.limit if self.kind == "once" else 0

    def step(self, env, old, count):
        a = self.first(env)
        if self.kind == "prev":
            value, next_value = old == 1, a
        elif self.kind in ("held", "once"):
            advance = np.minimum(old, self.limit - 1) + 1
            if self.kind == "held":
                next_value = np.where(a, advance, 0)
                value = next_value == self.limit
            else:
                next_value = np.where(a, 0, advance)
                value = next_value < self.limit
        else:
            value = np.logical_or(a, old == 1) if self.kind == "ever" else np.logical_or(
                self.second(env), np.logical_and(a, old == 1))
            next_value = value
        env[self.key] = value
        return column(ints(0, self.limit), next_value, count)


@dataclass(frozen=True)
class Assignment:
    read: object
    interval: object
    raw: tuple = None


@dataclass
class Program:
    inputs: dict
    states: dict
    outputs: dict
    defaults: dict
    rules: list

    def step(self, env, count):
        targets = {**self.outputs, **self.states}
        values = {name: column(domain, env[name] if name in self.states else self.defaults[name],
                               count).copy() for name, domain in targets.items()}
        remaining = np.ones(count, dtype=bool)
        for condition, assignments in self.rules:
            selected = np.logical_and(remaining, condition(env))
            if not np.any(selected):
                continue
            for name, expr in assignments.items():
                result = np.asarray(expr.read(env), dtype=targets[name].dtype)
                np.copyto(values[name], result, where=selected)
            remaining &= ~selected
            if not np.any(remaining):
                break
        return values

    def output_intervals(self, env, count):
        lower = {name: np.full(count, domain.hi, dtype=domain.dtype)
                 for name, domain in self.outputs.items()}
        upper = {name: np.full(count, domain.lo, dtype=domain.dtype)
                 for name, domain in self.outputs.items()}
        remaining = np.ones(count, dtype=bool)
        for condition, assignments in itertools.chain(self.rules, [(None, {})]):
            if not np.any(remaining):
                break
            truth = 1 if condition is None else condition.truth(env)
            candidate = remaining & (truth != -1)
            if np.any(candidate):
                for name, domain in self.outputs.items():
                    expr = assignments.get(name)
                    lo, hi = expr.interval(env) if expr else (self.defaults[name],) * 2
                    np.minimum(lower[name], np.asarray(lo, dtype=domain.dtype),
                               out=lower[name], where=candidate)
                    np.maximum(upper[name], np.asarray(hi, dtype=domain.dtype),
                               out=upper[name], where=candidate)
            remaining &= truth != 1
        return {name: (lower[name], upper[name]) for name in self.outputs}


def clip(value, domain):
    # Non-int64 limits and values use Python integer comparisons.
    if domain.dtype is object:
        value = np.asarray(value, dtype=object)
    return np.clip(value, domain.lo, domain.hi)


def assignment(expr, domain, raw=None):
    if domain.lo <= expr.lo and expr.hi <= domain.hi:
        return Assignment(expr.read, expr.interval, raw)
    if expr.hi < domain.lo:
        return assignment(number(domain.lo), domain, raw)
    if expr.lo > domain.hi:
        return assignment(number(domain.hi), domain, raw)
    wide = not fits(min(expr.lo, domain.lo), max(expr.hi, domain.hi))

    def saturate(value):
        return clip(np.asarray(value, dtype=object) if wide else value, domain)

    def interval(env):
        lo, hi = expr.interval(env)
        return saturate(lo), saturate(hi)

    return Assignment(lambda env: saturate(expr.read(env)), interval, raw)


def program(source):
    parser = Parser(uncomment(source))
    parser.expect("ganglion")
    parser.name()
    inputs, states, outputs, defaults, rules = {}, {}, {}, {}, []
    roles = {"input": inputs, "state": states, "output": outputs}
    names = set()
    while parser.peek() in roles:
        role = parser.pop()
        name = parser.name()
        require(name not in names, f"duplicate declaration {name}")
        names.add(name)
        parser.expect(":")
        domain = parser.domain()
        roles[role][name] = domain
        if role == "input":
            require(parser.peek() != "=", "input declarations cannot have defaults")
        else:
            defaults[name] = parser.literal(domain) if parser.take("=") else domain.lo
    require(outputs or states, "program needs an output or state")
    parser.scope = {**inputs, **states}
    targets = {**outputs, **states}
    while parser.peek() in ("rule", "else"):
        selected = parser.pop() == "else"
        condition = Condition(lambda _: True, lambda _: 1) if selected else parser.condition()
        parser.expect("->")
        assignments = {}
        while True:
            name = parser.name()
            target = lookup(targets, name, "assignment target")
            require(name not in assignments, f"duplicate assignment to {name}")
            parser.expect("=")
            if target.kind == "int":
                start = parser.index
                raw = parser.lin()
                # Assert box assignments collect terms but keep floor divisions as terms.
                expr = integer_expression(*linear(raw, parser.scope, reduce_floors=False), parser.scope)
                tokens = parser.tokens[start:parser.index]
                if re.fullmatch(r"[+-]?[0-9]+", "".join(tokens)) and len(tokens) <= 2:
                    require(target.contains(expr.lo), f"integer literal outside range for {name}")
                assignments[name] = assignment(expr, target, raw)
            else:
                assignments[name] = assignment(number(parser.literal(target)), target)
            if not parser.take(","):
                break
        rules.append((condition, assignments))
        if selected:
            break
    parser.end()
    return Program(inputs, states, outputs, defaults, rules)



def integer(value):
    return type(value) is int


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def bad_number(value):
    raise Invalid(f"non-JSON number {value!r}")


def read_json(data):
    result = json.loads(data, object_pairs_hook=no_duplicates, parse_constant=bad_number)
    require(isinstance(result, dict), "expected a JSON object")
    return result


TEXT_SUFFIXES = {".gn", ".gns", ".gnv", ".json", ".csv", ".txt", ".md"}


def is_text(path, raw):
    if path.suffix.lower() == ".gz" or raw.startswith(b"\x1f\x8b"):
        return False
    if path.suffix.lower() in TEXT_SUFFIXES:
        return True
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return b"\0" not in raw


class Files:
    def __init__(self, folder, manifest):
        require(isinstance(manifest, dict), "files must be an object")
        self.folder = folder
        self.verified = {}
        mismatches, errors = [], []
        for name, digest in manifest.items():
            try:
                path = self.resolve(folder, name)
                raw = path.read_bytes()
            except (ValueError, OSError, RuntimeError) as exc:
                errors.append(f"cannot read listed file {name}: {exc}")
                continue
            data = raw.replace(b"\r\n", b"\n") if is_text(path, raw) else raw
            actual = hashlib.sha256(data).hexdigest()
            if not isinstance(digest, str) or not re.fullmatch(r"[A-Fa-f0-9]{64}", digest):
                errors.append(f"invalid SHA-256 for {name}")
            elif actual != digest.lower():
                mismatches.append(name)
            else:
                self.verified[path] = data
        if mismatches:
            errors.insert(0, "SHA-256 mismatch: " + ", ".join(mismatches))
        require(not errors, " | ".join(errors))

    @staticmethod
    def resolve(folder, name):
        require(isinstance(name, str) and name and "\0" not in name, "invalid file path")
        relative = Path(name)
        require(not relative.anchor, f"path must be relative: {name}")
        return (folder / relative).resolve()

    def bytes(self, path):
        require(path in self.verified, f"referenced file absent from files: {path}")
        return self.verified[path]

    def text(self, path):
        return self.bytes(path).decode("utf-8")

    def cert_path(self, name):
        return self.resolve(self.folder, name)


def codec_labels(domains, suffix=""):
    return [label + suffix for name, domain in domains.items()
            for label in ([f"{name}={item}" for item in domain.labels]
                          if domain.kind == "enum" else [name])]


def encode(env, domains, count):
    columns = [env[name] == i if domain.kind == "enum" else env[name]
               for name, domain in domains.items()
               for i in range(len(domain.labels) if domain.kind == "enum" else 1)]
    return np.column_stack(columns) if columns else np.empty((count, 0), dtype=np.int64)


@dataclass
class Network:
    layers: list

    def step(self, env, inputs, count):
        values = encode(env, inputs, count)
        for weights, biases, relu in self.layers:
            values = values.astype(weights.dtype, copy=False) @ weights.T + biases
            if relu:
                np.maximum(values, 0, out=values)
        return values


def network(files, path, model):
    obj = read_json(files.bytes(path))
    require(obj.get("format") == "ganglion-net/0.1", f"wrong network format: {path.name}")
    inputs = {**model.inputs, **model.states}
    require(obj.get("inputs") == codec_labels(inputs), f"network input codec mismatch: {path.name}")
    require(obj.get("outputs") == codec_labels(model.outputs) + codec_labels(model.states, "'"),
            f"network output codec mismatch: {path.name}")
    layers = obj.get("layers")
    require(isinstance(layers, list) and layers, f"network must have layers: {path.name}")
    magnitude = [1 if typ.kind == "enum" else max(abs(typ.lo), abs(typ.hi))
                 for typ in inputs.values() for _ in range(len(typ.labels) or 1)]
    parsed = []
    for i, layer in enumerate(layers):
        require(isinstance(layer, dict), f"invalid network layer {i}")
        weights, biases, relu = (layer.get(key) for key in ("W", "b", "relu"))
        require(relu is (i < len(layers) - 1), f"invalid relu flag in layer {i}")
        require(isinstance(weights, list) and weights and isinstance(biases, list)
                and len(weights) == len(biases) and all(map(integer, biases)),
                f"invalid weights or biases in layer {i}")
        require(all(isinstance(row, list) and len(row) == len(magnitude) and all(map(integer, row))
                    for row in weights), f"invalid weight matrix in layer {i}")
        bounds = [abs(bias) + sum(abs(w) * m for w, m in zip(row, magnitude))
                  for row, bias in zip(weights, biases)]
        safe = (max(itertools.chain(magnitude, bounds), default=0) <= I64_MAX
                and all(fits(w, w) for row in weights for w in row))
        dtype = np.int64 if safe else object
        parsed.append((np.asarray(weights, dtype=dtype), np.asarray(biases, dtype=dtype), relu))
        magnitude = bounds
    require(len(magnitude) == len(obj["outputs"]), f"network output width mismatch: {path.name}")
    return Network(parsed)


@dataclass
class Module:
    model: Program
    net: object = None
    net_path: object = None

    def step(self, env, count):
        if self.model.rules:
            return self.model.step(env, count)
        outputs = {**self.model.outputs, **self.model.states}
        values = self.net.step(env, {**self.model.inputs, **self.model.states}, count)
        return {name: column(domain, clip(values[:, i], domain), count)
                for i, (name, domain) in enumerate(outputs.items())}


def use_module(files, folder, alias, source, net=None, env=False):
    path = files.resolve(folder, source or f"{alias}.gn")
    try:
        model = program(files.text(path))
        net_path = files.resolve(folder, net) if net is not None else None
        if not model.rules:
            require(not env, "env must be a rule module")
            require(net_path is not None, "open module needs a network")
            require(all(domain.kind != "enum" for domain in (*model.outputs.values(), *model.states.values())),
                    "open module output or state cannot be an enum")
        return Module(model, network(files, net_path, model) if net_path else None, net_path)
    except ValueError as exc:
        raise Invalid(f"{path.name}: {exc}") from exc


@dataclass(frozen=True)
class Wire:
    source: str
    labels: object = None

    def read(self, signals):
        value = signals[self.source]
        return value if self.labels is None else self.labels[value]

    def interval(self, signals):
        lo, hi = signals[self.source]
        if self.labels is None:
            return lo, hi
        lo, hi = np.asarray(lo, dtype=np.intp), np.asarray(hi, dtype=np.intp)
        first, last = self.labels[lo], self.labels[hi]
        lower, upper = np.minimum(first, last), np.maximum(first, last)
        if np.any(hi - lo > 1):
            # Enum declaration orders can differ at the ends of a wire.
            for index, label in enumerate(self.labels):
                inside = (lo < index) & (index < hi)
                np.minimum(lower, label, out=lower, where=inside)
                np.maximum(upper, label, out=upper, where=inside)
        return lower, upper


def wire(src, source, target):
    require(source.kind == target.kind, f"incompatible wire type from {src}")
    if source.kind == "enum":
        require(set(source.labels) <= set(target.labels), f"incompatible enum wire from {src}")
        indexes = [target.labels.index(name) for name in source.labels]
        return Wire(src, None if indexes == list(range(len(indexes))) else np.asarray(indexes))
    require(target.lo <= source.lo <= source.hi <= target.hi, f"incompatible wire range from {src}")
    return Wire(src)


def topo(dependencies):
    order, ready = [], set()
    while len(order) != len(dependencies):
        chosen = next((name for name, needs in dependencies.items()
                       if name not in ready and needs <= ready), None)
        require(chosen is not None, "cyclic same-tick dependencies")
        order.append(chosen)
        ready.add(chosen)
    return order


def named(name):
    require(re.fullmatch(NAME, name) and name not in KEYWORDS, f"invalid identifier: {name}")
    return name


def statement_lines(files, path):
    return [(n, line.strip()) for n, line in enumerate(uncomment(files.text(path)).split("\n"), 1)
            if line.strip()]


def add_new(mapping, name, value):
    require(name not in mapping, f"duplicate name or destination: {name}")
    mapping[name] = value


def destinations(modules, role):
    return {f"{alias}.{name}": typ for alias, module in modules.items()
            for name, typ in getattr(module.model, role).items()}


def step_module(alias, module, signals, wiring, next_state, count):
    model = module.model
    local = {name: wiring[f"{alias}.{name}"].read(signals) for name in model.inputs}
    signals.update((f"{alias}.{name}", value) for name, value in local.items())
    local.update((name, signals[f"{alias}.{name}"]) for name in model.states)
    result = module.step(local, count)
    signals.update((f"{alias}.{name}", result[name]) for name in model.outputs)
    next_state.update((f"{alias}.{name}", result[name]) for name in model.states)


@dataclass
class System:
    modules: dict
    inputs: dict
    outputs: dict
    wires: dict
    order: list
    assertions: dict

    def step(self, signals, next_state, count, active=None):
        for alias in self.order:
            if active is None or alias in active:
                step_module(alias, self.modules[alias], signals, self.wires, next_state, count)

    def output_values(self, signals, names):
        for name in names:
            signals[name] = signals[self.outputs[name]]


USE = re.compile(rf"use\s+({NAME})(?:\s*=\s*(\S+))?(?:\s+net\s+(\S+))?")
ENV = re.compile(rf"env\s+({NAME})(?:\s*=\s*(\S+))?")
WIRE = re.compile(rf"wire\s+({SIGNAL})\s*->\s*({SIGNAL})")
OUTPUT = re.compile(rf"output\s+({NAME})\s*=\s*({NAME}\.{NAME})")


def system(files, path):
    lines = statement_lines(files, path)
    header = re.fullmatch(rf"system\s+({NAME})", lines[0][1]) if lines else None
    require(header, f"{path.name}: expected system header")
    named(header[1])
    modules, inputs, outputs, links, assertions = {}, {}, {}, {}, {}
    names, anonymous = set(), 0
    for n, line in lines[1:]:
        try:
            command = line.split()[0]
            if match := USE.fullmatch(line):
                alias = named(match[1])
                require(alias not in names, f"duplicate module or input: {alias}")
                names.add(alias)
                modules[alias] = use_module(files, path.parent, alias, match[2], match[3])
            elif command == "input":
                parser = Parser(line)
                parser.expect("input")
                name = parser.name()
                require(name not in names, f"duplicate module or input: {name}")
                names.add(name)
                parser.expect(":")
                inputs[name] = parser.domain()
                parser.end()
            elif match := WIRE.fullmatch(line):
                add_new(links, match[2], match[1])
            elif match := OUTPUT.fullmatch(line):
                add_new(outputs, named(match[1]), match[2])
            elif match := re.fullmatch(rf"assert\s+(?:({NAME})\s*:\s*)?(.+)", line):
                if match[1]:
                    name = named(match[1])
                else:
                    anonymous += 1
                    name = f"assert{anonymous}"
                add_new(assertions, name, match[2])
            else:
                raise Invalid(f"invalid system statement {line!r}")
        except ValueError as exc:
            raise Invalid(f"{path.name}:{n}: {exc}") from exc
    require(modules and outputs, "system requires at least one module and output")
    require(not inputs.keys() & outputs.keys(), "system input and output names overlap")
    destinations_in = destinations(modules, "inputs")
    sources = destinations(modules, "outputs")
    require(links.keys() == destinations_in.keys(),
            f"system wiring mismatch (missing {sorted(destinations_in.keys() - links.keys())}, "
            f"unknown {sorted(links.keys() - destinations_in.keys())})")
    wires = {dst: wire(src, lookup({**inputs, **sources}, src, "wire source"), destinations_in[dst])
             for dst, src in links.items()}
    dependencies = {alias: set() for alias in modules}
    for dst, src in links.items():
        if "." in src:
            dependencies[dst.split(".")[0]].add(src.split(".")[0])
    scope = {**inputs, **{name: lookup(sources, src, "output source") for name, src in outputs.items()}}
    parsed = {}
    for name, expr in assertions.items():
        parsed[name] = condition(expr, scope)
    return System(modules, inputs, outputs, wires, topo(dependencies), parsed)


def condition(source, scope, monitors=None):
    parser = Parser(source, scope, monitors)
    read = parser.condition()
    parser.end()
    return read, parser.references


@dataclass
class Property:
    kind: str
    tests: tuple
    monitors: list
    within: object = None


def property_definition(kind, source, scope):
    monitors = []
    if kind == "always":
        return Property(kind, (condition(source, scope, monitors)[0],), monitors)
    trigger, arrow, rest = source.partition("~>")
    require(arrow, "respond requires ~>")
    trigger_test = condition(trigger, scope, monitors)[0]
    parser = Parser(rest, scope, monitors)
    goal = parser.condition()
    unless = parser.condition() if parser.take("unless") else lambda _: False
    within = parser.natural() if parser.take("within") else None
    parser.end()
    return Property(kind, (trigger_test, goal, unless), monitors, within)


@dataclass
class Harness:
    system: System
    envs: dict
    early: list
    late: list
    wires: dict
    free: dict
    states: dict
    defaults: dict
    properties: dict

    def step(self, state, free_values, count):
        signals = {**dict(zip(self.states, state)), **dict(zip(self.free, free_values))}
        next_state = {}
        for alias in self.early:
            step_module(alias, self.envs[alias], signals, self.wires, next_state, count)
        for name in self.system.inputs:
            if name in self.wires:
                signals[name] = self.wires[name].read(signals)
        self.system.step(signals, next_state, count)
        self.system.output_values(signals, self.system.outputs)
        for alias in self.late:
            step_module(alias, self.envs[alias], signals, self.wires, next_state, count)
        return signals, [next_state[name] for name in self.states]


def harness(files, path):
    lines = statement_lines(files, path)
    header = re.fullmatch(r"check\s+(\S+)", lines[0][1]) if lines else None
    require(header, f"{path.name}: expected check header")
    sys_model = system(files, files.resolve(path.parent, header[1]))
    envs, links, properties = {}, {}, {}
    for n, line in lines[1:]:
        try:
            if match := ENV.fullmatch(line):
                alias = named(match[1])
                require(alias not in sys_model.modules and alias not in envs, f"duplicate env {alias}")
                envs[alias] = use_module(files, path.parent, alias, match[2], env=True)
            elif match := WIRE.fullmatch(line):
                add_new(links, match[2], match[1])
            elif match := re.fullmatch(rf"(always|respond)\s+({NAME})\s*:\s*(.+)", line):
                add_new(properties, named(match[2]), (match[1], match[3]))
            else:
                raise Invalid(f"invalid harness statement {line!r}")
        except ValueError as exc:
            raise Invalid(f"{path.name}:{n}: {exc}") from exc
    env_inputs = destinations(envs, "inputs")
    env_outputs = destinations(envs, "outputs")
    env_states = destinations(envs, "states")
    sys_outputs = {name: destinations(sys_model.modules, "outputs")[src]
                   for name, src in sys_model.outputs.items()}
    controller_signals = dict(sys_outputs)
    for role in ("inputs", "outputs", "states"):
        controller_signals.update(destinations(sys_model.modules, role))
    scope = {**controller_signals, **sys_model.inputs, **env_inputs, **env_outputs, **env_states}
    inputs = {**sys_model.inputs, **env_inputs}
    for dst, src in links.items():
        target = lookup(inputs, dst, "harness wire destination")
        wire(src, lookup(scope, src, "harness wire source"), target)
        if dst in sys_model.inputs:
            require(src in env_outputs or src in env_states,
                    f"system input {dst} must be driven by an env output or state")
    wires, output_deps, late = {}, {name: set() for name in envs}, set()
    for dst, target in inputs.items():
        src, seen = dst, set()
        while src in links:
            require(src not in seen, f"cyclic input alias at {src}")
            seen.add(src)
            src = links[src]
        wires[dst] = wire(src, scope[src], target)
        if dst in env_inputs:
            alias = dst.split(".")[0]
            if src in env_outputs:
                output_deps[alias].add(src.split(".")[0])
            elif src in controller_signals:
                late.add(alias)
    while True:
        expanded = late | {alias for alias, deps in output_deps.items() if deps & late}
        if expanded == late:
            break
        late = expanded
    early_order = topo({alias: deps for alias, deps in output_deps.items() if alias not in late})
    late_order = topo({alias: deps & late for alias, deps in output_deps.items() if alias in late})
    for dst in sys_model.inputs.keys() & links.keys():
        src = links[dst]
        require(src not in env_outputs or src.split(".")[0] not in late,
                f"late env output cannot drive system input {dst}")
    free = {name: typ for name, typ in sys_model.inputs.items() if name not in links}
    for alias in early_order + late_order:
        free.update((f"{alias}.{name}", typ) for name, typ in envs[alias].model.inputs.items()
                    if f"{alias}.{name}" not in links)
    modules = {alias: sys_model.modules[alias] for alias in sys_model.order}
    modules.update((alias, envs[alias]) for alias in early_order + late_order)
    defaults = {f"{alias}.{name}": module.model.defaults[name] for alias, module in modules.items()
                for name in module.model.states}
    parsed = {name: property_definition(kind, text, scope) for name, (kind, text) in properties.items()}
    used_wires = {name: binding for name, binding in wires.items() if name in links or name in env_inputs}
    return Harness(sys_model, envs, early_order, late_order, used_wires, free,
                   destinations(modules, "states"), defaults, parsed)



def case_count(domains):
    return math.prod(domain.size for domain in domains)


def bounded_count(domains, limit):
    total = case_count(domains)
    if total > limit:
        raise Unchecked(f"{total:,} cases exceed limit {limit:,}")
    return total


def combinations(domains):
    """Cartesian product without caching the values of any domain."""
    current = [domain.lo for domain in domains]
    while True:
        yield tuple(current)
        for i in reversed(range(len(domains))):
            if current[i] < domains[i].hi:
                current[i] += 1
                break
            current[i] = domains[i].lo
        else:
            return


def batches(dimensions, total):
    domains = list(dimensions.values())
    if total <= I64_MAX:
        for start in range(0, total, BATCH):
            indexes = np.arange(start, min(start + BATCH, total), dtype=np.int64)
            values = {}
            for name, domain in reversed(list(dimensions.items())):
                if domain.dtype is object:
                    values[name] = indexes.astype(object) % domain.size + domain.lo
                else:
                    values[name] = indexes % domain.size + domain.lo
                indexes //= domain.size
            yield values, min(BATCH, total - start)
    else:
        rows = combinations(domains)
        while chunk := list(itertools.islice(rows, BATCH)):
            yield {name: np.array([row[i] for row in chunk], dtype=typ.dtype)
                   for i, (name, typ) in enumerate(dimensions.items())}, len(chunk)


def box_tokens(data):
    # Retain a partial token across reads. Line breaks carry no tree structure.
    partial = b""
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        while True:
            chunk = stream.read(1 << 20)
            tokens = (partial + chunk).split()
            partial = tokens.pop() if chunk and not chunk[-1:].isspace() else b""
            for token in tokens:
                if not (token.isdigit() or token.startswith(b"-") and token[1:].isdigit()):
                    raise Invalid(f"invalid box tree integer {token[:32]!r}")
                yield int(token)
            if not chunk:
                return


def box_batches(data, domains):
    tokens = box_tokens(data)
    dtype = object if any(domain.dtype is object for domain in domains) else np.int64
    pending = [(tuple(d.lo for d in domains), tuple(d.hi for d in domains))]
    lows, highs = [], []
    while pending:
        lo, hi = pending.pop()
        axis = next(tokens, None)
        if axis == -1:
            lows.append(lo)
            highs.append(hi)
            if len(lows) == BATCH:
                yield np.asarray(lows, dtype=dtype), np.asarray(highs, dtype=dtype)
                lows, highs = [], []
            continue
        if axis is None:
            raise Invalid("box tree ended with a missing subtree")
        if not 0 <= axis < len(domains):
            raise Invalid(f"invalid box split dimension {axis}")
        split = next(tokens, None)
        if split is None:
            raise Invalid("box split is missing its split value")
        if not lo[axis] <= split < hi[axis]:
            raise Invalid(f"invalid box split {axis} at {split} for [{lo[axis]}, {hi[axis]}]")
        pending.append((lo[:axis] + (split + 1,) + lo[axis + 1:], hi))
        pending.append((lo, hi[:axis] + (split,) + hi[axis + 1:]))
    require(next(tokens, None) is None, "extra integers after the box tree")
    if lows:
        yield np.asarray(lows, dtype=dtype), np.asarray(highs, dtype=dtype)


def box_layers(net):
    # The loader's absolute-sum bounds cover interval and affine arithmetic.
    # Every coefficient starts at zero or at one on a wide axis, whose
    # declared magnitude is at least one, and coefficients have no bias.
    dtype = object if any(w.dtype == object for w, _, _ in net.layers) else np.int64
    layers = []
    for weights, biases, relu in net.layers:
        weights = weights.astype(dtype, copy=False)
        layers.append((weights.T, np.maximum(weights, 0).T, np.minimum(weights, 0).T,
                       biases.astype(dtype, copy=False), relu))
    return dtype, layers


def box_network(lows, highs, wide, inputs, dtype, layers):
    count, dimensions = lows.shape
    first, last, scalar_units = [], [], []
    for i, (name, domain) in enumerate(inputs.items()):
        if domain.kind == "enum":
            require(not np.any(wide[:, i]), f"box does not fix enum {name}")
            for value in range(len(domain.labels)):
                encoded = lows[:, i] == value
                first.append(encoded)
                last.append(encoded)
        else:
            scalar_units.append((i, len(first)))
            first.append(lows[:, i])
            last.append(highs[:, i])
    lo = np.asarray(first, dtype=dtype).reshape(-1, count).T
    hi = np.asarray(last, dtype=dtype).reshape(-1, count).T
    # Row zero is the value at the low corner. Other rows are coefficients,
    # initialized to zero for coordinates fixed on this box.
    affine = np.zeros((count, 1 + dimensions, lo.shape[1]), dtype=dtype)
    affine[:, 0] = lo
    for axis, unit in scalar_units:
        affine[:, 1 + axis, unit] = wide[:, axis].astype(np.int64)
    for index, (weights, pos, neg, bias, relu) in enumerate(layers):
        low = lo @ pos + hi @ neg + bias
        high = hi @ pos + lo @ neg + bias
        if relu:
            require(not np.any((low < 0) & (high > 0)),
                    f"box crosses a ReLU in layer {index + 1}")
            lo, hi = np.maximum(low, 0), np.maximum(high, 0)
        affine = affine @ weights
        affine[:, 0] += bias
        if relu:
            affine *= (low >= 0)[:, None, :]
    return affine


def box_arithmetic(raw, inputs):
    """Compile the written expression, its linear coefficients and fixedness requirements."""
    op, *args = raw
    if op == "num":
        return number(args[0]), {}, set()
    if op == "var":
        return variable(args[0], inputs[args[0]]), {args[0]: 1}, set()
    if op == "*":
        coef, names = product(raw, inputs)
        if not names:
            return number(coef), {}, set()
        expr = integer_expression(0, {("product", tuple(names)): coef}, inputs)
        return (expr, {names[0]: coef}, set()) if len(names) == 1 else (expr, {}, set(names))
    left, coefficients, fixed = box_arithmetic(args[0], inputs)
    if op == "/":
        return arithmetic(operator.floordiv, left, number(args[1])), {}, fixed | coefficients.keys()
    if op == "pos":
        return left, coefficients, fixed
    if op == "neg":
        return arithmetic(operator.mul, number(-1), left), {n: -c for n, c in coefficients.items()}, fixed
    right, other, fixed_right = box_arithmetic(args[1], inputs)
    sign = 1 if op == "+" else -1
    for name, coef in other.items():
        coefficients[name] = coefficients.get(name, 0) + sign * coef
    return arithmetic(operator.add if sign == 1 else operator.sub, left, right), coefficients, fixed | fixed_right


def box_outputs(model, inputs, assignments):
    for name, domain in itertools.chain(model.outputs.items(), model.states.items()):
        assigned = assignments.get(name)
        expr, coefficients, fixed = None, {}, ()
        if assigned is not None:
            read = assigned.read
            if assigned.raw is not None:
                expr, coefficients, fixed = box_arithmetic(assigned.raw, inputs)
        elif name in model.states:
            read = operator.itemgetter(name)
            if domain.kind != "enum":
                coefficients = {name: 1}
        else:
            read = number(model.defaults[name]).read
        ordered = [coefficients.get(var, 0) for var in inputs]
        dtype = np.int64 if all(fits(c, c) for c in ordered) else object
        yield name, domain, read, expr, np.asarray(ordered, dtype=dtype), fixed


def check_box_outputs(outputs, lows, highs, wide, affine, inputs):
    count = len(lows)
    low = {name: lows[:, i] for i, name in enumerate(inputs)}
    env = {name: (low[name], highs[:, i]) for i, name in enumerate(inputs)}
    unit = 0
    for name, domain, read, expr, coefficients, fixed in outputs:
        width = len(domain.labels) or 1
        actual = affine[:, :, unit:unit + width]
        unit += width
        value = column(domain, read(low), count)
        if domain.kind == "enum":
            value = value[:, None] == np.arange(width)
        else:
            value = value[:, None]
        require(not np.any(actual[:, 0] != value), f"box network differs at the low corner for {name}")

        unsaturated = True
        if expr is not None:
            a, b = expr.interval(env)
            # Convert comparisons too: NumPy can promote an out-of-range
            # Python integer against an int64 array to floating point.
            if not fits(min(expr.lo, domain.lo), max(expr.hi, domain.hi)):
                a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
            unsaturated = (b > domain.lo) & (a < domain.hi)
            require(not np.any(unsaturated & ((a < domain.lo) | (b > domain.hi))),
                    f"box assignment saturates on only part of the interval for {name}")
            for var in fixed:
                require(not np.any(unsaturated & (env[var][0] != env[var][1])),
                        f"box assignment for {name} has an unfixed nonlinear variable {var}")
        mask = wide & np.asarray(unsaturated)[..., None]
        expected = np.where(mask, coefficients, 0)
        require(not np.any(actual[:, 1:] != expected[:, :, None]),
                f"box network differs in affine coefficients for {name}")


def check_boxes(data, model, net):
    inputs = {**model.inputs, **model.states}
    dtype, layers = box_layers(net)
    conditions = [condition for condition, _ in model.rules]
    rule_outputs = [list(box_outputs(model, inputs, assignments)) for _, assignments in model.rules]
    rule_outputs.append(list(box_outputs(model, inputs, {})))
    for lows, highs in box_batches(data, tuple(inputs.values())):
        wide = lows != highs
        affine = box_network(lows, highs, wide, inputs, dtype, layers)
        env = {name: (lows[:, i], highs[:, i]) for i, name in enumerate(inputs)}
        choice = np.full(len(lows), len(conditions), dtype=np.intp)
        for i, condition in enumerate(conditions):
            remaining = choice == len(conditions)
            if not np.any(remaining):
                break
            truth = condition.truth(env)
            require(not np.any(remaining & (truth == 0)), f"box rule {i + 1} has an unknown condition")
            choice[remaining & (truth == 1)] = i
        for i, outputs in enumerate(rule_outputs):
            selected = choice == i
            if np.any(selected):
                check_box_outputs(outputs, lows[selected], highs[selected], wide[selected], affine[selected], inputs)


def check_module(claim, sys_model, files, limit):
    module = lookup(sys_model.modules, claim.get("module"), "module")
    name = claim["module"]
    require(module.model.rules, f"{name} is an open module without rules to compare")
    evidence = claim.get("evidence")
    require(evidence in ("exhaustive", "boxes", "solver"), "unknown module evidence")
    if "net" in claim:
        path = files.cert_path(claim["net"])
        if module.net_path is not None:
            require(path == module.net_path, "module claim names a different network than the system")
            net = module.net
        else:
            net = network(files, path, module.model)
    else:
        net = module.net
    require(net is not None, "module claim has no network")
    if evidence == "solver":
        raise Unchecked("solver evidence")
    model = module.model
    if evidence == "boxes":
        check_boxes(files.bytes(files.cert_path(claim.get("boxes"))), model, net)
        return
    inputs = {**model.inputs, **model.states}
    outputs = {**model.outputs, **model.states}
    for env, count in batches(inputs, bounded_count(inputs.values(), limit)):
        got = net.step(env, inputs, count)
        expected = encode(model.step(env, count), outputs, count)
        if np.any(got != expected):
            row, unit = np.argwhere(got != expected)[0]
            example = {key: int(values[row]) for key, values in env.items()}
            label = (codec_labels(model.outputs) + codec_labels(model.states, "'"))[unit]
            raise Invalid(f"network differs on {example}, {label}: got {got[row, unit]}, "
                          f"expected {expected[row, unit]}")


def assert_box_dimensions(sys_model, opened, refs):
    dimensions = {}
    free_sources = {**sys_model.inputs, **destinations(sys_model.modules, "outputs")}

    def add_source(source):
        if source.split(".")[0] not in opened:
            dimensions.setdefault(source, free_sources[source])

    for alias in opened:
        model = sys_model.modules[alias].model
        for name in model.inputs:
            add_source(sys_model.wires[f"{alias}.{name}"].source)
        dimensions.update((f"{alias}.{name}", domain) for name, domain in model.states.items())
    for name in sorted(refs):
        add_source(sys_model.outputs.get(name, name))
    return dimensions


def check_assert_boxes(data, sys_model, opened, test, refs, visible_outputs):
    dimensions = assert_box_dimensions(sys_model, opened, refs)
    leaf_number = 1
    for lows, highs in box_batches(data, tuple(dimensions.values())):
        count = len(lows)
        signals = {name: (lows[:, i], highs[:, i]) for i, name in enumerate(dimensions)}
        for alias in opened:
            model = sys_model.modules[alias].model
            env = {name: sys_model.wires[f"{alias}.{name}"].interval(signals) for name in model.inputs}
            env.update((name, signals[f"{alias}.{name}"]) for name in model.states)
            signals.update((f"{alias}.{name}", interval)
                           for name, interval in model.output_intervals(env, count).items())
        sys_model.output_values(signals, visible_outputs)
        truth = np.broadcast_to(test.truth(signals), (count,))
        failing = np.flatnonzero(truth != 1)
        if len(failing):
            row = failing[0]
            status = "false" if truth[row] == -1 else "unknown"
            raise Invalid(f"assert condition is {status} on box leaf {leaf_number + row}")
        leaf_number += count


def check_assert(claim, sys_model, files, limit):
    test, refs = lookup(sys_model.assertions, claim.get("name"), "assert")
    opened = claim.get("opened")
    require(isinstance(opened, list) and all(isinstance(name, str) and name in sys_model.modules
                                             for name in opened), "invalid opened module list")
    require(len(opened) == len(set(opened)), "duplicate opened module")
    method = claim.get("method")
    require(method in ("exhaustive", "symbolic", "boxes"), "unknown assert method")
    visible_outputs = [name for name in sys_model.outputs if name in refs]
    if method == "boxes":
        for alias in opened:
            require(sys_model.modules[alias].model.rules, f"assert boxes includes open module {alias}")
        order = [alias for alias in sys_model.order if alias in opened]
        data = files.bytes(files.cert_path(claim.get("boxes")))
        check_assert_boxes(data, sys_model, order, test, refs, visible_outputs)
        return
    active, dimensions = set(), {}
    outputs = destinations(sys_model.modules, "outputs")
    needed = [sys_model.outputs.get(name, name) for name in sorted(refs)]
    while needed:
        source = needed.pop()
        if source in sys_model.inputs:
            dimensions[source] = sys_model.inputs[source]
            continue
        alias = source.split(".")[0]
        if alias not in opened:
            dimensions[source] = outputs[source]
        elif alias not in active:
            active.add(alias)
            model = sys_model.modules[alias].model
            needed.extend(sys_model.wires[f"{alias}.{name}"].source for name in model.inputs)
            dimensions.update((f"{alias}.{name}", domain) for name, domain in model.states.items())
    for signals, count in batches(dimensions, bounded_count(dimensions.values(), limit)):
        sys_model.step(signals, {}, count, active)
        sys_model.output_values(signals, visible_outputs)
        truth = np.broadcast_to(test(signals), (count,))
        if not np.all(truth):
            row = np.flatnonzero(~truth.astype(bool))[0]
            example = {key: int(signals[key][row]) for key in dimensions}
            raise Invalid(f"assert is false in abstraction at {example}")


@dataclass
class Transition:
    loop: Harness
    prop: Property

    @property
    def response(self):
        return self.prop.kind == "respond"

    def layout(self):
        domains = dict(self.loop.states)
        for i, monitor in enumerate(self.prop.monitors, 1):
            domains[f"mon{i}"] = ints(0, monitor.limit)
        if self.response:
            domains.update(pend=BOOL, cnt=BOOL)
        return domains

    def initial(self):
        values = list(self.loop.defaults.values()) + [m.initial for m in self.prop.monitors]
        return values + ([0, 0] if self.response else [])

    def step(self, cols, free, count):
        state_width = len(self.loop.states)
        env, nxt = self.loop.step(cols[:state_width], free, count)
        for i, monitor in enumerate(self.prop.monitors, state_width):
            nxt.append(monitor.step(env, cols[i], count))
        if not self.response:
            return nxt, self.prop.tests[0](env)
        trigger, goal, unless = (test(env) for test in self.prop.tests)
        pending = np.logical_and(np.logical_or(cols[-2], trigger), np.logical_not(goal))
        counted = np.logical_and(pending, np.logical_not(unless))
        return nxt + [column(BOOL, pending, count), column(BOOL, counted, count)], counted

    def replay(self, trace, start=None):
        require(isinstance(trace, list), "trace or witness must be a list of ticks")
        domains = list(self.layout().values())
        cols = [column(typ, val, 1) for typ, val in zip(domains, self.initial() if start is None else start)]
        streak, longest, last = 0, 0, None
        for i, tick in enumerate(trace, 1):
            require(isinstance(tick, list) and len(tick) == len(self.loop.free)
                    and all(typ.contains(val) for typ, val in zip(self.loop.free.values(), tick)),
                    f"trace tick {i} has wrong arity or out-of-domain value")
            free = [column(typ, val, 1) for typ, val in zip(self.loop.free.values(), tick)]
            cols, truth = self.step(cols, free, 1)
            last = bool(truth)
            streak = streak + 1 if last else 0
            longest = max(longest, streak)
        return tuple(int(col[0]) for col in cols), last, longest


CSV_INT = re.compile(r"[+-]?[0-9]+")


def csv_integer(field):
    require(CSV_INT.fullmatch(field), f"invalid node integer {field!r}")
    return int(field)


class Nodes:
    def __init__(self, data, layout, response):
        self.domains = list(layout.values())
        names = list(layout) + (["rank"] if response else [])
        rows, ranks = [], []
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as raw, io.TextIOWrapper(raw, encoding="utf-8",
                                                                            newline="") as stream:
            reader = csv.reader(stream, strict=True)
            require(next(reader, None) == names, "node header does not match the required columns")
            for row in reader:
                require(len(row) == len(names), f"node row {reader.line_num} has wrong width")
                values = tuple(map(csv_integer, row))
                rows.append(values[:-1] if response else values)
                if response:
                    ranks.append(values[-1])
        require(rows, "node file is empty")
        self.count = len(rows)
        native = all(typ.dtype is np.int64 for typ in self.domains)
        try:
            self.columns = (list(np.array(rows, dtype=np.int64, order="F").T) if native else
                            [np.array(values, dtype=typ.dtype) for typ, values in zip(self.domains, zip(*rows))])
        except OverflowError as exc:
            raise Invalid("node value outside declared domain") from exc
        for name, typ, values in zip(layout, self.domains, self.columns):
            require(np.min(values) >= typ.lo and np.max(values) <= typ.hi,
                    f"node values outside domain of {name}")
        self.ranks = np.asarray(ranks, dtype=np.int64 if not ranks or fits(min(ranks), max(ranks)) else object)
        self.packed = native and case_count(self.domains) <= I64_MAX + 1
        if self.packed:
            keys = self.pack(self.columns, self.count)
            self.order = np.argsort(keys)
            self.keys = keys[self.order]
            require(not np.any(self.keys[1:] == self.keys[:-1]), "duplicate node")
        else:
            self.index = {row: i for i, row in enumerate(rows)}
            require(len(self.index) == len(rows), "duplicate node")

    def pack(self, cols, count):
        keys = np.zeros(count, dtype=np.int64)
        for typ, values in zip(self.domains, cols):
            if typ.size == 1:
                continue
            if typ.size <= I64_MAX:
                keys *= typ.size
            # A radix of 2**63 can only have zero preceding digits.
            keys += values - typ.lo
        return keys

    def find(self, cols, count):
        if not self.packed:
            tuples = zip(*cols) if len(cols) else itertools.repeat((), count)
            return np.fromiter((self.index.get(tuple(row), -1) for row in tuples),
                               dtype=np.intp, count=count)
        keys = self.pack(cols, count)
        loc = np.searchsorted(self.keys, keys)
        np.minimum(loc, self.count - 1, out=loc)
        return np.where(self.keys[loc] == keys, self.order[loc], -1)


def check_invariant(claim, trans, files):
    worst = None
    if trans.response:
        worst = claim.get("worst")
        require(integer(worst) and worst >= 0, "worst must be a nonnegative integer")
        bound = trans.prop.within
        require(bound is None or worst <= bound, f"worst {worst} exceeds within {bound}")
        _, _, wait = trans.replay(claim.get("witness"))
        require(wait == worst, f"witness reaches {wait} counted ticks, expected worst {worst}")
    layout = trans.layout()
    nodes = Nodes(files.bytes(files.cert_path(claim.get("nodes"))), layout, trans.response)
    initial = [column(typ, val, 1) for typ, val in zip(layout.values(), trans.initial())]
    first = nodes.find(initial, 1)[0]
    require(first >= 0, "initial node is missing")
    if trans.response:
        require(nodes.ranks[first] == 0, "initial node rank must be 0")
        ranks = nodes.ranks[nodes.columns[-1] == 1]
        require(not ranks.size or (int(ranks.min()) >= 1 and int(ranks.max()) <= worst),
                f"counted node rank outside 1..{worst}")
    free_domains = list(trans.loop.free.values())
    for start in range(0, nodes.count, BATCH):
        end = min(start + BATCH, nodes.count)
        count = end - start
        cols = [col[start:end] for col in nodes.columns]
        for values in combinations(free_domains):
            free = [column(typ, val, count) for typ, val in zip(free_domains, values)]
            nxt, truth = trans.step(cols, free, count)
            if not trans.response and not np.all(truth):
                raise Invalid(f"always condition is false in the node set with free values {values}")
            successors = nodes.find(nxt, count)
            if np.any(successors < 0):
                row = np.flatnonzero(successors < 0)[0]
                missing = tuple(int(col[row]) for col in nxt)
                raise Invalid(f"successor missing from node set: {missing}, free values {values}")
            if trans.response:
                counted_edge = (cols[-1] == 1) & (nxt[-1] == 1)
                if np.any(counted_edge & (nodes.ranks[start:end] <= nodes.ranks[successors])):
                    raise Invalid(f"rank fails to decrease on counted edge with free values {values}")


def check_failure(claim, trans):
    state, last, longest = trans.replay(claim.get("trace"))
    if not trans.response:
        require(last is False, "always trace does not end at a false tick")
    elif "cycle" in claim:
        cycle = claim["cycle"]
        require(isinstance(cycle, list) and cycle, "cycle must be a nonempty list of ticks")
        end, _, wait = trans.replay(cycle, state)
        require(wait == len(cycle), "lasso cycle contains an uncounted tick")
        require(end[:-1] == state[:-1], "lasso cycle does not return to its starting state, monitors and pend")
    else:
        bound = trans.prop.within
        require(bound is not None and longest > bound, "trace does not violate a response bound")


def check_claim(claim, sys_model, loop, files, limit):
    require(isinstance(claim, dict), "claim must be an object")
    kind = claim.get("kind")
    if kind == "module":
        check_module(claim, sys_model, files, limit)
    elif kind == "assert":
        check_assert(claim, sys_model, files, limit)
    elif kind in ("always", "respond"):
        require(loop is not None, "temporal claim requires a .gnv root")
        prop = lookup(loop.properties, claim.get("name"), "property")
        require(prop.kind == kind, "claim kind differs from property kind")
        require(type(claim.get("holds")) is bool, "holds must be a JSON boolean")
        trans = Transition(loop, prop)
        if claim["holds"]:
            check_invariant(claim, trans, files)
        else:
            check_failure(claim, trans)
    else:
        raise Invalid(f"unknown claim kind {kind!r}")


def report(index, claim, status, reason=""):
    kind = claim.get("kind") if isinstance(claim, dict) else None
    name = claim.get("module" if kind == "module" else "name") if isinstance(claim, dict) else None
    subject = " ".join(str(value) for value in (kind, name) if isinstance(value, str))
    line = f"{index}. {subject} {status}" if subject else f"{index}. {status}"
    print(line.replace("\r", r"\r").replace("\n", r"\n")
          + (f" ({' '.join(str(reason).splitlines())})" if reason else ""), flush=True)


def run(path, limit):
    claims = []
    rejected = False
    try:
        cert = read_json(path.read_bytes())
        require(isinstance(cert.get("claims"), list), "claims must be a list")
        claims = cert["claims"]
        require(cert.get("format") == "ganglion-cert/2", "wrong certificate format")
        require(cert.get("spec") == "1.0-draft", "wrong specification version")
        files = Files(path.parent, cert.get("files"))
        root = files.cert_path(cert.get("root"))
        suffix = root.suffix.lower()
        require(suffix in (".gns", ".gnv"), "root must be .gns or .gnv")
        loop = harness(files, root) if suffix == ".gnv" else None
        sys_model = loop.system if loop else system(files, root)
    except (ValueError, OSError, RecursionError) as exc:
        rejected = True
        if claims:
            for i, claim in enumerate(claims, 1):
                report(i, claim, "REJECTED", exc)
        else:
            report("Preflight", None, "REJECTED", exc)
    else:
        for i, claim in enumerate(claims, 1):
            try:
                check_claim(claim, sys_model, loop, files, limit)
            except Unchecked as exc:
                report(i, claim, "NOT CHECKED", exc)
            except (ValueError, OSError, EOFError, csv.Error, zlib.error, RecursionError) as exc:
                rejected = True
                report(i, claim, "REJECTED", exc)
            else:
                report(i, claim, "CHECKED")
    print("CERTIFICATE REJECTED" if rejected else "CERTIFICATE ACCEPTED")
    return int(rejected)


def main():
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path)
    parser.add_argument("--limit", type=int, default=10_000_000)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    return run(args.certificate.resolve(), args.limit)


if __name__ == "__main__":
    sys.exit(main())

