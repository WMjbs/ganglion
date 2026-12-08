"""How program values map to network input/output units.

Input vector  = inputs (declaration order) then current states.
Output vector = outputs (declaration order) then next states.

    bool        -> 1 unit, 0/1
    {a, b, c}   -> one unit per value, one-hot
    int[lo..hi] -> 1 unit holding the integer itself
"""
from __future__ import annotations

from .ast import BoolT, EnumT, IntT, Program, Type, fmt_value


class DecodeError(Exception):
    pass


def _labels(name: str, t: Type) -> list:
    if isinstance(t, EnumT):
        return [f"{name}={v}" for v in t.values]
    return [name]


def input_labels(prog: Program) -> list:
    return [lab for v in prog.inputs + prog.states for lab in _labels(v.name, v.type)]


def input_bounds(prog: Program) -> list:
    """(lo, hi) of every input unit."""
    out = []
    for v in prog.inputs + prog.states:
        if isinstance(v.type, IntT):
            out.append((v.type.lo, v.type.hi))
        else:
            out.extend([(0, 1)] * len(_labels(v.name, v.type)))
    return out


def output_labels(prog: Program) -> list:
    labs = [lab for v in prog.outputs for lab in _labels(v.name, v.type)]
    labs += [lab + "'" for v in prog.states for lab in _labels(v.name, v.type)]
    return labs


def encode_value(t: Type, v) -> list:
    if isinstance(t, BoolT):
        return [int(v)]
    if isinstance(t, IntT):
        return [v]
    return [1 if v == x else 0 for x in t.values]


def encode(prog: Program, inputs: dict, state: dict) -> list:
    vec = []
    for v in prog.inputs:
        vec += encode_value(v.type, inputs[v.name])
    for v in prog.states:
        vec += encode_value(v.type, state[v.name])
    return vec


def encode_outputs(prog: Program, outputs: dict, next_state: dict) -> list:
    """The exact output vector a correct network must produce."""
    vec = []
    for v in prog.outputs:
        vec += encode_value(v.type, outputs[v.name])
    for v in prog.states:
        vec += encode_value(v.type, next_state[v.name])
    return vec


def _decode_value(name: str, t: Type, units: list):
    if isinstance(t, BoolT):
        if units[0] not in (0, 1):
            raise DecodeError(f"{name}: expected 0 or 1, got {units[0]}")
        return bool(units[0])
    if isinstance(t, IntT):
        if not t.lo <= units[0] <= t.hi:
            raise DecodeError(f"{name}: {units[0]} outside {t}")
        return int(units[0])
    if any(u not in (0, 1) for u in units) or sum(units) != 1:
        raise DecodeError(f"{name}: not one-hot {list(units)}")
    return t.values[list(units).index(1)]


def decode(prog: Program, vec) -> tuple:
    vec = [int(x) for x in vec]
    i, outputs, state = 0, {}, {}
    for v, dest in [(v, outputs) for v in prog.outputs] + [(v, state) for v in prog.states]:
        n = len(_labels(v.name, v.type))
        dest[v.name] = _decode_value(v.name, v.type, vec[i:i + n])
        i += n
    return outputs, state


def parse_value(t: Type, text: str):
    """Parse a value typed on the command line."""
    text = text.strip()
    if isinstance(t, BoolT):
        if text in ("true", "1"):
            return True
        if text in ("false", "0"):
            return False
    elif isinstance(t, IntT):
        try:
            v = int(text)
        except ValueError:
            v = None
        if v is not None and t.lo <= v <= t.hi:
            return v
    elif text in t.values:
        return text
    raise ValueError(f"{text!r} is not a value of {t}")


def fmt_assign(d: dict) -> str:
    return ", ".join(f"{k}={fmt_value(v)}" for k, v in d.items())
