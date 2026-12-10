"""Vectorized rules: one step of a .gn program over many cases at once (numpy arrays instead of scalars).

The same semantics as interp.py, column by column: the first true rule fires; outputs it does not set take their
default; states it does not set keep their value; arithmetic saturates at the target's range; `/` is floor division.
Values: bool -> bool array, int -> int64 array, enum -> numpy str array.  tests/test_vexec.py checks it against
interp.step on every case of the example programs."""
from __future__ import annotations

import numpy as np

from .ast import And, BoolT, Cmp, EnumT, IntT, LinCmp, LinExpr, Not, Or, Ref, lin_value
from .interp import _CMP


def vec_cond(e, env: dict, n: int) -> np.ndarray:
    if isinstance(e, Ref):
        return np.asarray(env[e.name], dtype=bool)
    if isinstance(e, Cmp):
        return np.asarray(_CMP[e.op](env[e.name], e.value), dtype=bool)
    if isinstance(e, LinCmp):
        return np.asarray(_CMP[e.op](lin_value(e.terms, 0, env), e.const), dtype=bool)
    if isinstance(e, Not):
        return ~vec_cond(e.expr, env, n)
    if isinstance(e, And):
        out = np.ones(n, dtype=bool)
        for x in e.items:
            out &= vec_cond(x, env, n)
        return out
    if isinstance(e, Or):
        out = np.zeros(n, dtype=bool)
        for x in e.items:
            out |= vec_cond(x, env, n)
        return out
    raise AssertionError(e)


def column(t, values, n: int) -> np.ndarray:
    """A constant or a column, as the array kind used for type t."""
    if isinstance(t, BoolT):
        return np.broadcast_to(np.asarray(values, dtype=bool), (n,))
    if isinstance(t, IntT):
        return np.broadcast_to(np.asarray(values, dtype=np.int64), (n,))
    return np.broadcast_to(np.asarray(values, dtype=str), (n,))


def vec_step(prog, inputs: dict, state: dict, n: int):
    """inputs/state: name -> column of length n.  Returns (outputs, next_state) as columns."""
    env = {**inputs, **state}
    outs = {v.name: column(v.type, v.default, n) for v in prog.outputs}
    nxt = {v.name: column(v.type, state[v.name], n) for v in prog.states}
    target = {v.name: v for v in list(prog.outputs) + list(prog.states)}
    left = np.ones(n, dtype=bool)
    for r in prog.rules:
        fire = left.copy() if r.cond is None else left & vec_cond(r.cond, env, n)
        if not fire.any():
            if r.cond is None:
                break
            continue
        for name, x in r.assigns.items():
            v = target[name]
            if isinstance(x, LinExpr):
                x = np.clip(lin_value(x.terms, x.const, env), v.type.lo, v.type.hi)
            dest = outs if name in outs else nxt
            dest[name] = np.where(fire, x, dest[name])
        left &= ~fire
        if r.cond is None or not left.any():
            break
    return outs, nxt


def vec_net_step(prog, net, inputs: dict, state: dict, n: int):
    """An open module (or any module) through its network, batched; the network's output encodes the values."""
    cols = []
    for v, src in [(v, inputs) for v in prog.inputs] + [(v, state) for v in prog.states]:
        x = src[v.name]
        if isinstance(v.type, EnumT):
            cols += [(np.asarray(x) == val).astype(np.int64) for val in v.type.values]
        else:
            cols.append(np.asarray(x).astype(np.int64))
    y = net.forward(np.stack(cols, axis=1) if cols else np.zeros((n, 0), dtype=np.int64))
    outs, nxt, i = {}, {}, 0
    for v, dest in [(v, outs) for v in prog.outputs] + [(v, nxt) for v in prog.states]:
        if isinstance(v.type, EnumT):
            k = len(v.type.values)
            dest[v.name] = np.array(v.type.values)[np.argmax(y[:, i:i + k], axis=1)]
            i += k
        else:
            dest[v.name] = y[:, i] != 0 if isinstance(v.type, BoolT) else y[:, i]
            i += 1
    return outs, nxt
