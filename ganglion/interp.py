"""Reference interpreter: the ground truth every network is checked against."""
from __future__ import annotations

from .ast import And, Cmp, Not, Or, Program, Ref

_CMP = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


def eval_cond(e, env: dict) -> bool:
    if isinstance(e, Ref):
        return env[e.name]
    if isinstance(e, Cmp):
        return _CMP[e.op](env[e.name], e.value)
    if isinstance(e, Not):
        return not eval_cond(e.expr, env)
    if isinstance(e, And):
        return all(eval_cond(x, env) for x in e.items)
    if isinstance(e, Or):
        return any(eval_cond(x, env) for x in e.items)
    raise AssertionError(e)


def initial_state(prog: Program) -> dict:
    return {v.name: v.default for v in prog.states}


def step(prog: Program, inputs: dict, state: dict):
    """Run one step. Returns (outputs, next_state).

    The first rule whose condition holds fires; `else` always holds.
    Outputs not set by the fired rule take their default; states keep their value.
    """
    env = {**inputs, **state}
    assigns = {}
    for r in prog.rules:
        if r.cond is None or eval_cond(r.cond, env):
            assigns = r.assigns
            break
    outputs = {v.name: assigns.get(v.name, v.default) for v in prog.outputs}
    next_state = {v.name: assigns.get(v.name, state[v.name]) for v in prog.states}
    return outputs, next_state
