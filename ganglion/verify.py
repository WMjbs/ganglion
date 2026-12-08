"""Check a network against the reference interpreter on every input/state combination."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

import numpy as np

from .ast import Program, domain, domain_size
from .codec import DecodeError, decode, encode, input_labels, output_labels
from .interp import step
from .network import Network

DEFAULT_LIMIT = 1_000_000
DEFAULT_SAMPLES = 100_000


@dataclass
class Counterexample:
    inputs: dict
    state: dict
    expected: tuple  # (outputs, next_state)
    got: object  # (outputs, next_state) or an error message


@dataclass
class Report:
    space: int  # number of possible (input, state) combinations
    checked: int
    exhaustive: bool
    failures: int = 0
    examples: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failures == 0

    def summary(self) -> str:
        if self.ok and self.exhaustive:
            return f"VERIFIED: matches the rules on all {self.space} cases"
        if self.ok:
            return f"TESTED ONLY: {self.checked} random cases of {self.space} passed (not a proof)"
        return f"FAILED: {self.failures} of {self.checked} cases differ"


def _cases(prog: Program, limit: int, samples: int, seed: int):
    vars_ = prog.inputs + prog.states
    space = 1
    for v in vars_:
        space *= domain_size(v.type)
    if space <= limit:
        return space, True, itertools.product(*(domain(v.type) for v in vars_))
    rng = random.Random(seed)

    def pick(t):
        d = domain(t) if domain_size(t) <= 10_000 else None
        return rng.choice(d) if d else rng.randint(t.lo, t.hi)

    return space, False, (tuple(pick(v.type) for v in vars_) for _ in range(samples))


def verify(prog: Program, net: Network, limit: int = DEFAULT_LIMIT, samples: int = DEFAULT_SAMPLES,
           seed: int = 0, max_examples: int = 10) -> Report:
    if net.input_labels != input_labels(prog) or net.output_labels != output_labels(prog):
        raise ValueError("network inputs/outputs do not match the program's layout")

    space, exhaustive, cases = _cases(prog, limit, samples, seed)
    n_in = len(prog.inputs)
    rows, envs = [], []
    for case in cases:
        inputs = {v.name: x for v, x in zip(prog.inputs, case[:n_in])}
        state = {v.name: x for v, x in zip(prog.states, case[n_in:])}
        envs.append((inputs, state))
        rows.append(encode(prog, inputs, state))

    report = Report(space, len(rows), exhaustive)
    if not rows:
        return report
    Y = net.forward(np.array(rows, dtype=np.int64))
    for (inputs, state), y in zip(envs, Y):
        expected = step(prog, inputs, state)
        try:
            got = decode(prog, y)
        except DecodeError as e:
            got = f"invalid output: {e}"
        if got != expected:
            report.failures += 1
            if len(report.examples) < max_examples:
                report.examples.append(Counterexample(inputs, state, expected, got))
    return report
