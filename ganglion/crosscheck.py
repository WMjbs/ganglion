"""A second opinion on "no solution": every INFEASIBLE that a proof rests on is asked again of Z3.

Why: CP-SAT 9.15 answers INFEASIBLE on satisfiable models when big coefficients meet big domains (found on
textile_roll_invoice; smallest case: three variables, two constraints, coefficient 6.7e9 - docs/design.md 5.3).
The verifier's whole claim is "CP-SAT found no input", so that answer needs an independent check.

Z3 works with exact (arbitrary precision) integers and shares no code with CP-SAT.  The CP-SAT model is
translated as it stands - the proto, not our Python that built it - so whatever CP-SAT was asked, Z3 is asked
too.  Only the constraint kinds the verifier uses are translated; anything else means "not confirmed".

confirm_infeasible(model) -> True only when Z3 also says unsat.  sat (CP-SAT was wrong), unknown and
timeouts are all False: the caller then treats the question as not proved.
"""
from __future__ import annotations

import time

STATS = {"asked": 0, "confirmed": 0, "refuted": 0, "unknown": 0, "seconds": 0.0}


class Untranslatable(Exception):
    pass


def to_z3(model):
    """The CP-SAT model's constraints as a list of Z3 formulas (objective ignored: only feasibility)."""
    import z3

    p = model.Proto()
    xs = [z3.Int(f"x{i}") for i in range(len(p.variables))]
    out = []

    def in_domain(e, flat):
        flat = list(flat)
        parts = [z3.And(e >= flat[k], e <= flat[k + 1]) for k in range(0, len(flat), 2)]
        return parts[0] if len(parts) == 1 else z3.Or(parts)

    for x, v in zip(xs, p.variables):
        out.append(in_domain(x, v.domain))

    def lit(l):
        return xs[l] == 1 if l >= 0 else xs[-l - 1] == 0

    for c in p.constraints:
        if c.has_linear():
            lin = c.linear
            e = z3.Sum([int(a) * xs[v] for v, a in zip(lin.vars, lin.coeffs)]) if len(lin.vars) else z3.IntVal(0)
            f = in_domain(e, lin.domain)
        elif c.has_bool_or():
            f = z3.Or([lit(l) for l in c.bool_or.literals])
        elif c.has_bool_and():
            f = z3.And([lit(l) for l in c.bool_and.literals])
        elif c.has_exactly_one():
            f = z3.Sum([z3.If(lit(l), 1, 0) for l in c.exactly_one.literals]) == 1
        elif c.has_at_most_one():
            f = z3.Sum([z3.If(lit(l), 1, 0) for l in c.at_most_one.literals]) <= 1
        elif c.has_lin_max():  # target = max(exprs); AddMinEquality is stored as max of negations
            def expr(le):
                return z3.Sum([int(a) * xs[v] for v, a in zip(le.vars, le.coeffs)] + [z3.IntVal(int(le.offset))])
            t, es = expr(c.lin_max.target), [expr(e) for e in c.lin_max.exprs]
            f = z3.And(z3.And([t >= e for e in es]), z3.Or([t == e for e in es]))
        else:
            raise Untranslatable(str(c)[:80])
        enf = list(c.enforcement_literal)
        out.append(z3.Implies(z3.And([lit(l) for l in enf]), f) if enf else f)
    return out


def confirm_infeasible(model, time_limit: float = 120.0) -> bool:
    """Does Z3 agree that the CP-SAT model has no solution?"""
    import z3

    t = time.time()
    STATS["asked"] += 1
    try:
        fs = to_z3(model)
    except Untranslatable:
        STATS["unknown"] += 1
        return False
    s = z3.SolverFor("QF_LIA")
    s.set("timeout", max(1, int(time_limit * 1000)))
    s.add(fs)
    r = s.check()
    STATS["seconds"] += time.time() - t
    if r == z3.unsat:
        STATS["confirmed"] += 1
        return True
    STATS["refuted" if r == z3.sat else "unknown"] += 1
    return False
