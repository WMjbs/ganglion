"""Arithmetic extension: linear conditions, expression assignments, int states."""
import os
import random
import unittest

from ganglion.ast import Cmp, GangError, LinCmp, LinExpr, fmt_lin
from ganglion.compiler import compile_program
from ganglion.interp import initial_state, step
from ganglion.optimize import compile_best, compile_optimized
from ganglion.parser import parse, parse_file
from ganglion.symbolic import symbolic_verify
from ganglion.verify import verify

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")

HEAD = "ganglion t\ninput a : int[-3..5]\ninput b : int[0..4]\ninput g : bool\nstate n : int[0..7]\noutput o : int[-2..9]\n"


def cond_of(text):
    return parse(HEAD + f"rule {text} -> o = 1").rules[0].cond


class TestParse(unittest.TestCase):
    def test_normalization(self):
        cases = {
            "a > b": LinCmp((("a", 1), ("b", -1)), ">=", 1),
            "a < b": LinCmp((("a", -1), ("b", 1)), ">=", 1),
            "2*a + b >= n + 3": LinCmp((("a", 2), ("b", 1), ("n", -1)), ">=", 3),
            "2*a + 2*b >= 5": LinCmp((("a", 1), ("b", 1)), ">=", 3),   # gcd, ceil(5/2)
            "-a == b - 1": LinCmp((("a", 1), ("b", 1)), "==", 1),      # sign-normalized
            "a - b != 2": LinCmp((("a", 1), ("b", -1)), "!=", 2),
            "2*a >= 5": Cmp("a", ">=", 3),                              # one variable -> Cmp
            "-a <= -2": Cmp("a", ">=", 2),
            "3 - a > 0": Cmp("a", "<=", 2),
            "a + a == 4": Cmp("a", "==", 2),
            "a < 3": Cmp("a", "<", 3),                                  # plain form kept as written
            "a + b - b >= 1": Cmp("a", ">=", 1),
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual(cond_of(text), want)

    def test_assignments(self):
        p = parse(HEAD + "rule g -> n = n + 1, o = a - b + 2\nrule a > 0 -> o = 3, n = 2*b\nelse -> o = n")
        self.assertEqual(p.rules[0].assigns, {"n": LinExpr((("n", 1),), 1), "o": LinExpr((("a", 1), ("b", -1)), 2)})
        self.assertEqual(p.rules[1].assigns["o"], 3)
        self.assertEqual(p.rules[2].assigns["o"], LinExpr((("n", 1),), 0))

    def test_errors(self):
        bad = [
            ("rule g + a >= 1 -> o = 1", "int variables only"),
            ("rule a >= 1 -> o = a % 2", "unexpected character"),
            ("rule a - a >= 0 -> o = 1", "always true or always false"),
            ("rule 2*a == 3 -> o = 1", "never be equal"),
            ("rule a > b -> o = g", "int variables only"),
            ("rule a > o -> o = 1", "cannot read output"),
            ("rule a > 1 -> o = o + 1", "cannot read output"),
            ("rule a + b -> o = 1", "expected a comparison"),
            ("rule a > b -> g = a", "cannot assign to input"),
            ("rule a == true -> o = 1", "compare it with a number"),
            ("rule a >= 1 -> o = 12", "not a value"),
        ]
        for tail, msg in bad:
            with self.subTest(tail=tail):
                with self.assertRaises(GangError) as cm:
                    parse(HEAD + tail)
                self.assertIn(msg, str(cm.exception))

    def test_fmt_lin(self):
        self.assertEqual(fmt_lin((("a", 2), ("b", -1)), 3), "2*a - b + 3")
        self.assertEqual(fmt_lin((("a", -1),)), "-a")
        self.assertEqual(fmt_lin((), -4), "-4")


class TestProducts(unittest.TestCase):
    SRC = """
        ganglion area
        input w : int[-3..6]
        input h : int[0..5]
        input k : int[-2..2]
        state acc : int[-10..40] = 0
        output a : int[-20..30]
        output big : bool
        rule w*h >= 2*k + 6 -> a = w*h - k, big = true, acc = acc + 2*w*k
        rule h*h > w -> a = 3*k*h, acc = acc - w
        else -> a = -w*w + 4, acc = 0
    """

    def test_parse_and_step(self):
        p = parse(self.SRC)
        self.assertEqual(p.rules[0].cond, LinCmp(((("k", -2)), (("h", "w"), 1)), ">=", 6))
        self.assertEqual(p.rules[2].assigns["a"], LinExpr(((("w", "w"), -1),), 4))
        out, st = step(p, {"w": 6, "h": 5, "k": 2}, {"acc": 39})
        self.assertEqual((out["a"], out["big"], st["acc"]), (28, True, 40))  # 30-2; 39+24 saturates at 40
        out, st = step(p, {"w": -3, "h": 0, "k": 1}, {"acc": 5})
        self.assertEqual((out["a"], st["acc"]), (0, 8))                       # 0*0 > -3: a = 3*1*0

    def test_exact(self):
        p = parse(self.SRC)
        for net in (compile_program(p), compile_best(p)):
            rep = verify(p, net)
            self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
        self.assertEqual(symbolic_verify(p, compile_program(p)).status, "proved")

    def test_three_factors(self):
        # x*y*z: built as (bits of the narrowest factor) times (the product of the others)
        p = parse(HEAD + "rule a*b*n >= 7 -> o = 2*n*a*b - 1\nelse -> o = a*a*n")
        self.assertEqual(p.rules[0].cond, LinCmp(((("a", "b", "n"), 1),), ">=", 7))
        self.assertEqual(p.rules[1].assigns["o"], LinExpr(((("a", "a", "n"), 1),), 0))
        for net in (compile_program(p), compile_best(p)):
            rep = verify(p, net)
            self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
        self.assertEqual(symbolic_verify(p, compile_program(p)).status, "proved")

    def test_errors(self):
        for tail, msg in [("rule a*(b + n) >= 1 -> o = 1", "only variables can be multiplied"),
                          ("rule a*(b / 2) >= 1 -> o = 1", "only variables can be multiplied"),
                          ("rule a*g >= 1 -> o = 1", "int variables only")]:
            with self.subTest(tail=tail):
                with self.assertRaises(GangError) as cm:
                    parse(HEAD + tail)
                self.assertIn(msg, str(cm.exception))


class TestDivision(unittest.TestCase):
    SRC = """
        ganglion t
        input a : int[-7..20]
        input b : int[0..9]
        input g : bool
        output o : int[-5..30]
        output f : bool
        rule (a + 2) / 3 >= b - 1 && g -> o = 3*a/2 - b, f = true
        rule (a > 3 || !g) && a*b/10 < 4 -> o = (a + 9) / 10 + b/4
        rule (2*a - b) / 5 == 1 -> o = -a / 4
        else -> o = 1
    """

    def test_floor_semantics(self):
        p = parse(self.SRC)
        # rule 1: (-7+2)//3 = -2 >= 3-1? no.  rule 2: (-7 > 3 or not g) false.  rule 3: (-14-3)//5 = -4.  else
        self.assertEqual(step(p, {"a": -7, "b": 3, "g": True}, {}), ({"o": 1, "f": False}, {}))
        # rule 1: (5+2)//3 = 2 >= 1 and g: o = 15//2 - 2 = 5
        self.assertEqual(step(p, {"a": 5, "b": 2, "g": True}, {}), ({"o": 5, "f": True}, {}))
        # rule 3: (2*3-1)//5 = 1: o = -(3//4) = 0;  (-a)/4 would differ, -a/4 means -(a//4)?  check below
        self.assertEqual(step(p, {"a": 3, "b": 1, "g": False}, {})[0]["o"], (3 + 9) // 10 + 1 // 4)

    def test_parenthesized_conditions_still_work(self):
        p = parse(HEAD + "rule (a > 1 || g) && !(b == 2) -> o = 1")
        self.assertEqual(step(p, {"a": 2, "b": 3, "g": False}, {"n": 0})[0]["o"], 1)

    def test_exact(self):
        p = parse(self.SRC)
        net = compile_program(p)
        rep = verify(p, net)
        self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
        self.assertEqual(symbolic_verify(p, net).status, "proved")

    def test_long_division(self):
        # many quotient steps: the bit-by-bit build is exact, needs fewer neurons, and its
        # remainder bounds stay tight (interval arithmetic alone overflowed int64 here)
        import ganglion.compiler as C
        p = parse("""
            ganglion t
            input a : int[0..60]
            input b : int[0..90]
            output o : int[0..200]
            rule a >= 3 -> o = (a*b + 37) / 29
            else -> o = (5*b - a + 7) / 3
        """)
        steps = C._compile(p, None, [])
        used = []
        binary = C._compile(p, C.BINARY_FROM, used)
        self.assertTrue(used)
        self.assertLess(binary.neuron_count(), steps.neuron_count())
        self.assertLess(max(int(abs(L.b).max()) for L in binary.layers), 10 ** 6)
        for net in (binary, compile_program(p)):
            rep = verify(p, net)
            self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
        self.assertEqual(symbolic_verify(p, binary).status, "proved")

    def test_errors(self):
        for tail, msg in [("rule a / 0 >= 1 -> o = 1", "positive whole number"),
                          ("rule a / b >= 1 -> o = 1", "positive whole number"),
                          ("rule (a + b) * b >= 1 -> o = 1", "no products of sums")]:
            with self.subTest(tail=tail):
                with self.assertRaises(GangError) as cm:
                    parse(HEAD + tail)
                self.assertIn(msg, str(cm.exception))


class TestSemantics(unittest.TestCase):
    def test_saturation(self):
        p = parse(HEAD + "rule g -> n = n + 3, o = 2*a - b\nelse -> n = n - 2, o = a - 10")
        self.assertEqual(step(p, {"a": 5, "b": 0, "g": True}, {"n": 6}), ({"o": 9}, {"n": 7}))   # 10 -> 9, 9 -> 7
        self.assertEqual(step(p, {"a": -3, "b": 4, "g": False}, {"n": 1}), ({"o": -2}, {"n": 0}))  # -13 -> -2, -1 -> 0

    def test_int_state_keeps_value(self):
        p = parse(HEAD + "rule g -> n = n + 1\nelse -> o = n")
        s = initial_state(p)
        for g in (True, True, False, True):
            out, s = step(p, {"a": 0, "b": 0, "g": g}, s)
        self.assertEqual(s["n"], 3)
        self.assertEqual(out["o"], -2)  # default (lowest value) when the else rule did not fire

    def test_parking_example(self):
        p = parse_file(os.path.join(EXAMPLES, "parking.gn"))
        s = initial_state(p)
        seen = []
        # capacity drops below the count at step 5: free = 0 - 1 saturates at 0
        for car_in, car_out, cap in [(1, 0, 2), (1, 0, 2), (1, 0, 2), (0, 1, 2), (0, 0, 0), (0, 1, 0), (0, 1, 0)]:
            out, s = step(p, {"car_in": bool(car_in), "car_out": bool(car_out), "capacity": cap}, s)
            seen.append((out["gate"], out["free"], s["count"]))
        self.assertEqual(seen, [("open", 1, 1), ("open", 0, 2), ("closed", 0, 2), ("closed", 1, 1),
                                ("closed", 0, 1), ("closed", 0, 0), ("closed", 0, 0)])


def random_program(rng):
    ints, lines = [], ["ganglion f"]
    for i in range(rng.randint(1, 3)):
        lo = rng.randint(-4, 2)
        lines.append(f"input x{i} : int[{lo}..{lo + rng.randint(1, 5)}]")
        ints.append(f"x{i}")
    lines.append("input g : bool")
    for i in range(rng.randint(0, 2)):
        lo = rng.randint(-3, 1)
        hi = lo + rng.randint(1, 4)
        lines.append(f"state s{i} : int[{lo}..{hi}] = {rng.randint(lo, hi)}")
        ints.append(f"s{i}")
    lo = rng.randint(-5, 0)
    hi = lo + rng.randint(2, 8)
    lines.append(f"output o : int[{lo}..{hi}] = {rng.randint(lo, hi)}")

    def lin():
        parts = [f"{rng.choice([1, 2, -1, 3, -2])}*{v}" for v in rng.sample(ints, rng.randint(1, len(ints)))]
        return " + ".join(parts + [str(rng.randint(0, 3))]).replace("+ -", "- ")

    def cond():
        a = f"{lin()} {rng.choice(['<', '<=', '>', '>=', '==', '!='])} {rng.randint(-3, 5)}"
        return f"{a} && g" if rng.random() < 0.3 else a

    def assigns():
        out = [f"o = {lin()}"]
        out += [f"{v} = {lin()}" for v in ints if v.startswith("s") and rng.random() < 0.5]
        return ", ".join(out)

    for _ in range(rng.randint(1, 3)):
        lines.append(f"rule {cond()} -> {assigns()}")
    lines.append(f"else -> {assigns()}")
    return "\n".join(lines)



def random_term_program(rng):
    """Products (of two or three variables) and floor divisions (also nested), with ranges wide enough for the
    bit-by-bit builds."""
    lines, ints = ["ganglion ft"], []
    for i in range(rng.randint(2, 3)):
        lo = rng.randint(-6, 3)
        lines.append(f"input x{i} : int[{lo}..{lo + rng.randint(3, 20)}]")
        ints.append(f"x{i}")
    lines.append("input g : bool")
    if rng.random() < 0.4:
        lines.append(f"state s : int[0..{rng.randint(3, 9)}] = 0")
        ints.append("s")
    lo = rng.randint(-20, 0)
    lines.append(f"output o : int[{lo}..{lo + rng.randint(10, 60)}] = 0")

    def term():
        a, b, c = rng.choice(ints), rng.choice(ints), rng.choice(ints)
        kind = rng.choice(["prod", "div", "divprod", "prod3", "divprod3"])
        if kind == "prod":
            return f"{rng.choice([1, 2, -1])}*{a}*{b}"
        if kind == "prod3":
            return f"{rng.choice([1, 2, -1])}*{a}*{b}*{c}"
        inner = {"divprod": f"{a}*{b}", "divprod3": f"{a}*{b}*{c}"}.get(kind, f"{rng.choice([1, 3, 7])}*{a}")
        return f"({inner} + {rng.randint(0, 40)}) / {rng.choice([2, 3, 5, 11])}"

    def expr():
        return " + ".join([term()] + [rng.choice(ints)] * rng.randint(0, 1) + [str(rng.randint(-3, 3))]).replace("+ -", "- ")

    for _ in range(rng.randint(1, 2)):
        cond = f"{expr()} {rng.choice(['<', '>=', '>', '!='])} {rng.choice(ints)}"
        if rng.random() < 0.3:
            cond += " && g"
        extra = ", s = s + 1" if "s" in ints and rng.random() < 0.5 else ""
        lines.append(f"rule {cond} -> o = {expr()}{extra}")
    lines.append(f"else -> o = {expr()}")
    return "\n".join(lines)


class TestTermsInOptimizer(unittest.TestCase):
    """Products and divisions in the optimizing compiler: lifted out as inputs, computed by a front network."""

    def test_random_term_programs_exact(self):
        # 12 here (a few minutes); seeds 100..299 were run once by hand: 190 programs (158 with x*y*z), 0 wrong networks
        rng = random.Random(5)
        done = 0
        while done < 12:
            src = random_term_program(rng)
            try:
                p = parse(src)
            except GangError:
                continue
            for net in (compile_program(p), compile_optimized(p)):
                rep = verify(p, net)
                self.assertTrue(rep.ok and rep.exhaustive, src + "\n" + rep.summary())
            done += 1

    def test_lift_and_compose(self):
        from ganglion.optimize import lift_terms
        p = parse_file(os.path.join(EXAMPLES, "..", "benchmarks", "problems", "margin_collateral",
                                    "margin_collateral_v3_small.gn"))
        inner, keys = lift_terms(p)
        self.assertEqual(len(keys), 1)                       # the one rounding division (product inside)
        self.assertEqual([v.name for v in inner.inputs][-1], "_t0")
        plain, opt = compile_program(p), compile_optimized(p)
        self.assertLess(opt.neuron_count(), plain.neuron_count())
        rep = verify(p, opt)
        self.assertTrue(rep.ok and rep.exhaustive, rep.summary())

    def test_benchmark_sizes(self):
        # regression guard (2026-12-09): before the front network the optimizer refused these
        root = os.path.join(EXAMPLES, "..", "benchmarks", "problems")
        for f, most in (("booklet_imposition/booklet_imposition.gn", 32),
                        ("laundry_dose_pump/laundry_dose_pump.gn", 58),
                        ("rail_encoder_bin/rail_encoder_bin.gn", 27),
                        ("margin_collateral/margin_collateral_v3_small.gn", 35)):
            with self.subTest(f=f):
                p = parse_file(os.path.join(root, f))
                net = compile_best(p)
                self.assertTrue(verify(p, net).ok)
                self.assertLessEqual(net.neuron_count(), most)


class TestCompile(unittest.TestCase):
    def test_parking_exact(self):
        p = parse_file(os.path.join(EXAMPLES, "parking.gn"))
        for net in (compile_program(p), compile_best(p)):
            rep = verify(p, net)
            self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
            self.assertEqual(symbolic_verify(p, net).status, "proved")

    def test_random_programs_exact(self):
        # compiled networks equal the interpreter everywhere; the symbolic verifier agrees
        rng = random.Random(11)
        done = 0
        while done < 60:
            try:
                p = parse(random_program(rng))
            except GangError:
                continue  # e.g. a comparison that is always true
            net = compile_program(p)
            rep = verify(p, net)
            self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
            if done % 6 == 0:
                self.assertEqual(symbolic_verify(p, net).status, "proved")
            done += 1

    def test_optimizer_random_programs_exact(self):
        # the optimizing compiler's linear literals and product neurons must stay exact
        rng = random.Random(23)
        done = 0
        while done < 40:
            try:
                p = parse(random_program(rng))
            except GangError:
                continue
            net = compile_optimized(p)
            rep = verify(p, net)
            self.assertTrue(rep.ok and rep.exhaustive, rep.summary())
            done += 1

    def test_optimizer_sizes(self):
        # regression guard: plain compiler 33 / 28 / 14 neurons
        root = os.path.join(os.path.dirname(__file__), "..")
        for f, most in (("examples/parking.gn", 12),
                        ("benchmarks/problems/pin_attempt_lock/pin_attempt_lock_v2.gn", 10),
                        ("benchmarks/problems/sample_staleness/sample_staleness_v2.gn", 4)):
            with self.subTest(f=f):
                p = parse_file(os.path.join(root, f))
                net = compile_optimized(p)
                self.assertTrue(verify(p, net).ok)
                self.assertLessEqual(net.neuron_count(), most)

    def test_symbolic_finds_broken_arithmetic(self):
        # a network that forgets to saturate must be rejected by both verifiers
        p = parse(HEAD + "rule g -> n = n + 1\nelse -> o = a + b")
        q = parse(HEAD.replace("int[0..7]", "int[0..8]")
                  + "rule g -> n = n + 1\nelse -> o = a + b")
        wrong = compile_program(q)
        right = compile_program(p)
        wrong.input_labels, wrong.output_labels = right.input_labels, right.output_labels
        self.assertFalse(verify(p, wrong).ok)
        rep = symbolic_verify(p, wrong)
        self.assertEqual(rep.status, "counterexample")
        self.assertEqual(rep.example.state["n"], 7)  # only the saturating step differs

    def test_large_ranges_symbolic(self):
        # far beyond exhaustive checking: the proof is symbolic
        p = parse("""
            ganglion big
            input cap_a : int[1..25000]
            input load_a : int[0..25000]
            input cap_b : int[1..25000]
            input load_b : int[0..25000]
            input ship : int[1..25000]
            output route : {hold, a, b}
            output left : int[0..25000]
            rule ship > cap_a - load_a && ship > cap_b - load_b -> route = hold
            rule ship > cap_a - load_a -> route = b, left = cap_b - load_b - ship
            rule ship > cap_b - load_b -> route = a, left = cap_a - load_a - ship
            rule cap_a - load_a <= cap_b - load_b -> route = a, left = cap_a - load_a - ship
            else -> route = b, left = cap_b - load_b - ship
        """)
        net = compile_program(p)
        self.assertEqual(symbolic_verify(p, net).status, "proved")
        out, _ = step(p, {"cap_a": 100, "load_a": 30, "cap_b": 50, "load_b": 0, "ship": 60}, {})
        self.assertEqual(out, {"route": "a", "left": 10})



class TestClaims(unittest.TestCase):
    """Lemmas the compiler attaches to a network: proved by the verifier before use, never trusted."""
    SRC = """
        ganglion c
        input l : int[0..3000]
        input b : int[0..1000]
        input need : int[0..1300]
        output short : int[0..1300] = 0
        rule need > (l*b + 500) / 1000 -> short = need - (l*b + 500) / 1000
    """

    def test_claims_are_made_and_proved(self):
        p = parse(self.SRC)
        net = compile_program(p)
        kinds = {c["kind"] for c in net.valid_claims()}
        self.assertEqual(kinds, {"range", "bit", "term"})
        rep = symbolic_verify(p, net)
        self.assertEqual(rep.status, "proved")
        self.assertIn("0 dropped", rep.detail)

    def test_wrong_claims_are_dropped(self):
        import copy
        p = parse(self.SRC)
        net = compile_program(p)
        bad = copy.deepcopy(net.valid_claims())
        for c in bad:
            if c["kind"] == "term":
                c["const"] += 1          # off by one: false
            elif c["kind"] == "range":
                c["hi"] = c["lo"]        # far too tight: false
            elif c["kind"] == "bit":
                c["k"] += 1              # the wrong bit: false (or out of range)
        # each wrong claim comes first, right next to the true one it corrupts: it must be dropped, and the
        # proof (which needs the true claims; without any it does not finish in minutes) must still go through
        mixed = [c for pair in zip(bad, net.valid_claims()) for c in pair]
        net.set_claims(mixed + [{"kind": "nonsense"}, {"kind": "term", "layer": 0, "coef": [[999, 1]]}])
        rep = symbolic_verify(p, net)
        self.assertEqual(rep.status, "proved", rep.summary())
        dropped = int(rep.detail.split(", ")[1].split()[0])
        self.assertGreaterEqual(dropped, len(bad) // 2)

    def test_all_claims_wrong_is_never_a_false_verdict(self):
        import copy
        p = parse(self.SRC)
        net = compile_program(p)
        bad = copy.deepcopy(net.valid_claims())
        for c in bad:
            if c["kind"] in ("term", "bit"):
                c["const"] += 1
        net.set_claims(bad)
        self.assertIn(symbolic_verify(p, net, time_limit=20).status, ("proved", "unknown"))

    def test_claims_do_not_hide_a_wrong_network(self):
        p = parse(self.SRC)
        net = compile_program(p)
        net.layers[-1].b[0] += 1      # every output off by one; the claims (on hidden units) still hold
        net.claims_digest = net.digest()
        rep = symbolic_verify(p, net)
        self.assertEqual(rep.status, "counterexample")

    def test_claims_survive_json_but_not_edits(self):
        from ganglion.network import Network
        p = parse(self.SRC)
        net = compile_program(p)
        back = Network.from_dict(net.to_dict())
        self.assertEqual(back.valid_claims(), net.valid_claims())
        back.layers[0].b[0] += 1
        self.assertEqual(back.valid_claims(), [])
        self.assertNotIn("claims", back.to_dict())

    def test_claims_hold_and_magnitudes_fit_on_samples(self):
        # every claim of every compiled product/division benchmark holds on sampled inputs (corners included),
        # and no weight * unit product passes MAX_MAGNITUDE (it did: c*a ~ 2.8e20 in the one-layer bit shape,
        # which only "worked" in numpy by int64 wrap-around and would be undefined behaviour in C)
        import glob
        from ganglion.ast import BoolT, EnumT, key_from_json, term_value
        from ganglion.codec import encode
        from ganglion.compiler import MAX_MAGNITUDE
        from ganglion.optimize import _uses_products
        rng = random.Random(3)
        root = os.path.join(EXAMPLES, "..", "benchmarks", "problems")
        for f in sorted(glob.glob(os.path.join(root, "*", "*.gn"))):
            try:
                p = parse_file(f)
            except GangError:
                continue
            if not _uses_products(p):
                continue
            net = compile_program(p)
            with self.subTest(f=os.path.basename(f)):
                for i in range(40):
                    env = {}
                    for v in p.inputs + p.states:
                        t = v.type
                        if isinstance(t, BoolT):
                            env[v.name] = rng.random() < 0.5
                        elif isinstance(t, EnumT):
                            env[v.name] = rng.choice(t.values)
                        else:
                            env[v.name] = t.lo if i == 0 else t.hi if i == 1 else rng.randint(t.lo, t.hi)
                    h = [int(x) for x in encode(p, {v.name: env[v.name] for v in p.inputs},
                                                {v.name: env[v.name] for v in p.states})]
                    acts = []
                    for L in net.layers:
                        W, b = L.W.tolist(), L.b.tolist()
                        for row in W:
                            for w, x in zip(row, h):
                                self.assertLessEqual(abs(w * x), MAX_MAGNITUDE)
                        h = [sum(w * x for w, x in zip(row, h)) + c for row, c in zip(W, b)]
                        if L.relu:
                            h = [max(x, 0) for x in h]
                        acts.append(h)
                    for c in net.valid_claims():
                        u = acts[c["layer"]]
                        if c["kind"] == "range":
                            self.assertTrue(c["lo"] <= u[c["unit"]] <= c["hi"], c)
                            continue
                        val = sum(w * u[j] for j, w in c["coef"]) + c["const"]
                        tv = term_value(key_from_json(c["term"]), env)
                        if c["kind"] == "bit":
                            tv = ((tv - c["lo"]) >> c["k"]) & 1
                            tv *= term_value(key_from_json(c["times"]), env) if "times" in c else 1
                        self.assertEqual(val, tv, c)

    def test_vacuous_model_is_refused(self):
        # a model that excludes a real input would make any proof vacuous: it must be caught
        from ortools.sat.python import cp_model
        from ganglion.symbolic import _check_not_vacuous
        p = parse(self.SRC)
        m = cp_model.CpModel()
        var = {v.name: m.NewIntVar(v.type.lo, v.type.hi, v.name) for v in p.inputs}
        _check_not_vacuous(p, m, var, workers=2)              # fine: nothing excluded
        m.Add(var["l"] >= 1)                                   # a "wrong bound": l = 0 is gone
        with self.assertRaises(AssertionError):
            _check_not_vacuous(p, m, var, workers=2)

    def test_z3_translation_agrees_with_cpsat(self):
        # crosscheck.py translates CP-SAT protos to Z3; on small random models (every constraint kind the
        # verifier uses) both must agree on feasibility.  Numbers stay small: here CP-SAT is the reference.
        from ortools.sat.python import cp_model
        from ganglion.crosscheck import confirm_infeasible
        rng = random.Random(11)
        seen = {"sat": 0, "unsat": 0}
        for _ in range(120):
            m = cp_model.CpModel()
            xs = [m.NewIntVar(-5, 5, "") for _ in range(3)]
            bs = [m.NewBoolVar("") for _ in range(3)]
            for _ in range(rng.randint(3, 8)):
                kind = rng.choice(["lin", "enf", "or", "one", "max", "min"])
                e = sum(rng.randint(-3, 3) * x for x in xs) + rng.randint(-4, 4)
                if kind == "lin":
                    m.Add(e >= rng.randint(0, 12))
                elif kind == "enf":
                    m.Add(e <= rng.randint(-12, 0)).OnlyEnforceIf(rng.choice(bs + [b.Not() for b in bs]))
                elif kind == "or":
                    m.AddBoolOr(rng.sample(bs, 2)).OnlyEnforceIf(rng.choice(bs).Not())
                elif kind == "one":
                    m.AddExactlyOne(bs)
                elif kind == "max":
                    m.AddMaxEquality(xs[0], [xs[1], xs[2] + rng.randint(-2, 2)])
                else:
                    m.AddMinEquality(xs[1], [xs[0], rng.randint(-3, 3)])
            s = cp_model.CpSolver()
            s.parameters.num_workers = 1
            st = s.Solve(m)
            self.assertIn(st, (cp_model.OPTIMAL, cp_model.INFEASIBLE))
            self.assertEqual(confirm_infeasible(m, 10), st == cp_model.INFEASIBLE)
            seen["unsat" if st == cp_model.INFEASIBLE else "sat"] += 1
        self.assertGreater(min(seen.values()), 10, seen)

    def test_z3_refuses_cpsat_false_infeasible(self):
        # OR-Tools 9.15 calls this satisfiable model INFEASIBLE with presolve off (fixed in 10.0.0rc1):
        # r = b = 0, on = 1 satisfies it.  Z3 must not confirm.
        from ortools.sat.python import cp_model
        from ganglion.crosscheck import confirm_infeasible
        m = cp_model.CpModel()
        r = m.NewIntVar(0, 13421772799, "r")
        b, on = m.NewBoolVar("b"), m.NewBoolVar("on")
        m.Add(-r + 6710886400 * b >= -3355443199).OnlyEnforceIf(on)
        m.Add(-r + 6710886400 * b <= -3355443200).OnlyEnforceIf(on.Not())
        self.assertFalse(confirm_infeasible(m, 10))

    def test_local_proofs_hold_on_real_inputs(self):
        # everything the cut-point prover proved (bounds, exact forms, facts) checked against real runs.
        # It once "proved" textile's layer-29 units always on (CP-SAT called a satisfiable window empty)
        import numpy as np
        from ganglion.ast import BoolT, IntT, is_div
        from ganglion.codec import input_labels
        from ganglion.cutpoint import prove_claims
        root = os.path.join(EXAMPLES, "..", "benchmarks", "problems")
        rng = random.Random(7)
        for name in ("textile_roll_invoice", "water_submeter_charge", "invoice_late_interest"):
            p = parse_file(os.path.join(root, name, name + ".gn"))
            net = compile_program(p)
            trace = []
            prove_claims(p, net, 300, 8, trace=trace)
            labels = input_labels(p)
            with self.subTest(problem=name):
                for i in range(150):
                    env = {}
                    for v in p.inputs:
                        t = v.type
                        if isinstance(t, IntT):
                            env[v.name] = rng.choice([t.lo, t.hi]) if i % 4 == 0 else rng.randint(t.lo, t.hi)
                        elif isinstance(t, BoolT):
                            env[v.name] = rng.randint(0, 1)
                        else:
                            env[v.name] = rng.choice(list(t.values))
                    x = {lab: (int(env[lab.split("=")[0]] == lab.split("=")[1]) if "=" in lab else int(env[lab]))
                         for lab in labels}

                    def term(k):
                        if isinstance(k, str):
                            return x[k]
                        if is_div(k):
                            _, ts, c, d = k
                            return (sum(cf * term(n) for n, cf in ts) + c) // d
                        return term(k[0]) * term(k[1])

                    def atom(a):
                        if a[0] == "in":
                            return x[a[1]]
                        if a[0] == "term":
                            return term(a[1])
                        bit = ((term(a[1]) - a[2]) >> a[3]) & 1
                        return bit * term(a[4]) if a[0] == "part" else bit

                    def ev(f):
                        return sum(c * atom(a) for a, c in f[0].items()) + f[1]

                    h = np.array([x[lab] for lab in labels], dtype=object)
                    for li, (nb, ne, nf) in enumerate(trace):
                        L = net.layers[li]
                        z = L.W.astype(object) @ h + L.b.astype(object)
                        h = np.maximum(z, 0) if L.relu else z
                        for j, (lo, hi) in enumerate(nb):
                            self.assertTrue(lo <= z[j] <= hi, (li, j, env))
                            if ne[j] is not None:
                                self.assertEqual(ev(ne[j]), h[j], (li, j, env))
                        for units, fc, ff in nf:
                            self.assertEqual(sum(w * h[j] for j, w in units.items()) + fc, ev(ff), (li, env))

    def test_bare_network_gets_claims_guessed(self):
        # a hand-made or shrunk network has no claims: they are guessed from samples (infer.py), then proved
        p = parse(self.SRC)
        net = compile_program(p)
        net.claims, net.claims_digest = [], ""
        rep = symbolic_verify(p, net, time_limit=120)
        self.assertEqual(rep.status, "proved", rep.summary())
        self.assertIn("guessed from samples", rep.detail)
        self.assertEqual(net.claims, [])  # the caller's network is not changed

    def test_guessed_claims_do_not_hide_a_wrong_network(self):
        p = parse(self.SRC)
        net = compile_program(p)
        net.claims, net.claims_digest = [], ""
        net.layers[-1].b[0] += 1
        self.assertEqual(symbolic_verify(p, net, time_limit=120).status, "counterexample")

    def test_guesses_find_every_compiler_bit_and_term(self):
        import json
        from ganglion.infer import infer_claims
        p = parse_file(os.path.join(EXAMPLES, "..", "benchmarks", "problems", "textile_roll_invoice",
                                    "textile_roll_invoice.gn"))
        net = compile_best(p)

        def sig(c):
            return c["kind"], c["layer"], json.dumps(c.get("term")), c.get("k"), json.dumps(c.get("times"))

        want = {sig(c) for c in net.valid_claims() if c["kind"] != "range"}
        got = {sig(c) for c in infer_claims(p, net)}
        self.assertTrue(want)
        self.assertEqual(want - got, set())

    def test_wide_product_into_rounding_division(self):
        # 18e12 inputs; product range 3e8, quotient 120001 values: hopeless as one question, ~10 s with claims
        p = parse_file(os.path.join(EXAMPLES, "..", "benchmarks", "problems", "margin_collateral",
                                    "margin_collateral_v3.gn"))
        net = compile_program(p)
        rep = symbolic_verify(p, net, time_limit=600)
        self.assertEqual(rep.status, "proved", rep.summary())

if __name__ == "__main__":
    unittest.main()
