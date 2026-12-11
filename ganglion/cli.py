"""Command line: python -m ganglion {check,compile,verify,run} FILE.gn ..."""
from __future__ import annotations

import argparse
import os
import json
import sys
import time

import numpy as np

from .ast import GangError
from .codec import decode, encode, fmt_assign, parse_value
from .compiler import CompileError, compile_program
from .interp import initial_state, step
from .network import Network
from .optimize import compile_best
from .system import ASSERT_LIMIT
from .parser import parse_file
from .verify import DEFAULT_LIMIT, verify


def _compile(args, prog) -> Network:
    if getattr(args, "plain", False):
        return compile_program(prog)
    return compile_best(prog, search=getattr(args, "search", 0.0) or 0.0)


def _load_net(args, prog) -> Network:
    return Network.load(args.net) if getattr(args, "net", None) else _compile(args, prog)


def cmd_check(args) -> int:
    prog = parse_file(args.file)
    print(f"ok: ganglion {prog.name} - {len(prog.inputs)} inputs, {len(prog.states)} states, "
          f"{len(prog.outputs)} outputs, {len(prog.rules)} rules")
    return 0


def cmd_compile(args) -> int:
    prog = parse_file(args.file)
    net = _compile(args, prog)
    print(net.summary())
    if args.output:
        net.save(args.output)
        print(f"saved to {args.output}")
    return 0


def cmd_ruletab(args) -> int:
    """The module as a rule table (.gnr) for the fixed interpreter (runtime/gn_rules.c), written only after Z3
    has proved that the table, run as the C interpreter runs it, equals the rules on every input and state."""
    from . import ruletable as R
    from .table import interface_hash
    from .codec import input_labels, output_labels
    prog = parse_file(args.file)
    rp = R.compile_rules(prog)
    res = R.prove(prog, rp, args.timeout)
    print(f"{prog.name}: {len(rp.code)} ops, {len(rp.consts)} constants, {rp.n_regs} registers, "
          f"{rp.size_bytes()} bytes of program; proof: {res['status']} ({res['seconds']:.1f}s)")
    if res["status"] != "proved":
        if res.get("case"):
            print(f"  case: {res['case']}")
        print("not written: a rule table is written only when it is proved equal to the rules")
        return 1
    data = R.to_rtable(rp, prog)
    with open(args.output, "wb") as f:
        f.write(data)
    print(f"wrote {args.output} ({len(data)} bytes, interface hash "
          f"{interface_hash(input_labels(prog), output_labels(prog)):08x})")
    return 0


def _use_symbolic(args, prog) -> bool:
    if args.symbolic:
        return True
    from .symbolic import _space
    if _space(prog) <= args.limit:
        return False
    try:  # too many cases to enumerate: prove symbolically if the solver is installed
        import ortools  # noqa: F401
        return True
    except ImportError:
        return False


def _print_example(ce) -> None:
    print(f"  inputs[{fmt_assign(ce.inputs)}] state[{fmt_assign(ce.state)}]")
    print(f"    expected: {fmt_assign(ce.expected[0])} | next {fmt_assign(ce.expected[1])}")
    got = ce.got if isinstance(ce.got, str) else f"{fmt_assign(ce.got[0])} | next {fmt_assign(ce.got[1])}"
    print(f"    network : {got}")


def _ce_json(ce) -> dict:
    return {"inputs": ce.inputs, "state": ce.state,
            "expected": {"outputs": ce.expected[0], "next_state": ce.expected[1]},
            "got": ce.got if isinstance(ce.got, str) else {"outputs": ce.got[0], "next_state": ce.got[1]}}


def cmd_verify(args) -> int:
    prog = parse_file(args.file)
    net = _load_net(args, prog)
    if _use_symbolic(args, prog):
        from .symbolic import symbolic_verify
        sr = symbolic_verify(prog, net, time_limit=args.time_limit)
        if args.json:
            print(json.dumps({
                "ok": sr.ok, "method": "symbolic", "status": sr.status, "space": sr.space,
                "seconds": round(sr.seconds, 2), "hidden_sizes": net.hidden_sizes(),
                "neurons": net.neuron_count(), "params": net.param_count(),
                "counterexamples": [_ce_json(sr.example)] if sr.example else [],
            }, ensure_ascii=False, indent=1))
            return 0 if sr.ok else 1
        print(net.summary())
        print(sr.summary())
        if sr.example:
            _print_example(sr.example)
        return 0 if sr.ok else 1
    rep = verify(prog, net, limit=args.limit)
    if args.json:  # machine-readable feedback for an AI in the loop
        print(json.dumps({
            "ok": rep.ok, "exhaustive": rep.exhaustive, "space": rep.space, "checked": rep.checked,
            "failures": rep.failures, "hidden_sizes": net.hidden_sizes(),
            "neurons": net.neuron_count(), "params": net.param_count(),
            "counterexamples": [
                {"inputs": ce.inputs, "state": ce.state,
                 "expected": {"outputs": ce.expected[0], "next_state": ce.expected[1]},
                 "got": ce.got if isinstance(ce.got, str)
                 else {"outputs": ce.got[0], "next_state": ce.got[1]}}
                for ce in rep.examples
            ],
        }, ensure_ascii=False, indent=1))
        return 0 if rep.ok else 1
    print(net.summary())
    print(rep.summary())
    for ce in rep.examples:
        print(f"  inputs[{fmt_assign(ce.inputs)}] state[{fmt_assign(ce.state)}]")
        print(f"    expected: {fmt_assign(ce.expected[0])} | next {fmt_assign(ce.expected[1])}")
        got = ce.got if isinstance(ce.got, str) else f"{fmt_assign(ce.got[0])} | next {fmt_assign(ce.got[1])}"
        print(f"    network : {got}")
    return 0 if rep.ok else 1


def _parse_step(prog, text: str) -> dict:
    vals = {v.name: v.default for v in prog.inputs}
    for part in filter(None, (p.strip() for p in text.split(","))):
        if "=" not in part:
            raise ValueError(f"expected name=value, got {part!r}")
        name, raw = (s.strip() for s in part.split("=", 1))
        var = next((v for v in prog.inputs if v.name == name), None)
        if var is None:
            raise ValueError(f"{name} is not an input")
        vals[name] = parse_value(var.type, raw)
    return vals


def cmd_run(args) -> int:
    prog = parse_file(args.file)
    net = _load_net(args, prog)
    steps = [_parse_step(prog, s) for s in (args.steps or [""])]
    state = initial_state(prog)
    all_ok = True
    for i, inputs in enumerate(steps, 1):
        exp_out, exp_next = step(prog, inputs, state)
        y = net.forward(np.array(encode(prog, inputs, state), dtype=np.int64))
        try:
            got = decode(prog, y)
        except Exception as e:  # noqa: BLE001 - report any decode failure
            got = None
            err = str(e)
        ok = got == (exp_out, exp_next)
        all_ok &= ok
        print(f"step {i}: in[{fmt_assign(inputs)}] state[{fmt_assign(state)}]")
        print(f"   -> out[{fmt_assign(exp_out)}] next[{fmt_assign(exp_next)}]  "
              f"network {'agrees' if ok else 'DISAGREES: ' + (err if got is None else str(got))}")
        state = exp_next
    return 0 if all_ok else 1


def _size_key(net: Network):
    return (net.neuron_count(), len(net.hidden_sizes()), net.param_count())


def cmd_shrink(args) -> int:
    from .shrink import all_cases, pool_search, pool_search2, prune, search

    prog = parse_file(args.file)
    cs = all_cases(prog, limit=args.limit)
    if not cs.exhaustive:
        print("warning: too many cases to check them all; results are TESTED ONLY, not verified")
    ladder = []

    def record(stage, net):
        ladder.append((stage, net))
        print(f"[{stage}] {net.summary()}")

    def pruned(stage, net):
        log = []
        p = prune(prog, net, cs, log)
        print(f"  prune: {len(log)} changes" + "".join(f"\n    - {m}" for m in log[:args.show]) +
              (f"\n    ... {len(log) - args.show} more" if len(log) > args.show else ""))
        record(stage + " + prune", p)

    from .bounds import LineBound, depth_advice, one_layer_lower_bound, output_rank

    adv, lb, rk = depth_advice(prog), one_layer_lower_bound(prog), output_rank(prog, limit=args.limit)
    if rk > lb.neurons:
        lb = LineBound(rk, "", None)
    print("plan (before any search)")
    print(f"  depth advice: {adv.hidden_layers} hidden layer(s) - {adv.reason}")
    print(f"  proven: the last hidden layer needs >= {rk} neurons at any depth (output rank)")
    if lb.neurons and lb.var:
        print(f"  proven: any 1-hidden-layer network needs >= {lb.neurons} neurons "
              f"(kink count along {lb.var} with {fmt_assign(lb.fixed)})")
    else:
        print("  no integer input with range >= 3: kink bound gives nothing here")

    def optimal(net):
        return lb.neurons and len(net.hidden_sizes()) == 1 and net.neuron_count() <= lb.neurons

    print("stage 1: safe passes")
    A = compile_program(prog)
    record("compiler", A)
    pruned("compiler", A)
    try:
        from .optimize import compile_optimized
        O = compile_optimized(prog)
        record("optimizing compiler", O)
        pruned("optimizing compiler", O)
    except CompileError as e:
        print(f"[optimizing compiler] skipped: {e}")
    for path in args.net or []:
        net = Network.load(path)
        rep = verify(prog, net, limit=args.limit)
        if not rep.ok:
            print(f"[AI {path}] {rep.summary()} - skipped")
            continue
        record(f"AI {path}", net)
        pruned(f"AI {path}", net)

    best = min((n for _, n in ladder), key=_size_key)
    proofs, exact_proofs = [], []
    if optimal(best):
        print(f"  {best.neuron_count()} neurons meets the proven lower bound: optimal for 1 hidden layer, "
              f"skipping search")

    import time as _time
    deadline = _time.time() + args.budget

    def left():
        return deadline - _time.time()

    # stage 2a: small domains - enumerate every first-layer neuron (any real output weights)
    d = cs.X.shape[1]
    if (not args.no_search and not optimal(best) and cs.exhaustive and len(cs.X) <= 5000 and d <= 8):
        from .bounds import exact_check

        top = best.neuron_count() - (1 if len(best.hidden_sizes()) == 1 else 0)
        ns = [n for n in range(max(1, lb.neurons), top + 1) if n <= rk + 1]  # supported: <= 1 spare dim
        Ms = [M for M in (1, 2, 3) if (2 * M + 1) ** d <= 400_000]
        if ns and Ms:
            print(f"stage 2a: exhaustive check (small domain), n in {ns}, |W1| <= {Ms[-1]}, any real output weights")
            found = False
            for n in ns:
                for M in Ms:
                    status, net = exact_check(prog, n, M, log=lambda *_: None)
                    if status == "impossible":
                        print(f"  n={n}, |W1| <= {M}: impossible")
                        if M == Ms[-1]:
                            exact_proofs.append((n, M))
                        continue
                    if net is not None and verify(prog, net, limit=args.limit).ok:
                        print(f"  n={n}, |W1| <= {M}: found")
                        record("exhaustive check", net)
                        found = True
                        break
                    print(f"  n={n}, |W1| <= {M}: exists but needs fractional output weights")
                if found:
                    break
            best = min((n for _, n in ladder), key=_size_key)

    if not args.no_search and not optimal(best):
        one_layer = len(best.hidden_sizes()) == 1
        top = min(args.max_neurons, best.neuron_count() - (1 if one_layer else 0))
        start = max(1, lb.neurons)
        w2 = args.max_out_weight
        print(f"stage 2: exact search, 1 hidden layer, n = {start}..{top}, |W1| <= {args.max_weight}, |W2| <= {w2}")
        res = search(prog, cs, top, max_weight=args.max_weight, time_limit=args.time_limit, start=start, w2=w2,
                     deadline=deadline)
        proofs = [(st.neurons, st.proven_M) for st in res.steps if st.proven_M]
        if res.net is not None:
            record("exact search", res.net)
        best = min((n for _, n in ladder), key=_size_key)

    if not args.no_pool and not optimal(best) and left() >= 1:
        print(f"stage 3: AI-seeded pool search (seeds: first layers of {len(ladder)} candidates)")
        net = pool_search(prog, cs, [n for _, n in ladder], rounds=args.pool_rounds,
                          time_limit=min(args.time_limit, left()), beat=best.neuron_count(), w2=args.max_out_weight)
        if net is not None:
            record("pool search", net)
        best = min((n for _, n in ladder), key=_size_key)

    if adv.hidden_layers >= 2 and not args.no_pool and left() >= 1:
        print(f"stage 4: two-layer pool search (depth advice: {adv.hidden_layers}), beat {best.neuron_count()}")
        net = pool_search2(prog, cs, [n for _, n in ladder], beat=best.neuron_count(),
                           time_limit=min(max(args.time_limit, 300), left()),
                           call_limit=min(max(args.time_limit, 120), left()),
                           w2=args.max_out_weight)
        if net is not None:
            record("two-layer pool search", net)
        best = min((n for _, n in ladder), key=_size_key)

    rep = verify(prog, best, limit=args.limit)
    if not rep.exhaustive:  # too many cases to enumerate: prove symbolically if possible
        try:
            from .symbolic import symbolic_verify
            rep = symbolic_verify(prog, best)
        except ImportError:
            pass
    print("\nresult")
    print(f"  smallest: {best.summary()}")
    print(f"  {rep.summary()}")
    if optimal(best):
        print(f"  OPTIMAL among 1-hidden-layer networks: proven lower bound {lb.neurons} is reached")
    for n, M in exact_proofs:
        print(f"  proof: no 1-hidden-layer network with {n} neurons, |W1| <= {M}, any biases, ANY real output weights")
    for n, M in proofs:
        print(f"  proof: no 1-hidden-layer network with {n} neurons, |W1| <= {M}, "
              f"|W2| <= {args.max_out_weight} (any biases)")
    if args.output:
        best.save(args.output)
        print(f"  saved to {args.output}")
    return 0 if rep.ok else 1


def cmd_plan(args) -> int:
    from .bounds import depth_advice, one_layer_lower_bound, output_rank

    prog = parse_file(args.file)
    adv, lb, rk = depth_advice(prog), one_layer_lower_bound(prog), output_rank(prog)
    net, best = compile_program(prog), compile_best(prog)
    print(f"depth advice : {adv.hidden_layers} hidden layer(s) - {adv.reason}")
    print(f"lower bound  : last hidden layer needs >= {rk} neurons, any depth (affine rank of the output table)")
    print(f"lower bound  : 1 hidden layer needs >= {max(lb.neurons, rk)} neurons (proven)"
          + (f" - kink count along {lb.var} with {fmt_assign(lb.fixed)}" if lb.neurons > rk else
             " - output rank"))
    print(f"upper bound  : compiler gives {best.neuron_count()} neurons {best.hidden_sizes()} "
          f"(plain compiler: {net.neuron_count()} in {len(net.hidden_sizes())} hidden layers)")
    return 0


def cmd_prove(args) -> int:
    from .bounds import exact_check

    prog = parse_file(args.file)
    status, net = exact_check(prog, args.neurons, args.max_weight)
    if status == "impossible":
        print(f"PROVEN: no 1-hidden-layer network with {args.neurons} neurons, integer |W1| <= {args.max_weight}, "
              f"any biases, any real output weights")
        return 0
    if net is None:
        print(f"a {args.neurons}-neuron network exists (|W1| <= {args.max_weight}) but needs fractional output weights")
        return 0
    rep = verify(prog, net, limit=args.limit)
    print(f"FOUND: {net.summary()}")
    print(f"  {rep.summary()}")
    if args.output:
        net.save(args.output)
        print(f"  saved to {args.output}")
    return 0 if rep.ok else 1


def cmd_system(args) -> int:
    from . import system as S
    over = {}
    for item in args.net or []:
        if "=" not in item:
            raise ValueError(f"--net expects MODULE=FILE.json, got {item!r}")
        k, v = item.split("=", 1)
        over[k.strip()] = v.strip()
    s = S.parse_system(args.file, nets=over)
    if args.action == "check":
        print(f"system {s.name}: {len(s.modules)} modules, run order {' -> '.join(s.order)}")
        for w in s.wires:
            src = w.src[1] if w.src[0] is None else f"{w.src[0]}.{w.src[1]}"
            print(f"  wire {src:<16} -> {w.dst[0]}.{w.dst[1]:<12} {s.source_type(w.src)}")
        print("  all inputs wired, every wire's type fits, no wire cycle")
        for m in s.order:
            mod = s.modules[m]
            kind = "open (weights only, clamped)" if mod.open else "rules"
            w = f", weights {os.path.basename(mod.net_path)}" if mod.net_path else ""
            print(f"  module {m}: {kind}{w}")
        for a in s.asserts:
            print(f"  assert {a.name}: {a.text}")
        return 0
    nets = S.compile_modules(s, plain=args.plain)
    if args.action == "prove":
        proofs = S.prove(s, nets, limit=args.limit, time_limit=args.time_limit)
        print("modules:")
        for p in proofs:
            print(f"  {p.module:<10} {p.source:<8} {p.neurons:>4} neurons  {p.method:<10} {p.space:>10,} cases  "
                  f"{p.seconds:6.2f}s  {'PROVED' if p.ok else 'NOT PROVED'}  {p.detail}")
        print(f"  wires: {len(s.wires)} checked, every source type fits its target (static)")
        total = sum(p.space for p in proofs)
        ok = all(p.ok for p in proofs)
        print(f"{'PROVED' if ok else 'NOT PROVED'}: system {s.name} = its specification on every tick "
              f"({total:,} module cases checked; the joint space is {S.joint_space(s):,})")
        if s.asserts:
            if not ok:
                print("asserts: skipped (they rely on the module proofs)")
                return 1
            print("asserts:")
            open_mods = [m for m in s.order if s.modules[m].open]
            for a in s.asserts:
                r = S.prove_assert(s, a, limit=args.assert_limit)
                dep = [m for m in r.opened if s.modules[m].open]
                if r.ok:
                    scope = ("for ANY weights of " + ", ".join(open_mods)) if open_mods and not dep else \
                            ("for these weights of " + ", ".join(dep)) if dep else "always"
                    print(f"  PROVED      {a.name}: {a.text}")
                    how = "symbolic (Z3)" if r.method == "symbolic" else r.note if r.method == "boxes" else f"{r.cases:,} cases"
                    print(f"              {scope}; uses {', '.join(r.opened) or 'no module'}, "
                          f"{how}, {r.seconds:.2f}s")
                else:
                    ok = False
                    print(f"  NOT PROVED  {a.name}: {a.text}")
                    if r.example:
                        print(f"              counterexample: {S.fmt_vals(r.example['property values'])}")
                        print(f"                free values: {S.fmt_vals(r.example['free'])}")
                        for m, o in r.example["opened outputs"].items():
                            print(f"                {m} -> {S.fmt_vals(o)}")
                    if r.note:
                        print(f"              ({r.note})")
        return 0 if ok else 1
    if args.action == "table":
        # tables only for modules proved equal to their rules (open modules: their clamp is in the C code)
        proofs = S.prove(s, nets, limit=args.limit, time_limit=args.time_limit)
        bad = [p.module for p in proofs if not p.ok]
        if bad:
            print(f"NOT PROVED: {', '.join(bad)} - no tables written (run 'system prove' for details)")
            return 1
        out = args.output or f"{s.name}_tables"
        os.makedirs(out, exist_ok=True)
        import shutil
        for f in ("gn_exec.h", "gn_exec.c"):
            shutil.copy(os.path.join(S.RUNTIME, f), os.path.join(out, f))
        src = os.path.join(out, f"{s.name}.c")
        with open(src, "w", encoding="utf-8") as f:
            f.write(S.system_c(s, nets, hybrid=args.hybrid, with_main=args.main, table=True))
        print(f"wrote {src} (+ gn_exec.c/.h): build once, load the logic with {s.name}_load(module, buf, len)")
        for m, data in S.module_tables(s, nets).items():
            p = os.path.join(out, f"{m}.gnt")
            with open(p, "wb") as f:
                f.write(data)
            kind = "open, clamped in C" if s.modules[m].open else "proved"
            print(f"wrote {p}  {len(data):>6} bytes  ({kind})")
        return 0
    if args.action == "export":
        code = S.system_c(s, nets, hybrid=args.hybrid, with_main=args.main)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(code)
            print(f"wrote {args.output}")
        else:
            print(code)
        return 0
    # run
    if args.scenario:
        with open(args.scenario, encoding="utf-8") as f:
            ticks = S.read_scenario(s, f)
    else:
        ticks = S.read_scenario(s, args.steps or [""])
    st_r, st_n = S.initial_states(s), S.initial_states(s)
    ref, eng = S.rules_engine(s), S.net_engine(s, nets)
    rows, all_ok = [], True
    for i, ext in enumerate(ticks, 1):
        out_r, st_r, mods = S.tick(s, ref, ext, st_r)
        try:
            out_n, st_n, _ = S.tick(s, eng, ext, st_n)
            ok = out_n == out_r and st_n == st_r
        except Exception as e:  # noqa: BLE001
            out_n, ok = str(e), False
        all_ok &= ok
        rows.append(out_r)
        if not args.quiet or not ok:
            print(f"tick {i:>3}: {S.fmt_vals(ext)}")
            if args.verbose:
                for m in s.order:
                    print(f"     {m:>8}: {S.fmt_vals(mods[m])}")
            print(f"       -> {S.fmt_vals(out_r)}   network {'agrees' if ok else 'DISAGREES: ' + str(out_n)}")
    if args.c:
        net_rows, rule_rows = S.run_c(s, nets, ticks, gcc=args.gcc, hybrid=args.hybrid)
        want = [S.encode_system_outputs(s, o) for o in rows]
        c_ok = net_rows == want and rule_rows == want
        all_ok &= c_ok
        print(f"C build: network and if/else {'agree with the rules on all' if c_ok else 'DIFFER on some of'} "
              f"{len(ticks)} ticks")
    print(f"{len(ticks)} ticks, {'all agree' if all_ok else 'MISMATCH'}")
    return 0 if all_ok else 1


def cmd_fix(args) -> int:
    from . import fixloop as F
    if args.file.endswith(".gns"):
        if not args.module:
            raise ValueError("--module is required for a .gns system")
        over = dict(x.split("=", 1) for x in (args.net or []))
        target = F.SystemTarget(args.file, args.module, nets=over)
        start = None if args.fresh else target.mod.net_path and Network.load(target.mod.net_path)
    else:
        target = F.ProgramTarget(args.file)
        start = None if args.fresh or not args.start else Network.load(args.start)
    start = start or None
    F.SYMBOLIC_SECONDS = args.proof_seconds
    author = F.make_author(args.author, args.model, args.effort)
    print(f"fix {target.name} (kind {target.kind}) with {author.label}, up to {args.rounds} rounds")
    workdir = args.workdir or os.path.join("fix_runs", f"{target.name}_{time.strftime('%Y%m%d_%H%M%S')}")
    net, hist = F.run_loop(target, author, rounds=args.rounds, start=start, workdir=workdir)
    print(f"log: {workdir}")
    if net is None:
        print(f"NOT FIXED after {len(hist)} rounds")
        return 1
    out = args.output or os.path.join(workdir, f"{target.name}.json")
    net.save(out)
    print(f"PROVED after {len(hist)} round(s): {net.summary()}  -> {out}")
    return 0


def cmd_build(args) -> int:
    from .build import BuildError, build
    try:
        build(args)
    except BuildError as e:
        print(str(e))
        return 1
    return 0


def cmd_certify(args) -> int:
    from .cert import certify
    path = certify(args.root, args.output, assert_limit=args.assert_limit)
    import json
    with open(path, encoding="utf-8") as f:
        cert = json.load(f)
    print(f"wrote {path}: {len(cert['claims'])} claim(s)"
          + (f"; NOT proved: {'; '.join(cert['unproved'])}" if cert["unproved"] else ""))
    failing = [c["name"] for c in cert["claims"] if c.get("holds") is False]
    if failing:
        print(f"properties that FAIL (the certificate holds their counterexamples): {', '.join(failing)}")
    return 0 if not cert["unproved"] and not failing else 1


def cmd_recheck(args) -> int:
    from .build import BuildError, recheck
    try:
        return 0 if recheck(args.cert) else 1
    except BuildError as e:
        print(str(e))
        return 1


def cmd_loop(args) -> int:
    if args.symbolic:
        from . import symtemporal as Y
        print("symbolic (IC3/PDR): the properties are proved of the rules; 'system prove' proves the networks "
              "equal to them")
        return 0 if Y.check(args.file, timeout_s=args.time_limit, bits=args.bits) else 1
    from . import temporal as T
    over = dict(item.split("=", 1) for item in args.net or [])
    return 0 if T.check(args.file, nets=over) else 1


def cmd_view(args) -> int:
    from .view import build_view
    nets = {}
    for item in args.net or []:
        k, v = item.split("=", 1) if "=" in item else ("net", item)
        nets[k.strip()] = v.strip()
    html = build_view(args.file, world=args.world, nets=nets, prove=not args.no_prove)
    stem = os.path.splitext(os.path.basename(args.file))[0]
    out = args.output or f"{stem}_view.html"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print(f"wrote {out} ({len(html) // 1024} KB): open it in a browser")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ganglion", description="Compile rule programs into exact ReLU networks.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("check", help="parse and type-check a .gn file")
    s.add_argument("file")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("compile", help="compile to a network and print its size")
    s.add_argument("file")
    s.add_argument("-o", "--output", help="save network as JSON")
    s.add_argument("--search", type=float, default=0.0, metavar="SECONDS",
                   help="also run the global cube selection (CP-SAT on input cells) for this long")
    s.add_argument("--plain", action="store_true", help="use the plain compiler (no optimizing rules)")
    s.set_defaults(fn=cmd_compile)

    s = sub.add_parser("ruletab", help="the rules as a rule table (.gnr) for the fixed interpreter, proved first")
    s.add_argument("file")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--timeout", type=float, default=300.0, help="Z3 time limit in seconds")
    s.set_defaults(fn=cmd_ruletab)

    s = sub.add_parser("verify", help="check the network against the rules on every case")
    s.add_argument("file")
    s.add_argument("--net", help="network JSON to verify (default: compile the file)")
    s.add_argument("--plain", action="store_true", help="use the plain compiler (no optimizing rules)")
    s.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="max cases for exhaustive checking")
    s.add_argument("--json", action="store_true", help="print the report as JSON")
    s.add_argument("--symbolic", action="store_true",
                   help="prove with CP-SAT instead of enumerating (automatic when cases exceed --limit)")
    s.add_argument("--time-limit", type=float, default=300.0, help="seconds for the symbolic proof")
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser("run", help="run steps through rules and network side by side")
    s.add_argument("file")
    s.add_argument("steps", nargs="*", help='one argument per step, e.g. "tick=true,pedestrian=false"')
    s.add_argument("--net", help="network JSON (default: compile the file)")
    s.add_argument("--plain", action="store_true", help="use the plain compiler (no optimizing rules)")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("plan", help="depth advice and proven neuron bounds, before any search")
    s.add_argument("file")
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("prove", help="exact yes/no: n neurons in 1 hidden layer with |W1| <= M (small domains)")
    s.add_argument("file")
    s.add_argument("--neurons", type=int, required=True)
    s.add_argument("--max-weight", type=int, default=2)
    s.add_argument("-o", "--output")
    s.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    s.set_defaults(fn=cmd_prove)

    s = sub.add_parser("shrink", help="find a smaller network: safe passes, then exact search")
    s.add_argument("file")
    s.add_argument("--net", action="append", help="AI-proposed network JSON to start from (repeatable)")
    s.add_argument("-o", "--output", help="save the smallest network as JSON")
    s.add_argument("--max-neurons", type=int, default=12, help="largest hidden size to search")
    s.add_argument("--max-weight", type=int, default=100, help="bound on |first-layer weight|")
    s.add_argument("--max-out-weight", type=int, default=2,
                   help="bound on |output-layer weight| in the searches (1 = only -1/0/1; larger is slower)")
    s.add_argument("--time-limit", type=float, default=120.0, help="seconds per hidden size")
    s.add_argument("--budget", type=float, default=600.0,
                   help="total seconds for the search stages 2-4 (the best network so far is kept)")
    s.add_argument("--no-search", action="store_true", help="skip the exact search (stage 2)")
    s.add_argument("--no-pool", action="store_true", help="skip the AI-seeded pool search (stage 3)")
    s.add_argument("--pool-rounds", type=int, default=4, help="re-seeding rounds for the pool search")
    s.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="max cases for exhaustive checking")
    s.add_argument("--show", type=int, default=5, help="prune log lines to show")
    s.set_defaults(fn=cmd_shrink)

    s = sub.add_parser("system", help="ganglia wired together (.gns): check, prove, run, export, table")
    s.add_argument("action", choices=["check", "prove", "run", "export", "table"],
                   help="table: prove the modules, then write C for the fixed executor + one .gnt per module (-o DIR)")
    s.add_argument("file")
    s.add_argument("steps", nargs="*", help='run: one argument per tick, e.g. "adc=150,setpoint=22"')
    s.add_argument("--scenario", help="run: file with one tick per line ('line * N' repeats)")
    s.add_argument("--c", action="store_true", help="run: also build the C with gcc and compare")
    s.add_argument("--gcc", default="gcc")
    s.add_argument("-v", "--verbose", action="store_true", help="run: show every module's outputs")
    s.add_argument("-q", "--quiet", action="store_true", help="run: print only mismatches")
    s.add_argument("--hybrid", action="store_true", help="C: products/divisions native, the rest as network")
    s.add_argument("--main", action="store_true", help="export: add a stdin/stdout main")
    s.add_argument("-o", "--output")
    s.add_argument("--plain", action="store_true", help="use the plain compiler")
    s.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    s.add_argument("--time-limit", type=float, default=300.0)
    s.add_argument("--net", action="append", metavar="MODULE=FILE.json",
                   help="use these weights for a module (AI-written); repeatable")
    s.add_argument("--assert-limit", type=int, default=ASSERT_LIMIT, help="max cases per assert abstraction")
    s.set_defaults(fn=cmd_system)

    s = sub.add_parser("build", help="weights -> proof -> C (and weight tables) + a certificate, in one step")
    s.add_argument("file", help=".gn (rule program) or .gns (system)")
    s.add_argument("--author", default="compiler",
                   help="who writes missing weights: compiler (rule modules only) | codex | claude-code | api | "
                        "cmd:COMMAND")
    s.add_argument("--model")
    s.add_argument("--effort")
    s.add_argument("--rounds", type=int, default=5, help="AI author: counterexample rounds per module")
    s.add_argument("--net", action="append", metavar="[MODULE=]FILE.json", help="weights to use instead")
    s.add_argument("--table", action="store_true", help="also weight tables (.gnt) + the fixed executor")
    s.add_argument("-o", "--output", metavar="DIR", help="output directory (default build/NAME)")
    s.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="max cases for exhaustive proofs")
    s.add_argument("--time-limit", type=float, default=300.0, help="seconds per symbolic proof")
    s.add_argument("--assert-limit", type=int, default=ASSERT_LIMIT, help="max cases per assert abstraction")
    s.set_defaults(fn=cmd_build)

    s = sub.add_parser("recheck", help="re-check a build certificate: hashes, proofs, regenerated outputs")
    s.add_argument("cert", help="NAME.cert.json written by build")
    s.set_defaults(fn=cmd_recheck)

    s = sub.add_parser("certify", help="prove a .gns or .gnv and write a certificate (spec §9, ganglion-cert/2) "
                                        "that an independent checker can confirm")
    s.add_argument("root", help="SYSTEM.gns or HARNESS.gnv")
    s.add_argument("-o", "--output", default="cert", help="output folder (default: cert)")
    s.add_argument("--assert-limit", type=int, default=ASSERT_LIMIT)
    s.set_defaults(fn=cmd_certify)

    s = sub.add_parser("loop", help="properties over time (.gnv): every reachable state of the system in a closed "
                                     "loop with a world model; always / respond, worst-case waits")
    s.add_argument("file")
    s.add_argument("--net", action="append", metavar="MODULE=FILE.json", help="weights for a module; repeatable")
    s.add_argument("--symbolic", action="store_true",
                   help="prove for all time without listing states (IC3/PDR): for big state spaces; "
                        "respond needs 'within'")
    s.add_argument("--time-limit", type=float, default=300.0, help="seconds per property with --symbolic")
    s.add_argument("--bits", action="store_true", help="with --symbolic: bit-vector encoding (often faster)")
    s.set_defaults(fn=cmd_loop)

    s = sub.add_parser("view", help="an interactive HTML page: the proved networks running, wiring, asserts")
    s.add_argument("file", help=".gn or .gns")
    s.add_argument("--world", metavar="FILE.js", help="a world model closing the loop (see ganglion/view.py)")
    s.add_argument("--net", action="append", metavar="[MODULE=]FILE.json", help="weights to use")
    s.add_argument("--no-prove", action="store_true", help="skip the proofs (the page then shows no proof badges)")
    s.add_argument("-o", "--output", metavar="FILE.html")
    s.set_defaults(fn=cmd_view)

    s = sub.add_parser("fix", help="counterexample loop: an AI writes weights until Ganglion proves them")
    s.add_argument("file", help=".gn (rule program) or .gns (system; give --module)")
    s.add_argument("--module", help="the module of the system to write")
    s.add_argument("--author", default="codex", help="codex | claude-code | api | cmd:COMMAND")
    s.add_argument("--model")
    s.add_argument("--effort")
    s.add_argument("--rounds", type=int, default=5)
    s.add_argument("--fresh", action="store_true", help="ignore the current weights, write from scratch")
    s.add_argument("--start", help=".gn: weights JSON to start from")
    s.add_argument("--net", action="append", metavar="MODULE=FILE.json", help=".gns: weights to use")
    s.add_argument("--workdir", help="where to log every round (default fix_runs/NAME_TIME)")
    s.add_argument("-o", "--output", help="save the proved weights here")
    s.add_argument("--proof-seconds", type=float, default=300.0, help="time limit of one symbolic proof")
    s.set_defaults(fn=cmd_fix)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except (GangError, CompileError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
