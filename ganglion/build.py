"""One command from rules to verified code, and a certificate anyone can re-check.

    ganglion build FILE.gn|FILE.gns [--author compiler|codex|...] [--table] [-o DIR]
    ganglion recheck DIR/NAME.cert.json

build: weights for every module (given, compiled, or written by an AI author in the counterexample loop),
then the proof (each module equals its rules: every case, or symbolically; open modules: clamp; system asserts),
then the outputs - only when everything is proved:
    NAME.json / weights/*.json   the proved weights
    NAME.c + NAME.h               the network baked into C (and the rules as if/else, for reference)
    --table: *.gnt + gn_exec.c/h  weight tables for the fixed executor (swap logic without a rebuild)
    NAME.cert.json                what was proved, how, and the SHA-256 of every source, weight and output file

recheck: the hashes of the sources and weights, the proofs again from scratch, and every output regenerated from
the weights and compared byte for byte (so the shipped C is the proved network, not just next to it).
Text files are hashed with CRLF read as LF, so a certificate survives a git checkout on another OS."""
from __future__ import annotations

import hashlib
import json
import os
import time

from .network import Network
from .parser import parse_file

CERT_FORMAT = "ganglion-cert/1"


class BuildError(Exception):
    pass


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("ganglion")
    except Exception:  # noqa: BLE001  (running from a source tree)
        return "dev"


def digest(data: bytes, text: bool = True) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if text else data).hexdigest()


TEXT_SUFFIXES = (".gn", ".gns", ".gnv", ".json", ".md", ".txt", ".csv", ".c", ".h")


def file_digest(path: str) -> str:
    """SHA-256; text files (by suffix, spec §9.1) with CRLF read as LF, everything else (.gnt, .gz, ...) as stored."""
    with open(path, "rb") as f:
        return digest(f.read(), text=path.lower().endswith(TEXT_SUFFIXES))


def _net_bytes(net: Network) -> bytes:
    return (json.dumps(net.to_dict(), indent=1) + "\n").encode("utf-8")


def _rel(path: str, base: str) -> str:
    """Relative to the certificate's directory (absolute when on another drive)."""
    try:
        return os.path.relpath(os.path.abspath(path), os.path.abspath(base)).replace(os.sep, "/")
    except ValueError:
        return os.path.abspath(path).replace(os.sep, "/")


def _runtime_files() -> dict:
    from .system import RUNTIME
    out = {}
    for f in ("gn_exec.h", "gn_exec.c"):
        with open(os.path.join(RUNTIME, f), "rb") as fh:
            out[f] = fh.read().replace(b"\r\n", b"\n")
    return out


def _need_solvers(space: int, limit: int) -> None:
    try:
        import ortools  # noqa: F401
        import z3  # noqa: F401
    except ImportError:
        raise BuildError(f"{space:,} cases is more than --limit {limit:,}: the proof is symbolic and needs OR-Tools "
                         f"and Z3:  pip install \"ganglion[symbolic]\"") from None


# -- proofs -------------------------------------------------------------------------------------------------------

def prove_rules(prog, net, limit: int, time_limit: float) -> dict:
    """A rule module equals its rules: every case when there are at most `limit`, else symbolically."""
    from .symbolic import _space
    from .verify import verify
    t0 = time.perf_counter()
    space = _space(prog)
    if space <= limit:
        rep = verify(prog, net, limit=limit)
        ok, method, detail = rep.ok and rep.exhaustive, "exhaustive", rep.summary()
    else:
        _need_solvers(space, limit)
        from .symbolic import symbolic_verify
        sr = symbolic_verify(prog, net, time_limit=time_limit)
        ok, method, detail = sr.ok, "symbolic", sr.summary()
    return {"ok": ok, "method": method, "cases": space, "detail": detail,
            "seconds": round(time.perf_counter() - t0, 2)}


def _assert_limit() -> int:
    from .system import ASSERT_LIMIT
    return ASSERT_LIMIT


def _system_proofs(s, nets, limit, time_limit, assert_limit, log) -> tuple:
    from . import system as S
    from .symbolic import _space
    for m in s.order:
        if not s.modules[m].open and _space(s.modules[m].prog) > limit:
            _need_solvers(_space(s.modules[m].prog), limit)
    mods = {}
    for p in S.prove(s, nets, limit=limit, time_limit=time_limit):
        mods[p.module] = {"ok": p.ok, "method": p.method, "cases": p.space, "detail": p.detail,
                          "seconds": round(p.seconds, 2)}
        log(f"  module {p.module:<10} {p.method:<10} {p.space:>10,} cases  {'PROVED' if p.ok else 'NOT PROVED'}")
    asserts = []
    if all(m["ok"] for m in mods.values()):
        open_mods = [m for m in s.order if s.modules[m].open]
        for a in s.asserts:
            r = S.prove_assert(s, a, limit=assert_limit)
            dep = [m for m in r.opened if s.modules[m].open]
            scope = ("for any weights of " + ", ".join(open_mods)) if open_mods and not dep else \
                    ("for these weights of " + ", ".join(dep)) if dep else "always"
            asserts.append({"name": a.name, "text": a.text, "ok": r.ok, "scope": scope, "cases": r.cases,
                            "method": r.method, "seconds": round(r.seconds, 2)})
            log(f"  assert {a.name:<16} {'PROVED' if r.ok else 'NOT PROVED'}  ({scope})")
    return mods, asserts


# -- outputs (regenerated byte for byte by recheck) ---------------------------------------------------------------

def _header(prog, name: str) -> str:
    from . import cexport as cx
    from .codec import input_labels, output_labels
    t = cx.io_type(prog)
    n = cx._cident(name)
    ins, outs = input_labels(prog), output_labels(prog)
    lines = [f"/* generated by ganglion build ({prog.name}) - do not edit */",
             f"#ifndef GN_{n.upper()}_H", f"#define GN_{n.upper()}_H", "#include <stdint.h>", "",
             f"/* x[{len(ins)}]: inputs, then the current state (enums one-hot, bools 0/1):"]
    lines += [f" *   x[{i}] {lab}" for i, lab in enumerate(ins)]
    lines += [f" * y[{len(outs)}]: outputs, then the next state (feed it back as the state next step):"]
    lines += [f" *   y[{i}] {lab}" for i, lab in enumerate(outs)]
    lines += [" */",
              f"void {n}_net(const {t} *x, {t} *y);    /* the proved network */",
              f"void {n}_rules(const {t} *x, {t} *y);  /* the rules as if/else (reference) */",
              "", "#endif", ""]
    return "\n".join(lines)


def program_outputs(prog, net, table: bool) -> dict:
    from .cexport import module_c
    name = prog.name
    out = {f"{name}.json": _net_bytes(net),
           f"{name}.h": _header(prog, name).encode("utf-8"),
           f"{name}.c": (f'#include "{name}.h"\n' + module_c(prog, net, name)).encode("utf-8")}
    if table:
        from .table import best_table
        out[f"{name}.gnt"] = best_table(prog, net)
        out.update(_runtime_files())
    return out


def system_outputs(s, nets, table: bool) -> dict:
    from . import system as S
    out = {f"weights/{m}.json": _net_bytes(s.modules[m].raw_net if s.modules[m].open else nets[m])
           for m in s.order}
    out[f"{s.name}.c"] = S.system_c(s, nets).encode("utf-8")
    if table:
        out[f"{s.name}_table.c"] = S.system_c(s, nets, table=True).encode("utf-8")
        out.update({f"{m}.gnt": data for m, data in S.module_tables(s, nets).items()})
        out.update(_runtime_files())
    return out


def _write(out_dir: str, files: dict) -> dict:
    hashes = {}
    for rel, data in files.items():
        p = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
        hashes[rel] = digest(data, text=not rel.endswith(".gnt"))
    return hashes


# -- authors ------------------------------------------------------------------------------------------------------

def _author(spec, model, effort):
    from . import fixloop as F
    return F.make_author(spec, model, effort)


def _ai_loop(target, args, log, workdir):
    from . import fixloop as F
    F.SYMBOLIC_SECONDS = args.time_limit
    author = _author(args.author, args.model, args.effort)
    log(f"  {target.name}: {author.label} writes the weights (up to {args.rounds} rounds, log {workdir})")
    net, hist = F.run_loop(target, author, rounds=args.rounds, workdir=workdir, log=lambda m: log("    " + m))
    if net is None:
        raise BuildError(f"{target.name}: not proved after {len(hist)} rounds "
                         f"({', '.join(r.status for r in hist)}); see {workdir}")
    return net, {"origin": f"ai:{author.label}", "rounds": len(hist)}


# -- build --------------------------------------------------------------------------------------------------------

def build(args, log=print) -> str:
    """Returns the certificate path; raises BuildError when something is not proved (nothing is written then)."""
    if args.file.endswith(".gns"):
        return _build_system(args, log)
    return _build_program(args, log)


def _cert(kind, src, out_dir, modules, asserts, outputs, args) -> str:
    cert = {"format": CERT_FORMAT, "ganglion": _version(), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "kind": kind, "source": {"path": _rel(src, out_dir), "sha256": file_digest(src)},
            "options": {"table": bool(args.table), "limit": args.limit, "time_limit": args.time_limit,
                        "assert_limit": getattr(args, "assert_limit", _assert_limit())},
            "modules": modules, "asserts": asserts, "outputs": outputs}
    return json.dumps(cert, ensure_ascii=False, indent=1) + "\n"


def _drop_cert(out_dir: str, name: str) -> None:
    """A failed build must not leave an earlier certificate next to new, unproved files."""
    p = os.path.join(out_dir, f"{name}.cert.json")
    if os.path.exists(p):
        os.remove(p)


def _build_program(args, log) -> str:
    from .optimize import compile_best
    prog = parse_file(args.file)
    out_dir = args.output or os.path.join("build", prog.name)
    log(f"build {prog.name} ({args.file})")
    _drop_cert(out_dir, prog.name)
    from .symbolic import _space
    if _space(prog) > args.limit:  # before any weights are written: say now what the proof will need
        _need_solvers(_space(prog), args.limit)
    if args.net:
        if len(args.net) != 1 or "=" in args.net[0]:
            raise BuildError("a .gn takes one --net FILE.json")
        net, info = Network.load(args.net[0]), {"origin": "given"}
    elif args.author == "compiler":
        log("  the compiler writes the weights")
        net, info = compile_best(prog), {"origin": "compiler"}
    else:
        from . import fixloop as F
        wd = os.path.join(out_dir, "ai_log")
        net, info = _ai_loop(F.ProgramTarget(args.file), args, log, wd)
    proof = prove_rules(prog, net, args.limit, args.time_limit)
    log(f"  {proof['method']}: {proof['detail']}")
    if not proof["ok"]:
        raise BuildError(f"{prog.name}: NOT PROVED - no outputs, no certificate")
    files = program_outputs(prog, net, args.table)
    os.makedirs(out_dir, exist_ok=True)
    hashes = _write(out_dir, files)
    modules = {prog.name: {"source": {"path": _rel(args.file, out_dir), "sha256": file_digest(args.file)},
                           "weights": {"path": f"{prog.name}.json", "sha256": hashes[f"{prog.name}.json"]},
                           **info, "neurons": net.neuron_count(), "layers": len(net.hidden_sizes()),
                           "proof": proof}}
    cert_path = os.path.join(out_dir, f"{prog.name}.cert.json")
    with open(cert_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(_cert("program", args.file, out_dir, modules, [], hashes, args))
    for rel in files:
        log(f"  wrote {os.path.join(out_dir, rel)}")
    log(f"PROVED: {prog.name} - certificate {cert_path}")
    return cert_path


def _build_system(args, log) -> str:
    from . import system as S
    from .optimize import compile_best
    over = {}
    for item in args.net or []:
        if "=" not in item:
            raise BuildError(f"--net expects MODULE=FILE.json for a .gns, got {item!r}")
        k, v = item.split("=", 1)
        over[k.strip()] = v.strip()
    s = S.parse_system(args.file, nets=over)
    out_dir = args.output or os.path.join("build", s.name)
    wdir = os.path.join(out_dir, "weights")
    os.makedirs(wdir, exist_ok=True)
    _drop_cert(out_dir, s.name)
    from .symbolic import _space
    for m in s.order:
        if not s.modules[m].open and _space(s.modules[m].prog) > args.limit:
            _need_solvers(_space(s.modules[m].prog), args.limit)
    log(f"build system {s.name} ({args.file}): {len(s.modules)} modules")
    paths, info = {}, {}
    for m in s.order:  # given weights, and the compiler, first; the AI then sees the other modules' weights
        mod = s.modules[m]
        if mod.net is not None:
            paths[m], info[m] = mod.net_path, {"origin": "given"}
        elif not mod.open and args.author == "compiler":
            log(f"  {m}: the compiler writes the weights")
            p = os.path.join(wdir, f"{m}.json")
            compile_best(mod.prog).save(p)
            paths[m], info[m] = p, {"origin": "compiler"}
        elif mod.open and args.author == "compiler":
            raise BuildError(f"open module {m} has no weights: give --net {m}=FILE.json or an AI --author")
    for m in s.order:
        if m in paths:
            continue
        from . import fixloop as F
        net, info[m] = _ai_loop(F.SystemTarget(args.file, m, nets=paths), args, log,
                                os.path.join(out_dir, "ai_log", m))
        p = os.path.join(wdir, f"{m}.json")
        net.save(p)
        paths[m] = p
    s = S.parse_system(args.file, nets=paths)
    nets = S.compile_modules(s)
    mods, asserts = _system_proofs(s, nets, args.limit, args.time_limit, args.assert_limit, log)
    bad = [m for m, p in mods.items() if not p["ok"]] + [a["name"] for a in asserts if not a["ok"]]
    if bad:
        raise BuildError(f"system {s.name}: NOT PROVED ({', '.join(bad)}) - no outputs, no certificate")
    files = system_outputs(s, nets, args.table)
    hashes = _write(out_dir, files)
    modules = {}
    for m in s.order:
        mod = s.modules[m]
        net = mod.raw_net if mod.open else nets[m]
        modules[m] = {"source": {"path": _rel(mod.path, out_dir), "sha256": file_digest(mod.path)},
                      "weights": {"path": f"weights/{m}.json", "sha256": hashes[f"weights/{m}.json"]},
                      **info[m], "open": mod.open, "neurons": net.neuron_count(),
                      "layers": len(net.hidden_sizes()), "proof": mods[m]}
    cert_path = os.path.join(out_dir, f"{s.name}.cert.json")
    with open(cert_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(_cert("system", args.file, out_dir, modules, asserts, hashes, args))
    log(f"  wrote {len(files)} files to {out_dir}")
    log(f"PROVED: system {s.name}, {len(mods)} modules, {len(asserts)} asserts - certificate {cert_path}")
    return cert_path


# -- recheck ------------------------------------------------------------------------------------------------------

def recheck(cert_path: str, log=print) -> bool:
    """Re-check a certificate from scratch.  True when every hash matches, every proof holds again and every
    output regenerates to the same bytes."""
    with open(cert_path, encoding="utf-8") as f:
        cert = json.load(f)
    if cert.get("format") != CERT_FORMAT:
        log(f"not a {CERT_FORMAT} certificate")
        return False
    base = os.path.dirname(os.path.abspath(cert_path))
    at = lambda rel: os.path.normpath(os.path.join(base, rel))  # noqa: E731
    ok = True

    def same(label, path, want):
        nonlocal ok
        if not os.path.exists(path):
            log(f"  MISSING   {label}: {path}")
            ok = False
            return
        got = file_digest(path)
        log(f"  {'ok' if got == want else 'CHANGED':<9} {label}")
        ok &= got == want

    opt = cert["options"]
    log(f"recheck {cert['kind']} certificate {cert_path} (made by ganglion {cert['ganglion']}, {cert['created']})")
    log("hashes:")
    same("source " + cert["source"]["path"], at(cert["source"]["path"]), cert["source"]["sha256"])
    for m, d in cert["modules"].items():
        if cert["kind"] == "system":
            same(f"{m} source", at(d["source"]["path"]), d["source"]["sha256"])
        same(f"{m} weights", at(d["weights"]["path"]), d["weights"]["sha256"])
    if not ok:
        log("NOT VALID: the files are not the ones that were proved")
        return False
    log("proofs (again, from scratch):")
    if cert["kind"] == "program":
        (m, d), = cert["modules"].items()
        prog = parse_file(at(cert["source"]["path"]))
        net = Network.load(at(d["weights"]["path"]))
        p = prove_rules(prog, net, opt["limit"], opt["time_limit"])
        log(f"  module {m:<10} {p['method']:<10} {p['cases']:>10,} cases  {'PROVED' if p['ok'] else 'NOT PROVED'}")
        ok &= p["ok"]
        files = program_outputs(prog, net, opt["table"])
    else:
        from . import system as S
        s = S.parse_system(at(cert["source"]["path"]), nets={m: at(d["weights"]["path"])
                                                              for m, d in cert["modules"].items()})
        nets = S.compile_modules(s)
        mods, asserts = _system_proofs(s, nets, opt["limit"], opt["time_limit"], opt["assert_limit"], log)
        ok &= all(p["ok"] for p in mods.values()) and all(a["ok"] for a in asserts)
        ok &= len(asserts) == len(cert["asserts"])
        files = system_outputs(s, nets, opt["table"])
    log("outputs (regenerated from the weights):")
    if set(files) != set(cert["outputs"]):
        log(f"  DIFFERENT file set: {sorted(set(files) ^ set(cert['outputs']))}")
        ok = False
    for rel, data in sorted(files.items()):
        regen = digest(data, text=not rel.endswith(".gnt"))
        want = cert["outputs"].get(rel)
        shipped = os.path.join(base, rel)
        on_disk = file_digest(shipped) if os.path.exists(shipped) else None
        good = regen == want == on_disk
        log(f"  {'ok' if good else 'MISMATCH':<9} {rel}" + ("" if good else
            f"  (regenerated {'=' if regen == want else '!='} certificate, file on disk "
            f"{'missing' if on_disk is None else '=' if on_disk == want else '!='} certificate)"))
        ok &= good
    log("VALID: everything re-proved and regenerated identically" if ok else "NOT VALID")
    return ok
