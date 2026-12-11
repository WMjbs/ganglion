"""Certificates in the spec's format `ganglion-cert/2` (docs/spec.md §9): what holds, and evidence a small
independent checker can confirm without this code.

    ganglion certify ROOT.gnv|ROOT.gns -o DIR

Evidence:
  module   - "exhaustive" (the checker compares every case) or "solver" (CP-SAT + Z3; the checker reports it as
             not checked by itself).  Compiled networks are written to DIR/nets/ so the claim has a file.
  assert   - the opened modules of the abstraction (the checker enumerates it).
  always   - holds: every explored node (closed-loop state + monitor states), an inductive invariant;
             fails: a trace.
  respond  - holds: every explored node with pend/cnt and a rank (longest counted chain from it), plus a witness
             trace that reaches the worst wait; fails: a lasso (prefix + cycle) or a trace past `within`."""
from __future__ import annotations

import gzip
import json
import os
import time

import numpy as np

from . import system as S
from . import temporal as T
from .ast import IntT
from .build import file_digest

FORMAT = "ganglion-cert/2"
EXHAUSTIVE_MAX = 10_000_000  # module cases a checker compares one by one; past it, a box tree
SPEC = "1.0-draft"


def _val(t, idx):
    """Value index (the explorer's) -> spec value: int as itself, bool 0/1, enum its 0-based position."""
    return idx + t.lo if isinstance(t, IntT) else idx


def _write_nodes(path: str, header: list, cols: list) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        f.write(",".join(header) + "\n")
        if cols:
            np.savetxt(f, np.stack([np.asarray(c, dtype=np.int64) for c in cols], 1), fmt="%d", delimiter=",")


class _Certifier:
    def __init__(self, root: str, out: str, assert_limit: int, log):
        self.root, self.out, self.log = os.path.abspath(root), os.path.abspath(out), log
        self.assert_limit = assert_limit
        os.makedirs(self.out, exist_ok=True)
        self.files, self.claims, self.unproved = {}, [], []

    def rel(self, p: str) -> str:
        """Relative to the certificate's folder (absolute when on another drive)."""
        try:
            return os.path.relpath(os.path.abspath(p), self.out).replace(os.sep, "/")
        except ValueError:
            return os.path.abspath(p).replace(os.sep, "/")

    def add_file(self, p: str) -> str:
        r = self.rel(p)
        self.files[r] = file_digest(p)
        return r

    # ------------------------------------------------------------------ system
    def system(self, s) -> None:
        self.add_file(s.path)
        for m in s.order:
            mod = s.modules[m]
            self.add_file(mod.path)
            if mod.net_path:
                self.add_file(mod.net_path)
        nets = S.compile_modules(s)
        for p in S.prove(s, nets, limit=None):
            mod = s.modules[p.module]
            if mod.open:
                continue
            if not p.ok:
                self.unproved.append(f"module {p.module}: {p.detail}")
                continue
            if mod.net_path:
                net_file = self.rel(mod.net_path)
            else:
                os.makedirs(os.path.join(self.out, "nets"), exist_ok=True)
                path = os.path.join(self.out, "nets", f"{p.module}.json")
                nets[p.module].save(path)
                net_file = self.add_file(path)
            claim = {"kind": "module", "module": p.module, "net": net_file, "evidence": "exhaustive"}
            if p.space > EXHAUSTIVE_MAX:  # too many cases for a checker to compare: a box tree, else the solvers
                from .boxcert import certify_module
                os.makedirs(os.path.join(self.out, "boxes"), exist_ok=True)
                path = os.path.join(self.out, "boxes", f"{p.module}.boxes.gz")
                n = certify_module(mod.prog, nets[p.module], path)
                if n is None:
                    claim["evidence"] = "solver"
                else:
                    claim.update(evidence="boxes", boxes=self.add_file(path))
                    self.log(f"  module {p.module}: {n:,} boxes")
            self.claims.append(claim)
        for a in s.asserts:
            r = S.prove_assert(s, a, limit=self.assert_limit)
            if r.ok:
                claim = {"kind": "assert", "name": a.name, "opened": r.opened, "method": r.method}
                big = S._space_of(s, a, set(r.opened)) > EXHAUSTIVE_MAX
                if big and not any(s.modules[m].open for m in r.opened):  # a box tree a checker can walk
                    from .assertbox import certify_assert
                    os.makedirs(os.path.join(self.out, "boxes"), exist_ok=True)
                    path = os.path.join(self.out, "boxes", f"assert_{a.name}.boxes.gz")
                    n = certify_assert(s, a, r.opened, path)
                    if n is not None:
                        claim.update(method="boxes", boxes=self.add_file(path))
                        self.log(f"  assert {a.name}: {n:,} boxes")
                self.claims.append(claim)
            else:
                self.unproved.append(f"assert {a.name}: {r.note or 'counterexample'}")
            self.log(f"  assert {a.name}: {'proved' if r.ok else 'NOT proved'} (opened {', '.join(r.opened)})")

    # ------------------------------------------------------------------ closed loop
    def loop(self, h) -> None:
        self.add_file(h.path)
        for e, prog in h.envs.items():
            self.add_file(self._env_path(h, e))
        loop = T.Loop(h)
        explored = loop.explore()
        R = explored[0]
        state_names = [f"{m}.{v.name}" for m, v in loop.state_vars]
        state_types = [v.type for _, v in loop.state_vars]
        free_types = [t for _, t in loop.free]
        F = loop.F

        def free_values(edges):
            out = []
            for e in edges:
                f = int(e) % F
                out.append([int(_val(t, int(col[f]))) for t, col in zip(free_types, loop.free_idx)])
            return out

        for p in h.props:
            r = T.prove_property(loop, explored, p)
            ev = r.evidence or {}
            claim = {"kind": p.kind, "name": p.name, "holds": bool(r.ok)}
            if p.kind == "always" and r.ok:
                claim["nodes"] = self._nodes(p, loop, R, ev, state_names, state_types, None)
            elif p.kind == "always":
                claim["trace"] = free_values(r.trace)
            elif "cycle" in ev:
                claim.update(worst=None, trace=free_values(ev["prefix"]), cycle=free_values(ev["cycle"]))
            else:
                claim["worst"] = r.bound
                claim["witness" if r.ok else "trace"] = free_values(r.trace or [])
                if r.ok:
                    claim["nodes"] = self._nodes(p, loop, R, ev, state_names, state_types, ev)
            self.claims.append(claim)
            self.log(f"  {p.kind} {p.name}: {'holds' if r.ok else 'fails'}"
                     + (f", worst {r.bound}" if p.kind == "respond" and r.bound is not None else ""))

    @staticmethod
    def _env_path(h, e):
        import re
        with open(h.path, encoding="utf-8") as f:
            src = S._strip_comments(f.read())
        m = re.search(rf"^\s*env\s+{e}(?:\s*=\s*(\S+))?\s*$", src, re.M)
        p = (m.group(1) if m and m.group(1) else e + ".gn")
        return p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(h.path)), p)

    def _nodes(self, p, loop, R, ev, state_names, state_types, resp) -> str:
        rr, mon = ev["r"], ev["mon"]
        nodes, M = rr["nodes"], rr["M"]
        s_idx, mkey = nodes // M, nodes % M
        cols = [_val(t, c) for t, c in zip(state_types, loop.unpack(R[s_idx]))]
        mcols = rr["unpack"](mkey) if M > 1 else []
        header = state_names + [f"mon{i + 1}" for i in range(len(mon.radix))]
        cols += list(mcols[:len(mon.radix)])
        if resp is not None:
            pend, cnt = mcols[len(mon.radix)], mcols[len(mon.radix) + 1]
            rank = np.zeros(nodes.size, dtype=np.int64)
            cn, height = resp["cn"], resp["height"]
            hit = cnt.astype(bool)
            rank[hit] = height[np.searchsorted(cn, nodes[hit])]
            header += ["pend", "cnt", "rank"]
            cols += [pend, cnt, rank]
        name = f"{p.name}.nodes.csv.gz"
        path = os.path.join(self.out, name)
        _write_nodes(path, header, cols)
        return self.add_file(path)

    def write(self) -> str:
        cert = {"format": FORMAT, "spec": SPEC, "root": self.rel(self.root),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "files": self.files, "claims": self.claims,
                "unproved": self.unproved}
        path = os.path.join(self.out, "cert.json")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(cert, f, ensure_ascii=False, indent=1)
            f.write("\n")
        return path


def certify(root: str, out: str, assert_limit: int = S.ASSERT_LIMIT, log=print) -> str:
    c = _Certifier(root, out, assert_limit, log)
    if root.endswith(".gnv"):
        h = T.parse_harness(root)
        c.system(h.sys)
        c.loop(h)
    else:
        c.system(S.parse_system(root))
    return c.write()
