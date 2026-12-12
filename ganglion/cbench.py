"""Check and time the exported C (cexport.py) on this machine.

Vectors: every case when there are few, else corners and random points (infer._sample).  The expected
outputs come from the interpreter.  Both C functions must match them on every vector before anything
is timed.  Timing (x86, rdtsc): for each vector the fastest of R calls (so noise is removed and what is
left is the cost of that input), then the mean and the max over vectors, and the spread max - min.
A branch-free function should show max == min; an if/else chain shows the cost of its worst path."""
from __future__ import annotations

import itertools
import os
import subprocess
import tempfile

from .ast import domain
from .cexport import _cident, io_type, module_c
from .codec import encode, encode_outputs, input_labels, output_labels
from .interp import step

HARNESS = r"""
#include <stdio.h>
#include <stdint.h>
#include <x86intrin.h>
typedef %(T)s T;
void %(N)s_net(const T *x, T *y);
void %(N)s_rules(const T *x, T *y);
#define NV %(NV)d
#define NI %(NI)d
#define NO %(NO)d
static const T X[NV][NI] = {%(X)s};
static const T Y[NV][NO] = {%(Y)s};
typedef void (*fn)(const T *, T *);
static uint64_t best[NV];
static void timeit(fn f, const char *tag, int reps) {
    T y[NO];
    uint64_t over = (uint64_t)-1;
    for (int r = 0; r < 1000; r++) {
        _mm_lfence(); uint64_t a = __rdtsc(); _mm_lfence(); uint64_t b = __rdtsc(); _mm_lfence();
        if (b - a < over) over = b - a;
    }
    for (int i = 0; i < NV; i++) best[i] = (uint64_t)-1;
    for (int r = 0; r < reps; r++)
        for (int i = 0; i < NV; i++) {
            _mm_lfence(); uint64_t a = __rdtsc(); _mm_lfence();
            f(X[i], y);
            _mm_lfence(); uint64_t b = __rdtsc(); _mm_lfence();
            uint64_t d = b - a > over ? b - a - over : 0;
            if (d < best[i]) best[i] = d;
        }
    uint64_t mn = (uint64_t)-1, mx = 0; double sum = 0;
    for (int i = 0; i < NV; i++) { if (best[i] < mn) mn = best[i]; if (best[i] > mx) mx = best[i]; sum += best[i]; }
    uint64_t t0 = __rdtsc();
    for (int r = 0; r < reps; r++) for (int i = 0; i < NV; i++) f(X[i], y);
    uint64_t t1 = __rdtsc();
    printf("%%s mean %%.1f min %%llu max %%llu loop %%.1f\n", tag, sum / NV,
           (unsigned long long)mn, (unsigned long long)mx, (double)(t1 - t0) / ((double)reps * NV));
}
int main(void) {
    T y[NO];
    int bad_net = 0, bad_rules = 0;
    for (int i = 0; i < NV; i++) {
        %(N)s_net(X[i], y);
        for (int j = 0; j < NO; j++) if (y[j] != Y[i][j]) { bad_net++; if (bad_net < 4) printf("net wrong at %%d out %%d: %%lld != %%lld\n", i, j, (long long)y[j], (long long)Y[i][j]); break; }
        %(N)s_rules(X[i], y);
        for (int j = 0; j < NO; j++) if (y[j] != Y[i][j]) { bad_rules++; if (bad_rules < 4) printf("rules wrong at %%d out %%d: %%lld != %%lld\n", i, j, (long long)y[j], (long long)Y[i][j]); break; }
    }
    printf("vectors %%d bad_net %%d bad_rules %%d\n", NV, bad_net, bad_rules);
    if (bad_net || bad_rules) return 1;
    timeit(%(N)s_net, "net", %(R)d);
    timeit(%(N)s_rules, "rules", %(R)d);
    return 0;
}
"""


def _write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def vectors(prog, max_all: int = 4096, n: int = 2000):
    vs = prog.inputs + prog.states
    space = 1
    for v in vs:
        space *= len(domain(v.type)) if space <= max_all else 1
    if space <= max_all:
        pts = [dict(zip([v.name for v in vs], c)) for c in itertools.product(*(domain(v.type) for v in vs))]
    else:
        from .infer import _sample
        pts = _sample(prog, n, seed=1)
    X, Y = [], []
    names_in = {v.name for v in prog.inputs}
    for p in pts:
        inp = {k: p[k] for k in names_in}
        st = {v.name: p[v.name] for v in prog.states}
        o, s = step(prog, inp, st)
        X.append([int(a) for a in encode(prog, inp, st)])
        Y.append([int(a) for a in encode_outputs(prog, o, s)])
    return X, Y


def _arr(rows, t):
    suf = "LL" if t == "int64_t" else ""
    return ",".join("{" + ",".join(f"{v}{suf}" for v in r) + "}" for r in rows)


def run(prog, net, gcc: str = "gcc", opt: str = "-O2", reps: int = 30, workdir: str = None,
        hybrid_parts=None, source: str = None) -> dict:
    name = _cident(prog.name)
    t = io_type(prog)
    X, Y = vectors(prog)
    d = workdir or tempfile.mkdtemp(prefix="gncb_")
    mod = os.path.join(d, f"{name}.c")
    har = os.path.join(d, f"{name}_bench.c")
    exe = os.path.join(d, "gnb.exe")  # Windows asks for admin rights for names with "patch", "setup", ...
    _write(mod, source or module_c(prog, net, name, hybrid_parts))
    _write(har, HARNESS % dict(T=t, N=name, NV=len(X), NI=len(input_labels(prog)),
                                        NO=len(output_labels(prog)), X=_arr(X, t), Y=_arr(Y, t), R=reps))
    c = subprocess.run([gcc, opt, "-msse2", "-o", exe, mod, har], capture_output=True, text=True)
    if c.returncode:
        raise RuntimeError(f"C compile failed in {d}: " + c.stderr[-2000:])
    p = subprocess.run([exe], capture_output=True, text=True)
    res = {"vectors": len(X), "out": p.stdout, "code": p.returncode, "dir": d}
    for line in p.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] in ("net", "rules"):
            res[parts[0]] = {parts[i]: float(parts[i + 1]) for i in range(1, len(parts) - 1, 2)}
    return res
