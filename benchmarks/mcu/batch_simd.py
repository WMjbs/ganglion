"""Batch experiment: n instances per call, SoA layout, same loop for network and rules; gcc -O3 -mavx2."""
import os, re, subprocess, sys, json, tempfile
G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path.insert(0, G)
from ganglion.parser import parse_file
from ganglion import cexport
from ganglion.cexport import _cident, io_type, _FDIV
from ganglion.cbench import vectors
from ganglion.codec import input_labels, output_labels
GCC = os.environ.get("GANGLION_GCC", "gcc")

def body(fn_src):
    a = fn_src.index("{\n") + 2; b = fn_src.rindex("}")
    return fn_src[a:b]

def soa(code):
    code = re.sub(r"\bx\[(\d+)\]", r"X[\1*N+k]", code)
    return re.sub(r"\by\[(\d+)\]", r"Y[\1*N+k]", code)

H = r"""
#include <stdio.h>
#include <stdint.h>
#include <x86intrin.h>
typedef %(T)s T;
#define N %(NV)d
%(FDIV)s
%(LOGIC)s
__attribute__((noinline)) void net_b(const T *restrict X, T *restrict Y) { for (int k = 0; k < N; k++) { %(NET)s } }
__attribute__((noinline)) void rules_b(const T *restrict X, T *restrict Y) { for (int k = 0; k < N; k++) { %(RULES)s } }
static T X[%(NI)d*N], Y[%(NO)d*N], E[%(NO)d*N];
static const T XA[N][%(NI)d] = {%(XA)s};
static const T YA[N][%(NO)d] = {%(YA)s};
int main(void) {
  for (int k = 0; k < N; k++) { for (int i = 0; i < %(NI)d; i++) X[i*N+k] = XA[k][i]; for (int j = 0; j < %(NO)d; j++) E[j*N+k] = YA[k][j]; }
  int bad = 0;
  int badn = 0, badr = 0;
  net_b(X, Y); for (int i = 0; i < %(NO)d*N; i++) { if (Y[i] != E[i] && badn < 3) printf("net i=%%d got %%ld want %%ld ", i, (long)Y[i], (long)E[i]); badn += Y[i] != E[i]; }
  rules_b(X, Y); for (int i = 0; i < %(NO)d*N; i++) { if (Y[i] != E[i] && badr < 3) printf("rules i=%%d got %%ld want %%ld ", i, (long)Y[i], (long)E[i]); badr += Y[i] != E[i]; }
  bad = badn + badr; printf("badn %%d badr %%d ", badn, badr);
  double best[2] = {1e30, 1e30};
  for (int r = 0; r < 200; r++) {
    uint64_t a = __rdtsc(); net_b(X, Y); uint64_t b = __rdtsc(); rules_b(X, Y); uint64_t c = __rdtsc();
    if ((double)(b - a) < best[0]) best[0] = (double)(b - a);
    if ((double)(c - b) < best[1]) best[1] = (double)(c - b);
  }
  printf("bad %%d net %%.2f rules %%.2f\n", bad, best[0] / N, best[1] / N);
  return 0;
}
"""

def run(f, flags):
    p = parse_file(f); inner, keys, inet = cexport.hybrid(p)
    name = _cident(p.name); t = io_type(p)
    src = cexport.hybrid_net_c(p, inner, keys, inet, name, t)
    # logic function stays a static inline; the net wrapper body goes in the loop
    logic_end = src.index(f"void {name}_net(")
    logic = ""
    lbody = re.sub(r"(?<![A-Za-z0-9_])x\[", "a[", body(src[:logic_end]))
    wrap = body(src[logic_end:])
    wrap = re.sub(r"\s*\w+_logic\(a, y\);", "", wrap)
    if "_logic(a, b)" in wrap:
        return {"error": "wide inner type"}
    netb = soa(wrap + lbody)
    rules = soa(body(cexport.rules_c(p, name, t)))
    X, Y = vectors(p, n=1024)
    X, Y = X[:1024], Y[:1024]
    arr = lambda rows: ",".join("{" + ",".join(f"{v}{'LL' if t=='int64_t' else ''}" for v in r) + "}" for r in rows)
    d = tempfile.mkdtemp(prefix="gnbatch_")
    c = os.path.join(d, "b.c"); exe = os.path.join(d, "gnb.exe")
    open(c, "w").write(H % dict(T=t, NV=len(X), NI=len(X[0]), NO=len(Y[0]), FDIV=_FDIV, LOGIC=logic, NET=netb, RULES=rules, XA=arr(X), YA=arr(Y)))
    r = subprocess.run([GCC, *flags, "-o", exe, c], capture_output=True, text=True)
    if r.returncode: return {"error": r.stderr[-500:], "dir": d}
    out = subprocess.run([exe], capture_output=True, text=True).stdout
    o = out.split()[-6:]
    return {"bad": int(o[1]), "net": float(o[3]), "rules": float(o[5]), "log": out[:400]}

import glob
files = sorted(glob.glob(G + "/examples/*.gn")) + sorted(glob.glob(G + "/benchmarks/problems/*/*.gn"))
for f in files:
    if not re.search(r"(?m)^[ \t]*ganglion[ \t]", open(f, encoding="utf-8").read()):
        continue
    row = {"p": os.path.basename(f)[:-3]}
    for tag, flags in (("o2", ["-O2", "-msse2"]), ("avx2", ["-O3", "-mavx2", "-mfma"])):
        try: row[tag] = run(f, flags)
        except Exception as e: row[tag] = {"error": repr(e)[:200]}
    print(json.dumps(row), flush=True)
