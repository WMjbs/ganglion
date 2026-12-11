"""Work units (Algebra.simplify calls) the optimizing compiler spends per program, per visiting order.
Used to calibrate optimize.ORDER_WORK / COMPILE_WORK.  Usage: PYTHONPATH=. python benchmarks/count_work.py [cap]"""
import glob, sys, time
from ganglion import optimize as O
from ganglion.parser import parse_file

cap = int(sys.argv[1]) if len(sys.argv) > 1 else 5_000_000
orders = []
orig = O._compile_once


def once(*a, **k):
    w0 = O._SPENT[0]
    try:
        return orig(*a, **k)
    finally:
        orders.append(O._SPENT[0] - w0)


O._compile_once = once
files = sorted(glob.glob("examples/**/*.gn", recursive=True) + glob.glob("benchmarks/**/*.gn", recursive=True))
for f in files:
    try:
        prog = parse_file(f)
    except Exception:
        continue
    if not prog.rules:
        continue
    orders.clear()
    w0 = O._SPENT[0]
    t = time.time()
    try:
        net = O.compile_optimized(prog, work=cap, order_work=10**12)  # all 4 orders, to see each one's cost
        res = f"{net.neuron_count()}n"
    except O.CompileBudget:
        res = "BUDGET"
    except Exception as e:
        res = type(e).__name__
    print(f"{O._SPENT[0] - w0:>9} {time.time() - t:7.2f}s {res:>8} {orders} {f}", flush=True)
