"""Weight tables (.gnt): a network as data for the fixed executor (ganglion/runtime/gn_exec.c).

The layout is described in ganglion/runtime/gn_exec.h.  `to_table` refuses a network the executor could not run exactly:
every weight must fit the element size, and (where it can be shown) every unit's value must fit int64, the
executor's word.  The interface hash ties a table to its module's unit labels, so a table for one module cannot be
loaded into another module's slot."""
from __future__ import annotations

import struct
import zlib

import numpy as np

from .network import Layer, Network

MAGIC = b"GNT1"
VERSION = 1
I32 = (1 << 31) - 1
I63 = (1 << 63) - 1


def interface_hash(input_labels, output_labels) -> int:
    text = "in:" + ",".join(input_labels) + "|out:" + ",".join(output_labels)
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


ACC32 = 0x10


def to_table(net: Network, elem: int = None, acc32: bool = False, sparse=False) -> bytes:
    """The table bytes.  elem = 4 or 8 bytes per weight (default: 4 when every weight fits int32).
    acc32: the executor accumulates in 32 bits - exact only when every unit's value fits int32 on every input,
    which the caller must have shown (exact_fits(..., bits=31)); needs 4-byte weights.
    sparse: False (dense layers), True (every layer stores only its nonzero weights) or "auto" (a layer is
    sparse when that means fewer multiply-adds than half of dense).  Run time depends on the table only."""
    vals = [int(v) for L in net.layers for a in (L.W, L.b) for v in a.flat]
    big = max((abs(v) for v in vals), default=0)
    if elem is None:
        elem = 4 if big <= I32 else 8
    if elem == 4 and big > I32:
        raise ValueError(f"a weight ({big}) does not fit int32: use 8-byte elements")
    if big > I63:
        raise ValueError(f"a weight ({big}) does not fit int64")
    if acc32 and elem != 4:
        raise ValueError("32-bit accumulation needs 4-byte weights")
    if net.layers[-1].relu:
        raise ValueError("last layer must be linear")
    for L in net.layers:
        if L.W.shape[0] > 1024:
            raise ValueError("a layer is wider than the executor's 1024 units")
    fmt = "<i" if elem == 4 else "<q"
    body = bytearray()
    for L in net.layers:
        rows, cols = L.W.shape
        nnz = int((L.W != 0).sum())
        sp = bool(sparse) if sparse != "auto" else nnz * 2 < rows * cols
        body += struct.pack("<HHBB2x", rows, cols, int(L.relu), int(sp))
        if not sp:
            for v in L.W.flat:
                body += struct.pack(fmt, int(v))
            for v in L.b.flat:
                body += struct.pack(fmt, int(v))
            continue
        for v in L.b.flat:
            body += struct.pack(fmt, int(v))
        for r in range(rows):
            cs = [c for c in range(cols) if L.W[r, c] != 0]
            body += struct.pack("<I", len(cs))
            for c in cs:
                body += struct.pack(fmt, int(L.W[r, c]))
            idx = struct.pack(f"<{len(cs)}H", *cs)
            body += idx + bytes(-len(idx) % 4)
    total = 20 + len(body) + 4
    head = MAGIC + struct.pack("<BBHHHII", VERSION, elem | (ACC32 if acc32 else 0), len(net.layers), len(net.input_labels),
                               len(net.output_labels), total,
                               interface_hash(net.input_labels, net.output_labels))
    data = head + bytes(body)
    return data + struct.pack("<I", zlib.crc32(data) & 0xFFFFFFFF)


def from_table(data: bytes, input_labels, output_labels) -> Network:
    """Read a table back (labels come from the module; the interface hash must match them)."""
    if data[:4] != MAGIC:
        raise ValueError("not a Ganglion table")
    version, elem, n_layers, n_in, n_out, total, iface = struct.unpack("<BBHHHII", data[4:20])
    if version != VERSION or elem not in (4, 8, 4 | ACC32) or total != len(data):
        raise ValueError("bad table header")
    elem &= 0x0F
    if (zlib.crc32(data[:-4]) & 0xFFFFFFFF) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("CRC mismatch")
    if iface != interface_hash(input_labels, output_labels):
        raise ValueError("table is for another module (interface mismatch)")
    fmt, off, layers = ("<i" if elem == 4 else "<q"), 20, []
    for _ in range(n_layers):
        rows, cols, relu, sp = struct.unpack("<HHBB2x", data[off:off + 8])
        off += 8
        if not sp:
            W = np.array(struct.unpack(f"<{rows * cols}{fmt[1]}", data[off:off + rows * cols * elem]),
                         dtype=np.int64).reshape(rows, cols)
            off += rows * cols * elem
        b = np.array(struct.unpack(f"<{rows}{fmt[1]}", data[off:off + rows * elem]), dtype=np.int64)
        off += rows * elem
        if sp:
            W = np.zeros((rows, cols), dtype=np.int64)
            for r in range(rows):
                n, = struct.unpack("<I", data[off:off + 4])
                off += 4
                ws = struct.unpack(f"<{n}{fmt[1]}", data[off:off + n * elem])
                off += n * elem
                cs = struct.unpack(f"<{n}H", data[off:off + 2 * n])
                off += 2 * n + (-2 * n) % 4
                for c, v in zip(cs, ws):
                    W[r, c] += v
        layers.append(Layer(W, b, bool(relu)))
    return Network(list(input_labels), list(output_labels), layers)


def exact_fits_int64(prog, net, limit: int = 1_000_000):
    return exact_fits(prog, net, limit, bits=63)


def exact_fits(prog, net, limit: int = 1_000_000, bits: int = 63):
    """(True/False/None, detail): does every unit's exact value stay inside +-(2^bits - 1) on every declared
    input (bits=63: int64, the executor's word; bits=31: int32, for 32-bit accumulation)?
    Shown by interval arithmetic, or by exact evaluation of every case when there are at most `limit`.
    None when neither can show it (the table is still exact if it does; the proof did not cover it)."""
    from .cexport import net_bounds
    top = (1 << bits) - 1
    worst, _ = net_bounds(prog, net)
    if worst <= top:
        return True, f"interval bound fits {bits + 1} bits"
    from .symbolic import _space
    if _space(prog) > limit:
        return None, f"interval bound 2^{worst.bit_length() - 1}; too many cases to evaluate exactly"
    from .codec import encode
    from .verify import _cases
    n_in = len(prog.inputs)
    rows = []
    for case in _cases(prog, limit, 0, 0)[2]:
        inputs = {v.name: x for v, x in zip(prog.inputs, case[:n_in])}
        state = {v.name: x for v, x in zip(prog.states, case[n_in:])}
        rows.append(encode(prog, inputs, state))
    h = np.array(rows, dtype=object)
    peak = 0
    for L in net.layers:
        h = h.dot(L.W.astype(object).T) + L.b.astype(object)
        peak = max(peak, int(np.abs(h).max()) if h.size else 0)
        if L.relu:
            h = np.where(h > 0, h, 0)
    return (peak <= top), f"exact peak 2^{max(peak, 1).bit_length() - 1} over all cases"


def best_table(prog, net, limit: int = 1_000_000) -> bytes:
    """32-bit accumulation when it is shown exact (much faster on 32-bit cores), else 64-bit."""
    small = all(abs(int(v)) <= I32 for L in net.layers for a in (L.W, L.b) for v in a.flat)
    fits = small and exact_fits(prog, net, limit, bits=31)[0] is True
    return to_table(net, elem=4 if fits else None, acc32=fits, sparse="auto")


def c_array(name: str, data: bytes) -> str:
    lines = [f"static const uint8_t {name}[{len(data)}] __attribute__((aligned(4))) = {{"]
    for i in range(0, len(data), 16):
        lines.append("    " + ", ".join(f"0x{x:02x}" for x in data[i:i + 16]) + ",")
    lines.append("};")
    return "\n".join(lines)
