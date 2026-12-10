"""Check and time the exported C on an emulated Cortex-M0+ (the RP2040's core), no board needed.

The module (cexport.module_c) is built with arm-none-eabi-gcc for cortex-m0plus, loaded into unicorn and
both functions are called on every vector (cbench.vectors).  Outputs must match the interpreter.

Cycles are counted per executed instruction with the Cortex-M0+ timings (ARM DDI 0484C, table 3-1), code
run from SRAM (no flash wait states):
    most instructions 1;  LDR/STR (all widths) 2;  LDM/STM/PUSH 1+N;  POP 1+N, 3+N with PC;
    B<cond> 2 taken / 1 not;  B 2;  BL 3;  BX/BLX 2;  MULS 1 (RP2040 has the single-cycle multiplier).
Library calls (64-bit multiply, division: libgcc's __aeabi_*) are counted as executed, instruction by
instruction.  The RP2040 SDK swaps 32-bit division for its hardware divider (8 cycles); not modelled here,
so divisions cost what libgcc's software routine costs - the same for the network and the rules."""
from __future__ import annotations

import os
import struct
import subprocess
import tempfile

from .cexport import _cident, io_type, module_c
from .cbench import vectors
from .codec import input_labels, output_labels

ARM_GCC = r"D:/develop/HW/RP2040/Tools/gcc-arm-none-eabi-10.3-2021.10/bin/arm-none-eabi-gcc.exe"
BASE = 0x20000000
SIZE = 0x80000
XADDR = BASE + 0x60000
YADDR = BASE + 0x61000
STACK = BASE + 0x7FF00
RET = BASE + 0x70000  # a `b .` the call returns to


def _write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def build(src: str, d: str, gcc: str = ARM_GCC, opt: str = "-O2") -> str:
    c = os.path.join(d, "m.c")
    elf = os.path.join(d, "m.elf")
    _write(c, src)
    r = subprocess.run([gcc, "-mcpu=cortex-m0plus", "-mthumb", opt, "-ffreestanding", "-nostdlib",
                        f"-Wl,-Ttext=0x{BASE:x}", "-Wl,-e,0", c, "-lgcc", "-o", elf], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("arm build failed: " + r.stderr[-2000:])
    return elf


def _symbols(elf: str) -> dict:
    from elftools.elf.elffile import ELFFile
    out = {}
    with open(elf, "rb") as f:
        e = ELFFile(f)
        for s in e.get_section_by_name(".symtab").iter_symbols():
            if s["st_info"]["type"] == "STT_FUNC":
                out[s.name] = (s["st_value"] & ~1, s["st_size"])
    return out


def _segments(elf: str):
    from elftools.elf.elffile import ELFFile
    with open(elf, "rb") as f:
        e = ELFFile(f)
        return [(seg["p_paddr"], seg.data(), seg["p_memsz"]) for seg in e.iter_segments() if seg["p_type"] == "PT_LOAD"]


_COND = {"eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"}


class _Cycles:
    def __init__(self):
        from capstone import CS_ARCH_ARM, CS_MODE_MCLASS, CS_MODE_THUMB, Cs
        self.cs = Cs(CS_ARCH_ARM, CS_MODE_THUMB + CS_MODE_MCLASS)
        self.cache = {}
        self.n = 0
        self.prev = None  # (fallthrough address, cost if taken, cost if not)

    def cost(self, uc, addr, size):
        k = self.cache.get(addr)
        if k is None:
            ins = next(self.cs.disasm(bytes(uc.mem_read(addr, size)), addr))
            m, ops = ins.mnemonic.split(".")[0], ins.op_str
            regs = ops.count(",") + 1 if "{" in ops else 0
            if m.startswith(("ldr", "str")):
                k = ("f", 2)
            elif m.startswith(("ldm", "stm")) or m == "push":
                k = ("f", 1 + regs)
            elif m == "pop":
                k = ("f", (3 if "pc" in ops else 1) + regs)
            elif m in ("bl",):
                k = ("f", 3)
            elif m in ("bx", "blx"):
                k = ("f", 2)
            elif m == "b":
                k = ("f", 2)
            elif m[:1] == "b" and m[1:] in _COND:  # beq, bne, ...
                k = ("c", 2, 1)
            elif "pc" in ops.split(",")[0] and m in ("mov", "add"):
                k = ("f", 2)
            else:
                k = ("f", 1)
            self.cache[addr] = k
        return k

    def hook(self, uc, addr, size, _):
        if self.prev is not None:
            fall, taken, not_taken = self.prev
            self.n += taken if addr != fall else not_taken
            self.prev = None
        k = self.cost(uc, addr, size)
        if k[0] == "c":
            self.prev = (addr + size, k[1], k[2])
        else:
            self.n += k[1]


def run(prog, net=None, hybrid_parts=None, opt: str = "-O2", workdir: str = None, n: int = 2000,
        source: str = None, vecs=None) -> dict:
    from unicorn import UC_ARCH_ARM, UC_HOOK_CODE, UC_MODE_MCLASS, UC_MODE_THUMB, Uc
    from unicorn.arm_const import UC_ARM_REG_LR, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_SP

    name = _cident(prog.name)
    t = io_type(prog)
    wide = t == "int64_t"
    src = source or module_c(prog, net, name, hybrid_parts)
    d = workdir or tempfile.mkdtemp(prefix="gnmcu_")
    elf = build(src, d, opt=opt)
    syms = _symbols(elf)
    X, Y = vecs or vectors(prog, n=n)
    uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB + UC_MODE_MCLASS)
    uc.mem_map(BASE, SIZE)
    for addr, data, memsz in _segments(elf):
        uc.mem_write(addr, data + bytes(memsz - len(data)))
    uc.mem_write(RET, b"\xfe\xe7")  # b .
    cyc = _Cycles()
    uc.hook_add(UC_HOOK_CODE, cyc.hook)
    fmt = "<q" if wide else "<i"
    w = 8 if wide else 4
    n_out = len(output_labels(prog))
    res = {"vectors": len(X), "dir": d}
    for fn in ("net", "rules"):
        addr, fsize = syms[f"{name}_{fn}"]
        cycles, bad = [], 0
        for x, y in zip(X, Y):
            uc.mem_write(XADDR, b"".join(struct.pack(fmt, v) for v in x))
            uc.reg_write(UC_ARM_REG_R0, XADDR)
            uc.reg_write(UC_ARM_REG_R1, YADDR)
            uc.reg_write(UC_ARM_REG_SP, STACK)
            uc.reg_write(UC_ARM_REG_LR, RET | 1)
            cyc.n, cyc.prev = 0, None
            uc.emu_start(addr | 1, RET)
            got = [struct.unpack(fmt, uc.mem_read(YADDR + i * w, w))[0] for i in range(n_out)]
            bad += got != y
            cycles.append(cyc.n)
        res[fn] = {"bad": bad, "mean": sum(cycles) / len(cycles), "min": min(cycles), "max": max(cycles),
                   "bytes": fsize}
    res["helpers"] = sorted(k for k in syms if k.startswith("__"))
    res["text_bytes"] = sum(s for k, (a, s) in syms.items())
    return res
