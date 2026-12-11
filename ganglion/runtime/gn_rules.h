/* Ganglion rule-table interpreter: runs one .gn module compiled to a register program (ganglion/ruletable.py).
 *
 * The logic is data, like a weight table, but the data is the rules themselves: each condition and each
 * assignment is a few register operations.  Every rule is evaluated on every step and the first matching one is
 * chosen arithmetically, every operation is written without data-dependent branches, and division by a constant
 * is a multiply and a shift (exact on the value's whole range, checked when the program is made).  So a step
 * takes the same time for every input; the time depends on the program only.
 *
 * Values are int32_t.  The compiler refuses a program whose values could leave [-(2^30 - 1), 2^30 - 1].
 * The caller checks a program once (gn_rules_check, or gn_rules_open for a table loaded at run time) before
 * running it.  Arithmetic wraps (it is done in uint32_t), so a checked program can only give wrong values, never
 * run outside its buffers or into undefined behaviour - whatever its data.
 *
 * Rule table (.gnr), for swapping the logic without a rebuild (little-endian; the buffer must be 4-byte aligned):
 *   "GNR1" | u8 version=1 | u8 0 | u16 inputs | u16 outputs | u16 registers | u16 ops | u16 constants
 *   | u32 total length | u32 interface hash (CRC-32 of the module's unit labels, as for weight tables)
 *   | ops: 4 x i16 each (op, d, a, b) | constants: i32 each | outputs: i16 register each, padded to 4 bytes
 *   | u32 CRC-32 of everything before it */
#ifndef GN_RULES_H
#define GN_RULES_H
#include <stdint.h>

typedef struct { int16_t op, d, a, b; } gn_rop;

typedef struct {
    const gn_rop *code;
    const int32_t *k;
    const int16_t *out;
    uint16_t n_code, n_k, n_out, n_in, n_regs;
} gn_rprog;

enum { GN_R_CONST, GN_R_ADD, GN_R_SUB, GN_R_MUL, GN_R_MULK, GN_R_DIVF, GN_R_GE, GN_R_EQ, GN_R_AND, GN_R_OR,
       GN_R_NOT, GN_R_SEL, GN_R_CLAMP, GN_R_MOV, GN_R_N_OPS };

enum { GN_R_OK = 0, GN_R_E_SHORT = -1, GN_R_E_MAGIC = -2, GN_R_E_VERSION = -3, GN_R_E_LENGTH = -4,
       GN_R_E_CRC = -5, GN_R_E_IFACE = -6, GN_R_E_REGS = -7, GN_R_E_PROGRAM = -8, GN_R_E_ALIGN = -9 };

/* 0 when every register and constant index is in range (registers above the inputs only) and every division's
 * shift is 0..31, else -1. */
int gn_rules_check(const gn_rprog *p);
/* Check a rule table and point *p into it (keep buf alive): format, length, CRC, the interface hash `iface`
 * expected by the slot it is loaded into, at most `max_regs` registers (the caller's scratch), and
 * gn_rules_check.  GN_R_OK or a GN_R_E_ code; *p is untouched on failure. */
int gn_rules_open(gn_rprog *p, const uint8_t *buf, uint32_t len, uint32_t iface, uint16_t max_regs);
/* r: n_regs scratch registers (not cleared: a proved program never reads one before writing it).
 * x: n_in inputs; y: n_out outputs. */
void gn_rules_run(const gn_rprog *p, const int32_t *x, int32_t *y, int32_t *r);
#endif
