/* Ganglion rule-table interpreter: runs one .gn module compiled to a register program (ganglion/ruletable.py).
 *
 * The logic is data, like a weight table, but the data is the rules themselves: each condition and each
 * assignment is a few register operations.  Every rule is evaluated on every step and the first matching one is
 * chosen arithmetically, every operation is written without data-dependent branches, and division by a constant
 * is a multiply and a shift (exact on the value's whole range, checked when the program is made).  So a step
 * takes the same time for every input; the time depends on the program only.
 *
 * Values are int32_t.  The compiler refuses a program whose values could leave [-(2^30 - 1), 2^30 - 1].
 * The caller checks a program once (gn_rules_check) before running it. */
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

/* 0 when every register and constant index is in range (registers above the inputs only), else -1. */
int gn_rules_check(const gn_rprog *p);
/* r: n_regs scratch registers.  x: n_in inputs; y: n_out outputs. */
void gn_rules_run(const gn_rprog *p, const int32_t *x, int32_t *y, int32_t *r);
#endif
