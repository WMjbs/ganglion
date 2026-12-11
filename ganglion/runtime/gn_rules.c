#include "gn_rules.h"

int gn_rules_check(const gn_rprog *p) {
    for (uint16_t i = 0; i < p->n_code; i++) {
        const gn_rop *c = &p->code[i];
        if (c->op < 0 || c->op >= GN_R_N_OPS || c->d < p->n_in || c->d >= p->n_regs) return -1;
        int ka = c->op == GN_R_CONST, kb = c->op == GN_R_MULK, k4 = c->op == GN_R_DIVF, k2 = c->op == GN_R_CLAMP;
        if (ka ? (c->a < 0 || c->a >= p->n_k) : (c->a < 0 || c->a >= p->n_regs)) return -1;
        if (c->op == GN_R_CONST || c->op == GN_R_NOT || c->op == GN_R_MOV) continue;
        int nb = k4 ? 4 : k2 ? 2 : 1;
        if (kb || k4 || k2) { if (c->b < 0 || c->b + nb > p->n_k) return -1; }
        else if (c->b < 0 || c->b >= p->n_regs) return -1;
    }
    for (uint16_t i = 0; i < p->n_out; i++)
        if (p->out[i] < 0 || p->out[i] >= p->n_regs) return -1;
    return 0;
}

void gn_rules_run(const gn_rprog *p, const int32_t *x, int32_t *y, int32_t *r) {
    const int32_t *k = p->k;
    for (uint16_t i = 0; i < p->n_in; i++) r[i] = x[i];
    for (uint16_t i = 0; i < p->n_code; i++) {
        const gn_rop c = p->code[i];
        int32_t v, t;  /* operands are read per op: in CONST, MULK, DIVF and CLAMP some are constant indices */
        switch (c.op) {  /* the op sequence is fixed by the program, so this never depends on the data */
        case GN_R_CONST: v = k[c.a]; break;
        case GN_R_ADD:   v = r[c.a] + r[c.b]; break;
        case GN_R_SUB:   v = r[c.a] - r[c.b]; break;
        case GN_R_MUL:   v = r[c.a] * r[c.b]; break;
        case GN_R_MULK:  v = r[c.a] * k[c.b]; break;
        case GN_R_DIVF:  v = ((r[c.a] + k[c.b]) * k[c.b + 1] >> k[c.b + 2]) - k[c.b + 3]; break;
        case GN_R_GE:    v = ((r[c.a] - r[c.b]) >> 31) + 1; break;                 /* a >= b */
        case GN_R_EQ:    t = r[c.a] - r[c.b]; v = ((t | -t) >> 31) + 1; break;     /* a == b */
        case GN_R_AND:   v = r[c.a] & r[c.b]; break;
        case GN_R_OR:    v = r[c.a] | r[c.b]; break;
        case GN_R_NOT:   v = 1 - r[c.a]; break;
        case GN_R_SEL:   v = r[c.d] + r[c.a] * (r[c.b] - r[c.d]); break;           /* a ? b : r[d], a is 0 or 1 */
        case GN_R_CLAMP:
            t = r[c.a] - k[c.b]; v = r[c.a] - (t & (t >> 31));                     /* max(a, lo) */
            t = v - k[c.b + 1];  v = k[c.b + 1] + (t & (t >> 31));                 /* min(v, hi) */
            break;
        default:         v = r[c.a]; break;                                         /* MOV */
        }
        r[c.d] = v;
    }
    for (uint16_t i = 0; i < p->n_out; i++) y[i] = r[p->out[i]];
}
