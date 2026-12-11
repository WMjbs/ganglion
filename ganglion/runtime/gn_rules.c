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
        if (k4 && (p->k[c->b + 2] < 0 || p->k[c->b + 2] > 31)) return -1;
    }
    for (uint16_t i = 0; i < p->n_out; i++)
        if (p->out[i] < 0 || p->out[i] >= p->n_regs) return -1;
    return 0;
}

/* Wrapping arithmetic: exact for every program the compiler makes (values stay in +-(2^30 - 1)). */
#define W(x) ((uint32_t)(x))
#define S(x) ((int32_t)(x))

void gn_rules_run(const gn_rprog *p, const int32_t *x, int32_t *y, int32_t *r) {
    const int32_t *k = p->k;
    for (uint16_t i = 0; i < p->n_in; i++) r[i] = x[i];
    for (uint16_t i = 0; i < p->n_code; i++) {
        const gn_rop c = p->code[i];
        int32_t v, t;  /* operands are read per op: in CONST, MULK, DIVF and CLAMP some are constant indices */
        switch (c.op) {  /* the op sequence is fixed by the program, so this never depends on the data */
        case GN_R_CONST: v = k[c.a]; break;
        case GN_R_ADD:   v = S(W(r[c.a]) + W(r[c.b])); break;
        case GN_R_SUB:   v = S(W(r[c.a]) - W(r[c.b])); break;
        case GN_R_MUL:   v = S(W(r[c.a]) * W(r[c.b])); break;
        case GN_R_MULK:  v = S(W(r[c.a]) * W(k[c.b])); break;
        case GN_R_DIVF:  v = S(W(S((W(r[c.a]) + W(k[c.b])) * W(k[c.b + 1])) >> k[c.b + 2]) - W(k[c.b + 3])); break;
        case GN_R_GE:    v = (S(W(r[c.a]) - W(r[c.b])) >> 31) + 1; break;                  /* a >= b */
        case GN_R_EQ:    t = S(W(r[c.a]) - W(r[c.b])); v = 1 - (int32_t)((W(t) | (0u - W(t))) >> 31); break;
        case GN_R_AND:   v = r[c.a] & r[c.b]; break;
        case GN_R_OR:    v = r[c.a] | r[c.b]; break;
        case GN_R_NOT:   v = S(1u - W(r[c.a])); break;
        case GN_R_SEL:   v = S(W(r[c.d]) + W(r[c.a]) * (W(r[c.b]) - W(r[c.d]))); break;  /* a ? b : r[d] */
        case GN_R_CLAMP:
            t = S(W(r[c.a]) - W(k[c.b])); v = S(W(r[c.a]) - W(t & (t >> 31)));            /* max(a, lo) */
            t = S(W(v) - W(k[c.b + 1])); v = S(W(k[c.b + 1]) + W(t & (t >> 31)));         /* min(v, hi) */
            break;
        default:         v = r[c.a]; break;                                                 /* MOV */
        }
        r[c.d] = v;
    }
    for (uint16_t i = 0; i < p->n_out; i++) y[i] = r[p->out[i]];
}

/* ------------------------------------------------------------------ rule tables (.gnr) */
static uint32_t rd16(const uint8_t *b) { return (uint32_t)b[0] | ((uint32_t)b[1] << 8); }
static uint32_t rd32(const uint8_t *b) { return rd16(b) | (rd16(b + 2) << 16); }

static uint32_t crc32(const uint8_t *b, uint32_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; i++) {
        c ^= b[i];
        for (int j = 0; j < 8; j++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

int gn_rules_open(gn_rprog *p, const uint8_t *b, uint32_t len, uint32_t iface, uint16_t max_regs) {
    if (((uintptr_t)b & 3u) != 0) return GN_R_E_ALIGN;
    if (len < 28) return GN_R_E_SHORT;
    if (b[0] != 'G' || b[1] != 'N' || b[2] != 'R' || b[3] != '1') return GN_R_E_MAGIC;
    if (b[4] != 1 || b[5] != 0) return GN_R_E_VERSION;
    if (rd32(b + 16) != len) return GN_R_E_LENGTH;
    if (crc32(b, len - 4) != rd32(b + len - 4)) return GN_R_E_CRC;
    if (rd32(b + 20) != iface) return GN_R_E_IFACE;
    uint32_t n_in = rd16(b + 6), n_out = rd16(b + 8), n_regs = rd16(b + 10), n_code = rd16(b + 12), n_k = rd16(b + 14);
    if (n_regs > max_regs || n_regs < n_in) return GN_R_E_REGS;
    uint32_t off_k = 24 + 8 * n_code, off_out = off_k + 4 * n_k, end = off_out + ((2 * n_out + 3u) & ~3u);
    if (end + 4 != len) return GN_R_E_LENGTH;
    gn_rprog q;
    q.code = (const gn_rop *)(const void *)(b + 24);   /* 4-byte aligned, little-endian, as the format says */
    q.k = (const int32_t *)(const void *)(b + off_k);
    q.out = (const int16_t *)(const void *)(b + off_out);
    q.n_code = (uint16_t)n_code; q.n_k = (uint16_t)n_k; q.n_out = (uint16_t)n_out;
    q.n_in = (uint16_t)n_in; q.n_regs = (uint16_t)n_regs;
    if (gn_rules_check(&q)) return GN_R_E_PROGRAM;
    *p = q;
    return GN_R_OK;
}
