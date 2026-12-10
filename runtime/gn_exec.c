#include "gn_exec.h"

typedef char gn_arith_shift_check[(-2 >> 1) == -1 ? 1 : -1];

static uint32_t rd16(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
static uint32_t rd32(const uint8_t *p) { return rd16(p) | (rd16(p + 2) << 16); }

/* hot-loop reads: p is 4-byte aligned (checked by gn_open), so one load on a little-endian core */
#if defined(__GNUC__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
typedef uint32_t __attribute__((may_alias)) gn_u32;
typedef uint16_t __attribute__((may_alias)) gn_u16;
static inline uint32_t ld32(const uint8_t *p) { return *(const gn_u32 *)(const void *)p; }
static inline uint32_t ld16(const uint8_t *p) { return *(const gn_u16 *)(const void *)p; }
#else
#define ld32 rd32
#define ld16 rd16
#endif
static inline uint64_t ldv(const uint8_t *p, uint32_t elem) {
    if (elem == 4) return (uint64_t)(int64_t)(int32_t)ld32(p);
    return (uint64_t)ld32(p) | ((uint64_t)ld32(p + 4) << 32);
}

uint32_t gn_crc32(const uint8_t *p, uint32_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

static uint32_t pad4(uint32_t n) { return (n + 3u) & ~3u; }

int gn_open(gn_table *t, const uint8_t *b, uint32_t len) {
    if (((uintptr_t)b & 3u) != 0) return GN_E_ALIGN;
    if (len < 24) return GN_E_SHORT;
    if (b[0] != 'G' || b[1] != 'N' || b[2] != 'T' || b[3] != '1') return GN_E_MAGIC;
    if (b[4] != 1) return GN_E_VERSION;
    if (b[5] != 4 && b[5] != 8 && b[5] != (4 | GN_ACC32)) return GN_E_ELEM;
    if (rd32(b + 12) != len) return GN_E_LENGTH;
    if (gn_crc32(b, len - 4) != rd32(b + len - 4)) return GN_E_CRC;
    uint32_t elem = b[5] & 0x0Fu, end = len - 4;
    uint32_t n_layers = rd16(b + 6), n_in = rd16(b + 8), n_out = rd16(b + 10);
    if (n_layers == 0 || n_in == 0 || n_out == 0) return GN_E_SHAPE;
    uint32_t off = 20, prev = n_in, maxw = n_in;
    for (uint32_t l = 0; l < n_layers; l++) {
        if (off + 8 > end) return GN_E_SHORT;
        uint32_t rows = rd16(b + off), cols = rd16(b + off + 2), relu = b[off + 4], sparse = b[off + 5];
        if (cols != prev || rows == 0 || relu > 1 || sparse > 1 || b[off + 6] || b[off + 7]) return GN_E_SHAPE;
        if (l + 1 == n_layers && relu) return GN_E_LAST_RELU;
        if (rows > GN_MAX_WIDTH) return GN_E_WIDTH;
        off += 8;
        if (sparse) {
            if ((uint64_t)rows * elem > end - off) return GN_E_SHORT;
            off += rows * elem;
            for (uint32_t r = 0; r < rows; r++) {
                if (off + 4 > end) return GN_E_SHORT;
                uint32_t n = rd32(b + off);
                if (n > cols) return GN_E_SHAPE;
                off += 4;
                if (off + n * elem + pad4(2 * n) > end) return GN_E_SHORT;
                const uint8_t *ci = b + off + n * elem;
                for (uint32_t k = 0; k < n; k++)
                    if (rd16(ci + 2 * k) >= cols) return GN_E_COLUMN;
                off += n * elem + pad4(2 * n);
            }
        } else {
            if ((uint64_t)rows * (cols + 1) * elem > end - off) return GN_E_SHORT;
            off += rows * (cols + 1) * elem;
        }
        if (rows > maxw) maxw = rows;
        prev = rows;
    }
    if (prev != n_out) return GN_E_SHAPE;
    if (off != end) return GN_E_LENGTH;
    t->buf = b; t->len = len; t->elem = (uint8_t)elem; t->acc32 = (b[5] & GN_ACC32) != 0;
    t->n_layers = (uint16_t)n_layers; t->n_in = (uint16_t)n_in; t->n_out = (uint16_t)n_out;
    t->iface = rd32(b + 16);
    t->max_width = (uint16_t)maxw;
    return GN_OK;
}

/* ReLU without a branch: keep v unless (relu layer and v < 0) */
static inline int64_t relu64(uint64_t acc, uint64_t mask) {
    uint64_t neg = (uint64_t)((int64_t)acc >> 63);
    return (int64_t)(acc & ~(neg & mask));
}
static inline int64_t relu32(uint32_t acc, uint32_t mask) {
    uint32_t neg = (uint32_t)((int32_t)acc >> 31);
    return (int64_t)(int32_t)(acc & ~(neg & mask));
}

void gn_run(const gn_table *t, const int64_t *x, int64_t *y, int64_t *scratch) {
    const uint8_t *p = t->buf + 20;
    const int64_t *in = x;
    int64_t *bufs[2] = { scratch, scratch + t->max_width };
    const uint32_t elem = t->elem;
    for (uint32_t l = 0; l < t->n_layers; l++) {
        uint32_t rows = rd16(p), cols = rd16(p + 2), relu = p[4], sparse = p[5];
        int64_t *out = (l + 1 == t->n_layers) ? y : bufs[l & 1];
        const uint8_t *w = p + 8;
        if (sparse) {
            const uint8_t *bias = w, *q = w + rows * elem;
            for (uint32_t r = 0; r < rows; r++) {
                uint32_t n = ld32(q);
                const uint8_t *wv = q + 4, *ci = wv + n * elem;
                if (t->acc32) {
                    uint32_t acc = ld32(bias + 4 * r);
                    for (uint32_t k = 0; k < n; k++) acc += ld32(wv + 4 * k) * (uint32_t)in[ld16(ci + 2 * k)];
                    out[r] = relu32(acc, 0u - relu);
                } else {
                    uint64_t acc = ldv(bias + elem * r, elem);
                    for (uint32_t k = 0; k < n; k++) acc += ldv(wv + elem * k, elem) * (uint64_t)in[ld16(ci + 2 * k)];
                    out[r] = relu64(acc, 0u - (uint64_t)relu);
                }
                q = ci + pad4(2 * n);
            }
            p = q;
        } else {
            const uint8_t *bias = w + rows * cols * elem;
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t *wr = w + r * cols * elem;
                if (t->acc32) {
                    uint32_t acc = ld32(bias + 4 * r);
                    for (uint32_t c = 0; c < cols; c++) acc += ld32(wr + 4 * c) * (uint32_t)in[c];
                    out[r] = relu32(acc, 0u - relu);
                } else {
                    uint64_t acc = ldv(bias + elem * r, elem);
                    for (uint32_t c = 0; c < cols; c++) acc += ldv(wr + elem * c, elem) * (uint64_t)in[c];
                    out[r] = relu64(acc, 0u - (uint64_t)relu);
                }
            }
            p = bias + rows * elem;
        }
        in = out;
    }
}

const char *gn_strerror(int e) {
    switch (e) {
    case GN_OK: return "ok";
    case GN_E_SHORT: return "table too short";
    case GN_E_MAGIC: return "not a Ganglion table";
    case GN_E_VERSION: return "unknown table version";
    case GN_E_ELEM: return "bad element size";
    case GN_E_LENGTH: return "length mismatch";
    case GN_E_CRC: return "CRC mismatch (corrupt table)";
    case GN_E_SHAPE: return "layer shapes do not chain";
    case GN_E_LAST_RELU: return "last layer must be linear";
    case GN_E_WIDTH: return "layer too wide";
    case GN_E_IFACE: return "table is for another module (interface mismatch)";
    case GN_E_ALIGN: return "table buffer not 4-byte aligned";
    case GN_E_COLUMN: return "column index out of range";
    default: return "unknown error";
    }
}
