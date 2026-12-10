/* Ganglion fixed executor: runs a weight table (.gnt) - one integer ReLU network.
 *
 * The executor is the only code that has to be trusted on the device; the logic is data.  A table is checked
 * (magic, version, sizes, layer chain, column indices, CRC-32) before it can be used, so a corrupt or truncated
 * table is refused, never run.  Running a table does the same operations for every input (fixed loops,
 * branch-free ReLU), so its time depends on the table only, never on the input.
 *
 * Arithmetic: each unit is accumulated in uint64_t (two's-complement wrap-around) and read back as int64_t.
 * The result is exact whenever the unit's true value fits in int64_t, whatever order the partial sums take.
 * A table marked ACC32 (int32 weights, every unit's value shown offline to fit int32_t) is accumulated in
 * uint32_t instead - exact under the same rule, and far cheaper on a 32-bit core (no 64-bit multiply).
 * A wrong ACC32 mark can only make the values wrong, never unsafe to run.
 *
 * Table layout (little-endian; the buffer must be 4-byte aligned, every field below stays 4-byte aligned):
 *   "GNT1" | u8 version=1 | u8 word: weight bytes (4 or 8), + 0x10 for ACC32 (only with 4) | u16 layers
 *   | u16 inputs | u16 outputs | u32 total length | u32 interface hash (CRC-32 of the unit labels)
 *   | per layer: u16 rows | u16 cols | u8 relu | u8 sparse | 2 pad bytes
 *       dense:  rows*cols weights (row-major) | rows biases
 *       sparse: rows biases | per row: u32 n | n weights | n u16 column indices (padded to 4 bytes)
 *   | ... | u32 CRC-32 of everything before it
 */
#ifndef GN_EXEC_H
#define GN_EXEC_H
#include <stdint.h>

#define GN_MAX_WIDTH 1024
#define GN_ACC32 0x10

typedef struct {
    const uint8_t *buf;
    uint32_t len;
    uint16_t n_layers, n_in, n_out, max_width;
    uint8_t elem;
    uint32_t iface;
    uint8_t acc32;
} gn_table;

enum { GN_OK = 0, GN_E_SHORT = -1, GN_E_MAGIC = -2, GN_E_VERSION = -3, GN_E_ELEM = -4, GN_E_LENGTH = -5,
       GN_E_CRC = -6, GN_E_SHAPE = -7, GN_E_LAST_RELU = -8, GN_E_WIDTH = -9, GN_E_IFACE = -10,
       GN_E_ALIGN = -11, GN_E_COLUMN = -12 };

uint32_t gn_crc32(const uint8_t *p, uint32_t n);
/* Check a table; on success fill *t (which keeps pointing into buf: keep buf alive). */
int gn_open(gn_table *t, const uint8_t *buf, uint32_t len);
/* Run: x has n_in values, y gets n_out values, scratch holds 2 * max_width values. */
void gn_run(const gn_table *t, const int64_t *x, int64_t *y, int64_t *scratch);
const char *gn_strerror(int code);

#endif
