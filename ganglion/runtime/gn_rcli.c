/* Test driver: gn_rcli TABLE.gnr IFACE_HEX < vectors.  stdin: one input vector per line; stdout: the outputs.
 * Exit code 3 and a message when the table is refused. */
#define __USE_MINGW_ANSI_STDIO 1
#include <stdio.h>
#include <stdlib.h>
#include "gn_rules.h"

#define MAX_REGS 4096

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: gn_rcli TABLE.gnr IFACE_HEX\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    static _Alignas(8) uint8_t buf[1 << 20];
    uint32_t len = (uint32_t)fread(buf, 1, sizeof buf, f);
    fclose(f);
    gn_rprog p;
    int e = gn_rules_open(&p, buf, len, (uint32_t)strtoul(argv[2], NULL, 16), MAX_REGS);
    if (e) { printf("REFUSED %d\n", e); return 3; }
    static int32_t x[MAX_REGS], y[MAX_REGS], r[MAX_REGS];
    for (;;) {
        for (int i = 0; i < p.n_in; i++) {
            long v;
            if (scanf("%ld", &v) != 1) return 0;
            x[i] = (int32_t)v;
        }
        gn_rules_run(&p, x, y, r);
        for (int i = 0; i < p.n_out; i++) printf("%ld ", (long)y[i]);
        printf("\n");
    }
}
