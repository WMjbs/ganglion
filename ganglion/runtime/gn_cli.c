/* Test driver: gn_cli TABLE.gnt < vectors.  stdin: one input vector per line; stdout: the outputs.
 * Exit code 3 and a message when the table is refused. */
#define __USE_MINGW_ANSI_STDIO 1
#include <stdio.h>
#include <stdlib.h>
#include "gn_exec.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gn_cli TABLE.gnt\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    static _Alignas(8) uint8_t buf[1 << 22];
    uint32_t len = (uint32_t)fread(buf, 1, sizeof buf, f);
    fclose(f);
    gn_table t;
    int e = gn_open(&t, buf, len);
    if (e) { printf("REFUSED %d %s\n", e, gn_strerror(e)); return 3; }
    int64_t x[GN_MAX_WIDTH], y[GN_MAX_WIDTH], s[2 * GN_MAX_WIDTH];
    for (;;) {
        for (int i = 0; i < t.n_in; i++) {
            long long v;
            if (scanf("%lld", &v) != 1) return 0;
            x[i] = v;
        }
        gn_run(&t, x, y, s);
        for (int i = 0; i < t.n_out; i++) printf("%lld ", (long long)y[i]);
        printf("\n");
    }
}
