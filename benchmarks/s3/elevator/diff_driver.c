/* Reads "p0 p1 p2 served ticks dir call0 call1 call2 at_floor floor door_closed obstruct overload estop" lines,
   prints "motor door alarm p0 p1 p2 served ticks dir" after one elevator_step.  Used by diff_test.py. */
#include <stdio.h>
#include "modules.h"
int main(void) {
    int a[15];
    while (1) {
        for (int i = 0; i < 15; i++) if (scanf("%d", &a[i]) != 1) return 0;
        elevator_state s = {{a[0], a[1], a[2], (enum served)a[3]}, a[4], (enum dir)a[5]};
        elevator_out o = elevator_step(&s, a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14]);
        printf("%d %d %d %d %d %d %d %d %d\n", o.motor, o.door, o.alarm, s.req.pending0, s.req.pending1,
               s.req.pending2, s.req.served_floor, s.open_ticks, s.direction);
    }
}
