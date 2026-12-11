/* no_overshoot of examples/reflex/reflex.gns with the brain written as C (what the AI would write without
   Ganglion: the same function as brain.json).  -DBAD: a brain that keeps heating past the setpoint.
   cbmc overshoot_harness.c [-DBAD] */
#include "modules.h"
int nondet_int(void);
bool nondet_bool(void);

static int brain_step(int temp, int setpoint) {
    int p = 2 * (setpoint - temp) + 2;
#ifdef BAD
    p += 6;
#endif
    if (p < 0) return 0;
    if (p > 10) return 10;
    return p;
}

int main(void) {
    int adc = nondet_int();      __CPROVER_assume(0 <= adc && adc <= 255);
    int setpoint = nondet_int(); __CPROVER_assume(15 <= setpoint && setpoint <= 30);
    bool reset = nondet_bool();
    int last = nondet_int();     __CPROVER_assume(0 <= last && last <= 255);
    bool tripped = nondet_bool();

    int temp; bool fault, trip; int heat; enum fan fan;
    sensor_step(adc, &last, &temp, &fault);
    safety_step(temp, fault, reset, &tripped, &trip);
    gate_step(brain_step(temp, setpoint), trip, &heat, &fan);

    __CPROVER_assert(temp <= setpoint + 1 || heat == 0, "no_overshoot");
    return 0;
}
