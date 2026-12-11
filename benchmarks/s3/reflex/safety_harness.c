/* The four safety asserts of examples/reflex/reflex.gns, for ANY brain output (brain = nondet power 0..10)
   and any state in its declared range: the question Ganglion's `system prove` answers.
   cbmc safety_harness.c */
#include "modules.h"
int nondet_int(void);
bool nondet_bool(void);

int main(void) {
    int adc = nondet_int();      __CPROVER_assume(0 <= adc && adc <= 255);
    int setpoint = nondet_int(); __CPROVER_assume(15 <= setpoint && setpoint <= 30);
    bool reset = nondet_bool();
    int last = nondet_int();     __CPROVER_assume(0 <= last && last <= 255);
    bool tripped = nondet_bool();
    int power = nondet_int();    __CPROVER_assume(0 <= power && power <= 10);   /* the brain: anything */
    (void)setpoint;

    int temp; bool fault, trip; int heat; enum fan fan;
    sensor_step(adc, &last, &temp, &fault);
    safety_step(temp, fault, reset, &tripped, &trip);
    gate_step(power, trip, &heat, &fan);
    bool alarm = trip;

    __CPROVER_assert(!alarm || heat == 0, "trip_cuts_heat");
    __CPROVER_assert(temp < 45 || heat == 0, "hot_cuts_heat");
    __CPROVER_assert(!fault || heat == 0, "fault_cuts_heat");
    __CPROVER_assert(!alarm || fan == FAN_HIGH, "alarm_fan");
    return 0;
}
