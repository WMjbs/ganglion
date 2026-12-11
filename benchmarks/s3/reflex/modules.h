/* examples/reflex as an engineer would write it without Ganglion: plain if/else C, one function per module.
   Same rules as examples/heater/{sensor,safety}.gn and examples/reflex/gate.gn. */
#include <stdbool.h>

enum fan { FAN_OFF, FAN_LOW, FAN_HIGH };

/* sensor.gn: ADC -> temperature (mean of two samples), wiring fault */
static void sensor_step(int adc, int *last, int *temp, bool *fault) {
    if (adc <= 2 || adc >= 253) {
        *fault = true;
        *temp = 53;
    } else {
        *fault = false;
        *temp = (adc + *last) / 8 - 10;
        *last = adc;
    }
}

/* safety.gn: overheat trip, latched until reset */
static void safety_step(int temp, bool fault, bool reset, bool *tripped, bool *trip) {
    if (fault || temp >= 45) {
        *trip = true;
        *tripped = true;
    } else if (*tripped && reset && temp < 35) {
        *trip = false;
        *tripped = false;
    } else if (*tripped) {
        *trip = true;
    } else {
        *trip = false;
    }
}

/* gate.gn: the brain's power passes only when there is no trip */
static void gate_step(int power, bool trip, int *heat, enum fan *fan) {
    if (trip) {
        *heat = 0;
        *fan = FAN_HIGH;
    } else if (power > 0) {
        *heat = power;
        *fan = FAN_LOW;
    } else {
        *heat = 0;
        *fan = FAN_OFF;
    }
}
