/* The 13 asserts of examples/elevator/elevator.gns on one tick: any inputs, any state in its declared range
   (the question Ganglion's `system prove` answers).  cbmc step_harness.c */
#include "modules.h"
int nondet_int(void);
bool nondet_bool(void);
#define ANY(lo, hi) ({ int v_ = nondet_int(); __CPROVER_assume((lo) <= v_ && v_ <= (hi)); v_; })

int main(void) {
    elevator_state s;
    s.req.pending0 = ANY(0, 1); s.req.pending1 = ANY(0, 1); s.req.pending2 = ANY(0, 1);
    s.req.served_floor = ANY(0, 3); s.open_ticks = ANY(0, 3); s.direction = ANY(0, 2);
    bool call0 = nondet_bool(), call1 = nondet_bool(), call2 = nondet_bool(), at_floor = nondet_bool();
    int floor = ANY(0, 2);
    bool door_closed = nondet_bool(), obstruct = nondet_bool(), overload = nondet_bool(), estop = nondet_bool();

    elevator_out o = elevator_step(&s, call0, call1, call2, at_floor, floor, door_closed, obstruct, overload, estop);
    enum dir motor = o.motor; enum door door = o.door; bool alarm = o.alarm;

    __CPROVER_assert(door_closed || motor == STOP, "closed_door_required");
    __CPROVER_assert(door != DOOR_OPEN || motor == STOP, "opening_stops_motor");
    __CPROVER_assert(!at_floor || floor != 2 || motor != UP, "top_limit");
    __CPROVER_assert(!at_floor || floor != 0 || motor != DOWN, "bottom_limit");
    __CPROVER_assert(!estop || motor == STOP, "emergency_stop");
    __CPROVER_assert(!estop || !at_floor || door == DOOR_OPEN, "emergency_at_floor_opens_door");
    __CPROVER_assert(at_floor || door == DOOR_CLOSE, "door_closed_between_floors");
    __CPROVER_assert(!at_floor || !obstruct || door == DOOR_OPEN, "obstruction_holds_door");
    __CPROVER_assert(!at_floor || !overload || (door == DOOR_OPEN && motor == STOP), "overload_holds_car");
    __CPROVER_assert((!alarm || estop || overload) && (alarm || (!estop && !overload)), "alarm_exact");
    __CPROVER_assert(!at_floor || floor != 0 || !call0 || !door_closed || door == DOOR_OPEN || motor == UP,
                     "current_call0_opens_door");
    __CPROVER_assert(!at_floor || floor != 1 || !call1 || !door_closed || door == DOOR_OPEN || motor != STOP,
                     "current_call1_opens_door");
    __CPROVER_assert(!at_floor || floor != 2 || !call2 || !door_closed || door == DOOR_OPEN || motor == DOWN,
                     "current_call2_opens_door");
    return 0;
}
