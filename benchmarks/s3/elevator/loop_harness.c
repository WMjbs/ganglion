/* examples/elevator/loop.gnv in C: the controller (modules.h) in a closed loop with the shaft, door and sensor
   models, N ticks from the initial state, every free input (calls, overload, estop, someone) nondet each tick.
   CBMC checks every run of length N (bounded model checking): it is a proof for all reachable behaviour only if
   N covers the reachable diameter plus the longest wait.
   cbmc loop_harness.c -DN=80 -DLIMIT=40 --unwind 81 --unwinding-assertions
   -DLIMIT=21 asks for a run whose wait reaches 22 (the exact worst wait Ganglion reports). */
#include "modules.h"
#ifndef N
#define N 80
#endif
#ifndef LIMIT
#define LIMIT 40
#endif
bool nondet_bool(void);

typedef struct { bool pend; int count; } respond_mon;

static void respond(respond_mon *m, bool trigger, bool goal, bool unless) {
    m->pend = (m->pend || trigger) && !goal;
    bool counted = m->pend && !unless;
    m->count = counted ? m->count + 1 : 0;
}

int main(void) {
    elevator_state s = {{0, 0, 0, NONE}, 0, STOP};
    int pos = 0; bool door_open = false;           /* shaft states */
    bool d1 = false, d2 = false, d3 = false, d4 = false;  /* door_open on the last 4 ticks, for door_dwell */
    respond_mon m0 = {false, 0}, m1 = {false, 0}, m2 = {false, 0};

    for (int t = 0; t < N; t++) {
        bool call0 = nondet_bool(), call1 = nondet_bool(), call2 = nondet_bool();
        bool overload = nondet_bool(), estop = nondet_bool(), someone = nondet_bool();
        /* sensors.gn */
        bool at_floor; int floor;
        if (pos == 0) { at_floor = true; floor = 0; }
        else if (pos == 1) { at_floor = false; floor = 0; }
        else if (pos == 2) { at_floor = true; floor = 1; }
        else if (pos == 3) { at_floor = false; floor = 1; }
        else { at_floor = true; floor = 2; }
        /* doorway.gn */
        bool obstruct = door_open && someone;
        bool door_closed = !door_open;
        /* controller */
        elevator_out o = elevator_step(&s, call0, call1, call2, at_floor, floor, door_closed, obstruct, overload, estop);

        /* always */
        __CPROVER_assert(!(pos == 4 && o.motor == UP) && !(pos == 0 && o.motor == DOWN), "stays_in_shaft");
        __CPROVER_assert(o.motor == STOP || !door_open, "never_moves_open");
        __CPROVER_assert(o.motor != STOP || at_floor || estop, "keeps_moving_between_floors");
        __CPROVER_assert(!(d1 && !door_open) || (d1 && d2 && d3), "door_dwell");
        /* respond */
        bool unless = estop || overload || obstruct;
        respond(&m0, call0, at_floor && floor == 0 && door_open, unless);
        respond(&m1, call1, at_floor && floor == 1 && door_open, unless);
        respond(&m2, call2, at_floor && floor == 2 && door_open, unless);
        __CPROVER_assert(m0.count <= LIMIT, "serve0");
        __CPROVER_assert(m1.count <= LIMIT, "serve1");
        __CPROVER_assert(m2.count <= LIMIT, "serve2");

        /* shaft.gn (pos saturates at 0..4) */
        d4 = d3; d3 = d2; d2 = d1; d1 = door_open;
        int up = o.motor == UP, down = o.motor == DOWN;
        if (o.door == DOOR_OPEN) { pos += up - down; door_open = true; }
        else if (obstruct) { pos += up - down; if (!up && !down) door_open = true; }
        else { pos += up - down; door_open = false; }
        if (pos < 0) pos = 0;
        if (pos > 4) pos = 4;
    }
    return 0;
}
