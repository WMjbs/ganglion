/* examples/elevator (round 2) as plain if/else C, one function per module, same rules as the .gn files.
   .gn semantics: first matching rule; outputs not assigned take their default; states not assigned keep their
   value; int assignments saturate at the declared range. */
#include <stdbool.h>

enum door { DOOR_OPEN, DOOR_CLOSE };
enum dir { STOP, UP, DOWN };
enum served { NONE, FLOOR0, FLOOR1, FLOOR2 };

static int sat01(int v) { return v > 1 ? 1 : v; }

typedef struct { int pending0, pending1, pending2; enum served served_floor; } request_state;

static void request_step(int call0, int call1, int call2, bool at_floor, bool here0, bool here1, bool here2,
                         request_state *s, bool serve[3], int waiting[3]) {
    int p0 = s->pending0 + call0, p1 = s->pending1 + call1, p2 = s->pending2 + call2;
    serve[0] = serve[1] = serve[2] = false;
    waiting[0] = waiting[1] = waiting[2] = 0;
    if (!at_floor) {
        s->served_floor = NONE;
        s->pending0 = sat01(p0); s->pending1 = sat01(p1); s->pending2 = sat01(p2);
        waiting[0] = sat01(p0); waiting[1] = sat01(p1); waiting[2] = sat01(p2);
    } else if (here0 && p0 > 0 && (s->served_floor != FLOOR0 || p1 + p2 == 0)) {
        serve[0] = true; s->served_floor = FLOOR0; s->pending0 = 0;
        s->pending1 = sat01(p1); s->pending2 = sat01(p2);
        waiting[1] = sat01(p1); waiting[2] = sat01(p2);
    } else if (here1 && p1 > 0 && (s->served_floor != FLOOR1 || p0 + p2 == 0)) {
        serve[1] = true; s->served_floor = FLOOR1; s->pending1 = 0;
        s->pending0 = sat01(p0); s->pending2 = sat01(p2);
        waiting[0] = sat01(p0); waiting[2] = sat01(p2);
    } else if (here2 && p2 > 0 && (s->served_floor != FLOOR2 || p0 + p1 == 0)) {
        serve[2] = true; s->served_floor = FLOOR2; s->pending2 = 0;
        s->pending0 = sat01(p0); s->pending1 = sat01(p1);
        waiting[0] = sat01(p0); waiting[1] = sat01(p1);
    } else {
        s->pending0 = sat01(p0); s->pending1 = sat01(p1); s->pending2 = sat01(p2);
        waiting[0] = sat01(p0); waiting[1] = sat01(p1); waiting[2] = sat01(p2);
    }
}

static enum door doors_step(bool at_floor, const bool serve[3], bool obstruct, bool overload, bool estop,
                            int *open_ticks) {
    if (!at_floor) {
        *open_ticks = 0;
        return DOOR_CLOSE;
    } else if (estop || obstruct || overload || serve[0] || serve[1] || serve[2]) {
        if (*open_ticks < 3) *open_ticks += 1;
        return DOOR_OPEN;
    } else if (*open_ticks > 0 && *open_ticks < 3) {
        *open_ticks += 1;
        return DOOR_OPEN;
    } else {
        *open_ticks = 0;
        return DOOR_CLOSE;
    }
}

static enum dir drive_step(bool at_floor, int floor, const int wait[3], bool door_closed, enum door door,
                           bool estop, enum dir *direction) {
    if (estop || !door_closed || door == DOOR_OPEN) return STOP;
    if (!at_floor && *direction == UP) return UP;
    if (!at_floor && *direction == DOWN) return DOWN;
    if (!at_floor) return STOP;
    if (floor == 1 && wait[0] == 1 && wait[2] == 1 && *direction == DOWN) { *direction = DOWN; return DOWN; }
    if ((floor == 0 && wait[1] == 1) || (floor < 2 && wait[2] == 1)) { *direction = UP; return UP; }
    if ((floor > 0 && wait[0] == 1) || (floor == 2 && wait[1] == 1)) { *direction = DOWN; return DOWN; }
    return STOP;
}

typedef struct { request_state req; int open_ticks; enum dir direction; } elevator_state;
typedef struct { enum dir motor; enum door door; bool alarm; } elevator_out;

static elevator_out elevator_step(elevator_state *s, bool call0, bool call1, bool call2, bool at_floor, int floor,
                                  bool door_closed, bool obstruct, bool overload, bool estop) {
    bool here0 = at_floor && floor == 0, here1 = at_floor && floor == 1, here2 = at_floor && floor == 2;
    bool serve[3]; int waiting[3];
    request_step(call0, call1, call2, at_floor, here0, here1, here2, &s->req, serve, waiting);
    elevator_out o;
    o.door = doors_step(at_floor, serve, obstruct, overload, estop, &s->open_ticks);
    o.motor = drive_step(at_floor, floor, waiting, door_closed, o.door, estop, &s->direction);
    o.alarm = estop || overload;
    return o;
}
