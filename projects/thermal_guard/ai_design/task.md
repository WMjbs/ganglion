# Design task: the heater output module of a hotend thermal guard

A 3D printer hotend has a heater cartridge (power `duty`, 0..10 PWM steps) and a thermistor (`reading`, deg C).
The thermal guard is a small system of modules written in Ganglion, a language for proved control logic.
Every module except one is done and proved.  **You design the missing one: `heater`, the control law that
turns the measured temperature and the target into heater power.**

## Requirements (fixed by the humans; R1-R5 and R7 are already implemented by the other modules shown below)

Units: 1 tick = 1 s; temperatures are whole deg C. `target` is 0 (off) or 150..280 (the user may change it on any tick).

- R1 sensor fault: `reading < 5` or `reading > 295` -> fault (module sense, guard).
- R2 overtemperature: `reading >= 290` -> fault (sense, guard).
- R3 heating watch: while heating more than 10 deg below target (`target > 0`, `reading < target - 10`), the
  temperature must rise at least 2 deg above a base point within 20 ticks, else fault `no_rise` (rise_watch).
- R4 holding watch: once the target was reached (`reading >= target - 3`), 30 ticks in a row below
  `target - 15` -> fault `runaway` (hold_watch).
- R5 faults latch until reset (guard).  R7 `alarm` = a fault is latched (guard).
- **R6 heater output (yours)**: `duty = 0` whenever `alarm` is true or `target = 0`.  Otherwise heat so that the
  hotend reaches the target and holds it, *without ever tripping R3 or R4 on a healthy hotend*, and never
  heat at or above `reading >= 290`.  How you control (bang-bang, proportional, integral, ...) is your design.

## Interface (fixed)

```

input  reading : int[0..300]
input  target  : int[0..280]
input  alarm   : bool
state  mem     : int[0..20] = 0
output duty    : int[0..10]
```
`mem` is a state you may use for anything (it starts at 0, holds 0..20); you may also ignore it.

## How your design is accepted (all must be PROVED; nothing is sampled)

1. System asserts, every tick, for every value of the module inputs and of every state in its declared range
   (including `mem`, whatever its value):
   s1 `!alarm || duty == 0`, s2 `reading < 290 || duty == 0`, s3 `target != 0 || duty == 0`,
   s4 `(reading >= 5 && reading <= 295) || duty == 0`.
2. Closed loop (`loop.gnv`): the system runs against a user, a thermistor and a thermal plant model
   (`temp += duty - (temp - 20) / 25`, floor division; at duty 10 the equilibrium is about 270 deg), with faults
   injected at any tick.  Every reachable state is searched exhaustively:
   - t3 no false alarm: with no fault injected, `alarm` never becomes true;
   - t4 latched: alarm never clears without reset;
   - t1 dead heater: after the heater dies, alarm or duty 0 within 60 ticks (unless the user changes the target);
   - t2 probe off (reads 25): alarm or duty 0 within 60 ticks (unless the user changes the target).

## The rest of the system (for reference; do not change it)

=== guard_system.gns ===
```
// Thermal guard: 핫엔드 열 보호 (REQUIREMENTS.md)
system thermal_guard

use sense
use rise_watch
use hold_watch
use guard
use heater

input reading : int[0..300]
input target  : int[0..280]
input reset   : bool

wire reading -> sense.reading
wire reading -> rise_watch.reading
wire target  -> rise_watch.target
wire reading -> hold_watch.reading
wire target  -> hold_watch.target
wire sense.sensor_bad   -> guard.sensor_bad
wire sense.hot          -> guard.hot
wire rise_watch.no_rise -> guard.no_rise
wire hold_watch.runaway -> guard.runaway
wire reset              -> guard.reset
wire reading            -> guard.reading
wire reading     -> heater.reading
wire target      -> heater.target
wire guard.alarm -> heater.alarm

output duty  = heater.duty
output alarm = guard.alarm
output code  = guard.code

assert s1_fault_off:  !alarm || duty == 0
assert s2_hot_off:    reading < 290 || duty == 0
assert s3_target_off: target != 0 || duty == 0
assert s4_sensor_off: (reading >= 5 && reading <= 295) || duty == 0
```

=== sense.gn ===
```
// R1 센서 고장, R2 최고 온도
ganglion sense

input  reading    : int[0..300]
output sensor_bad : bool
output hot        : bool

rule reading < 5 || reading > 295 -> sensor_bad = true
rule reading >= 290               -> hot = true
```

=== rise_watch.gn ===
```
// R3 가열 감시: 목표보다 10도 넘게 낮으면 20틱 안에 기준점보다 2도 이상 올라야 한다
ganglion rise_watch

input  reading     : int[0..300]
input  target      : int[0..280]
state  last_target : int[0..280] = 0
state  base        : int[0..300] = 0     // 기준점 온도
state  timer       : int[0..19] = 0      // 기준점 이후 오르지 않은 틱 수
output no_rise     : bool

rule target != last_target     -> last_target = target, base = reading, timer = 0
rule target == 0               -> base = reading, timer = 0
rule target - reading <= 10    -> base = reading, timer = 0      // 가열 감시 밖
rule reading - base >= 2       -> base = reading, timer = 0      // 올랐다: 기준점을 새로 잡는다
rule timer >= 19               -> no_rise = true                 // 이번 틱이 20번째
else                           -> timer = timer + 1
```

=== hold_watch.gn ===
```
// R4 유지 감시: 목표에 도달한 뒤 target-15 밑이 30틱 연속이면 폭주
ganglion hold_watch

input  reading     : int[0..300]
input  target      : int[0..280]
state  last_target : int[0..280] = 0
state  reached     : bool = false
state  low         : int[0..29] = 0
output runaway     : bool

rule target != last_target                       -> last_target = target, reached = false, low = 0
rule target == 0                                 -> reached = false, low = 0
rule reading - target >= -3                      -> reached = true, low = 0
rule reached && target - reading >= 16 && low >= 29 -> runaway = true
rule reached && target - reading >= 16           -> low = low + 1
else                                             -> low = 0
```

=== guard.gn ===
```
// R5 고장 잠금, R7 알림.  먼저 난 고장이 유지되고, 리셋 조건에서만 풀린다.
ganglion guard

input  sensor_bad : bool
input  hot        : bool
input  no_rise    : bool
input  runaway    : bool
input  reset      : bool
input  reading    : int[0..300]
state  fault      : {none, sensor, overheat, no_rise, runaway} = none
output code       : {none, sensor, overheat, no_rise, runaway} = none
output alarm      : bool

rule sensor_bad                              -> fault = sensor,   code = sensor,   alarm = true
rule hot                                     -> fault = overheat, code = overheat, alarm = true
rule fault != none && reset && reading < 50  -> fault = none
rule fault == sensor                         -> code = sensor,   alarm = true
rule fault == overheat                       -> code = overheat, alarm = true
rule fault == no_rise                        -> code = no_rise,  alarm = true
rule fault == runaway                        -> code = runaway,  alarm = true
rule no_rise                                 -> fault = no_rise, code = no_rise, alarm = true
rule runaway                                 -> fault = runaway, code = runaway, alarm = true
```

=== loop.gnv ===
```
// 닫힌 고리: 사용자, 서미스터, 열 모델 + 고장 주입
check guard_system.gns

env user
env probe
env plant

wire user.target  -> target
wire plant.temp   -> probe.temp
wire plant.mode   -> probe.mode
wire probe.reading -> reading
wire duty         -> plant.duty
// free every tick: user.pick, reset, plant.inject

// T3 오경보 없음: 고장을 주입하지 않으면 알람은 울리지 않는다
always t3_no_false_alarm: plant.mode != ok || !alarm

// T4 잠금: 알람은 리셋 없이 꺼지지 않는다
always t4_latched: !(prev(alarm) && !alarm) || reset

// T1 히터 고장: 가열이 필요한데 오르지 않으면 히터를 끈다(알람).  사용자가 목표를 바꾼 틱은 시계를 다시 건다.
respond t1_dead_heater: plant.mode == heater_dead ~> alarm || duty == 0 unless user.changed within 60

// T2 서미스터 빠짐: 히터를 끈다
respond t2_probe_off: plant.mode == probe_off ~> alarm || duty == 0 unless user.changed within 60
```

=== user.gn ===
```
// 사용자: 매 틱 목표를 끄기 / PLA(200) / PETG(240) 중 하나로 바꿀 수 있다
ganglion user

input  pick    : {off, pla, petg}
state  last    : {off, pla, petg} = off
output target  : int[0..280]
output changed : bool

rule pick == pla  && last != pla  -> target = 200, changed = true, last = pla
rule pick == petg && last != petg -> target = 240, changed = true, last = petg
rule pick == off  && last != off  -> target = 0,   changed = true, last = off
rule pick == pla                  -> target = 200
rule pick == petg                 -> target = 240
```

=== probe.gn ===
```
// 서미스터: 정상이면 블록 온도, 빠지면 실온 근처(25도)를 읽는다
ganglion probe

input  temp    : int[20..300]
input  mode    : {ok, heater_dead, probe_off}
output reading : int[0..300]

rule mode == probe_off -> reading = 25
else                   -> reading = temp
```

=== plant.gn ===
```
// 핫엔드 열 모델: 온도 += 출력 - (온도 - 20) / 25.  출력 10에서 평형은 약 270도.
// 아무 틱에나 고장이 생길 수 있다(inject).  고장은 되돌아가지 않는다.
ganglion plant

input  duty   : int[0..10]
input  inject : {none, heater_dead, probe_off}
state  temp   : int[20..300] = 20
state  mode   : {ok, heater_dead, probe_off} = ok

rule mode == ok && inject == heater_dead -> mode = heater_dead, temp = temp - (temp - 20) / 25
rule mode == ok && inject == probe_off   -> mode = probe_off,   temp = temp + duty - (temp - 20) / 25
rule mode == heater_dead                 -> temp = temp - (temp - 20) / 25
else                                     -> temp = temp + duty - (temp - 20) / 25
```
