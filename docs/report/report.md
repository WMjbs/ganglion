# Ganglion: proved control logic with exact worst-case response times, certificates and an independent checker

*Technical report, 2026-12-12. Repository: https://github.com/WMjbs/ganglion (MIT). Every claim in §5 can be
re-run with [reproduce.py](reproduce.py); see Appendix A.*

## Abstract

Small embedded controllers (heater guards, command links, elevator logic) are still mostly written as hand-made
if/else code and checked by testing. Ganglion is a small rule language and a toolset for this kind of logic.
Modules are first-match rule lists over bounded integers, booleans and enums. Systems wire modules together and
state safety assertions. Closed-loop harnesses add world models and temporal properties. The tool proves three
things: the data forms a module is deployed as (a rule table for a fixed interpreter, or an integer ReLU network)
equal its rules on every input; the system assertions hold, including "for any output" of modules without rules; and temporal properties
hold for all time, with the **exact** worst-case response time and a witness run, or a counterexample (a finite run
or a lasso). Proofs are exported as certificates that a separate checker of about 1,700 lines confirms. That
checker was written from the specification alone, by a different author than the tool.

We compare Ganglion on the same models with if/else C + CBMC and with NuSMV and Kind 2. In 50 checks the three
model checkers never disagree. NuSMV is faster at checking, and CBMC is faster for single-step assertions.
Ganglion's contribution is not speed. It *finds* the exact worst wait (the other tools can only confirm a bound
they are given), it ties the deployed artifact to the rules, and its results come with independently checkable
evidence. We report three case studies and an experiment in which an AI (Codex) writes the logic as an untrusted
author: across 51 answers, 11 were wrong and all 11 were caught with counterexamples. One of these errors affected
1.3 % of inputs. We also report a negative result: on a Cortex-M0+, the network form brings no advantage over
branch-free C or a rule-table interpreter.

## 1. Introduction

Control logic in small devices has three properties that make full proofs practical:
- it is **finite**: bounded integers, a few enums, small counters;
- it is **reactive**: one step per tick, with state;
- its requirements are **temporal**: "the heater is cut within 20 ticks of a probe failure", "a command accepted is
  applied exactly once", "a call is served".

Testing samples such logic, and the bugs that matter hide in rare timings. In our elevator case, random simulation
over 44,000 ticks never produced the button-press timing that starves the other floors. Exhaustive exploration
found it at once (§5.4).

Ganglion's contributions are:
1. **A small language** for modules (`.gn`), wiring with assertions (`.gns`), and closed-loop harnesses (`.gnv`)
   with past-time operators and a bounded-response operator `T ~> G unless U within N` (§2).
2. **Exact worst-case response times**. For every `respond` property the checker computes the exact worst wait
   over all runs and gives a run that attains it. If some run waits forever, it gives a lasso (§3.3).
3. **Artifact equivalence**. A module can be deployed as if/else C, branch-free C, a rule table with a fixed
   interpreter, or an integer ReLU network baked into C or run from a weight table. The rule table and the network
   are proved equal to the rules on the whole domain. The generated C is checked against the rule interpreter on
   test vectors (§3.1).
4. **Certificates and an independent checker**. A normative specification defines a certificate format whose
   evidence a separate, small checker confirms. The checker needs neither the tool nor its solvers (§4).
5. **An honest evaluation** against CBMC, NuSMV and Kind 2, on three case studies and with an AI as untrusted
   author. It includes the places where Ganglion is slower or brings nothing (§5, §6).

Ganglion began as "compile rules into exact neural networks". The comparison with CBMC (§5.1) showed that the
value lies in the proofs, not in the network form. Networks are now one output format among several.

## 2. The language

**Modules (`.gn`).** A module declares typed inputs, outputs and states, then a list of rules. The first rule
whose condition holds fires. Outputs it does not assign take their defaults, and states it does not assign keep
their values. Integer assignments saturate at the declared range. Division is floor division.

```gn
// R3 heating watch: more than 10 degrees below target, the reading must rise 2 degrees within 20 ticks
ganglion rise_watch

input  reading     : int[0..300]
input  target      : int[0..280]
state  last_target : int[0..280] = 0
state  base        : int[0..300] = 0     // reference temperature
state  timer       : int[0..19] = 0      // ticks since the reference without a rise
output no_rise     : bool

rule target != last_target     -> last_target = target, base = reading, timer = 0
rule target == 0               -> base = reading, timer = 0
rule target - reading <= 10    -> base = reading, timer = 0      // outside the watch
rule reading - base >= 2       -> base = reading, timer = 0      // it rose: new reference
rule timer >= 19               -> no_rise = true                 // this is the 20th tick
else                           -> timer = timer + 1
```
([projects/thermal_guard/rise_watch.gn](../../projects/thermal_guard/rise_watch.gn), comments translated.)

Conditions are boolean combinations of comparisons between linear terms. Products of variables and division by
constants are allowed. The normative semantics is [docs/spec.md](../spec.md) (v1.0-draft, about 600 lines).

**Systems (`.gns`).** A system instantiates modules, wires outputs to inputs with static type containment, and
states `assert` properties over one tick. A module can be declared **open**: it has an interface but no rules, and
its weights are written by someone else, for example an AI. Assertions about a system with an open module are
proved for *any* output of that module, clamped to its declared ranges. This is the Simplex pattern: an
unconstrained part behind a proved guard.

**Harnesses (`.gnv`).** A harness closes the loop. It adds environment modules, written in the same rule language,
that model the plant, the link, the user, and fault injection. Every unwired input becomes a free choice on every
tick. Properties are:
- `always P`, where `P` may use the past-time operators `prev(c)`, `held(N, c)`, `once(N, c)` and `since(a, b)`;
- `respond T ~> G unless U within N`: after `T`, `G` comes; ticks where `U` holds restart the count; the
  worst count must be at most `N`. Without `within`, the property asks for the exact worst count and whether it
  is finite.

## 3. What is proved, and how

### 3.1 Module = deployed form
The proofs here concern the two data forms: networks and rule tables. A rule table is proved equal to its rules
with Z3. The proof also covers the absence of int32 overflow in the interpreter's registers. The C generators
(if/else, branch-free, baked network) are checked against the rule interpreter on test vectors. They are not proved.

A module with up to about 10⁶ cases (inputs × states) is checked exhaustively. Larger modules are checked
symbolically with CP-SAT. Because a proof is an INFEASIBLE answer, every INFEASIBLE that a proof relies on is asked
again of Z3. This rule came from a real failure: OR-Tools 9.15 answered INFEASIBLE for a satisfiable model when big
coefficients met big domains. The smallest such model had 3 variables and 2 constraints, and the bug is fixed in
10.0.0rc1. For networks, the compiler attaches cut-point lemmas (bits, partial products, quotients) that are
proved one at a time before use. For modules above 10⁷ cases, the certificate carries a box tree instead of a
solver answer: a partition of the domain into integer boxes. On each leaf every ReLU is stable, one rule is
determined, and the two affine maps agree. `rise_watch` (1.43 × 10¹¹ cases) needs 3 million boxes, built in 73 s
and checked in 15 s.

### 3.2 System assertions
An assertion is proved over an abstraction. Modules are opened one at a time and replaced by their tabulated or
interval behaviour until the assertion is decided. If the abstraction is too large to list, it is split into
interval boxes at the thresholds the rules use. Z3 is the last resort. Of the 54 assertions in the repository, the
52 that open only rule modules are decided with at most 1,062 boxes, in 0.04 s or less.

### 3.3 Temporal properties for all time
The explicit checker:
1. explores every reachable state of the closed loop;
2. takes the product with small monitors for the past-time operators and for `respond` (two bits, *pending* and
   *counted*);
3. searches the product breadth-first.

For `respond`, it restricts the graph to *counted* nodes and repeatedly peels sinks. A node's height is the
longest chain of counted ticks that starts at it. The maximum height is the exact worst wait, and a path to the
node that attains it is the witness. If peeling stops with nodes left, they contain a cycle, and the checker
reports a lasso. Modules too big to tabulate are evaluated lazily. A random falsifier (`temporal.falsify`) runs
thousands of runs in which inputs change only occasionally. It finds deep counterexamples in seconds. In the
thermal guard it found in 1.7 s a 47-tick run that bounded model checking needed 592 s for.

For larger state spaces there is a symbolic mode (`loop --symbolic`). It translates the rules into a Z3 transition
relation and proves `respond ... within` with Spacer (IC3/PDR) after BMC has found the longest wait that actually
occurs. In our measurements it handles a 16-client arbiter but is weak on arithmetic plants (§6).

The explicit checker is memory-bound. It originally stored every signal for every (state, free value) edge. It now
keeps only the signals the properties read, in the smallest integer type, and works in chunks of 10⁶ edges. On
`cmd_link_delay` this took the check from 716 s and about 20 GB to 404 s and 4.4 GB, with identical results. It
also made a model with 3.7 million states × 128 free values per tick provable in about an hour with 10 GB (§5.3).

## 4. Trust: certificates and an independent checker

`ganglion certify` writes a certificate (`ganglion-cert/2`, spec §9). It records the hashes of all source files
and one claim per module, assertion and temporal property, each with evidence:

| claim | evidence the checker re-checks |
|---|---|
| module = rules (small) | the checker enumerates every case itself |
| module = rules (large) | box tree: on each leaf, ReLU stability, one rule, equal affine maps |
| assertion | enumeration or an assertion box tree |
| `always` holds | every reachable product node: an inductive invariant (contains the start, closed under steps, all nodes satisfy `P`) |
| `respond` holds with worst W | every node with its pending/counted bits and a rank (a ranking function); a witness run of length W |
| a failure | the counterexample run or the lasso, replayed |

The checker [checker/gncheck.py](../../checker/gncheck.py) (1,715 lines, Python standard library and numpy) was
written by Codex from the specification alone, in an empty workspace without the tool's code. The run logs show
no access outside that workspace. To trust a certificate one trusts this file, Python and numpy. One does not need
to trust the tool (about 14,000 lines), CP-SAT or Z3.

Building certificates and the checker found three problems in the reference implementation:
- evidence files were hashed as text instead of bytes;
- enum intervals were computed wrongly across relabelled wires in assertion boxes;
- a silent regression in the thermal guard, found while writing its certificate. Assertion S4 had stopped being
  proved after a design change, and no single command re-checked everything, so nobody noticed.

The checker's author also listed 22 ambiguities in the specification, with the reading it chose for each. They
were folded into the draft specification. The checker
rejects every tampering we tried, 13 kinds in all, including a removed invariant node, a lowered worst wait, a
flattened rank, an edited source, a changed box split and a removed sub-tree.

## 5. Evaluation

Machine: Windows 11, Python 3.10, 32 GB of memory. Times are wall clock.

### 5.1 Against if/else C + CBMC
We translated two systems into plain if/else C. For the elevator, a differential test confirmed that the C equals
the rules on all 294,912 (input, state) cases. We then checked both versions with CBMC 6.11
([benchmarks/s3](../../benchmarks/s3/README.md)).

| question | if/else + CBMC | Ganglion |
|---|---|---|
| reflex: 4 safety asserts, brain output arbitrary | proved, 1.3 s (`nondet` brain) | proved, 3.7 s |
| elevator: 13 one-tick asserts | proved, 0.1 s | proved, 84 s (mostly compiling one module) |
| elevator: temporal properties | to depth N only: N=40 3.5 s, N=80 29 s | all time, 228 reachable states, ms per property |
| elevator: worst wait | rerun with different bounds (fails at 21, holds at 22) | exact 22 / 10 / 22 and the run, one pass |

"Safe for any brain output" is a property of the guard architecture, and CBMC proves it just as easily. The
difference is in temporal properties: unbounded proofs and exact worst waits.

### 5.2 Against NuSMV and Kind 2
`tsexport` writes Ganglion's own transition system to `.smv` and to Lustre, so all tools see the same model. Each
temporal result becomes a reachability question. A worst wait W is checked twice: *wait > W* must be unreachable
and *wait > W−1* must be reachable ([benchmarks/compare](../../benchmarks/compare/README.md)). The models are the
thermal guard and a broken variant, the elevator, cmd_link, and an arbiter with k = 8, 12, 16 and 24 clients.

- **50 checks, 0 disagreements.** NuSMV 2.6 answered all 50 as expected. Kind 2 answered 41 and timed out on 9
  (300 s limit), mostly arithmetic and long bounds.
- **NuSMV is the fastest.** It takes 3 to 28 s per check including Docker start-up, and about 6 s on the 24-client
  arbiter, where Ganglion's explicit checker cannot start.
- Ganglion's explicit checker is comparable on models with a few hundred thousand states and much slower on the
  arbiter. Its symbolic mode needs 793 s for k = 16.

### 5.3 Case studies
**Thermal guard** ([projects/thermal_guard](../../projects/thermal_guard/README.md)): a 3D-printer hot-end
protection controller. It has five modules and a plant model with heater and probe faults. Requirements R1–R7
were translated literally.
- The first proof attempt found a conflict between two requirements. Proportional-only control settles 11 °C
  below the target, which is inside the "no rise" detection window, so a healthy heater raised an alarm after
  20 ticks.
- After the control law was fixed, all four temporal properties were proved over 426,566 reachable states, with
  worst-case cut-off times of 21 and 20 ticks.

**Command link** ([projects/cmd_link](../../projects/cmd_link/README.md)): a host and a device exchange commands
over a lossy link, with retransmission, duplicate suppression and a watchdog.
- Before seeing any answer, we wrote 10 hidden properties. We validated them on our own reference design and on
  two mutants, which both fail with 15-tick counterexamples.
- Codex, given only the problem, wrote a design that passed all 10 in its first round. Its certificate (25 claims)
  was accepted by the independent checker without changes.

**Changed link assumption** ([projects/cmd_link_delay](../../projects/cmd_link_delay/README.md)): we changed the link
so that frames may be delayed by 1–3 ticks and reordered.
- Both designs proved on the old link broke: the reference design with a 3-tick silence, the Codex design by
  applying one command twice.
- Given one counterexample and no hidden properties, Codex fixed its design by widening a time window from 9 to
  11 ticks. A mutant with window 10 fails, so the bound is tight to one tick.
- With command values 0..3 the model has 3,742,960 reachable states and 128 free values per tick. All 10
  properties are proved, with worst waits of 12 and 10 ticks.
- A mutant without the time window fails a safety property. It also fails liveness: an accepted command is
  silently lost in a 9-tick cycle. Random testing (20,000 runs of 400 ticks) found only the safety failure, and a
  wait that never ends cannot be seen in finite random runs at all.

### 5.4 An AI as untrusted author
Ganglion treats the AI as an author whose output is not trusted.
- **Difficulty ladder** ([benchmarks/ai](../../benchmarks/ai/LADDER.md)): generated rule problems at five levels of
  logic and five of arithmetic, plus four traps, all checked exhaustively. Codex writes network weights and gets
  counterexamples back.
  - Over all experiments, 11 of 51 answers were wrong, and all 11 were caught with a counterexample. No wrong
    answer passed.
  - One wrong answer differed from the rules on 2,701 of 215,306 cases (1.3 %), which random testing could easily
    miss.
  - The main cause of error was a gap in the specification, not skill: whether `/` rounds toward zero or down.
    Adding one sentence to the prompt removed every arithmetic error (6/6 first answers proved, against 1/6
    before).
- **Elevator** ([examples/elevator](../../examples/elevator/README.md)): Codex wrote the controller from a
  natural-language problem.
  - Its first answer passed 12 hidden assertions and 44,000 ticks of random simulation. The temporal checker
    found starvation: pressing the button of the current floor every 4 ticks keeps the doors reopening forever.
  - Given the lasso and one added requirement, and not the hidden checks, Codex produced a second version. It is
    proved with exact worst waits of 22, 10 and 22 ticks.

### 5.5 Deployment forms on a Cortex-M0+ (emulated)
We counted cycles in an emulator (unicorn, with per-instruction cycle counts from the ARM documentation; ARM gcc
10.3 `-O2`). The table shows three of the
eight thermal-guard modules ([benchmarks/b_exp](../../benchmarks/b_exp/README.md)).

| module | if/else | branch-free C | rule table + interpreter | weight table + executor |
|---|---|---|---|---|
| guard | 30–82 | 732 | 5,512 | 7,928 |
| heater | 20–64 | 156 | 2,117 | 29,492 |
| sense | 16–20 | 25 | 780 | 871 |

- Constant time does not need networks: branch-free C is constant time and the fastest of the constant-time forms.
- When logic must be swappable without rebuilding, the rule table beats the weight table in 7 of 8 modules. Its
  interpreter is also smaller (448 B against 774 B).
- A bit-parallel table form (32 rules per word) is also constant time, but it is slower than the worst if/else
  path for 4 to 32 rules ([benchmarks/mcu](../../benchmarks/mcu/many_rules.py)).
- Networks remain an output for cases we did not test, such as learned modules.

## 6. Limitations and threats to validity

- **Scale of the explicit checker.** It is exact and finds worst waits, but it is bounded by memory and time. The
  largest model here (3.7 × 10⁶ states × 128) takes about an hour. The symbolic mode does not yet handle the
  arithmetic plants of our case studies. For large models NuSMV is the better engine, but its answers are not
  certificates.
- **Proofs are relative to the world models.** Environment modules state the assumptions, such as "at most two
  consecutive losses while the link is up". In cmd_link_delay a wrong link model first produced false failures,
  which we noticed because two unrelated designs failed the same property.
- **No hardware yet.** Cycle counts come from an emulator. No board measurement or WCET analysis has been done.
- **Generated C is tested, not proved.** Networks and rule tables are proved equal to the rules. The C generators
  are checked against the interpreter on test vectors only. CBMC could close this gap, as in §5.1.
- **Small and self-made evaluation.** There are three case studies and a handful of examples. One party wrote the
  tool, the hidden checks and the reference designs. The AI author was a single system (Codex).
- **Trusted base.** The checker trusts Python and numpy. The specification is a draft, and there is no mechanised
  proof of the checker (for example in Lean). That step is deferred.
- **Provenance.** Ganglion was built by one person with AI coding assistants. Most of the implementation was
  written by Claude (Anthropic) under the author's direction. The independent checker and the designs under test
  were written by Codex (OpenAI). The separation of authors between tool and checker is deliberate. Both still
  depend on the same specification.

## 7. Related work

- **Model checking of reactive designs.** NuSMV [Cimatti et al., CAV 2002] and Kind 2 [Champion et al., TACAS
  2016] check the same kind of transition systems. Spacer/IC3 [Bradley, VMCAI 2011; Komuravelli et al., CAV 2014]
  underlies our symbolic mode. CBMC [Clarke, Kroening, Lerda, TACAS 2004] checks C directly. SCADE/Lustre and PLC
  languages (IEC 61131-3) are the industrial setting for such logic. Ganglion's differences are exact worst-wait
  computation, artifact equivalence and certificates.
- **Certifying algorithms and model checkers** [McConnell et al., 2011; Namjoshi, CAV 2001] motivate the
  certificate design: inductive invariants and ranking functions as evidence that a small checker confirms.
- **Simplex architecture** [Sha, IEEE Software 2001]: an unverified controller behind a verified safety guard. It
  is the pattern behind our open modules.
- **Compiling programs into networks** (RASP, Tracr [Lindner et al., NeurIPS 2023], ALTA) and LLM-written weights
  are exact-but-manual or automatic-but-approximate. Ganglion's network output began there. §5.5 shows when it
  is, and mostly is not, worth choosing.

## 8. Conclusion

For finite reactive control logic, exhaustive proof is practical. Several things that tests and bounded checks
miss come from it directly: exact worst-case response times, lassos for starvation, and counterexamples that let
an AI author repair its design from one run. Certificates confirmed by a small checker written separately from the
specification move trust away from the tool and its solvers. Ganglion is slower than NuSMV and CBMC at what those
tools do. We think its place is next to them: a language and a trust layer for small controllers, with mature
model checkers as possible back-ends.

---

## Appendix A. Reproduction

Requirements: Python 3.10+ and `pip install -e ".[symbolic]"`. Optional: Docker (CBMC, NuSMV, Kind 2) and
`arm-none-eabi-gcc` with unicorn (M0+ cycles).

```
python docs/report/reproduce.py --list            # every check with its tier and expected time
python docs/report/reproduce.py                   # quick tier: C1-C5b, about 20 minutes
python docs/report/reproduce.py --tier full       # + C4d, C4e, C5c and the test suite, about 3 hours
python docs/report/reproduce.py --with docker     # + CBMC and NuSMV / Kind 2
```

Each check runs one command and compares its output with the claim: expected verdicts, worst waits and state
counts. It prints PASS or FAIL per claim and writes `build/reproduce/results.json`.

| id | claim (section) | command |
|---|---|---|
| C1 | asserts hold for any brain output (2, 5.1) | `ganglion system prove examples/reflex/reflex.gns` |
| C2a | elevator worst waits 22 / 10 / 22 (5.4) | `ganglion loop examples/elevator/loop.gnv` |
| C2b | elevator round 1 starvation lasso (5.4) | `ganglion loop examples/elevator/round1/starvation.gnv` |
| C3 | thermal guard T1–T4, worst 21 / 20 (5.3) | `ganglion loop projects/thermal_guard/loop.gnv` |
| C4a–c | old designs break, repair proves (5.3) | `ganglion loop projects/cmd_link_delay/{old_ref,old_codex,maint}/loop.gnv` |
| C4d | nowin mutant fails p4 and r2 (5.3) | `ganglion loop projects/cmd_link_delay/mutants/nowin/loop.gnv` |
| C4e | 3.7 M states × 128 proved (3.3, 5.3) | `ganglion loop projects/cmd_link_delay/round1/loop_full.gnv` |
| C5a | certificate accepted (4) | `ganglion certify examples/elevator/loop.gnv` then `checker/gncheck.py` |
| C5b | tampered certificate rejected (4) | `python -m unittest tests.test_cert.TestIndependentChecker` |
| C5c | cmd_link: 25 claims checked (4, 5.3) | `ganglion certify projects/cmd_link/round1/loop.gnv` then `checker/gncheck.py` |
| X1 | CBMC on the if/else reflex (5.1) | Docker image `ganglion-cbmc` |
| X2 | NuSMV / Kind 2, 50 checks (5.2) | `python benchmarks/compare/run.py` |
| X3 | M0+ cycles (5.5) | `python benchmarks/b_exp/three_way.py` |

The AI experiments (§5.4) need the Codex CLI and are not deterministic, so the reproduction script does not rerun
them. Their prompts, answers and logs are in the repository (`benchmarks/ai/`, `examples/elevator/`,
`projects/*/round1`, `projects/cmd_link_delay/maint`). The certificates and checks of those answers *are*
re-run above.
