# Task 3: check assert evidence "boxes", still from the specification only

Same rules as before (BRIEF.md): you are the independent implementation; use only `spec.md` and the files in this
folder; never open or import other Ganglion code.

`spec.md` changed in §9.3: an `assert` claim may now have `"method": "boxes"` with a `boxes` file: a split tree over
the assert's abstraction (same file format as module box trees). The variables are the abstraction's free values in
the order defined under "자유 값의 순서". Each leaf must pass "assert의 상자 증거": interval evaluation of the opened
rule modules (three-valued conditions, candidate rules, hull of the candidates' output intervals, arithmetic
assignments clamped to the target range) and of the assert's condition, which must be true. A `"boxes"` assert is
checked regardless of the case limit.

1. Extend `checker/gncheck.py` to check assert `"boxes"` evidence exactly as the spec defines it, vectorized with
   numpy and exact integer arithmetic (Python integers where int64 could overflow).
   - `cases/thermal_guard/cert`: assert `s4_sensor_off` now has box evidence (its abstraction has 71 million cases).
   - `cases/elevator_abox/cert`: the elevator certificate made with every assert as box evidence (13 asserts) and
     every module as module box evidence.
   - `cases/cmd_link/`: a new project (command link over a lossy channel; `round1/` sources, `checks/` world model).
     Its certificate has no box evidence; it is a regression case for everything else.
   All three must be ACCEPTED, as must the earlier cases.
2. Tamper tests in `scratch/` (never modify `cases/`; fix the hashes so only the evidence is wrong):
   change one split of an assert box tree so a leaf is no longer decided, drop a subtree of an assert box tree,
   change the `opened` list of a box-evidence assert, and change a rule in a source module so that the assert's
   condition becomes false on some point of a leaf (the assert claim must then be REJECTED). All must be REJECTED.
3. Append to `checker/SPEC_ISSUES.md` any new ambiguity you met, and to `checker/RESULTS.md` the new results with
   timings.

Answer with a short summary: per-case results, timings, tamper results, new spec issues.
