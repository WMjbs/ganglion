# Task: an independent certificate checker for Ganglion, written from the specification only

You are the **second, independent implementation**. The point is independence: write it ONLY from `spec.md` in this
folder. Do not look for, open or import any other Ganglion code anywhere on this machine (no `ganglion` package, no
files outside this folder). If the spec leaves something unclear, decide, write the decision down (see 4), and go on.

## What to build
`checker/gncheck.py`: one Python file (3.10+, standard library + numpy only; aim for well under 1,500 lines).

    python checker/gncheck.py PATH/cert.json [--limit N]

It implements spec §9.4 for certificates in format `ganglion-cert/2`:
1. re-hash every file in `files` (CRLF read as LF for text files) and reject on any mismatch;
2. parse and check the sources from scratch: `.gn` (§2), `.gns` (§7.1-7.3), `.gnv` (§8.1-8.2), network JSON (§3.3);
3. check every claim as §9.3 says: `module` (exhaustive comparison when it fits `--limit`, default 10,000,000 cases;
   otherwise or for evidence "solver": NOT CHECKED with the reason), `assert` (enumerate the abstraction; NOT CHECKED
   if it is over the limit), `always` and `respond` (holds: the node file is an inductive invariant, ranks decrease,
   the witness reaches `worst`; fails: replay the trace / lasso);
4. print one line per claim: `CHECKED`, `REJECTED (why)` or `NOT CHECKED (why)`, then a final line
   `CERTIFICATE ACCEPTED` or `CERTIFICATE REJECTED`; exit code 0 / 1.

Performance: `cases/thermal_guard` has ~430,000 nodes x 18 free value combinations per property; evaluate the
closed-loop step vectorized with numpy (whole columns at once), not one node at a time in Python. Target: each case
in a few minutes at most.

## Test material
`cases/<name>/cert/cert.json` for five cases (they reference their sources under `cases/<name>/src` and nearby).
Python with numpy: `d:/develop/other/hobby/ganglion/.venv/Scripts/python.exe`.
Run your checker on all five. Also make sure it REJECTS tampered certificates: e.g. a node file with one node removed,
`worst` lowered by one, a changed source file, a trace that does not fail. Do such tampering on copies in a scratch
folder inside this workspace (`scratch/`), never on `cases/`.

## Also write
- `checker/SPEC_ISSUES.md`: every place where `spec.md` was ambiguous, incomplete or seemed wrong, with the section,
  what you chose, and why. This list is as important as the checker.
- `checker/RESULTS.md`: the output of the checker on the five cases and on your tampered copies.

Answer at the end with a short summary: results per case, the spec issues (titles), and anything you could not do.
