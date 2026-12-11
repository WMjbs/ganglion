# Task 2: check module evidence "boxes" (and one fix), still from the specification only

Same rules as before (BRIEF.md): you are the independent implementation; use only `spec.md` and the files in this
folder; never open or import other Ganglion code.

`spec.md` changed: §9.3 now defines a third kind of module evidence, `"boxes"`: a split tree over the module's
domain whose every leaf must pass the obligations under "상자 증거" (interval propagation through the network,
three-valued rule conditions, both sides affine on the box, equal coefficients on wide variables and equal values
at the low corner). Small modules now come with `"exhaustive"` evidence instead of `"solver"`.

1. Extend `checker/gncheck.py` to check `"boxes"` evidence exactly as the spec defines it. Vectorize with numpy:
   `cases/thermal_guard/cert` has a module with about 3,000,000 leaves (domain of 143 billion points). Use exact
   integer arithmetic; if int64 could overflow for some network, fall back to Python integers for it.
2. Spec §2.4 now says a comparison that can never be equal because of the coefficients' gcd is an error for `!=`
   as well as `==`. Make the checker follow it.
3. Tamper tests in `scratch/` (never modify `cases/`): change one split value of a box tree, drop a subtree,
   change one network weight of a boxes-checked module (fix the hashes so only the evidence is wrong). All must be
   REJECTED.
4. Append to `checker/SPEC_ISSUES.md` any new ambiguity you met, and to `checker/RESULTS.md` the new results with
   timings.

Answer with a short summary: per-claim results for cases/thermal_guard, timings, tamper results, new spec issues.
