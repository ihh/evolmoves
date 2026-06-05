# SMIDE WebGPU Forward — per-row f32 rescale (deferred)

Status: **attempted, reverted, deferred.** Notes for whoever picks it up.

## Why

`smideForwardWebGPU` runs the Forward DP in f32 (WGSL has no f64).  In the
odds-ratio convention the dp values grow in magnitude with the row index,
and f32 absolute error is ∝ magnitude.  Measured against the f64 WASM
reference (NVIDIA/Vulkan):

| Ly  | abs err | rel err |
|-----|---------|---------|
| 120 | 8.6e-5  | 1.0e-7  |
| 255 | 1.5e-4  | 8e-8    |
| 1000| 5.5e-3  | 1.1e-6  |

So the **relative** error is already at the f32 floor (~1e-7 ≈ machine
eps); only the **absolute** error grows (because the value is large).
A per-row max-rescale (keep the row's dominant log-value at 0) would cut
the absolute error ~5–10× at long lengths.  This is a *modest* win — it is
NOT a correctness issue, and most proteins (Ly < 1000) are already under
1e-3 absolute.  Hence: deferred, not urgent.

## What was attempted (commit reverted; see git history near 7c9fb4d)

Per-row, in-place, after the chunk loop in `smide_forward_rowscan.wgsl`:
1. reduce `row_max = max_{j,s∈{M,I,D}} dp[i,j,s]` (workgroup tree reduce);
2. subtract: `dp[i,j,s] -= row_max` (NEG_INF cells saturate);
3. record `offset[i] = row_max` to a 5th storage binding.

Host (`dispatchers/smide.ts`): read `offset[]` back, form
`cumOffset[i] = Σ_{k≤i} offset[k]` in **f64**, and un-rescale every read:
`getLogF(i,j,s) = dp_rescaled + cumOffset[i]`,
`logForwardInternal += cumOffset[Lx]`.

## What went wrong

It returned **wrong** values: a systematic offset (~1–4 nats) that did not
match f64.  Instrumented dump (Lx=80, Ly=70, per-row reduce vs CPU
absolute row-max):

```
row : kernel offset[i]   CPU abs row-max   expected increment
 0  : -4.2190            -4.2190           -4.2190   (ok: no prior row)
 1  : -1.6185            -1.6185           +2.6006   (offset == ABSOLUTE max, not increment!)
 2  : -0.8717            -3.0548           -1.4363   (neither absolute nor increment — in-between)
```

`offset[1]` equals the **absolute** row max, meaning **row 1 computed its
Forward reading row 0 *un-rescaled*** — row 0's rescale write was not the
version row 1's dispatch read.  `offset[2]` is neither the absolute max nor
a clean increment — an in-between value, i.e. a *partial-visibility* (race)
signature, not a clean deterministic miscalculation.

## Is this a commutativity failure? (No — it's ordering/visibility.)

A natural hypothesis: "in-place rescale-by-max doesn't commute with the
affine (logaddexp-semiring) composition, so a second pass is needed."

The **math commutes**: the rescale subtracts a single *uniform* per-row
constant `c` from every cell of row i.  `logaddexp` is shift-equivariant
(`logaddexp(a−c, b−c) = logaddexp(a,b) − c`), and so is the affine scan
element `(u, v)`: subtracting `c` from the `u` components shifts the
composed `U` by `−c` and **leaves `V` (the accumulated `v = log_trans[I→I]`)
unchanged** — `(logaddexp(u_b−c, v_b+(u_a−c)), v_b+v_a) = (U−c, V)`.  The
I-scan, the M/D logaddexp, and the cross-chunk carry are all in one uniform
frame per row, so a uniform per-row shift passes straight through.  With
perfect cross-dispatch visibility, `dp[i,*] = F_true[i,*] − cumOffset[i]`
exactly and the host un-rescale is exact.

The empirical failure is consistent instead with a **cross-dispatch
memory-ordering / visibility problem**: the dispatcher submits one row per
`queue.submit()` to enforce inter-row ordering; the basic single
compute-write to `dp[i,*]` *is* reliably visible to row i+1's next submit
(the un-rescaled multi-block kernel validates at rel ~1e-7).  Adding a
*second* in-place RMW of the same cells (the rescale) at the end of row i's
dispatch is apparently not consistently ordered before row i+1's read — the
mixed-frame offsets above are the tell.

So the user's conclusion ("a second pass is needed") is **right in
outcome**, but for ordering, not commutativity.

## Proper-fix architecture (any one of these)

1. **Separate rescale pass per row.** After row i's compute dispatch, a
   second dispatch (its own submit, or a second compute pass in the same
   encoder so the inter-pass barrier orders it) does reduce-max → subtract →
   record `offset[i]`.  This makes the rescaled values a distinct,
   properly-ordered write that row i+1 is guaranteed to read.  Cost: 2×
   submits per row (already O(Lx) submits, so no asymptotic change).
2. **Single-submit all-rows kernel.** One workgroup iterates rows serially
   with `workgroupBarrier()`s between rows (a persistent-kernel style),
   keeping the rescale and the next row's read in the *same* workgroup —
   no cross-submit hazard at all.  Bigger rework, but it *also* removes the
   O(Lx) submit overhead (a perf win) and is the natural substrate for the
   #170–#172 linear-space strip DPs.
3. **Thread the cumulative offset into the kernel.** Keep dp un-rescaled in
   the buffer but pass a per-row running `cumOffset` scalar (uniform) the
   kernel subtracts when reading the previous row; equivalent to (1)/(2) in
   effect.

Recommendation: do (1) first (smallest change, directly testable against
the existing parity harness at Ly = 256/700/1000); reach for (2) only if
the single-submit kernel is being built anyway for perf or linear-space.

## Validation bar when re-attempting

- Ly ≤ 255 (single chunk) must still match WASM at rel ~1e-7 (regression).
- Ly = 256 / 700 / 1000 (2–4 chunks): the **absolute** error should drop to
  ~1e-4-or-better (vs 5.5e-3 today at Ly=1000), confirming the rescale
  actually helped — not just "still correct".
- Cross-check the per-row `offset[i]` equals the **increment**
  `rowmax_true[i] − cumOffset[i−1]`, not the absolute max (the bug above).
