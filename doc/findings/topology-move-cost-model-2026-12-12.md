# A cost model for one topology attempt, and where the BAli-Phy gap actually is

2026-12-12.  Ian: *"I want to understand why BaliPhy is faster.  So far you haven't given
clearly reasoned, theory grounded answers supported by clear data."*  Fair.  This file is the
model, its predictions, and the measurements that test them — in that order.

## 1.  The model

Both samplers do the same two things per topology attempt: resample the alignment near the
changed edge, then score the substitution likelihood.

**BAli-Phy** (`three_way_NNI_sample` → `sample_A5_multi`; 94 % of their NNI attempts):

    T_bp = K·M·S̄²·c_dp            (alignment: 1-D DP over EXISTING columns)
         + K·d·M·A²·c_peel        (substitution: memoised, d = O(1))

**EvolMoves** (`nniAlign`):

    T_em = P_dp·Lx·Ly·A·c'_dp     (alignment: 2-D pair-HMM Forward)
         + P_peel·B·M·A²·c_peel   (substitution: recomputed, B = 2N−2)

Symbols: K candidates, M alignment columns, S̄ per-column allowed states, d dirty branches,
A alphabet, B branches, N taxa, L sequence length, P passes.

## 2.  The two structural differences, each one line of their code

**(a) The alignment DP is linear for them, quadratic for us.**
`sample-A5.cc`: `a1234 = remove_silent(...)` then `new DParrayConstrained(a1234.size(), m12345)`
— an ARRAY indexed by existing column, with the four OUTER nodes' alignment held FIXED and
`Matrices->states(c2+1) = allowed_states_for_mask[mask]` restricting the state set per column by
residue presence.  Their own `order_of_computation()` returns `Σ_c |states(c)|·|states(c+1)|`.
Ours is a 2-D Forward over `(Lx,Ly)` with an A-wide emission dot per match cell.

**(b) Their dirty-CLV set is O(1); ours is O(N).**
`sample-topology-NNI.cc:644`:

    PP.select_root(b);              // root the tree AT the branch being changed
    PP.cache_likelihood_branches();

Rooting at the modified edge leaves no path-to-root to dirty.  We peel from
`canonical_root` = `max(node id)` and walk all `B = 2N−2` branches on every call.

⛔ **BOTH ARE SPEC DIVERGENCES ON OUR SIDE**, not ideas we lacked — see
`doc/plans/spec-vs-rust-audit.md`.  `\alignnodes` (main.tex:3046) stipulates rooting at `m`,
`\splitandalign` (:3127) at `l`; `\columnprob` (:882) holds "for any root in r", which is the
licence that makes the local root free.  `\secref{minimalrealignenvelope}` (:1477) states the
minimal envelope is "used by \prunegraftalign / NNIA ... holding the cross-topology-persistent
matches fixed".

## 3.  Predictions, and the measurements that test them

Controlled simulated fixtures (`evolmoves simulate`, balanced trees, LG08), so L and N are the
independent variables and no fixture dimension is baked into the result.  Startup removed by
differencing n=4 against n=12.

    prediction                                   predicted    measured
    1. our DP ~ Lx·Ly·A    (full envelope)       slope 2      1.98   (R² 1.000)
    2. our DP ~ L·s        (minimal envelope)    slope ~1     1.32   (R² 0.913)
    3. our peel ~ P·B·M, M ~ L                   slope 1      0.98   (R² 0.996)
    4. our peel ~ B = 2N−2, N 8→32               5.12×        4.84×
       our DP independent of N                   flat         1.3 % spread
    5. their DP: column-steps per DP call = M    M ≈ 33       32.7   (L=30)

★ The model also REPRODUCES the previously measured branch-column ratio with no fitting:
`(P·B)/(K·d) · (M_em/M_bp) = (1.40·21)/(3·1.07) · (695/481) = 9.2 × 1.44 = 13.3×`, against a
measured 13.3×.  `d = 1.07` is the back-calculated dirty-branch count — i.e. O(1), as (b) says.

### The minimal envelope does what the spec says it does

    L     full envelope   minimal envelope   ratio
     30         502,249             53,516     9.4×
     74       2,832,703            130,118    21.8×
     93       4,459,819            149,430    29.8×
    162      13,778,159            755,545    18.2×
    299      46,720,720            825,732    56.6×

The saving GROWS with L (ratio ∝ L^0.78), which is the signature of the lower exponent rather
than a constant-factor win.  ⚠ R² 0.913 vs the full envelope's 1.000: pin density varies across
independently simulated fixtures because I did not control it.  That slope is softer than the
others and should be re-measured at controlled pin density.

## 4.  A third lever, found by decomposing the remainder

Per attempt (full envelope, BB12029, 215.5M Ir): peel 53.7 %, alignment DP 17.9 %, and a
remainder of 28.3 % which decomposes as `probspace_prep` 7.5 %, `log_align_nodes_prob` 3.3 %,
allocator+memset+memmove 4.7 %, `build_msa` 2.0 %, `exp_at` 1.6 %.

`probspace_prep` runs **9,192 `log_sum_exp` calls per attempt at ~1,763 Ir each**, and allocates
a 20-element scratch buffer on each one (9,204 `calloc` + 9,240 `free`).  It computes
`xOdds[i][j] = log Σ_κ (x[i][κ] + log_sub[κ][j])` in log space and then exponentiates the whole
result for a probability-space DP.  The identical quantity in probability space is one row of an
`(L×A)·(A×A)` gemm: ~20 mul-adds, no transcendental, no allocation.  This is the project's own
documented probspace conversion ([[probspace-dp-conversion]]), applied to the DP, the traceback
and Felsenstein, but not to this prep.

★ Also measured: **we run the alignment DP TWICE per attempt** — `prune_graft_align_forward`
(forward realign) and `log_align_nodes_prob` (reverse density), 6 calls each per 12 attempts.
`sample_A5_base` returns `{Matrices, sampling_pr}` from ONE DP, so their proposal density is
free.  Per-attempt DP *count* is comparable (3 vs 2); the gap is per-DP cost.

## 5.  ⛔ Three measurement traps, all of which bit me in this session

1. **Substring conflation.**  `propagate_toward_root` matches BOTH
   `propagate_toward_root_fixed<20>` (35.0M) and a generic `propagate_toward_root` (9.9M);
   `DParrayConstrained::forward` matches both `forward(int)` (per column) and `forward()` (per
   DP).  Match the FULL signature.  (This is the third recorded instance.)
2. **Inlined callees.**  `propagate_toward_root_fixed` is `inline`, so callgrind attributes most
   of its body to the caller and its self-Ir UNDERSTATES it ~10×.  Use call COUNTS (exact,
   inline-immune) for structural claims, not self-Ir.
3. **Startup domination.**  A 12-iteration BAli-Phy run is ~99 % startup
   (`read_cached_module` 1.9B, cereal 0.6B, malloc/free 4.8B of 19.4B total).  Per-CALL figures
   are startup-immune; totals are not.  Difference two iteration counts, or use per-call.

## 6.  What the model says the levers are worth

From the measured 199.3M/attempt split on BB12029 (N=12, B=22, L≈480):

    as measured            DP 91.0M   peel 70.0M   other 38.3M  = 199.3M
    + minimal envelope     DP ~3.0M   (≥30×; measured 57× at L=299, rising with L)
    + spec rooting + memo  peel 6.4M  (B/d = 22/2 = 11×)
    both                   DP 3.0M    peel 6.4M    other 38.3M  =  47.7M   vs BAli-Phy 23.2M

⇒ the remainder becomes ~80 % of the attempt and is the next thing to decompose.  `probspace_prep`
and the allocator traffic are already 12 % of it and are addressable by the §4 conversion.

## 7.  ★ The levers are COUPLED: the envelope is a precondition for the CLV cache

The three levers are not independent, and this reorders the work.

A CLV cache keyed on `(node, column)` is only useful for the columns that SURVIVE the move.
✔ MEASURED at full envelope: between the current state and an `nniAlign` proposal, only
**19-27 % of columns survive** (content overlap, 10 consecutive proposals).  With local rooting
giving ~`(B-2)/B = 20/22 = 0.91` clean nodes, the reusable fraction is `0.91 × 0.25 ≈ 0.23`,
i.e. **~1.3×, not the 11× the dirty-node count alone suggests.**

What makes BAli-Phy's cache pay is that `sample_A5_multi` resamples ONLY the two internal
nodes' placement through the EXISTING columns — `a1234`, the four outer nodes' alignment, is
held FIXED — so from every outer subtree's point of view the columns do not move at all.  Their
`select_root(b)` + memo table and their fixed-outer-alignment DP are **one mechanism**, not two.

⇒ **Our minimal realign envelope is the same construction** (pin the cross-topology-persistent
matches), so it is the PRECONDITION for a CLV cache to pay, not a parallel optimisation.
Implementation order is therefore forced:

  1. settle the minimal-envelope default (a spec divergence; its justifying RFdist/sec
     measurement must be RE-DERIVED now the cost half is ~57× better) — zero new code;
  2. then the local rooting + per-branch CLV cache (proposal Phase 3), whose win is bounded by
     the column survival that (1) determines;
  3. `probspace_prep`'s log-space→probspace conversion, independent of both.

⚠ (3) is NOT the quick win it first looks: `log_sum_exp` subtracts a per-position max, so a
probability-space gemm needs per-row scaling and is therefore a RE-BASELINE, not a bit-neutral
refactor.  The bit-neutral part of it is only the per-call `vec![0.0; a]` scratch allocation
(9,204 `calloc` + 9,240 `free` per attempt, ~0.25 % of the attempt).

⬜ OWED before (2) is sized: re-measure column survival with the minimal envelope ON.  It needs
engine instrumentation (a rebuild), so it is blocked behind the RFdist/sec A/B currently using
the binary.

## 8.  ⛔ Our pin and A5's are DIFFERENT restrictions, not strong/weak versions of one

Ian (2026-12-12): *"It may be that the minimal envelope is not justified on RFdist/sec grounds,
but we need to compare like with like on BaliPhy."*

The two constructions restrict OPPOSITE things:

- **`sample_A5_multi` fixes the FRAME.**  `a1234` — the four OUTER nodes' mutual alignment — is
  held fixed, and the two INTERNAL nodes (the quantity being resampled) are free to take any
  placement through those columns, with `allowed_states_for_mask` restricting only by residue
  presence.  The resampled object has its full freedom.
- **Our minimal envelope restricts the RESAMPLED OBJECT.**  `cross_topology_persistent_pin_columns`
  (`regraft.rs:48`) pins a column only when all five of `{j, x, e, i, k}` are present — and `x`
  is the MOVING SUBTREE ROOT — then passes each kept column with `x`'s own residue position in
  it.  So a pinned column fixes where the moving subtree sits, which is exactly the degree of
  freedom the proposal exists to explore.

⇒ "pinning costs mixing" is NOT established by our measurement, because our pin is not their
pin.  A5 pins the frame and loses no proposal freedom; ours pins the proposal.  That asymmetry
is a sufficient mechanism for the measured RFdist/sec 0.34× on its own, with no implication that
a frame-only pin would cost anything.

### The like-for-like design (running)

One fixture (BB12029 warm start), one wall budget, **CPU-ISOLATED, arms strictly in series**
(a timed A/B with concurrent load is this project's recorded trap, and it had already
contaminated my first attempt at this comparison):

    A  ours, FULL envelope     — the shipped default; violates \secref{minimalrealignenvelope}
    B  ours, MINIMAL envelope  — spec-compliant; old verdict measured against the masking build
    C  BAli-Phy                — the reference, whose A5 pins the frame not the proposal

⚠ Metric is RFdist/sec.  moves/sec is what mis-reported this trade the first time
([[minimal-envelope-topology-mixing-loss]]).  ⚠ BAli-Phy has no wall-clock flag, so arm C is
bounded with `timeout` and its ACTUAL wall is measured.

⬜ If B still loses to A on RFdist/sec while C does well, the next experiment is the
**frame-only pin**: drop `col_has(col, x)` from the predicate and `x`'s entry from each kept
column, so the outer nodes' mutual alignment is pinned but the moving subtree floats — i.e. the
actual A5 analogue.  That is a code change on a DB-validated path and needs
`_stat_db_minimal_envelope` re-validation.
