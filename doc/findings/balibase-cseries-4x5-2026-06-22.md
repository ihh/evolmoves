# BAliBASE 4-family × 5-model eval: LG / +Γ4 / +C10 / +C20 / +C60 (2026-06-22)

Task #141.  First end-to-end run of the LG+C-series profile mixtures (built in
this cycle) and +Γ4 against plain LG on four BAliBASE families, after the
BlockyRateMatrix O(C·A²) storage refactor + transitions-only + lazy-emission
fixes made the mixture *likelihood* fast (LG+C60 ~19 ms/eval).

## Setup

- Families: BB11002, BB11020, BB12002, BB12029 (`~/bio-datasets/data/balibase/bali3`).
- 5 models: `lg.json`; `lg.json --gamma 4`; `lg-c{10,20,60}.json`.
- **Shared LG warm-start per family** (the warm-start aligner does not support
  blocky models — `init -m lg-c10.json` throws in `fsa/pipeline.ts`), then MCMC +
  MEA(tcs) consensus + `score-msa` under each model from the same start.  Cleaner
  comparison (identical start) but means per-model warm-start is a future item.
- `consensus-alignment` has no `--gamma`, so the +Γ4 consensus is decoded under
  base LG (second-order effect on column probabilities).
- Hands-free `--target-ess 100`, `--max-seconds 240`, full envelope, CPU/WASM
  (`DISABLE_WGSL=1`).  Per-cell sample count (n) reported — it is the confound.

## Result (MEA-tcs consensus SPS / TCS vs reference; n = post-burn-in samples)

```
family        LG  (n)         +Γ4 (n)        +C10 (n)       +C20 (n)     +C60        MUSCLE
BB11002   .324/.171 (250)  .250/.209 (86) .255/.158 (42) .247/.150 (9) .272/.128(1) .465/.227
BB11020   .545/.131 (60)   .480/.100 (32) .513/.175 (8)  .405/.131 (5)  MCMC_FAIL   .649/.210
BB12002   .907/.737 (139)  .902/.724 (40) .874/.658 (14) .871/.683 (4)  MCMC_FAIL   .909/.733
BB12029   .753/.465 (24)   .753/.475 (7)  .732/.431 (4)  .731/.422 (1)  MCMC_FAIL   .804/.502
```

## Reading it

1. **All five models run correctly** — the C-series load, score, and sample with
   no crashes.  The storage/perf work paid off: the mixture likelihood is fast.
2. **The comparison is confounded by sample count for the mixtures.**  In a 240 s
   CPU budget LG gets 24–250 samples, +Γ4 7–86, +C10 4–42, +C20 1–9, and **+C60
   produces <1 post-burn-in sample on 3/4 families** (`MCMC_FAIL` = too slow, not
   a crash: ~a handful of MCMC iterations in 240 s).  C20/C60 are too
   sample-starved for a fair consensus.
3. **Where samples are adequate (LG, +Γ4): +Γ4 ≈ LG** — near-tied on BB12002
   (.907/.737 vs .902/.724) and BB12029, LG modestly ahead on BB11020.  Consistent
   with the earlier "+Γ4 at parity with LG08" finding.
4. **MUSCLE leads on SPS (pair recall) on all four**, and on TCS (column recall)
   on three — but **EvolMoves (LG, MEA-tcs) beats MUSCLE on TCS on BB12002**
   (.737 vs .733, 179 vs 178 reference columns).  This matches the 218-family
   5-method run, where EvolMoves wins per-family TCS on ~46% (44/95) while MUSCLE
   leads the aggregate; the three TCS losses here are the short/divergent RV11
   families (BB11002, BB11020) + BB12029, where MUSCLE is strongest.  Per-family
   decoder check on BB12002: MEA-tcs (.737) > FSA-on-trace (.712) > warm-start
   (.696) — the MCMC consensus does improve on the starting alignment.

## The real bottleneck (next target)

Mixture *likelihood* is fast now, but mixture **MCMC** is gated by the
**alignment-proposal Forward**: its match emission is O(L²·C·A) and the xOdds
precompute O(L·C·A²), paid per alignment move and NOT cached across iterations
the way the column-likelihood memo is.  That is why +C60 manages only a handful
of iterations / 240 s on these L≈80–130 families.  Levers, in rough order:
- **GPU**: the WGSL Forward is already blocky-aware (parity-validated this cycle)
  and would parallelize the L²·C·A work — but these families sit below the default
  GPU engage threshold (√(Lx·Ly) ≥ 200) and this box's GPU is ~1.25× slower on the
  full stack, so it needs the threshold lowered / a faster GPU to pay off.
- A per-iteration **xOdds/logMatch cache** for the proposal Forward (analogous to
  the column-likelihood memo).
- Cheaper move mix for mixtures (down-weight full-envelope realignment).

Bottom line: the C-series is correct and usable for the likelihood; **+C20/+C60
are not yet practical for full-MCMC alignment on CPU** until the proposal Forward
is accelerated.  C10 is borderline; +Γ4 and LG are the practical protein models.

Raw per-cell TSVs + logs: `/tmp/c5x4/`.
