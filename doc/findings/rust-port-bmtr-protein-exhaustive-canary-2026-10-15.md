# BMTR (batchReattachMTM) — protein-exhaustive specific-candidate weight canary (OPEN)

**Date:** 2026-10-15. **Status:** OPEN (task #114). **Branch:** `rust-port-p0-kernel-gaps`.
Commits: `844f1096` (engine), `aeef18b4` (gate), `da495ebf` (use_edge_peel fix + test.failing marker).

## What shipped (BMTR Phase-1)

`batch_reattach_move` (MT=116, `--weight-batch-reattach`) is in `rust/src/engine.rs` — the branch-axis
generalisation of `reattach_mtm_move`, reusing its undated-wrapper draws + `reattach_weight` +
`prune_graft_align_forward`/`prune_graft_forward` verbatim, with the branch-axis candidate SET replacing the
K length-try loop. Config rides `x5_json` (`w_batch_reattach`/`bmtr_candidates`/`bmtr_external`/`bmtr_reach`/
`bmtr_realign`/`bmtr_beta`); dispatch after reattachMtm / before the dated movers (`selectMove` order
`wSPM → wBMTR → wTVSM`); `runner.rs` maps 116 ⇒ "batchReattach". Both regimes (exhaustive/subsampled), both
externals (carried/uniform), realign + `--bmtr-no-realign`.

## Gate result (`§BMTR` in `engine-logsub-parity.test.ts`)

Mixed chain treeScale+branchSlide+batchReattach vs real `runMCMC`, N=120, 5 configs × 3 fixtures:

| config | DNA-4 | protein-6 | protein-8 |
|---|---|---|---|
| exh-carried   | **0** | **5.83e-4** | **2.84e-14** |
| exh-uniform   | **0** | **5.83e-4** | **2.84e-14** |
| sub-carried   | 0 | 0 | 0 |
| sub-uniform   | 0 | 0 | 0 |
| exh-norealign | 0 | 0 | 0 |

11/15 bit-identical 0.00e+0 (0 move/accept mismatch, final MSA+topology+BL identical everywhere). The 4
**exhaustive + realign + protein** cases diverge (marked `test.failing` — the strict `maxHR=0` assertion is
PRESERVED, so a fix fails the marker; NOT a relaxed-bound floor).

## Isolation (decisive diagnostics run this session)

1. **NOT the fast paths.** Forcing BOTH `use_edge_peel` and `use_fast_logsub` OFF (full peel + full
   `log_sub_history_mix` weight) leaves protein-6 at **5.83e-4 unchanged** (DNA/protein-8 got slightly
   worse: 1.42e-14 / 6.25e-13). So the big divergence is in the FULL reattach-weight path, not the
   carried-CLV/edge-peel optimisations.
2. **NOT scorer reuse.** A fresh-per-candidate `CarriedClvScorer` (vs the reused once-per-base scorer)
   is byte-identical ⇒ no RefCell state-leak across candidate edges. (Reverted to reused — matches
   `reattach_mtm_move`, faster.)
3. **`use_edge_peel`: the port spec's premise was wrong.** The spec said "re-peel == `usePeelBatch`
   forEdge ⇒ set use_edge_peel=false". But the per-edge peel (== TS forEdge, per
   `reattach-wholetree-peel.test`) diverges from the naive re-peel by ~5e-4, and TS's exhaustive BMTR
   uses `usePeelBatch` (forEdge). Gating `use_edge_peel` to the batch path (`realign && single-class &&
   N>=kStar`, = TS `usePeelBatch`) fixed DNA-4 (7e-15 → 0) but introduced protein-8's **2.84e-14**
   (edge-peel vs TS forEdge at the ULP) — a SEPARATE tiny peel-choice canary from the protein-6 one.
4. **Exhaustive-only + reattachMtm-clean.** The divergence is absent in subsampled (N=2 — doesn't sample
   the offending candidate) and the SAME `prune_graft_align_forward` is 0.00e+0 for `reattach_mtm_move`
   (whose single attach-chosen target never lands on the offending candidate). So it is a SPECIFIC
   candidate graft `(i,j,x,l,n)` whose full reattach weight the engine computes ~5.83e-4 off TS,
   surfaced only by exhaustive evaluation of the whole candidate SET (its weight enters `logZf`/`logZr`
   without being the selected/accepted one — hence `accMismatch=0`, final state identical).

## Pinpoint (TS-only gate diagnostic, this session)

The divergence is **exactly ONE move**: iteration **i=48** (SEED=9191, protein-6 exh-carried), logHR
ts=−1.8022100049009282 vs eng=−1.8016274001525260, Δ=**5.826e-4**. All 43 other batchReattach moves are
EXACTLY 0. So a single batchReattach move's weight-SUM (logZf or logZr) is off by 5.8e-4 — one candidate
in that move's set. (exh-uniform diverges identically ⇒ independent of the external g.)

## Next step (the fix)

A per-candidate weight-component native-repro, now scoped to the ONE move at iter 48:
- Add a debug field to `MoveChainOut` (wasm has no stdout) — e.g. `bmtr_debug: Vec<(iter, Vec<(target_branch,
  log_w)> fwd, Vec<...> rev)>` populated per batchReattach move — and mirror it in the TS batched block
  (push per-candidate `logW`). Run protein-6 exh-carried, diff the iter-48 candidate lists ⇒ the diverging
  candidate's `target_branch`.
- For that candidate, dump `prune_graft_align_forward`'s components (`log_lh_prime`, `log_prob_mid_fwd`,
  `dest_lift_sum`, `log_prob_align_fwd`, `log_q`) and diff against TS `pruneGraftAlignForward` — find the
  diverging term (the #91 engine-component-instrumentation methodology).
- Likely suspects for a protein-only, specific-graft, full-peel weight divergence: a length-cap
  (`maxInternalSeqLenRatio=2`) / envelope / NoTracebackPath edge case for that graft geometry, or a
  summation-order/− term in the realign weight assembly that only that candidate's structure triggers.
- protein-8's 2.84e-14 is the edge-peel-vs-forEdge ULP — resolve alongside (or confirm it's the inherent
  per-candidate edge-peel accumulation and chase to 0 via matching TS's forEdge summation).

## DEFERRED-BY-NAME (unchanged from the port spec Part 4)

deferred-pendant RB (`--bmtr-defer-pendant`), Mode-2 dated BMTR, GPU batched Forward, the `usePeelBatch`
whole-tree forEdge amortization (perf; the per-edge peel is the bit-match), N-candidate trajectory logging,
mixture×BMTR.
