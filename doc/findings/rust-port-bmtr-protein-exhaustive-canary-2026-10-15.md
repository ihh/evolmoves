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

## Component localization (per-candidate native-repro, this session)

Ran the per-candidate weight-component diff (engine `MoveChainOut.bmtr_debug` vs a TS `__BMTR_DBG` dump in
the batched block; both push per batchReattach move in trajectory-identical order ⇒ the diverging entry is
the iter-48 move). Result — the diverging move (k=15 = the 16th batchReattach = iter 48) has **one
candidate** (c=0, **target branch = 2**) whose weight differs, and **exactly one component**:

```
TS : {b:2, w:-107.55982269, llhp:-104.0016687308, lpaf:-0.00046065549813, dls:-4.44e-16, lpmf:-0.00010290650544, v:1}
ENG: {b:2, w:-107.55914401, llhp:-104.0016687308, lpaf:-0.00113933404493, dls:-4.44e-16, lpmf:-0.00010290650544, v:1}
```

`log_lh_prime` (llhp), `dest_lift_sum` (dls), `log_prob_mid_fwd` (lpmf) are **identical**. ONLY
**`log_prob_align_fwd` (lpaf)** differs: TS −4.607e-4 vs ENG −1.139e-3 (Δ6.787e-4 = the whole logHR gap).
`log_lh_prime` identical ⇒ **h′ (and its alignment) is identical** — so the SAME sampled pendant alignment
gets a different FORWARD DENSITY.

`log_prob_align_fwd` comes from `split_and_align` (`rust/src/engine.rs:10745`): `log_align` = the pendant
`align_nodes(h_m, m, h_x, x, l_mx, …)` forward density. It is **INDEPENDENT of both fast paths**: the 5.83e-4
is identical with `use_edge_peel` TRUE (edge-peel seqm) OR FALSE (exact `log_history_root_pswm` seqm), AND
with `use_fast_logsub` on/off. So the divergence is in the **core `align_nodes` forward-density computation**
(or `split_and_align`'s pendant assembly) for candidate branch-2's graft geometry — a geometry
`reattachMtm`'s single attach never targets (hence reattachMtm's protein-6 gate stays 0.00e+0 while
BMTR's exhaustive evaluation surfaces it). `align_nodes` is otherwise validated bit-identical, so this graft
exercises an uncovered path.

## `phi_mx` is identical ⇒ PURE DENSITY divergence (derived, no rebuild)

`dest_lift_sum` (dls) AND `log_prob_mid_fwd` (lpmf) are **bit-identical** between tiers (−4.44e-16 / −1.0290650544e-4).
`dest_lift_sum = log_prob_sampled_paths_prime − l_mx_lift`, and `log_prob_sampled_paths_prime` is
`log_sampled_paths_prob` over the oriented proposed paths **including `phi_mx`** (`engine.rs:9904`); `lpmf` is
the midpoint (phi_lm/phi_mn) density. Their identity ⇒ **the entire sampled path set (phi_lm, phi_mn, phi_mx,
phi_ik) is bit-identical**. So this is NOT a traceback-tie / path divergence — it is a **pure forward-DENSITY
divergence**: `align_nodes` samples the identical `phi_mx` but returns a different `log_align` (the pendant
forward-sampling density). Combined with the seqm-source-independence, the divergence lives in `align_nodes`'s
forward-density accumulation for this `(h_m, m, h_x, x, l_mx)`, for the identical path.

## Next step (the fix)

Instrument `align_nodes` (`engine.rs:10745` call; def earlier) for the branch-2 candidate at iter 48, both tiers:
- Dump, alongside the forward sampling density `log_align`, the **marginal** density
  `log_align_nodes_prob(phi_mx)` (validated bit-identical 1.8e-15 elsewhere) for the SAME path. If the marginal
  matches TS but `log_align` doesn't ⇒ the divergence is specifically in the forward-sampling-density
  accumulation (the per-traceback-step forward-weighted selection probabilities), not the path's intrinsic
  density. If the marginal ALSO diverges ⇒ the Forward matrix itself differs (seqm / emission / transition).
- Then dump the `seqm` (m-profile) used + the Forward matrix row sums to pin the cell. m is a freshly-spliced
  node (`split_branch`); its profile peel over the gapped `h_m` is the prime suspect, but seqm-source-
  independence means look at the x-observed / emission / gap-handling in the forward too.
- The protein-8 2.84e-14 is a separate edge-peel-vs-forEdge ULP (resolve or confirm inherent).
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
