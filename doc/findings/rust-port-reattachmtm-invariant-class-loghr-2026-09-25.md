# Rust-engine reattachMtm logHR trace divergence under an invariant class (+I) — OPEN, benign, under investigation (2026-09-25)

**Status:** OPEN (actively drilling). **Benign / DB-preserved:** the divergence is a logHR *trace*
difference on **rejected** reattachMtm moves — the sampled state (final MSA, branch lengths, sampled
mixture) is bit-identical, `accMismatch=0`, `pwMismatch=0`. It is NOT a sampling-correctness bug; it is
a bit-identity ledger gap (the trace value differs by a non-machine-precision amount, up to ~3–5 nats).

## What it is

In a SAMPLED-mixture chain (treeScale+branchSlide+pInvSlide+alphaSlide+alignBranch+reattachMtm) under
**+I+Γ** (invariant class present, `p_inv>0`), the engine's `reattachMtm` computes a logHR that differs
from `runMCMC` by ~0.1 nat (protein-6, iter 57) up to ~3.14 (DNA-4) / ~5.12 (protein-8) at a FIXED
+I+Γ mixture (`p_inv=0.3976, α=0.2603`). The move REJECTS on both sides, so nothing downstream diverges.

- **+Γ ONLY (no invariant class): bit-identical.** `reattachMtm` (uniform AND likelihood attach) at
  fixed α=0.5 and α=0.4197 is byte-identical to runMCMC.  So the trigger is the **invariant class**.
- **Both uniform AND likelihood attach diverge** ⇒ NOT the D3 attach scorer (`score_edge` is
  byte-identical under +Γ/+I/+I+Γ — the `engine_carried_clv_score_edge_mix` gate = 0.00e+0).
- **alignBranch / alignNode / alignSubtree under +I+Γ: byte-identical** — even though alignNode/Subtree
  share `split_and_align` (SampleMidpoint + AlignNodes) with reattachMtm.  So it is NOT split_and_align.

## Localization so far (all byte-identical — the divergence is NOT here)

Using `engine_prune_graft_align_forward_mix` (a mix variant of the D5.2 breakdown export, added as
scaffolding) vs TS `pruneGraftAlignForward` with a +I+Γ BlockyRateMatrix `params.sub`
(`tkf92ParamsFromState`):

- The full per-candidate breakdown under +I+Γ is **byte-identical** over 40–60 attachments on BOTH the
  original fixtures AND a pre-reattached history AND the captured degenerate iter-57 history:
  `logLHPrime` ≤ 2.84e-14, `logProbAlignFwd/Rev`, `logProbMidFwd/Rev`, `logProbSampledPaths[Prime]`,
  `destLiftSum`, `srcLiftSum`, `lenLn/lenIk`, `valid` — ALL match.
- So `log_sub_history_mix` (the weight likelihood), the realign align/mid/lift densities, and validity
  are all correct under +I on the reattach path.

The iter-57 triggering history is DEGENERATE: two **empty-sequence internal nodes** (`seq_len=0`) and a
**degree-2 node** — features the standard fixtures never have (produced by the evolving chain).

## The remaining suspect (next step)

Since every breakdown COMPONENT is byte-identical, the residual must be in `reattach_mtm_move`'s MTM
ASSEMBLY under +I: `log_a = log_zf − log_zr + log_attach`, where `log_zf = logSumExp(K fwd weights)`,
`log_zr = logSumExp(star_home + K−1 reverse weights)`.  All the weights are `reattach_weight(bd, …)` of
byte-identical breakdowns, so on paper `log_zf`/`log_zr` should be byte-identical too — yet the assembled
`log_a` diverges.  The gap must therefore be a **selection (`star_idx`) or rng-draw-count difference**
inside the MTM loop that is +I-triggered (indirectly — e.g. +I shifts a candidate's weight enough that
the engine and TS pick a different MTM winner ⇒ different `star_home` in `log_zr`), OR a subtle
combination difference on the degenerate (empty-seq / degree-2) history.

**Next step:** instrument the engine `reattach_mtm_move` to expose `log_zf`, `log_zr`, `log_attach`,
`star_idx`, and the per-try weight vectors in the move trace (or a debug export), run the +I+Γ chain to
the divergent iter, and compare each against a TS `reattachMTMProposal` decomposition at the SAME state
(capture the live `h_pre` History + matched fork seed).  That pinpoints whether it is the winner
selection, a reverse-trial weight, or the `log_attach`/assembly — then fix + gate on 4/6/8 × DNA/protein
under +I / +I+Γ.

## Scaffolding in place

`engine_prune_graft_align_forward_mix` (engine.rs + wasm_api.rs) — the +Γ/+I breakdown export used above;
`engine_carried_clv_score_edge_mix` (shipped in 2f466026) — the score_edge-under-mixture export.  Both
reduce to their single-class counterparts for the trivial mix.

## Scope note

The default CLI runs `--gtr --gamma` (+Γ) commonly and `--gtr --invariant` (+I) less so; +I+Γ combined
is the affected regime.  Because the divergence is on REJECTED moves and DB is preserved (Extension-I
firewall), a run under +I still samples the correct posterior — this is a strict bit-identity gap, not a
correctness gap.  Tracking to full bit-identity per the ledger rule.
