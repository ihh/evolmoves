# M3 — topology-mixing failure at 12 leaves (root cause)

_2026-06-08 · Lambda · follow-up to the M3 Stage-3 result (pTopoD=0 at 12 leaves)._

## The symptom

M3 Stage 3 (top-3 finalists on the 12-leaf F-holdout) returned **displaced-init
pTopo = 0.000 for every setting** — chains started a few moves off the true
topology never recovered it in 5000 iterations. This is not a quiet caveat: it
means the sampler does no topology mixing at this scale.

## The diagnostic

`ts/experiments/benchmarks/m3/diag-topology-mixing.ts` runs the lean-mix kernel
on the 12-leaf F-holdout instance (seedBase 20260611, mean leaf L≈307) from a
truth init and a 5-PGA-displaced init, instrumenting `onProposal` for per-move
attempt/accept and topology-change counts, and computing the RF-to-truth
trajectory, distinct topologies, and `topologyTraceESS`.

| move | truth-init accept | displaced-init accept |
|---|---|---|
| alignSubtree | **0 / 863 (0.000)** | 17 / 780 (0.022) |
| pruneGraftAlign (SPRA) | **0 / 820 (0.000)** | 17 / 842 (0.020) |
| pruneGraft (SPR) | 1 / 810 (0.001) | 6 / 837 (0.007) |
| treeScale | 317 / 1685 (0.188) | 309 / 1704 (0.181) |
| branchSlide | 262 / 822 (0.319) | 265 / 837 (0.317) |

- **Topology-attempt fraction: 0.33** (PGA+PG), confirming the analytic 1.0/3.0.
- **Truth-init:** exactly **1** accepted topology change in 5000 iter; RF-to-truth
  stays 0; only branch-length moves are ever accepted. The chain is **frozen** at
  the global optimum — every alignment/topology proposal is downhill and rejected.
- **Displaced-init:** descends RF 16→10 in the first ~1000 iter, then **stalls at
  RF≈11** (trajectory `16 16 10 13 11 11 11 11 11 11`); 23 accepted topology
  changes, 6 distinct topologies visited, but **never reaches truth** (fraction at
  truth = 0). It is trapped in a **local** topology/alignment optimum — escaping
  needs an uphill move, which the sharp posterior rejects.

## Root cause

At 12 leaves × L≈307 protein the posterior is **sharp**: the substitution signal
(307 residues × 12 taxa) makes the true alignment/topology preferred by hundreds
of nats over neighbours. The bold proposals — a whole-subtree realignment
(AlignSubtree) or a prune-and-regraft (SPR/SPRA) — jump to regions that far worse,
so single-cold-chain acceptance collapses to ~0. The chain mixes **branch lengths
only**. This is the classic sharp-posterior / multimodal acceptance collapse, and
single-chain MCMC cannot cross the barriers.

## What this means for the M3 result

The M3 figure of merit (ESS_LL/sec) is dominated by what actually moves. At 12
leaves that is **only the branch lengths** — the alignment and topology are
frozen regardless of the move weights. So the M3 "lean mix wins" conclusion, at
scale, really means *"don't spend iterations on moves that are never accepted
anyway."* The per-step-efficiency tuning is valid and still the right default,
but it neither causes nor cures the topology-mixing barrier; it partly **masked**
it (ESS_LL/sec looked fine because branch-length mixing is healthy).

## Recommendation — replica exchange (parallel tempering)

The remedy is unambiguous and the codebase already supports it
(`RecoveryConfig.temperatures` / `swapInterval`, `runReplicaMCMCAsync`): run a
temperature ladder so hot rungs see a **flattened** likelihood, accept the bold
SPR/realign moves, cross the barriers, and propagate the mixing to the cold chain
via swaps. A **substitution-only** ladder (temper `T_sub`, hold `T_indel=1`) is
the right first cut — the sharp signal that rejects the moves is the substitution
likelihood, and sub-only tempering avoids the model-wide indel-length runaway
(see Ada's M2.E.2). `maxBranchLength` caps the hot rungs.

### Empirical test

_(Running: replica ladder T_sub=[1,2,4,8], swapInterval 50, on the same
displaced 12-leaf instance. Measuring per-rung SPR/realign acceptance and whether
the cold chain reaches the true topology. Results to follow.)_

This is the strongest near-term lever for Phase B at 8+ leaves; the M2
replica-ladder follow-ups (Ada) are directly relevant. It is orthogonal to the
move-weight tuning — keep the lean mix, add tempering.
