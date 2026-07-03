# Neural attachment-residual — first go/no-go measurement (2026-07-03)

**Harness:** `ts/experiments/nn-measure.ts` (P3). **Verdict: NO-GO for the minimal baseline** — the
trained linear residual *reduces* topology mixing by ~75%. But the failure is diagnostic, not a bug: it
pins the problem to **reward misalignment**, not regularization, and points at a concrete fix.

## Setup
Oracle mode, DNA, 6 leaves, `λ=0.03 μ=0.035 r=0.5`, displace 15, train 6000 iters → 1913 reattach rows /
2000 samples, A/B 6000 iters × 2 paired-seed replicates, `gpuPolicy:'neither'`, `EVOLMOVES_DISABLE_WGSL=1`.
BASE = likelihood-weighted attachment; TRAINED = BASE + `makeLinearResidualScorer(w)`.

## Runs (all NO-GO; verdict metric = topology-ESS/second)

| training | ‖w‖∞ | BASE topo-ESS | TRAINED topo-ESS | BASE align-ESS | TRAINED align-ESS | topoESS/s Δ |
|---|---|---|---|---|---|---|
| 200 ep, no L2 | 2842 | 206.3 | 49.2 | 123 | 129 | **−77%** |
| 15 ep, no L2  |  206 | 206.3 | 42.5 | 123 | 149 | **−80%** |
| 200 ep, l2=5  |   57 | 206.3 | 55.8 | 123 | 154 | **−74%** |

## Findings

1. **The collapse is ~constant (−74…−80%) across ‖w‖ ∈ [57, 2842] (a 50× range).** So it is NOT primarily
   over-peaking: shrinking the residual (fewer epochs, or L2) shrinks ‖w‖ 50× but does not lift the verdict.
   The *direction* the residual learns is what hurts, not its scale. (Regularization is still needed —
   unregularized REINFORCE on a softmax drives ‖w‖→∞ toward a deterministic policy — but it is secondary.)

2. **The residual TRADES topology mixing for alignment mixing.** Every trained run: topo-ESS 206→~50 (↓~75%)
   while align-ESS 123→~150 (↑~25%). The residual only touches the ATTACHMENT selection inside reattach
   (SPRA/PGA) moves — a TOPOLOGY move — yet it improves ALIGNMENT ESS and wrecks TOPOLOGY ESS.

3. **Leading mechanism — reward credit-assignment.** The training reward is the equal-weighted backward
   windowed-MSD (`nn-reward.computeWindowedMSD`, `[topo,branch,align]` z-scored equally), and a move is
   credited with the displacement in the window AFTER it. A reattach that makes a SMALL topology change is
   accepted more often and lets subsequent alignment moves mix → it gets credited with that (alignment)
   displacement; a BOLD topology jump is rejected more → credited with ~zero. So REINFORCE teaches the
   attachment residual to prefer HIGH-ACCEPTANCE, LOW-TOPOLOGY-CHANGE regrafts — the opposite of topology
   exploration. This is exactly the "reward is optimized, but it is the wrong measure-theoretic object"
   caution of the design §5 (and the δ-move / acceptance-collapse trap of §1), now observed.

## Recommended next steps (in order)

1. **Fix the reward for the attachment head.** The attachment selection is a topology move; reward it with
   TOPOLOGY displacement (RF²), not the equal-weighted composite dominated by alignment. Concretely: pass
   `weights:[1,0,0]` (or topology-heavy) to `computeWindowedMSD` for the attachment-residual reward — a
   one-line reward-design knob already in `nn-reward.ts`, currently unused by `trainFromData`. Re-run; expect
   the topo-for-align trade to shrink or reverse.
2. **Keep light regularization** (L2 + the design §E entropy bonus + grad clip) so the residual nudges rather
   than overrides — necessary but insufficient alone (shown above).
3. **Only then enrich features** (the deferred marginals / residue-Fitch / ∂ℓ∂t) and test a harder regime
   where topology mixing is genuinely the bottleneck. At 6 leaves the base likelihood policy already mixes
   topology well (BASE topo-ESS 206/2000) — little headroom for a residual to help even if perfectly aimed.

## Meta
The harness did its job: a clear, mechanistic go/no-go on the first real run, catching the failure mode the
design warned about. The whole log→train→deploy→measure loop is validated end-to-end. Reproduce:
`EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-measure.ts --mode oracle --leaves 6 --reps 2 --train-iters 6000 --ab-iters 6000 --displace 15 --seed 3000 [--l2 5]`.
