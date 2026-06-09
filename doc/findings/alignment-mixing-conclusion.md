# Alignment mixing at protein scale — diagnosis + the fix (overnight conclusion)

_2026-06-09 · Lambda · the "read this first" synthesis. Ties together tonight's
empirical bottleneck (`m3-topology-mixing.md` Batch 8 + `m3-alignment-recovery-plan.md`
empirical update), the BAli-Phy source review (`baliphy-mcmc-kernel-guide.md`), and
the recommended next step. New diagnostics: `ts/experiments/benchmarks/m3/diag-{gap-decompose,recover-trajectory,as-reject-decompose}.ts`._

## The diagnosis (pinned, quantitative)

The 12-leaf protein chain reaches the right topology but sits hundreds of nats below
truth because the **leaf alignment is frozen**. Three measured steps:

1. **~80% of the displaced gap is the SUBSTITUTION term** (mis-paired residues), not
   indel/gap structure (`diag-gap-decompose`). No internal-sequence length blow-up.
2. **Every alignment-changing move accepts ~0%** over 30-min chains: AlignSubtree
   **0/777**, PruneGraftAlign **0/785**, NNIAlign **1/3108**. Only branch-length moves
   (treeScale 20%, branchSlide 31%) and alignment-free NNI (1.8%) accept. The dSub the
   chain *does* recover is **branch-length re-fitting of the fixed bad alignment**, not
   alignment repair; `alnDist`-to-truth stays frozen (~0.13).
3. **Why ~0%:** every whole-subtree alignment resample proposes a **strictly worse**
   alignment — `frac(Target>0)=0` over 128 proposals (band 24 *and* full), even the best
   is 205–334 nats worse, and not one improved the substitution term (`diag-as-reject-decompose`).
   It is **length-driven** (L=10 accepts ~7%; L≈300 accepts 0% at **both** 4 and 12
   leaves → sequence length, not tree size), and **no band / subtree-size / weight lever
   changes it** (full band, subExp 0.7, alignSubtree wt 6 all leave `alnDist` frozen).

## The architectural root cause

`AlignSubtree` resamples **one** pairwise alignment at a time, conditioned on **concrete
internal sequences** (sampled) with the rest of the alignment held fixed. To fix a
mis-paired leaf residue you must re-pair across **multiple branches at once** (leaf↔parent
AND parent↔sibling/grandparent); a single-branch conditional provably cannot, and
resampling against a *wrong concrete internal sequence* just reproduces a wrong alignment.
The proposal is a typical draw from a **high-entropy** conditional, which at protein length
never beats the current branch-length-optimized point → reject.

## The fix (BAli-Phy's mechanism, source-verified)

BAli-Phy does **not** use single-branch banded resampling — its author explicitly
abandoned the band-around-the-current-path approach as "broken/reversibility-fragile"
(`std::abort()` in `sample-tri.cc`). Its workhorse is the **around-a-node Gibbs resample**
(`sample_node` 3-way, `sample_A5` 5-way): resample **all** pairwise alignments incident to
an internal node **jointly**, and — the crux — **marginalize the internal node's characters
via Felsenstein CLVs**: the alignment DP's match emission is the CLV dot product `m1·m2`
(`DPmatrixEmit::emitMM`), integrating out the internal residue **and** the alignment columns
in one DP. No tempering; same TKF-family indel model (RS07/TKF2). **The difference is purely
the move**, not the model.

Ranked fixes (matching our evidence):
- **#1 — add a 3-way around-a-node alignment resample with CLV emissions** (the `sample_node`
  analog). Directly attacks the coordinated-re-pairing failure our single-branch move can't reach.
- **#2 — make NNIAlign re-derive its alignment per candidate by DP + `choose_MH`** (BAli-Phy's
  `three_way_NNI_sample`) and **drop the path-relative band** (use full / sequence-anchored
  diagonal band).
- **#3 (secondary)** — full/diagonal band in AlignSubtree; indel-prior annealing — but
  annealing alone won't supply the re-pairing power (the gap is substitution-side); that must
  come from #1. (NOT the fix: a bigger band, parallel tempering alone, or marginalizing
  alignments in topology moves — we already find the right topology.)

_Source-verified (not hallucinated): `dp-matrix.cc:435 total += m1[t]*m2[t]` (CLV
dot-product match emission), `src/mcmc/sample-node.cc` + `sample-tri.cc` (the
around-a-node moves), and `sample-tri.cc:618 std::abort()` (the abandoned
band-around-path branch) all confirmed against the cloned `bredelings/BAli-Phy`._

## Implementation reality (honest)

This is a **new MCMC move and a new DP**, and a **spec change**. Caveat to the review's
"we already have most of the DP": our `TriadHMM`/`TriadForwardMatrix` is **path-conditioned**
— it samples a concrete internal sequence via a state path; its match emission is a
substitution prob between *concrete residues*, **not** a CLV dot product. We *do* have the
building blocks (Felsenstein CLVs via `ColumnLogProfile`; PSWM/profile machinery via
`logHistoryRootPSWM`; the Triad + gap-block DP), but the **fused 3-way CLV-emission alignment
DP** — Forward's alignment-sum × Felsenstein's character-sum around a node — is genuinely new,
and it operates on CLVs rather than the `History`'s concrete internal sequences. Per the
project rule (**spec first, then code**), it needs a LaTeX proposal + approval before
implementation.

## Recommended next step

**Draft a LaTeX proposal** for the around-a-node (3-way, CLV-emission) alignment resample —
the `sample_node` analog — for review: the DP (state space, CLV match emission, traceback
reading off the three pairwise alignments), the MH accept (incl. the `A3` length correction),
and what's reused vs new vs the existing TKF92 Triad / gap-block machinery. **Do not implement
before the spec is approved.** This is the gated decision for the human.

## Side result — GPU Felsenstein wired (the optimization tip)

Felsenstein is ~60% of per-iter cost at protein scale and was pinned to WASM because the
chain's likelihood evals were all **sync** (the async port covered the Forward, not the
Felsenstein). Added an opt-in `useAsyncLikelihood` flag (default OFF) that routes **every**
accept-path eval through the GPU-capable async likelihood, **consistently** (f32 DB-safe —
the whole chain is one tier). Validated: parity 3.0e-4 at f32, 561 tests green flag-off,
`felsenstein.gpu>0` in-chain, logL matches. **But the realistic end-to-end gain on the
12-leaf banded-protein workload is only ~1.06×** (7.1→7.5 it/s; `felsenstein gpu:572`):
per-eval GPU Felsenstein is 1.46×, but against the real WASM-Forward baseline the band-24
Forward stays on WASM and the CPU-side GPU-buffer marshalling (per-node sub-matrices + CLV
arrays, rebuilt each eval) dominates — the GPU only accelerates the matmul. (The worktree's
1.78× was an artifact: that baseline ran TS-Forward, not WASM.) Worth more on larger
trees / full-envelope configs; a correct, harmless, default-off option here.
