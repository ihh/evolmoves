# Alignment mixing at protein scale — diagnosis + the fix (overnight conclusion)

_2026-06-09 · Lambda · the "read this first" synthesis. Ties together tonight's
empirical bottleneck (`m3-topology-mixing.md` Batch 8 + `m3-alignment-recovery-plan.md`
empirical update), the BAli-Phy source review (`baliphy-mcmc-kernel-guide.md`), and
the recommended next step. New diagnostics: `ts/experiments/benchmarks/m3/diag-{gap-decompose,recover-trajectory,as-reject-decompose}.ts`._

---

## ⚠️ RESOLVED 2026-06-09 — the root cause was a KERNEL BUG, not the move architecture

**Read this banner first; the analysis below it (from earlier the same night) reached the
WRONG causal conclusion and is kept only for its empirical data.** The ~0% alignment-move
acceptance was **not** an architectural limitation of single-branch/whole-subtree resampling,
and the BAli-Phy around-a-node CLV move is **not required** to fix alignment mixing. The
actual cause was a localized bug in the SMIDE Forward's **match emission**:

- The kernel computed a **per-residue odds ratio** `logOdds[κ][k] = logSub[κ][k] − logDel[κ]
  − logIns[k]`, then summed it against the profiles — i.e. `E[odds]` = `Σ X·(e_M/(e_D·e_I))·Y`.
  The correct quantity (and what `main.tex` §"Forward algorithm with envelope" specifies) is
  the **profile-level** `odds[E] = E_M(i,j)/(E_D(i)·E_I(j))`. The two are equal only for
  **one-hot profiles or uniform π**; they diverge by **~5 nats/match** for the soft
  Felsenstein-CLV profiles at non-uniform π (LG) that **every internal node** carries.
- That distortion made the sampled alignment conditional wrong, so the single-branch resample
  (which **is** true Gibbs at full band) rejected ~100% at protein scale (single-branch logHR
  ≈ −1100 at the 12-leaf truth, not 0).

**The fix** (`fix/odds-emission-pswm`): premultiply the ancestral PSWM by the substitution
matrix `xOdds[i][k] = logSumExp_κ(x[i][κ] + logSub[κ][k])`, and subtract the profile-level
single-sequence backgrounds `logExD[i] = logSumExp_κ(x[i][κ]+logDel[κ])`, `logEyI[j] =
logSumExp_k(y[j][k]+logIns[k])` in `logMatch`. Applied to **all three production tiers**:
TS (`smide.ts` 4 Forward variants + `mcmc.ts` AlignNodes recomputations), Rust/WASM
(`smide.rs` 3 variants), and WGSL (both GPU dispatchers fold the backgrounds host-side into
the uploaded `x_in`/`y_prof`; the kernels are unchanged — the backgrounds are constant across
the reduced axis, so they pass through the log-sum-exp).

**Validated:**
- Single-branch `alignBranch` `logHR → 0` at full band, **100% accept** (was −83 at L=418,
  −1100 at 12-leaf); DB intact (`_alignnodes_sample_vs_density` passes — this is a
  Gibbs/efficiency repair, NOT a DB-correctness fix; the old code was self-consistent so DB
  always held, only mixing suffered).
- **Three-tier parity green** on soft Felsenstein profiles at non-uniform π: TS↔WGSL
  (`run-smide-{scalar,strip,antidiag,}-parity`, diffs ≤ 2e-6) and Rust(f64)↔WGSL
  (`cargo test --features gpu wgpu_smide_parity`, 4/4, diffs ≤ 1.7e-7).
- **Live payoff** (12-leaf D=1 protein, band-24, all-WASM `branchNode` mix): `alignBranch`
  accept **92.2%**, `alignNode` **44.1%** (both were ~0%); substitution-gap recovers from
  −315 (iter 25) → −44 (iter 1475); `alnDist` stays low (~0.04) instead of frozen at ~0.13.

**What remains the open frontier:** **topology** mixing, not alignment. RF-to-truth still
wanders 2–9 with `nni`/`nniAlign` accepting only ~3–10%, and the residual chain-logL gap
tracks RF, not `alnDist`. That is task M3's standing problem (replica exchange /
better topology moves — see `m3-topology-mixing.md`), **independent of this emission fix**.

**Therefore, below this banner:** the "architectural root cause" (§ high-entropy single-branch
conditional) and the ranked-fix recommendation (§ "add a 3-way around-a-node CLV resample…
spec change") **misattributed the cause**. The around-a-node CLV move (`sample_node` analog)
and the canonical `alignBranch`/`alignNode` moves are still genuine improvements worth having,
but they were **not** the alignment-mixing fix and are **not** gated prerequisites for it. The
empirical measurements below (the ~0% accept counts, the substitution-term displacement, the
length-dependence) are real and were correctly measured — only their explanation was wrong.

---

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
