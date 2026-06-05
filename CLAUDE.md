# CLAUDE.md - EvolMoves Project Guide

## ⚠️ Active session handoff — READ FIRST

If you are resuming work on the AlignSubtree H-R / envelope refactor
investigation, **read `doc/SESSION-HANDOFF.md` before doing anything
else.**  It contains:
- Summary of bugs fixed in the prior session and current test status
  (including which `_`-prefix diagnostic tests exist).
- Why an envelope refactor was proposed (precompute envelopes from
  leaf-leaf alignments at the top of `\alignsubtree`).
- How the refactor was planned, and complications that need user
  resolution before proceeding.
- Specific decision points awaiting the human's review.

There is also a residual 0.227-nat MCMC bias on the 3-leaf 01v10v1
fixture (in `rewindLogHR` composition, NOT in the envelope per recent
empirical verification).  The handoff doc explains the σ-mismatch
hypothesis for it.

Methodology rules in `doc/agent-debugging-guide.md` apply:
- LaTeX is primal; ask before editing.
- Don't churn production code on speculation.
- Write test code under `ts/__tests__/_*.test.ts`, not production
  changes, during investigation.

For MCMC convergence-failure investigations specifically, follow
`doc/mcmc-diagnostic-protocol.md` — a sequential 8-phase protocol
(establish symptom → confirm not noise → isolate move → per-(src,tgt)
asymmetry → proposal vs acceptance bug → localize helper → trace line
→ validate fix) plus standing rules (no bucketing, no Eureka claims
without quantitative validation, NaN-guard everywhere).

## Project Summary

EvolMoves implements a Markov Chain Monte Carlo (MCMC) kernel for joint Bayesian co-sampling of phylogenetic trees and multiple sequence alignments. The target distribution is the posterior over evolutionary histories implied by the Generalized Geometric Indel (GGI) model, approximated via the TKF92 model. The sampler uses HMM-based algorithms (Forward algorithm, stochastic traceback) to propose alignment changes, and Metropolis-Hastings acceptance/rejection to ensure correct sampling from the posterior.

### Key Goals
- Jointly sample phylogenetic tree topology, branch lengths, ancestral sequences, and multiple sequence alignments
- Use the TKF92 indel model (approximating GGI) for principled evolutionary modeling of insertions and deletions
- Implement subtree realignment, subtree prune-and-regraft (SPR/SPRA), and other MCMC moves
- Provide a reference implementation in TypeScript with comprehensive tests

## Implementation tier hierarchy (project-local override)

**The global "Reference Algorithm Implementation Standard" in `~/.claude/CLAUDE.md` lists JAX as the primary reference tier.  For EvolMoves specifically, that ordering is amended (2026-06-04).**  The rationale: EvolMoves's MCMC kernel does not need autodiff, our accessibility goal is best served by JS not Python, and Rust+`wgpu` lets a single WGSL kernel source run from TS-in-browser, TS-in-Node, AND Rust natively — collapsing the GPU-portability advantage that previously justified JAX-as-primary.

**EvolMoves tier hierarchy:**

| Role | Implementation | Status |
|---|---|---|
| **Definitive correctness reference** | **TypeScript** | The LaTeX-spec-faithful implementation.  The arbiter when tiers disagree.  Runs everywhere via Node / browser. |
| **Production acceleration (paired)** | **WebGPU/WGSL** + **Rust+WASM** | Together they cover all hardware/browser combinations: GPU when available, CPU fallback otherwise.  Both validated against TS.  One WGSL shader source runs from all three hosts (TS-in-browser, TS-in-Node, Rust+wgpu). |
| **Research / batch / TPU port** | **JAX** | Optional.  For users who need autograd, TPU access, or to extend the model from a Python notebook.  Not on the critical path; not the definitive reference. |
| **Native-Rust CLI** | (deferred) | A single-binary CLI is a downstream consumer of the Rust crate if a deployment niche demands it.  Currently deferred — the BEAST/RevBayes-competitiveness roadmap eats far more engineering effort than the CLI alone. |

See `doc/plans/{rust-port.md, webgpu-port.md, jax-port.md, competitive-platform-roadmap.md}` for the per-tier plans.  The project's correctness audit chain runs **TS → Rust (f64) → WGSL (f32 + log-rescale)**, not TS → JAX.

## LaTeX is the definitive specification — DO NOT EDIT WITHOUT EXPLICIT PERMISSION

`doc/tex/main.tex` is the **authoritative algorithmic specification** for this
project.  It is treated as definitive: if the LaTeX and the TypeScript
disagree, the LaTeX is right and the TypeScript is the bug.

You (the agent) MUST NOT edit `doc/tex/main.tex` (or any file under
`doc/tex/`) without **explicit prior permission from the human author**.
Permission is granted on a per-change basis, and only after you have
submitted a written proposal that:

1. Quotes the exact passage(s) of LaTeX you propose to change.
2. Describes the proposed amendment, with the new text in full.
3. Explains why the change is necessary (e.g. evidence of a bug in the
   algorithm, with reproducible numerical or structural diagnostics).
4. Identifies any TypeScript code, tests, or downstream documentation
   that would need to be updated to match.

Do not stage, commit, or push any LaTeX edits before you have a clear
"approved" reply.  If a fix is needed for a bug discovered in an
algorithm, the order of operations is: **propose the LaTeX amendment
first; await approval; apply the LaTeX edit; then update the TypeScript
to match the new LaTeX**.  Code-first fixes that diverge from the spec
are not acceptable, even if the code "works".

Cosmetic LaTeX cleanups (typo fixes, label-rename consistency, prose
clarifications) follow the same rule: propose first, apply after
approval.  This includes the existing `\alglabel{}` / `\algoref{}`
inconsistencies noted in the cross-reference table — they are flagged
for a future proposed cleanup, not acted on unilaterally.

## Build & Test

```bash
npm install
npm test          # default fast suite (~45 s, excludes _stat_*)
npm run test:stat # long-running statistical suite (~30+ min, _stat_* only)
npm run test:all  # everything
npm run doc       # builds TypeDoc documentation
cd doc/tex && make  # rebuilds LaTeX documentation PDF
```

See `ts/__tests__/STAT_TESTS.md` for what's in the statistical suite and why.

## Repository Structure

```
ts/                   TypeScript source
  __tests__/          Jest test files (mirror source file names)
    __data__/         Test data (LG matrix, Stockholm alignments, Newick trees)
doc/tex/main.tex      LaTeX specification of all algorithms and math
doc/mathematica/      Mathematica notebooks for analytical calculations
```

## Architecture Overview

The codebase follows a layered architecture, bottom-up:

1. **Primitives**: `mathutil.ts`, `sequence.ts`, `tree.ts`, `pairalign.ts` - basic types and data structures
2. **Substitution models**: `submat.ts` - rate matrices (dense, block-diagonal), matrix exponentiation
3. **HMM framework**: `hmm.ts` - abstract Pair HMM interface, gap probabilities, state path operations
4. **SMIDE implementation**: `smide.ts` - concrete 5-state (S,M,I,D,E) Pair HMM with Forward algorithm
5. **TKF92 model**: `tkf.ts` - joint/conditional Pair HMMs, Triad HMM for branch splitting
6. **Alignment envelopes**: `envelope.ts` - constrain DP search space (full, banded, local)
7. **Felsenstein algorithm**: `felsenstein.ts` - column likelihood via pruning, root profiles (PSWMs)
8. **MSA operations**: `msa.ts` - partial-order MSA representation, column iteration
9. **History management**: `history.ts` - central data structure combining tree + alignments + sequences
10. **MCMC kernel**: `mcmc.ts` - sampling moves (AlignSubtree, PruneGraftAlign, PruneGraft)
11. **CIGAR output**: `cigartree.ts` - CIGAR string encoding for alignment visualization

## Dynamic Programming Shapes (read this before porting)

The DP algorithms in this code, with the dimensions that matter for vectorization (JAX, GPU, SIMD):

| Algorithm | Shape | Where | Recurrence axis | Notes |
|---|---|---|---|---|
| **SMIDE Forward** | 2D over `(L_x+1) × (L_y+1)`, 5 states | `smide.ts: SmideForwardMatrix` (used by joint and conditional TKF92 PairHMMs) | Outer axis: rows `i=0..L_x` (sequential). Inner axis: cols `j=0..L_y` — within a row, M and D depend only on row `i-1` (parallel across `j`); I has an affine within-row dependence `I(i,j) = α_j + β_j · I(i,j-1)` that is solvable as an associative scan. | Use `jax.lax.scan` over rows wrapping `jax.lax.associative_scan` over columns for the I-recurrence. |
| **Triad Forward** | 1D over the input mid-alphabet sequence (length = `len(statepath)`), 13 states (one is null/eliminated) | `tkf.ts: TriadForwardMatrix`. The triad HMM is *not* 3D DP — although it models 3 sequences, it is conditioned on a sampled state path through the joint pair HMM, then run as a single-sequence HMM whose output is that path's mid-alphabet symbols. See `doc/tex/main.tex` §"TKF92 triad HMM" and §"Single sequence HMM adapter". | Sequential over the input symbols, but the per-step transition update is a constant-shape matrix-vector product: solvable as a 1D associative scan with `(M, b) → (M' M, M' b)` semiring composition. | Use `jax.lax.associative_scan`. |
| **Felsenstein pruning** | Tree-postorder × 1 column; per node: vector of length `|seqalph|`. Vectorize across `M` MSA columns simultaneously: shape `(N_nodes, M_cols, |alph|)`. | `felsenstein.ts: ColumnLogProfile`, `ColumnLogProb`, `logRootProfile` | Sequential over postorder tree levels (typically `O(log N)` for balanced, `O(N)` worst case). Within a level, parallel across nodes × columns × alphabet. | Use a static postorder schedule per `History`, batched matmul per branch via `jnp.einsum`; recompile only when topology changes. |
| **Triad gap-block 2D Forward** | 2D over `(d+1) × (s+1)`, ≤9 emitting gap states + S^gap + E^gap (≤11 total). Dummy alphabet (no PSWM, no emission factor). | `tkf.ts: TriadGapBlockMatrix` (used by `logSampledMidpointAlignProb` for both numerator anchor set `{MM, MD, IM, ID}` and denominator anchor set `{MM}`). | Outer axis: rows `d=0..d_max` (sequential). Inner axis: cols `s=0..s_max` — within a row, D-type emitting states depend only on row `d-1` (parallel across `s`); I-type emitters have an affine within-row dependence solvable as an associative scan; the E^gap state is computed at every `(d, s)` from the same-`(d, s)` emitting states. No M-type emitter (MM is always an anchor). | Same JAX pattern as SMIDE Forward (`jax.lax.scan` over rows wrapping `jax.lax.associative_scan` over columns), but with a different (smaller, dummy-alphabet) state set. The 2D matrix is reusable: per `(X, Y)` anchor pair, fill once over the maximum `(d, s)` seen in the alignment, then look up O(1) per gap block. |
| **BuildMSA** | `O(L_msa)` traversal; not numerically expensive | `history.ts: BuildMSA` | Sequential. | Stays on host (called once per likelihood eval); the alignment is a small integer structure. |

Bin/mask conventions for vectorized ports:
- **Pad lengths to geometric bins.** For sequence lengths `L_x, L_y` (and triad path lengths, and MSA column counts), pad up to the next bin in a fixed geometric series (e.g. `8, 16, 32, 64, 128, ...`). This keeps the number of distinct compiled JAX kernels at `O(log L_max) × O(log L_max)` (or `O(log L)` for 1D), avoiding recompilation per call.
- **Mask only when necessary.** The Forward likelihood is read at exactly `(L_x, L_y)`, not at the bin boundary, so within-bin "phantom" cells beyond the real sequence end never feed into the answer **provided emissions outside the real region are zero (log = −∞)**. For envelope-restricted DPs, confining the envelope indicator to `[1..L_x] × [1..L_y]` is sufficient; no extra masking pass is needed. For the unenveloped fast path or when reading off intermediate rows, use a fused `where(i ≤ L_x ∧ j ≤ L_y, value, −∞)` on the emission tensor.

## Cross-Reference: LaTeX Specification to TypeScript

The LaTeX document (`doc/tex/main.tex`) is the algorithmic specification. Section names are stable reference points (line numbers may shift). Below, LaTeX algorithm/equation names (from `\newcommand` macros) are mapped to their TypeScript implementations.

### Core Data Structures

| Concept (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| Dictionaries | `\dicts`, `\keys`, `\deletekey`, `\setkeyvalue` | Native `Map<K,V>` throughout |
| Trees | `\tree`, `\nodeset`, `\rootnode` | `tree.ts`: `Tree` (= `Set<BranchKey>`), `Node` (= `Integer`) |
| Tree navigation | `\children`, `\parentstub`, `\descendants`, `\leaves` | `tree.ts`: `Children()`, `Parent()`, `Descendants()`, `Leaves()` |
| Branch ordering | `\canonical{mn}` | `tree.ts`: `makeBranchKey(i,j)` (canonical "min,max" string) |
| Subtree operations | `\subtreeBranches`, `\subtreerootstub` | `tree.ts`: `SubtreeBranches()`, `SubtreeRoot()` |
| Sequences/Alphabets (sec "Sequences") | `\alphabet`, `\obsalph`, `\seqalph`, `\obsfn` | `sequence.ts`: `Alphabet`, `AlphabetMapping`, `ObservedFunction` |
| Pairwise alignments (sec "Pairwise alignments") | `\pairwise`, `\allpairwise`, `\directedpair` | `pairalign.ts`: `PairwiseAlignment` class |
| Alignment transpose | $a^T$ | `PairwiseAlignment.transpose()` |
| Alignment composition | $a \circ b$ | `PairwiseAlignment.compose()` |
| MSA (sec "Multiple alignments") | `\msa`, `\getpair`, `\alignedpos`, `\columnresidues` | `msa.ts`: `MSA` (= `MSAColumn[]`), `GetPair()`, `AlignedPos()`, `ColumnResidues()` |
| History (sec "The likelihood function") | `\history` | `history.ts`: `History` type |

### Evolutionary Model

| Concept (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| TKF probabilities (sec "TKF91 model transition probabilities") | `\tkfprobabilities` → $(\alpha,\beta,\gamma)$ | `tkf.ts`: `ComputeTKFProbs()` → `TKFProbs` |
| Root length distribution (sec "TKF92 equilibrium length distribution") | `\rootlengthprob` | Used implicitly in joint HMM normalization |
| Joint pair HMM matrix (sec "TKF92 joint pair HMM transition matrix") | `\jointpairmatrix` | `tkf.ts`: `TKF92JointPairHMM` constructor builds transition matrix |
| Joint pair HMM (sec "TKF92 joint pair HMM") | `\jointpairhmm` | `tkf.ts`: `TKF92JointPairHMM` class (extends `SmidePairHMM`) |
| TKF91 joint pair HMM matrix (sec "The TKF91 joint pair HMM transition matrix") | `\tkfonejointpairmatrix` | `tkf.ts`: `buildTKF91JointMatrix(probs)` |
| TKF91 conditional WFST matrix (sec "The TKF91 conditional WFST transition matrix") | `\tkfonecondpairmatrix` | `tkf.ts`: `buildTKF91CondMatrix(probs)` |
| TKF91 triad HMM (sec "The TKF91 triad HMM") | `\tkfonetriadhmm` | `tkf.ts`: built internally by `TriadHMM` constructor at r=0 |
| TKF92 triad HMM (sec "The TKF92 triad HMM") | `\triadhmm` | `tkf.ts`: `TriadHMM` class (13 states: SS,sI,MM,mI,MD,IM,iI,ID,Ds,Dm,Di,Dd,EE; built via TKF91 base + boundary-preserving r-correction; constructor signature `new TriadHMM(params, ellY, ellZ)`) |
| Triad gap subgraph as Pair HMM (sec "Triad gap subgraph as a Pair HMM") | `\triadgaphmm`, `\triadgapblockprob` | `tkf.ts`: `buildTriadGapHMM()`, `TriadGapBlockMatrix`, `logTriadGapBlockProb()` |
| Substitution matrix | `\submat`, `\eqm` | `submat.ts`: `RateMatrix` interface, `DenseRateMatrix`, `BlockyRateMatrix` |
| Model parameters | `\params = (\insrate,\delrate,\fragext,\submat,\eqm)` | `tkf.ts`: `TKF92Params = {sub: RateMatrix, indel: TKF92IndelParams}` |

### Pair HMM States & Paths

| Concept | LaTeX | TypeScript |
|---|---|---|
| SMIDE states | `\sta, \mat, \ins, \del, \fin` | `smide.ts`: `SmideStateIndex` enum (S=0, M=1, I=2, D=3, E=4) |
| State type function | `\statetype` | `hmm.ts`: `PairHMMStateType` enum, `StateTypeFunction` |
| State path | `\statepath` (= $\phi$) | `hmm.ts`: `StatePath` (= `StateIndex[]`) |
| Branch-indexed path set | `\pathset` (= $\mathcal{P}$); entry $\pathset_{lm}$ is the path on branch $(l,m)$ | `mcmc.ts`: `BranchPaths` (= `Map<BranchKey, SmideStatePath>`) |
| Matched-reverse involution | `\matchedrev` (= $\mathcal{R}$); $\sigma = \matchedrev(\pi)$ | Implicit per-iteration in `splitandalignprob` and `alignnodesprob`; no single function (the construction is embedded in the prob-version algorithms). |
| Triad states | `\triadstart, \matmat, \matins, ...` | `tkf.ts`: `TriadStateIndex` enum (SS=0..EE=12) |
| Mid-alphabet | $\{\mat,\ins,\del\}$ for triad output | `tkf.ts`: `MidAlphabetSymIndex` enum, `MidAlphabet` array |

### Algorithms

| Algorithm (LaTeX section & label) | LaTeX macro | TypeScript |
|---|---|---|
| **Felsenstein pruning** (sec "Felsenstein's discrete-state pruning algorithm") | `\columnprofile`, `\columnprob` | `felsenstein.ts`: `ColumnLogProfile()`, `ColumnLogProb()` |
| **Root profile / PSWM** (sec "Probability profile of a sequence in a MSA") | `\rootprofile` | `felsenstein.ts`: `logRootProfile()`, `logHistoryRootPSWM()` |
| **Gap probability** (sec "Gap probabilities summed over indel orderings") | `\gapprob` with $_2F_1$ hypergeometric | `hmm.ts`: `GapProb()`, `logGapProb()`; `mathutil.ts`: `hypergeom2F1()`, `logHypergeom2F1()` |
| **Gap traceback** (Alg GapTraceback) | `\gaptraceback` | `hmm.ts`: `GapTraceback()` |
| **Alignment traceback** (Alg PairwiseTraceback) | `\aligntraceback` | `hmm.ts`: `AlignTraceback()` |
| **Path probabilities** (sec "State path probabilities") | `\pathtransprob`, `\pathemitprob`, `\pathprob` | `hmm.ts`: `logPathTransProb()`, `logPathEmitProb()`, `logPathProb()` |
| **Pairwise align probabilities** (sec "Pairwise alignment probabilities") | `\pairaligngapprob`, `\pairemitprob`, `\pairprob` | `hmm.ts`: `logPairAlignGapProb()`, `logPairAlignEmitProb()`, `logPairAlignProb()` |
| **State path ↔ alignment** (sec "State paths and pairwise alignments") | `\statepathtopairalign`, `\ancestorlength`, `\descendantlength` | `hmm.ts`: `StatePathToPairAlign()`, `AncestorLength()`, `DescendantLength()` |
| **Most probable state path** (Alg aligntostate) | `\mostprobablestatepath` | `smide.ts`: `MostProbableStatePath()` |
| **Forward algorithm** (sec "Forward algorithm with envelope") | `\forwardmatrix`, `\forwardlikelihood` | `smide.ts`: `SmideForwardMatrix` class, `.getLogForward()` |
| **Forward traceback** (Alg Traceback) | `\forwardtraceback` | `smide.ts`: `SmideForwardMatrix.traceback()` |
| **Null state elimination** (sec "Null state elimination") | `\eliminatestates` | `tkf.ts`: `TriadElim()` |
| **Null state restoration** (Alg RestoreNull) | `\restorestates` | `tkf.ts`: `TriadRestoreNullState()` |
| **Strip path** | `\strippath` | `hmm.ts`: `StripPath()` |
| **Split triad path** | `\splittriadpathtojointcondpaths` | `tkf.ts`: `SplitTriadPath()` |
| **Compose triad path** (Alg composepaths) | `\composetriadpathfromjointcondpaths` | `tkf.ts`: `ComposeTriadPath()`; also `smide.ts`: `ComposeSmideStatePaths()` |
| **Transpose state path** | (implicit in `\directedpair`) | `smide.ts`: `TransposeSmideStatePath()` |

### Alignment Envelopes

| Envelope type (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| Path-based envelope | `\statepathenvelope` | `envelope.ts`: `StatePathEnvelope()` |
| Coordinate-based envelope | `\envelopefor` | `envelope.ts`: `CoordEnvelope()` |
| Full envelope | `\fullenvelope` | `envelope.ts`: `FullEnvelope()` |
| Banded envelope (sec "Banded envelope around a pairwise alignment") | `\alignmentbandedenvelope` | `envelope.ts`: `AlignmentBandedEnvelope()` |
| Local envelope | `\localenvelope`, `\localalignmentenvelope` | `envelope.ts`: `LocalAlignmentEnvelope()` |
| Envelope dispatch | `\makeenvelope` | `history.ts`: `MakeEnvelope()` |

### History Manipulations

| Operation (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| Build MSA from history (Alg buildmsa) | `\buildmsa` | `history.ts`: `BuildMSA()` |
| Add branch (Alg addbranch) | `\addbranch` | `history.ts`: `AddBranch()` |
| Delete branch (Alg deletebranch) | `\deletebranch` | `history.ts`: `DeleteBranch()` |
| Split branch (Alg splitbranch) | `\splitbranch` | `history.ts`: `SplitBranch()` |
| Merge branches (Alg mergebranches) | `\mergebranches` | `history.ts`: `MergeBranches()` |
| Make subtree (Alg makesubtree) | `\makesubtree` | `history.ts`: `MakeSubtree()` |
| Make pair guide (Alg makepairguide) | `\makepairguide` | `history.ts`: `MakePairGuide()` |

### MCMC Components & Moves

| Move (LaTeX section) | LaTeX macro | TypeScript |
|---|---|---|
| **Sample paths** (Alg samplepaths) | `\samplepaths` | `mcmc.ts`: `SamplePaths()` |
| **Sampled paths prob** (Alg samplepathsprob) | `\sampledpathsprob` | `mcmc.ts`: `logSampledPathsProb()` |
| **Sample midpoint** (Alg samplemid) | `\samplemidpoint` | `mcmc.ts`: `SampleMidpoint()` |
| **Sampled midpoint path prob** (Alg samplemidprob) | `\samplemidpointpathprob` | `mcmc.ts`: `logSampledMidpointPathProb()` |
| **Sampled midpoint align prob** (Alg samplemidpairprob) | `\samplemidpointalignprob` | `mcmc.ts`: `logSampledMidpointAlignProb()` |
| **Anchor walk (LM)** (Alg anchorwalklm) | `\anchorwalklm` | `mcmc.ts`: `anchorWalkLM()` |
| **Anchor walk (LN)** (Alg anchorwalkln) | `\anchorwalkln` | `mcmc.ts`: `anchorWalkLN()` |
| **Sample subtree** (Alg samplesubtree) | `\samplesubtree` | `mcmc.ts`: `SampleSubtree()` |
| **Align nodes** (sec "Align node to node", Alg alignnodes) | `\alignnodes` | `mcmc.ts`: `AlignNodes()` |
| **Align nodes prob** (Alg alignnodesprob) | `\alignnodesprob` | `mcmc.ts`: `logAlignNodesProb()` |
| **Split and align** (sec "Align node to midpoint of branch", Alg splitalign) | `\splitandalign` | `mcmc.ts`: `SplitAndAlign()` |
| **Split and align prob** (Alg splitalignprob) | `\splitandalignprob` | `mcmc.ts`: `logSplitAndAlignProb()` |
| **Align subtree** (sec "Realign subtree", Alg alignsubtree) | `\alignsubtree` | `mcmc.ts`: `AlignSubtree()` |
| **Prune-graft-align / SPRA** (sec "Subtree prune and regraft with alignment", Alg prunegraftalign) | `\prunegraftalign` | `mcmc.ts`: `PruneGraftAlign()` |
| **Prune-graft / SPR** (sec "Subtree prune and regraft without alignment", Alg prunegraft) | `\prunegraft` | `mcmc.ts`: `PruneGraft()` |
| **Target likelihood** (sec "The likelihood function") | `\targetdistribution` | `mcmc.ts`: `makeTKFLogLikelihood()` → `TargetLogLikelihood` |

### Key LaTeX Macros (Non-Obvious)

| Macro | Expansion | Meaning |
|---|---|---|
| `\insrate` | $\lambda$ | TKF insertion rate |
| `\delrate` | $\mu$ | TKF deletion rate |
| `\fragext` | $r$ | TKF92 fragment extension probability |
| `\ggi` | GGI (subscript) | Generalized Geometric Indel model |
| `\tkf` | TKF92 (subscript) | TKF92 model |
| `\smide` | $\{S,M,I,D,E\}$ | SMIDE state set |
| `\felsmx` | $E_\rho$ | Felsenstein matrix |
| `\pswm` | $W$ | Position-specific weight matrix |
| `\history` | $\mathcal{H}$ | Evolutionary history = (nodes, tree, branch lengths, seq lengths, pairwise alignments) |
| `\oneminus{x}` | $\bar{x}$ | $1-x$ shorthand |
| `\envcoords` | $\xi$ | Local envelope coordinates |
| `\guidemsa` | $\mathcal{M}^{(guide)}$ | Guide MSA for envelope construction |
| `\proposal` | $\mathcal{Q}$ | Proposal distribution |
| `\sigmainvariance` | $\sigma$-invariance | Structural identity preserved by `\samplemidpoint`: the composed output $\statepath^{(lm)}\compose\statepath^{(mn)}$ equals the input $\statepath^{(ln)}$, because `\samplemidpoint` only re-samples the $m$-attribution of indels (preserved by `\strippath`). Empirically verified by `_stat_sigma_invariance.test.ts`. NOT a density-cancellation claim — the per-iteration Hastings factor is $h_2/h_1$, not $\exp(\log h_1 + \log h_2)$. The augmented-MH detailed balance relies on the matched-reverse involution $\matchedrev$ on auxiliary trajectories, separately. |

## Implementation Status

### Complete and Tested
- All primitive data structures (trees, sequences, pairwise alignments, MSAs)
- Substitution rate matrices (dense, block-diagonal/mixture, JSON import)
- SMIDE Pair HMM (Forward algorithm, stochastic traceback)
- TKF92 model (joint pair HMM, 13-state boundary-preserving triad HMM built from TKF91 base + r-correction; the 6-state conditional pair HMM was removed in the strip-J refactor — see `doc/proposals/triad-strip-J.md` for the design rationale)
- Triad gap subgraph as a Pair HMM (`tkf.ts: buildTriadGapHMM`, `TriadGapBlockMatrix`, `logTriadGapBlockProb`): a dedicated 2D forward DP that sums triad path probabilities over a gap block of size (d, s) between two anchor states. The DP matrix is reusable across all blocks sharing the same (X, Y) anchor pair (filled once over the maximum (d, s) seen in that bucket; per-block lookup is O(1)). Used by `logSampledMidpointAlignProb` for both numerator (anchor set {MM, MD, IM, ID}) and denominator (anchor set {MM}) factors. See LaTeX §"Triad gap subgraph as a Pair HMM" for the spec.
- Felsenstein pruning algorithm
- Alignment envelopes (full, banded, local)
- History manipulation (add/delete/split/merge branches, build MSA)
- MCMC components: SamplePaths, SampleMidpoint, logSampledMidpointPathProb, logSampledMidpointAlignProb. The midpoint-prob functions now mirror SampleMidpoint's construction exactly via the TriadGapHMM machinery (no more composability-gap bug).
- MCMC components: AlignNodes, logAlignNodesProb, SplitAndAlign, logSplitAndAlignProb
- MCMC moves: AlignSubtree, PruneGraftAlign, PruneGraft
- CIGAR tree encoding
- File I/O: Newick, FASTA, Stockholm formats
- Forward TKF92 simulator (`ts/simulator.ts`): root length from `\rootlengthprob`, then per-branch **exact** joint sampling of `(state path, descendant sequence)` conditional on the parent sequence — via marginal-over-residues Forward DP on the regularized TKF92 conditional pair HMM followed by stochastic traceback. M-step traversals sample `Y[j-1] ~ exp(Qℓ)[X[i-1], ·]`; I-step traversals sample `Y[j-1] ~ eqm`. The per-branch draw is exact (no myopic step-wise renormalisation); composing per-branch draws top-down over a tree yields an exact joint history draw under the TKF92 generative model. Suitable for SBC and exact-marginal comparisons. (Earlier versions of this note described an older myopic implementation that has since been replaced; the live spec is at `ts/simulator.ts:9-12`.)
- Shared seeded RNG (`ts/rng.ts`): one `seededRNG` (LCG) used everywhere instead of four copy-pasted LCGs. `mersenneTwisterRNG` is available for new statistical work.
- MCMC runner safety: `runMCMC` no longer swallows exceptions silently. `MCMCConfig.strictMoves: true` re-throws errors raised inside a proposal kernel; otherwise they are tallied per-move-type in `MCMCTrace.errorCounts`. `MCMCConfig.burnIn` actually slices the trace now (previously stored, never honoured), with `MCMCTrace.burnInRecords` reporting how many thinned records were discarded.

### Open issues surfaced by the new tests

- ~~**MH-acceptance double-count.**~~ **RESOLVED.** Per the LaTeX
  `\alignsubtree`, `\prunegraftalign`, and `\prunegraft` algorithms,
  the returned `logHastingsRatio` is the FULL M-H log acceptance
  ratio (proposal Q-ratio + target log-likelihood ratio).  The
  runner accepts directly via `log(u) < logHR` and does NOT add a
  further target-ratio for these moves.  (The bug had been the
  runner adding it twice; an earlier code-side fix mistakenly went
  the other way and was reverted to align with the LaTeX.)
  `TreeScaling` and `BranchSliding` still return only the proposal-
  density Q-ratio and the runner adds the target ratio for them.

- ~~**SBC failure on PGA / mixed AS+PG+PGA.**~~ **RESOLVED 2026-06-01.**
  Was a test-setup manifold mismatch, not a kernel bug.  PGA and PG
  exactly preserve the total tree branch length while varying
  individual branches, so the chain's stationary marginal over
  `BranchLengthMap` lives on the constant-T simplex.  The simulator
  was pinning bls at a fixed corner of that simplex every replicate,
  so SBC ranked the truth's logL against draws from a different
  distribution.  Fixed by `sampleBranchLengthsPerReplicate: true`
  on `SBCConfig` (uses `sampleUniformSimplex` in `mathutil.ts`).
  PGA-only chi²(logL) 13.33→5.67; mixed AS+PG+PGA chi²(logL)
  19.00→4.00 at R=30, N=5000, seedBase=20260531.  Per-state DB
  with fine bl-binning was already passing for PGA/PG (commit
  49d9c2a), so the kernel-correctness conclusion is robust across
  two independent diagnostic frameworks.

### Tests Not Yet Written (commented-out placeholders in mcmc.test.ts:521-583)
The following MCMC functions are implemented but lack dedicated test cases:
- `AlignNodes` - integration test aligning two subtrees
- `logAlignNodesProb` - verifying probability matches AlignNodes output
- `SplitAndAlign` - combined midpoint + alignment test
- `logSplitAndAlignProb` - probability consistency check
- `makeTKFLogLikelihood` - log-likelihood computation test
- `AlignSubtree` - full subtree realignment test
- `PruneGraft` - alignment-free SPR test
- `PruneGraftAlign` - SPR with realignment test

### Not Yet Implemented
- Parameter-sampling MCMC moves (indel rates, substitution model parameters)
- Coalescent/clock priors (currently only uniform tree prior)
- Full MCMC kernel loop with mixing diagnostics
- Performance optimizations described in the LaTeX (sparse DP storage, precomputed emissions)

## Conventions & Patterns

- **Log-space arithmetic**: All probability calculations use log-space (`logSumExp`, `logGapProb`, etc.) to avoid underflow
- **Canonical branch keys**: Branches stored as `"min,max"` strings; `makeBranchKey()` ensures canonical ordering
- **Deterministic testing**: Tests use the shared `seededRNG` from `ts/rng.ts` (a Numerical-Recipes-style LCG) with fixed seeds for reproducibility. New statistical work that needs better-quality draws should use `mersenneTwisterRNG` from the same module.
- **Node indices**: Nodes are integers (`Node = Integer`); node names stored separately in `NodeNameMap`
- **0-indexed alignment positions**: `PairwiseAlignment` pairs use 0-based sequence positions (the first matched residue is `(0, 0)`). Sequence-length-aware code that walks pairs (e.g., `anchorWalkLM`, `logPairAlignGapProb`) initialises cursors at `-1` so that the leading gap is `li - (-1) - 1 = li`.
- **State paths include S and E**: Full state paths start with SmideStateS and end with SmideStateE
- **History is immutable-ish**: Operations like `AddBranch`, `DeleteBranch` return new History objects
- **LaTeX as spec**: The LaTeX document is the definitive algorithm specification; code should match it
- **MCMC runner errors are loud, not silent**: move kernels throw on structural problems; the runner either re-throws (`MCMCConfig.strictMoves: true`) or counts (`MCMCTrace.errorCounts`). Don't add bare `try {} catch {}` blocks back; if a fault path is intentionally non-fatal, surface it through the counter.

## Plans for next steps

`doc/plans/` contains three companion documents that enumerate the remaining work:
- `experimental-plan.md` — Tier 1 correctness experiments (per-move HR-consistency tests, Machine-Boss-as-oracle exact marginal-likelihood checks, ergodicity), Tier 2 effectiveness experiments (synthetic recovery, BAliBASE, posterior-predictive, burn-in characterisation), Tier 3 hyperparameter optimisation. Read this before adding more tests or experiments.
- `jax-port.md` — strongly-typed JAX port plan (jaxtyping + beartype + equinox + pydantic; geometric `LengthBin` enum; SMIDE 2D Forward as `jax.lax.scan` over rows wrapping `associative_scan` over columns; Triad 1D Forward as `associative_scan` in log-semiring; Felsenstein tree-postorder DP batched over MSA columns).
- `rust-port.md` — Cargo workspace layout, type translations from TS, hot-path performance differences, equivalence-test protocol against TS fixtures.
