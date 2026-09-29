# MUSCLE5 vs. EvolMoves — a source-level comparison

**Prepared 2026-06-24.** Based on an in-depth read of the MUSCLE5 source
(`github.com/rcedgar/muscle`, commit `6c69a9b`; 322 files / ~53k LOC) against
the EvolMoves codebase. All MUSCLE5 claims are cited `file:line` into its `src/`.
This is an analysis/finding — no code changed.

---

## 0. TL;DR

MUSCLE5 and EvolMoves are **the same problem solved from opposite
epistemologies**:

- **MUSCLE5** is a fast, heuristic, *discriminative* MSA **optimizer**. Its
  accuracy comes from (a) a **trained/empirical** pair-HMM (hardcoded constants,
  no evolutionary time), (b) a **ProbCons-style consistency transformation**
  (the real accuracy engine — cheap cross-sequence information sharing), (c) a
  **maximum-expected-accuracy** objective, (d) **benchmark-tuned** parameters,
  and (e) **decades of engineering** (flat/SIMD DP, sparse posteriors, Super5
  scaling to 10⁴ sequences). It emits a **point estimate** in seconds.
- **EvolMoves** is a principled, *generative*, Bayesian **co-estimator** of
  (tree, alignment, ancestral sequences) under TKF92, producing a **calibrated
  posterior**. Its strengths — uncertainty quantification, joint model-based
  tree+alignment inference, interpretable parameters — are exactly what a
  benchmark TC/SP score does *not* reward, and it pays for them in speed.

**MUSCLE's MSA lead is mostly a different design point, not an oversight.** Part
is genuinely fundamental (benchmark-objective alignment, the consistency trick,
speed/scale); part is *closable* by EvolMoves (model enrichment, better
consensus extraction, better proposals). Notably, MUSCLE5's headline feature —
*ensembles of alignments to assess tree robustness* (`README.md:7`) — is the
**same goal EvolMoves is built around**; the two converge on the destination
from opposite directions, and EvolMoves' differentiator is a *calibrated* joint
posterior vs. MUSCLE's *ad hoc* perturbation spread.

The borrow list (§6) is real and almost all of it is **proposal-side** — it can
make EvolMoves faster/more accurate **without touching the Bayesian target**.

---

## 1. At a glance

| | **MUSCLE5** | **EvolMoves** |
|---|---|---|
| Goal | Best single MSA (+ optional ensemble) | Posterior over (tree, alignment) |
| Model | 5-state double-affine pair-HMM, **empirical constants** | **Generative TKF92** (λ, μ, r) + rate matrix Q(t) |
| Evolutionary time | **None** (no branch lengths in scoring) | Branch lengths exponentiate Q; TKF indel rates × t |
| Cross-sequence info | **Consistency transformation** (ProbCons), 2 rounds | Tree likelihood (Felsenstein pruning over ancestors) |
| Objective | Maximum expected accuracy (MEA) | Joint posterior density (MCMC) |
| Tree | UPGMA on k-mer distance — **merge order only**, not scored | Sampled/co-estimated under the model |
| Output | Point estimate (deterministic) | Calibrated samples |
| Uncertainty | Perturbation ensemble (uncalibrated) | Posterior (calibrated, if converged) |
| Scale | 10³–10⁴ seqs (Super5), seconds–minutes | Small N, MCMC to convergence |
| Engineering | Flat/SIMD DP, sparse posteriors, mature | TS reference + WASM/WebGPU accel (in progress) |

---

## 2. MUSCLE5 architecture (from source)

### 2.1 The model: a trained pair-HMM, not a time-parameterized process

A **5-state double-affine-gap pair-HMM** (`pairhmm.h:11-18`): `M`, `IX`, `IY`
(insert on X / Y) and `JX`, `JY` — i.e. **two gap-length components** (a
"short" and a "long" geometric), giving a *mixture-of-two-geometrics* gap-length
distribution rather than a single geometric.

Critically, the transition/emission probabilities are **hardcoded empirical
constants** (`defaulthmmparams.cpp:18-27` amino acids; `:249-258` nucleotides):

```
T.START_M 0.6   T.M_M 0.96   T.M_IS 0.012  T.M_IL 0.008
T.IS_IS 0.35    T.IS_M 0.65  T.IL_IL 0.90  T.IL_M 0.10   + a 20×20 emission matrix
```

There is **no insertion rate, deletion rate, fragment-extension parameter,
substitution rate matrix, or branch length** anywhere in the alignment path
(verified: no `felsenstein`/`tkf`/`branchlength`/`rate matrix` in the aligner;
the only tree-distance utilities, `protdist.cpp`/`repredict.cpp`, are auxiliary,
not part of scoring). MUSCLE's "model" is a *fixed scoring function* tuned for
accuracy, not a generative description of evolution. **This is the single
biggest model-level difference from EvolMoves' TKF92.**

### 2.2 Pairwise posteriors + the consistency transformation (the accuracy engine)

For each sequence pair, MUSCLE runs **forward–backward** over the pair-HMM
(`fwdflat3.cpp`, `bwdflat3.cpp`) and extracts match posteriors
`P(i↔j) = exp(F+B−Z)` (`calcposteriorflat.cpp`). Then — the key step — a
**ProbCons-style consistency transformation** (`conspairflat.cpp`,
`relaxflat.cpp`, `mpcflat.cpp`) re-estimates every pairwise posterior as a
weighted sum over **paths through all other sequences Z**:

```
P'(X_i ↔ Y_j) ← P(X_i↔Y_j) + Σ_Z Σ_k P(X_i↔Z_k)·P(Z_k↔Y_j)
```

run **2 rounds by default** (`DEFAULT_CONSISTENCY_ITERS = 2`, `pairhmm.h:8`).
This propagates information across the whole input *without a tree model* and is
widely understood to be the dominant reason consistency-based aligners
(ProbCons, MAFFT-linsi, MUSCLE5) top accuracy benchmarks.

### 2.3 Progressive + iterative alignment

- **Guide tree:** UPGMA (`upgma5.cpp`) on **k-mer (6-mer) overlap distance**
  (`kmerdist66.cpp:76-80`). Used **only as the merge order** — it never enters a
  likelihood, and is **not** rebuilt from the draft alignment.
- **Progressive:** profile–profile MEA alignment along the tree
  (`alnmsasflat.cpp`, `calcalnflat.cpp` greedy DP on summed posteriors via
  `best3.h`).
- **Iterative refinement:** random tree-partition split → realign halves →
  keep if better, default ~100 iterations, objective = profile **self-score**
  (`refineflat.cpp`, `m3refine.cpp`). A heuristic local optimizer, not sampling.

### 2.4 The ensemble: pragmatic perturbation, not a posterior

Replicates are generated by perturbing two things (`align.cpp`,
`perturbhmm.cpp`):
- **Guide tree** — 4 discrete permutations (`TP_None/ABC/ACB/BCA`);
- **HMM params** — each transition/emission multiplied by a **uniform ±25%**
  factor (`DEFAULT_PERTURB_VAR = 0.25`, `hmmparams.h:16`) then renormalized.

Defaults: `diversified` = 100 replicates (same tree, perturbed params);
`stratified` = 4 trees × 100 (`help.h:24`). **All replicates are kept
unweighted — no accept/reject, no probabilistic weight.** "Confidence" is the
**empirical agreement frequency** across replicates
(`ensemble.cpp` `GetConf` = #replicates-with-column / total). This is explicitly
a robustness *spread*, not a calibrated posterior — the ±25% magnitude is an
engineering knob validated by benchmark Q/TC, not a model.

### 2.5 Scale: Super4 / Super5

For large N, **centroid clustering + hierarchical alignment**
(`super5.cpp`, `super4.cpp`): cluster input → align cluster **centroids** →
align each member to its centroid MSA → copy duplicates. Turns the ~O(N²)
all-pairs work into ~O(C²)+O(N) (C = #centroids ≪ N), reaching ~10⁴ sequences.
(Ensemble perturbation is disabled in Super5 — `super5.cpp` `Die("-replicates
not supported")`.)

### 2.6 Engineering

The pervasive `*flat*` files are **cache-friendly, SIMD-oriented, sparse**
re-implementations of the DP (sparse posterior matrices, flat arrays). This is
the kind of memory-layout work EvolMoves anticipates for its WASM/WebGPU tiers.

---

## 3. EvolMoves architecture (for contrast)

Generative **TKF92** indel model (insertion rate λ, deletion rate μ,
fragment-extension r) + a substitution **rate matrix exponentiated over branch
lengths**; **Felsenstein pruning** for the column likelihood over ancestral
sequences; **MCMC** (augmented-MH AlignSubtree/PGA/PG, NNI, branch/tree moves,
replica exchange) sampling the **joint posterior** over tree + alignment;
**MEA consensus** alignment and **consensus-tree** decoding from the samples.
The LaTeX spec is definitive; correctness (detailed balance, SBC) is the
primary design constraint — the opposite priority ordering from MUSCLE's
"benchmark accuracy + speed first."

---

## 4. Why MUSCLE leads as an MSA tool (fundamental differences)

1. **Its objective *is* the benchmark.** MUSCLE optimizes (and its constants are
   tuned for) SP/TC accuracy on BAliBASE/Balifam/Bralibase — the exact
   benchmarks it tops (`README.md:5`). EvolMoves targets a posterior; neither
   its MAP nor its consensus is *tuned* to maximize TC.
2. **Consistency does cheap, accurate cross-sequence information sharing.** The
   2-round relaxation (§2.2) is the dominant accuracy lever, and EvolMoves has
   no analogue on the **proposal** side — its cross-sequence coupling is the
   (far more expensive, untuned) tree likelihood.
3. **Point estimate + speed + scale.** Deterministic progressive+refine in
   seconds for thousands of sequences vs. MCMC-to-convergence on small N. For "I
   want *the* alignment," MUSCLE wins on throughput by orders of magnitude.
4. **No model-misspecification cost.** Empirical params can't be "wrong about
   evolution"; TKF92 is a simplified generative model whose bias (e.g.
   single-geometric gaps, site-independence) can hurt a model-based MAP.
5. **Engineering maturity.** Sparse/flat/SIMD DP and Super5 are years of
   optimization EvolMoves hasn't (yet) matched.

The flip side: EvolMoves *uniquely* offers a **calibrated joint posterior** and
**model-based tree co-estimation** — which is exactly what MUSCLE bolts on (badly,
in calibration terms) via its perturbation ensemble. The two are optimized for
different deliverables.

---

## 5. Convergent goal, divergent means: ensembles

MUSCLE5's ensemble exists to **assess whether downstream trees are robust to
alignment uncertainty** (`README.md:7`) — EvolMoves' founding motivation. But:

- MUSCLE's spread is **uncalibrated** (a ±25% parameter jitter + 4 tree perms,
  kept unweighted). It answers "how much does the alignment wobble under this ad
  hoc perturbation?" — not "what is P(alignment | data)?"
- EvolMoves' samples **are** P(tree, alignment | data) (when converged), and it
  co-estimates the phylogeny *under a model* rather than perturbing a fixed
  guide tree.

**EvolMoves' clearest competitive pitch is therefore not "a better single MSA"
but "calibrated joint tree+alignment uncertainty"** — the thing MUSCLE
approximates heuristically. This should frame benchmarking: compare
*calibration* and *downstream tree-support accuracy*, not just TC.

---

## 6. Opportunities to borrow (ranked; correctness notes)

Almost everything worth taking is **proposal-side or engineering** — it speeds
up / improves EvolMoves **without changing the Bayesian target**, so it cannot
break detailed balance.

- **B1 — Consistency-transformed posteriors as proposals / warm-start
  *(highest value)*.** Use a ProbCons-style 2-round relaxation of pairwise
  pair-HMM posteriors to build much better **proposal alignments** and chain
  **initialization** (the warm-start path already exists —
  `doc/findings/warmstart-alternatives.md`, the FSA/Viterbi aligners). Better
  proposals → faster mixing/burn-in; the target stays pure TKF92. This is the
  most likely single accuracy/speed win and is squarely in the
  "proposal-side > target-side" bug/efficiency priority.
- **B2 — Perturbed-guide-tree ensemble as multi-start MCMC seeding.** MUSCLE's
  4 tree perms × param jitter cheaply produce *diverse high-quality* starts.
  Seed independent chains / replica starts from such an ensemble for better mode
  coverage and burn-in (composes with the existing replica/`--chains`
  machinery). Proposal/initialization only.
- **B3 — Super5 centroid decomposition for large-N approximate inference.** MCMC
  won't scale to 10³–10⁴ sequences; a centroid-cluster → sample-centroids →
  attach-members scheme is a plausible *approximation* tier for big inputs
  (clearly labelled approximate, not the exact posterior).
- **B4 — Flat/SIMD DP + sparse posterior matrices.** Direct input to the
  WASM/WebGPU performance work (the DP-shapes table in `CLAUDE.md` already
  anticipates vectorization; MUSCLE's `*flat` files are a concrete reference for
  layout + sparsity thresholds).
- **B5 — Self-consistency / MEA score as a cheap quality metric.** MUSCLE picks
  the best ensemble member by a profile self-consistency score
  (`ensemble.cpp` `GetSelfScore`); a cheap analogue is useful for selecting
  warm-starts and as a fast convergence/quality diagnostic distinct from logL.
- **B6 — k-mer (6-mer) guide-tree distance** for a near-free initial tree at
  scale (cheaper than the current BioNJ warm-start for large N).
- **B7 — (model) two-component gap lengths.** MUSCLE's short/long gap states
  fit real indel-length distributions better than a single geometric — and
  EvolMoves is **already converging here** via the new `mixfrag` plugin
  (mixture-of-fragments indel; `ts/substmodels/mixfrag.ts`,
  `doc/archive/mixfrag-indel-plugin.md`). Worth cross-reading MUSCLE's parameter
  *values* as an empirical sanity check on the mixfrag priors. (This one *does*
  touch the target — it's a model enrichment, handled through the normal
  LaTeX-spec-first process, not a free proposal swap.)

---

## 7. What NOT to borrow

- **Do not adopt MUSCLE's uncalibrated perturbation as "uncertainty."** That is
  precisely the deficiency EvolMoves improves on; importing it would surrender
  the differentiator.
- **Do not tune the *target* to a benchmark.** Keep the generative posterior
  honest; benchmark-tune **proposals** only (B1/B2). Conflating the two would
  trade calibration for a TC point.
- **Keep the tree-based likelihood.** It is the principled core and the source
  of model-based tree co-estimation; MUSCLE's "tree = merge order" is a
  deliberate accuracy/speed trade EvolMoves should not copy.

---

## 8. Convergences already present in the repo

- **`mixfrag` indel plugin** ≈ MUSCLE's 2-component (short/long) gap model (§B7).
- **MEA consensus** (`consensus.ts`) ≈ MUSCLE's letter/column confidence — but
  EvolMoves' version is *calibrated* (posterior-derived) vs. MUSCLE's agreement
  frequency.
- **FSA / Viterbi warm-start** ≈ MUSCLE's progressive aligner — adding a
  consistency transformation (§B1) would close most of the remaining gap on
  proposal quality.

---

## 9. Suggested next steps (if pursued)

> **Follow-up plan (2026-09-29):** `doc/plans/muscle-competitive-warmstart.md` turns B1/B2
> into concrete warm-start items and adds position-specific column scoring (an
> O(K+A)-per-cell profile-class bound) as the main model gap versus MUSCLE.

1. Prototype a 2-round consistency relaxation over the existing pairwise
   pair-HMM posteriors and feed it to the warm-start aligner (B1); measure
   burn-in / ESS-per-second vs. the current FSA warm-start.
2. Add a perturbed-guide-tree multi-start seeder for `--chains` (B2).
3. Benchmark EvolMoves vs. MUSCLE5 on **calibration / tree-support** (not just
   TC) on BAliBASE families already in the repo — the comparison that plays to
   EvolMoves' actual strength (ties to the existing C-series BAliBASE harness).

*(Source clone retained at the session scratchpad `muscle5-src/` for follow-up
reading.)*
