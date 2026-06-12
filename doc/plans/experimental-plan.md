# Experimental plan: evaluating the EvolMoves MCMC sampler

Status: draft. Companion docs: `jax-port.md`, `rust-port.md`. The algorithmic
spec (`doc/tex/main.tex`) is the authoritative reference for everything below.

## 0. Status (2026-06-11)

The MCMC kernel is validated and the production sampler mixes both alignment and
topology at 12-leaf scale. The Tier-1/2/3 experiments defined below are catalogued
here as DONE / STALE (invalidated by a later kernel refactor — re-run before citing)
/ DROPPED. Canonical write-ups live in `doc/findings/`.

### Completed (with conclusions)

| experiment | status | conclusion / pointer |
|---|---|---|
| **1.1** simulator (forward TKF92) | ✅ done | Now **exact** per-branch (marginal-over-residues Forward DP + stochastic traceback) — NOT the old "myopic" step-wise sampler the historical snapshot described. `ts/simulator.ts`, `simulator.test.ts`. |
| **1.2** exact tests (Machine-Boss oracle + transducer composition) | ✅ done | `oracle.test.ts` (boss marginal-log-Z to 4 dp) + per-state DB diagnostic suite. Kernel is DB-correct: AlignSubtree augmented-MH, PG/PGA validated. |
| **1.3** stationarity (leaf-leaf marginals) | ✅ done | Partial-order-alignment hashing; binary fixtures pass. |
| **1.5** per-move Hastings-ratio consistency | ✅ done | `statistical.test.ts` pins the convention; RESOLVED the old "MH double-count" and "2-branch canonical-form" issues. |
| **1.6** SBC | ✅ PASS | V2 (DNA, R=1000, χ² baseline 47.4) and V3 (protein, R=1000, χ²=19.42 — better than baseline) both PASS. `findings/sbc-bl-saturation-2026-06-04.md`, `findings/v3-protein-sbc-2026-06-08.md`. |
| **2.1** synthetic recovery | ✅ done | The M3 recovery harness recovers truth tree+alignment; topology mixing at 12 leaves required NNI (see Dropped → NNI). |
| **2.3** posterior-predictive | ✅ shipped | `evolmoves posterior-predictive` (F4.3). |
| **3.1** static hyperparameter sweep (M3) | ✅ redone | **Production config: alignBranchFull-heavy alignment workhorse + NNI topology (default-on) + everything else low; band irrelevant (full envelope); treeScale small-tree-only.** Cross-fixture (F-std/F-hard/F-big). `findings/m3-alignbranchfull-screen.md`. |

Beyond the original plan: V1 (linear-space integration, PASS), V4 (per-state DB
suite), V5 (three-tier TS≡WASM≡WGSL parity), the async-likelihood unification, the
odds-emission PSWM fix, the consensus decoders (`consensus-alignment` MEA MSA +
`consensus-tree` MCC), and the FSA warm-start (`init`). EvolMoves now runs
end-to-end: **`init → mcmc → consensus-alignment + consensus-tree`**.

### Stale (invalidated by refactoring — re-run before citing)

- **Original M3 hyperparameter screen** (`findings/m3-hyperparam-screen.md`,
  `m3-stage1-screen.md`, any "best move weights" recommendation): predates the
  odds-emission fix and the async rollup, AND screened *banded* alignBranch — which
  is artifact-prone (band looked dominant at the harder/bigger fixtures only because
  banded alignBranch is too tight there). Superseded by the alignBranchFull
  re-screen (`m3-alignbranchfull-screen.md`).
- The early-branch "Status snapshot (handoff)" that previously filled this section
  (320-test state; "myopic" simulator; open MH/canonical issues): all resolved.

### Dropped

- **Parallel tempering / replica exchange for topology mixing** (Tier 3.4): tried,
  dropped. Sub-only tempering did not restore bold-move acceptance; model-wide
  tempering caused indel-length runaway. The fix was **NNI** (local nearest-neighbour
  topology + localized realign), now default-on in the CLI and validated at 12 leaves
  (RF 14→0). `findings/m3-topology-mixing.md`.
- **Bayesian optimization** (Tier 3.3) and **adaptive proposal scaling** (Tier 3.2):
  not pursued — the PB screen collapsed the search to a 1-D alignBranchFull-magnitude
  question, making them unnecessary.

### Open (genuine next steps, not dropped)

- **2.2 BAliBASE real-data benchmark** — not yet run; infrastructure exists (FSA
  warm-start + Stockholm I/O).
- **2.4 burn-in characterization** — not yet done.
- Optional **Stage-2** wBranchFull-magnitude fine-tune (low value; the bottleneck is solved).

## 1. Critical assessment of the current state

### 1.1 Tests
The 300 unit tests cover primitives (trees, sequences, MSAs, pairwise
alignments) thoroughly and verify Pair-HMM construction, Forward DPs, and
each MCMC component returns finite, structurally valid output. `mcmc.test.ts`
includes ground-truth-targeted tests for `SamplePaths`, `SampleMidpoint`,
`logSampledMidpointPathProb`, and `logSampledMidpointAlignProb` to ~3 decimal places.

The weak spots an adversarial reviewer would hit:
- `statistical.test.ts` is misnamed: none of its five tests verify a
  statistical property. "Detailed balance for AlignNodes" only checks
  `logTarget(history)` is finite; "ergodicity" only requires `≥ 2` distinct
  paths over 500 seeds; "likelihood consistency" only checks
  aligned > misaligned.
- No Markov-chain-level test verifies that a long chain on a small problem
  converges to the correct stationary distribution. Every move is taken on
  faith.
- Acceptance rates are not asserted. Move runners use bare `try/catch` that
  silently turn runtime errors into rejections (`mcmc-runner.ts:236-238`,
  `:343-345`), so a structurally broken move can pass all tests.
- The runner has its own LCG (`mcmc-runner.ts:62-68`) and tests have
  copy-paste LCGs; no top-level RNG abstraction.
- `tryPruneGraftMove`'s length correction is not tied to any explicit
  derivation in the spec or any test.
- No tests for indel rates near the `λ ≈ μ` boundary, very long branches,
  alphabet-size scaling, or boundary conditions (`L = 0`, `L = 1`).
- `makeTKFLogLikelihood` implicitly assumes a uniform prior over topologies
  and branch lengths; this is never tested or asserted.

### 1.2 Simulation experiments and benchmarks
The repo has `experiments/mixing-experiment.ts` (multi-chain ESS / R̂ /
ASDSF / acceptance) and `experiments/configs/*.json` (4 weight configs on a
single 4-protein dataset). `diagnostics.ts` implements the right standard
quantities (RF distance, alignment SP-distance, branch L2, ESS via Geyer,
Gelman–Rubin R̂, ASDSF).

What's missing:
- **No simulator from the model.** Without forward TKF92 simulation we have
  no synthetic ground truth to recover; ESS and R̂ tell us mixing within a
  mode, not that the mode is correct.
- **No external oracle.** Nothing is compared to an independent implementation.
- **Single dataset (`test.stk`).** No size scan, alphabet scan, indel-rate
  scan, branch-length scan.
- **No wall-clock benchmarking infrastructure.** Per-iteration timing is
  recorded but never analyzed for scaling.
- **All hyperparameters baked in.** No sweep, no adaptation.
- ASDSF and ESS measure mixing, not correctness; the strongest current
  diagnostic, R̂ on log-likelihood, is also the weakest possible R̂ — a
  one-dimensional projection that hides topology mixing.

## 2. Tier 1 — correctness experiments (must-have, cheap)

The configuration space of evolutionary histories is countably infinite even
for trivially small problems: ancestral sequences can carry arbitrarily many
residues that are inserted and then deleted before reaching any leaf. We
cannot enumerate. The strategy is (a) forward-simulate from the prior,
(b) use transducer composition + null-state elimination to compute exact
*marginal* quantities that the MCMC posterior must agree with, (c) run
local detailed-balance checks per move type.

### 2.1 / Tier 1.1 — `simulator.ts` — forward sampling via the TKF92 transducer
A new module that draws a `History` from the prior, conditioned on a fixed
tree topology and branch lengths.

Algorithm:
```
sample_history(tree, root, branch_lengths, params, rng) -> History:
  L_root ~ rootlengthprob(λ, μ, r)           # \rootlengthprob in main.tex
  seq[root] ~ iid(eqm)^L_root
  for branch (anc, desc) in preorder(tree, root):
      M_cond = TKF92CondPairHMM(params, branch_lengths[anc, desc])
      ψ, seq[desc] = forward_sample_cond(M_cond, seq[anc], rng)
      pairwise[anc, desc] = StatePathToPairAlign(ψ)
  return History(...)
```

Crucially, this uses the **conditional pair HMM** (the transducer), not the
joint pair HMM. The transducer reads from the ancestor tape and writes to
the descendant tape; sampling is forward, no traceback. `TKF92CondPairHMM`
is already implemented (`tkf.ts:154`); only the forward-sampling driver is
new (~50 lines).

Tests:
- Simulated histories pass `isValidHistory`.
- Empirical mean root length matches analytic `\rootlengthprob` mean over
  10⁴ replicates.
- Empirical descendant-length distribution per branch matches the closed
  form for short branches (`exp(-µℓ)`-type behavior at the boundaries).
- Compatibility test: simulating from `(tree, params)` and computing
  `makeTKFLogLikelihood` of the result reproduces the conditional pair-HMM
  path probability up to numerical noise.

### 2.2 / Tier 1.2 — Exact tests via transducer composition + Machine Boss oracle
Composing per-branch conditional pair HMMs along a tree yields a
multi-sequence HMM whose observable outputs are the leaf sequences. Internal
residues that go through a delete on the path to every leaf become null
states; Schur-complement null-state elimination (the same `TriadElim`
machinery, generalized — LaTeX §"Null state elimination") collapses these
into a finite-state-space HMM whose Forward likelihood is the **exact
marginal** `P(leaf_seqs | tree, params)`.

Two oracle quantities for small trees:
1. **Exact marginal likelihood** `Z = P(leaf_seqs | tree, params)`.
2. **Exact posterior over leaf-leaf alignment**
   `P(alignment | seq_a, seq_b, tree, params)` for 2- and 3-leaf trees:
   finite once leaf lengths are fixed.

We do not reimplement transducer composition. [Machine Boss]
(https://machineboss.org) is the oracle: it does symbolic transducer
composition, null-state elimination, Forward likelihood, and posterior
decoding over the composed machine.

**Machine Boss has TKF92 built in.** A reference state machine for the
TKF92 fork (root machine composed with two branch transducers down a
phylogenetic tree) can be obtained directly from the `boss` CLI; no
hand-written JSON is required. The minimal canonical command — using
the unary alphabet to illustrate state-space structure with no
substitution noise — is:

```
boss --tkf92-root-unary-id \
     --begin \
       --tkf92-branch-unary-id \
     --end \
     --phylo-tree-string '(A,B);'
```

`--tkf92-root-unary-id` emits the TKF92 root-length generator over the
unary alphabet (a single symbol; the substitution component is the
identity); `--begin` (`-B`, "left bracket") and `--end` (`-E`, "right
bracket") delimit a sub-machine on the RPN-style stack so that
`--phylo-tree-string` can grab it as the per-branch transducer;
`--tkf92-branch-unary-id` is that per-branch TKF92 transducer (again
over the unary alphabet, identity substitution); `--phylo-tree-string`
lays the bracketed branch transducer out along the given Newick tree
and composes it with the root generator on top of the stack. This
emits the composed phylo-transducer's JSON to stdout. With params
bound (`-P params.json --evaluate`) and leaf sequences supplied
(`--output-json` for multi-tape leaves), `--loglike` returns the exact
Forward marginal log P(leaves | tree, params), and `--posterior` /
`--align` give the alignment posterior or Viterbi alignment
respectively.

For the real evolutionary model we replace `--tkf92-{root,branch}-unary-id`
with the analogous flags that take an alphabet and substitution rate
matrix as arguments (a JSON file in Machine Boss's expected format,
emitted from our `RateMatrix` types). The unary-identity command above
serves as a smoke test of the harness wiring and a clean reference for
the indel-only state-space structure.

**Design note: oracle creates fixtures, tests run boss-free.** Machine
Boss is only required at *fixture-generation* time, not at *test-run*
time. The flow is:

1. A `regenerate.sh` developer script calls `boss` to produce a set of
   committed JSON fixtures, each capturing one of: (a) a raw symbolic
   state machine (machine JSON: states, transitions, weight
   expressions); (b) a numerical Forward log-likelihood
   `(tree, params, leaf_seqs) → log Z` for an evolmoves-comparable
   problem; (c) a leaf-leaf alignment posterior table
   `(params, seq_a, seq_b) → {cigar → log p}` for small problems where
   the alignment lattice is finite; or (d) generated DP code / tables
   for cases where the test harness needs to evaluate something more
   structured than a single number.
2. Fixtures live under `experiments/oracle/fixtures/` and are checked
   into git as part of the test corpus.
3. Tests under `ts/__tests__/oracle.test.ts` consume fixtures only —
   reading JSON, running evolmoves' computation against the same
   inputs, asserting agreement. Tests have no boss dependency, no
   subprocess calls, no network. CI runs them like any other Jest
   suite.
4. `regenerate.sh` is opt-in for developers, requires
   `BOSS=/path/to/boss` (env var or PATH), and is documented but never
   invoked by CI.

This keeps the test loop fast and reproducible while still giving us
an external oracle.

Concretely:

```
experiments/oracle/
  regenerate.sh                    # developer-only: rebuild fixtures via boss
  emit_submat.py                   # serialize a RateMatrix to Machine Boss JSON
  fixtures/
    raw/                           # boss machine JSON, structural fixtures
      branch_unary_id.json         # `boss --tkf92-branch-unary-id`
      root_unary_id.json           # `boss --tkf92-root-unary-id`
      tree_AB_unary_id.json        # composed (A,B) phylo-machine
    cases/                         # numerical fixtures (one file per test case)
      marginal_*.json              # tree, params, leaves, log_Z_boss
      pair_alignment_*.json        # params, seq_a, seq_b, alignments[{cigar,log_p}]
  README.md                        # explains the bake-once / run-anywhere pattern
ts/__tests__/oracle.test.ts        # reads fixtures, asserts evolmoves agrees
```

Machine Boss installation is opt-in (it's a system binary) and only
required for fixture regeneration. `scripts/install_machineboss.sh`
pins a known-good version for developers who need to add or refresh
fixtures.

Pass criteria: `|log Z_evolmoves − log Z_boss| < 1e-5` per case for
the marginal-likelihood fixtures; alignment-posterior log probs match
to the same tolerance.

### 2.3 / Tier 1.3 — Stationarity test on leaf-leaf alignment marginals
For a 2-leaf tree with short sequences (`L_a, L_b ≤ 8`, 2-letter alphabet,
fixed branch lengths):
1. Compute the exact posterior `P(alignment | seq_a, seq_b, params, tree)`
   via Machine Boss — finite distribution over leaf-leaf alignments.
2. Run MCMC for `10^5–10^6` iterations; accumulate the empirical marginal
   over leaf-leaf alignments using the canonical-CIGAR hash that
   `historiesAreEqual` already uses.
3. Compare empirical to reference via L1 distance and per-cell rank tests.

Pass: L1 < 0.02; no per-cell rank statistic significant at Bonferroni-
corrected α = 0.01. Same scheme works for 3-leaf trees.

### 2.4 / Tier 1.4 — Ergodicity check
For a 4-leaf tree with 3 distinct topologies, start 3 chains each pinned at
a different topology with high-likelihood alignments; verify all 3 chains
visit all 3 topologies within `10^4` iterations under each of:
`pruneGraft`-only, `pruneGraftAlign`-only, and a mixed cocktail. Catches
"chain stuck in topology" bugs that ESS won't.

### 2.5 / Tier 1.5 — Per-move Hastings-ratio consistency, two ways
For each move (`AlignSubtree`, `PruneGraftAlign`, `PruneGraft`, `TreeScale`,
`BranchSliding`):

(a) **Analytical:** compute `log q(H' | H) − log q(H | H')` from the move's
proposal density derivation; assert it equals the move's reported `logHR` up
to 1e-6. Catches sign flips immediately.

(b) **Empirical:** for a fixed `(H, H')` pair, run the move `N = 10^5` times
from `H`, tally how often the result is `H'`; reverse. The ratio of
empirical proposal frequencies should match `exp(logHR_reported)` to within
Monte Carlo error `O(1/√N)`. Catches subtle proposal-distribution bugs that
analytical inspection misses.

### 2.6 / Tier 1.6 — Simulation-based calibration (SBC)
For `R = 1000` synthetic problems drawn from the prior:
- Run MCMC for `T` post-burn-in iterations.
- For each scalar parameter (each branch length, tree height, total length,
  alignment length), compute the rank of the truth in the marginal posterior.
- Pool ranks across replicates; the histogram should be flat (Talts et al.
  2018). Non-flatness is a calibrated, parameter-resolved signal of
  sampler bias.

## 3. Tier 2 — effectiveness experiments (the headline numbers)

### 3.1 / Tier 2.1 — Synthetic recovery suite
A new `experiments/benchmarks/` directory with replayable JSON configs.
Per-replicate metrics computed on post-burn-in samples; mean ± SE over
`R = 8` replicates per cell.

| Axis | Levels |
|---|---|
| `n_leaves` | 4, 8, 16, 32, 64 |
| `mean_seq_len` | 50, 100, 200, 500 |
| `tree_height` (subs/site) | 0.1, 0.5, 1.0, 2.0 |
| `indel_rate` (λ) | 0.005, 0.02, 0.1 |
| `fragext` (r) | 0.5, 0.9 |
| `alphabet` | DNA, AA (LG) |

Full grid is 1440 cells; in practice, full grid for `n_leaves × seq_len`
plus a Latin-hypercube of 64 points across all axes.

Per-replicate metrics:
- **Truth recovery:** posterior probability of the true tree topology;
  per-branch posterior credible-interval coverage of the true length;
  per-column posterior probability that the true alignment column is in the
  credible alignment set (soft `SP_score`).
- **Calibration:** SBC rank histogram per scalar parameter (see 2.6).
- **Mixing:** ESS for log-likelihood, tree height, total tree length,
  root-PSWM entropy; ASDSF; per-branch R̂; topology-trace ESS via the
  symmetric-difference distance autocorrelation.
- **Throughput:** wall-clock per accepted sample, per ESS unit, per node,
  per alignment column.

### 3.2 / Tier 2.2 — Real-data benchmark (BAliBASE)
A curated subset of BAliBASE RV11 (~20 families with ≤ 16 sequences and
≤ 200 columns) where a hand-curated reference alignment exists.
Initialize with the reference tree (or NJ) and reference alignment; run
`10^6` iterations × 4 chains; report SP-score and column-score against
reference, plus posterior consensus alignment. If a baseline is wanted,
the same dataset can be run through BAli-Phy via `experiments/baselines/`
(Snakemake recipe; user provides the binary).

The "posterior consensus alignment" produced for SP-score/column-score
reporting (and for any other downstream consumer that needs a single
representative MSA from a trace) is obtained via the DAG-based maximum
expected accuracy (MEA) decoder in `ts/consensus.ts`.  The decoder
implements Herman et al. 2015 ("Efficient representation of uncertainty
in multiple sequence alignments using directed acyclic graphs", BMC
Bioinformatics 16:108), which reduces to the Holmes-Durbin 1998 pairwise
MEA algorithm in the 2-leaf case.  Given a list of post-burn-in,
appropriately thinned `MSA` samples (`BuildMSA(record.history)` for each
trace entry), `decodeMEA(samples)` returns a single `MSA` plus a vector
of per-column reliability scores in [0, 1].  The reliability scores are
the natural confidence annotation for visual inspection and for soft
SP-score variants.

**Two MEA objectives — record BOTH.**  `decodeMEA(samples, objective)` (exposed
as `consensus-alignment --objective tcs|sps`) supports two decode objectives
that align with the two BAliBASE metrics:
- `'tcs'` (default): each column scores its posterior frequency `P(C)`,
  maximising expected **total-column** score (column recovery).
- `'sps'`: each column's weight is scaled by its ungapped-row pair count
  `r(r-1)/2`, maximising an expected **sum-of-pairs** score that favours dense
  columns (residue-pair recovery).

Because each objective optimises a different one of the two reported metrics,
Tier 2.2 reporting MUST record SP-score and column-score (full and core blocks)
for **both** consensus variants — the TCS-objective decode AND the SPS-objective
decode — rather than a single decode; reporting only one conflates "which
consensus" with "which model".  (Empirically on BB11001 the TCS decode wins
column-score and the SPS decode wins SP-score, as expected — the spread between
them is comparable to the LG08-vs-+Γ4 model difference, so collapsing to one
objective would hide that.)  The current `'sps'` weighting is the column-as-unit
approximation `Σ_{pairs∈C} P(a~b) ≈ P(C)·r(r-1)/2`; an exact variant weighting
each pair by its own co-alignment posterior `P(a~b) ≥ P(C)` is a possible
refinement.

All BAliBASE Tier 2.2 reporting MUST route through this decoder rather
than picking, e.g., the maximum-a-posteriori sampled MSA: the MAP sample
is an arbitrary point estimate that does not in general optimise
expected per-column accuracy, whereas the MEA decoder does (this is the
defining property of Herman-Novak's algorithm).  Future "give me a
single MSA" use cases — interactive viewers, downstream phylogenetic
analyses requiring a fixed alignment, etc. — should likewise use
`decodeMEA`.

### 3.3 / Tier 2.3 — Posterior-predictive check
After burn-in, draw `K = 100` simulated histories from the posterior using
the §2.1 simulator; compute summary statistics (alignment length, gap-column
fraction, mean pairwise identity, mean branch length); compare empirical
CDFs to the observed-data values. Observed values should fall in the
interior of the posterior-predictive distribution.

### 3.4 / Tier 2.4 — Burn-in characterization
For each problem size, plot log-likelihood and tree-distance traces (against
final consensus) for 8 chains starting from: (a) the truth, (b) random NJ,
(c) star tree, (d) maximally-wrong tree. Define burn-in as the iteration
where between-chain variance of log-likelihood drops to within 10% of
within-chain variance. Output `burn_in.csv` keyed by problem size; the
runner's `--burn-in` default should be derived from this.

## 4. Tier 3 — hyperparameter optimization

Hyperparameters: move weights `(w_align, w_spra, w_spr, w_scale, w_slide)`
(4 free after sum-normalization), `subtreeExpansionProb p ∈ (0, 1)`,
`bandWidth K ∈ {16, 32, 64, 128, 256, ∞}`, `logScaleBound A ∈ (0, 1]`,
plus (when local realignment lands) the local-envelope-length distribution
parameters.

### 4.1 / Tier 3.1 — Static sweep
For each problem size in §3.1: Latin-hypercube of 64 hyperparameter configs
× 4 replicates × `10^5` iterations. Objective: maximize
`min(ESS_LL, ESS_topology) / wall-clock-second` subject to ASDSF < 0.01.
Report Pareto frontier and per-axis sensitivity (PRCC).

### 4.2 / Tier 3.2 — Adaptive proposal scaling (burn-in only)
Robbins–Monro adaptation, off after burn-in to preserve detailed balance:
- `logScaleBound A` → target acceptance ≈ 0.234 for `treeScale`.
- `bandWidth K` → keep envelope-clip rate < 1% of accepted moves.
- `subtreeExpansionProb p` → target mean subtree size ≈ √n_leaves.

Requires plumbing a real burn-in flag (currently stored but not respected).

### 4.3 / Tier 3.3 — Bayesian optimization
After §4.1 establishes ranges, GP-EI over 5–7 dims, 64 evaluations seeded
with the LHS results. Compare to the LHS best.

### 4.4 / Tier 3.4 — Parallel tempering
If single-chain mixing on hard problems (large `n_leaves`, large `r`) is
poor, prototype Metropolis-coupled MCMC: 4 chains at temperatures
`1, 1.2, 1.44, 1.73`, swap proposals every 100 iterations. Report
ESS_topology gain versus 4× single-chain wall-clock cost.

## 5. Required infrastructure

1. `ts/simulator.ts` — TKF92 transducer-based forward simulator (§2.1).
2. `ts/__tests__/balance.test.ts` — per-move HR consistency tests, both
   analytical and empirical (§2.5).
3. `experiments/oracle/` — Machine Boss harness (§2.2). Includes
   `scripts/install_machineboss.sh` and a Python wrapper.
4. `experiments/benchmarks/runner.ts` — replicate-aware runner with
   simulator-driven ground truth, parallel chains via `worker_threads`,
   replicate aggregation, JSON+CSV output schema, deterministic per-(config,
   replicate) seed derivation.
5. `experiments/benchmarks/configs/*.json` — one file per study.
6. `experiments/analysis/` — Python (or R) notebook directory for post-hoc
   plots; the TS layer emits machine-readable JSON/CSV. matplotlib/seaborn,
   no TS plotting dep.
7. `experiments/baselines/` — Snakemake recipe for BAli-Phy on the same data.
8. **MCMC runner changes:** real `burnIn` semantics (currently stored,
   never used to slice traces), an `adaptive: boolean` flag with adaptation
   tied to burn-in window, an explicit `proposalsErrored` counter so the
   silent-catch problem surfaces, replacement of the bare LCG with a single
   seedable RNG type used everywhere.
9. **CI** — manual-trigger GitHub Actions workflow for the small end of
   §3.1; uploads JSON results as artifacts. Catches performance regressions.

## 6. Recommended order of execution (value / effort)

1. Fix `statistical.test.ts` to actually test detailed balance per §2.5 on
   a 2-leaf, 2-letter, short-sequence problem. (1 day; catches the most
   consequential bug class.)
2. Write `ts/simulator.ts` per §2.1. (1–2 days; unlocks Tiers 1 and 2.)
3. Stop swallowing errors silently; add `proposalsErrored` counter and
   re-throw in test mode. (½ day.)
4. Replace the LCG copy-paste with a single seedable RNG type. (½ day.)
5. Wire the smallest cell of §3.1 (`n_leaves=4, len=50, height=0.5`) into
   CI as an artifact-producing benchmark. (1–2 days; first defensible
   "yes it works" plot.)
6. Set up `experiments/oracle/` against a locally-built Machine Boss; run
   §2.3 on the simplest 2-leaf problem. (2 days, mostly Machine Boss build —
   the TKF92 fork already exists in `boss` via
   `--tkf92-root-unary-id` / `--tkf92-branch-unary-id` for unary-alphabet
   smoke tests, so first-light is `boss ... --phylo-tree-string '(A,B);'`
   with no JSON authoring on our side.)
7. Then scale: full §3.1 sweep, Tier 3 hyperparameter studies, full JAX
   and Rust ports.

The repository today can prove its primitives compute the right *individual
numbers*. It cannot prove the chain samples from the right *distribution*.
That is the gap this plan closes.
