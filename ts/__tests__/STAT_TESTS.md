# Statistical consistency test suite

Long-running MCMC tests that validate kernel correctness empirically:
detailed-balance diagnostics, chain-vs-oracle comparisons, finite-K
stress tests, and likelihood / proposal-density verification.

These are **excluded from `npm test`** (the per-commit run) because
each test takes minutes to hours. They are split into two tiers:

```
npm run test:stat        # _stat_*.test.ts        (≤ ~30 min each, suite ~1-2 h)
npm run test:ultrastat   # _ultrastat_*.test.ts   (≥ 1 h each, suite many hours)
npm run test:all         # everything (regular + stat + ultrastat)
```

`_ultrastat_*` files were broken out 2026-06-02 to keep the routine
`test:stat` finishable in a normal workday.  The eight files in that
tier (`_ultrastat_sbc_long_mixed`, `_ultrastat_sbc_long`,
`_ultrastat_db_3leaf_Kinf`, `_ultrastat_db_3leaf_finiteK`,
`_ultrastat_chain_vs_oracle_3leaf`, `_ultrastat_per_state_db`,
`_ultrastat_db_multichain`, `_ultrastat_db_mixed_labeled`) are
intended for weekly / pre-release runs.

## Interface audit harness corrections (2026-09-08, issue #54)

The AS visit-ratio regression, its duplicated AS case in `_ultrastat_per_state_db`,
and the pinned realign gate use `__test_helpers__/visit-ratio.ts`. The first 10% of the
post-burn trajectory selects up to 20 states with at least 30 pilot visits. The
remaining 90% estimates each log visit ratio using its own influence series
`I_state/p_state - I_reference/p_reference` and the existing lugsail batch-means
variance. This includes serial dependence and covariance with the shared reference.
A fixed two-sided Bonferroni critical value 3.023341439739154 gives approximate
simultaneous 95% intervals for at most 20 comparisons. Selected states must have
at least 30 validation visits; at least two non-reference states must be checked.
These are asymptotic Monte Carlo checks, not proofs of detailed balance. The two
AS files repeat the same fixture/seed and are not independent replications.

The pinned regression also exercises node realignment with nonzero indels. A
zero reverse-envelope probability must reject before coupled-column relabeling:
relabeling an unsupported proposal can construct invalid partition keys even
though the proposal must ultimately be rejected. The fast regression checks
partition membership throughout a seed-4242 run; the long test checks the target
against plain TKF92 plus the closed-form CRP prior.

`_stat_db_partition_rate` integrates the whole simplex interval [0,1], including
its boundary mode. The numerical oracle and comparison chain use the same
piecewise-linear density; exact segment integrals give moments and quantiles.
A 2000-to-4000 interval refinement check guards reference accuracy. The old
[.02,.98] grid discarded substantial posterior mass.

`_stat_db_cat_topology` uses a rectangular four-tip alignment and an unrooted
binary tree with an actual NNI edge. It counts **adjacent topology-move
transitions only**, refreshing the predecessor after every iteration. CAT's
ordered Gibbs sweep is invariant but need not be reversible, so including its
transitions in a topology reversibility assertion was invalid. The first 10%
post-burn pilot selects at most 20 undirected pairs; the boundary transition is
dropped and the remaining 90% supplies validation counts. Pairs with at least
100 transitions are checked with signed flux `(N_ab-N_ba)/sqrt(N_ab+N_ba)`, including
zero reverse counts, against the same Bonferroni critical value. At least three
reliable pairs, more than ten states and topology acceptance above 1% are required.
Raw log flux deviations remain descriptive, not a fixed count-insensitive bound.

Why the activity denominator is conservative under the null: let `g_t` be +1/-1
for the selected reversible move crossing a fixed bin pair, zero otherwise;
`b(x)=E[g_t | X_t=x]`, `A=E[g_t²]`. Under stationarity and state-independent move
selection, reversibility of this channel gives `E[g_t | X_(t+1)=x]=-b(x)`, hence
`Cov(g_0,g_k)=-<b,P^(k-1)b>_π`, even if the full invariant mixture `P` is not
reversible. For N steps and m=N-1,
`Var(sum g_t)=N*A-Var(sum_(t=0)^(m-1) b(X_t))-m*E[b²] <= N*A`.
Thus transition activity bounds the variance of signed flux. Estimated activity,
burn-in, pilot selection and the normal approximation still require mixing;
this is an approximate asymptotic family-wise check, not exact finite-sample
coverage. In contrast, state visit-ratio errors above require serial variance
estimation; they are not antisymmetric transition currents.

The retired `_stat_db_report_multi` wrapper is removed with its already-deleted
driver; it is not a new disabled correctness test. The live TKF-DP and MixDom
standalone drivers release the GPU host on both success and failure. The GPU
aggregate runs only existing native and Dawn targets; updated smoke/parity
scripts assert actual iteration counts, finite traces, samples and swaps.
Cross-evaluation Felsenstein memo keys include the representative ancestral node
presence and ordered tree traversal so serial and parallel replicas retain
bit-identical f64 results without relaxing the parity assertion.

## Linear-space traceback — 3-tier distributional parity (#173)

Unlike everything else in this document these are **fast** tests (part of each
tier's routine suite, **not** `test:stat`); they are catalogued here because
they are empirical distributional-correctness checks.  Together they establish
that the linear-space stochastic traceback (`\linearspacetraceback`, LaTeX
§linspace) samples from the SAME conditional posterior as the full-matrix
Forward traceback in all three implementation tiers, and — via the
reverse-cut-replay score — is a detailed-balance-exact MCMC proposal.

| Tier | Where (command) | What it checks |
|---|---|---|
| **TS (f64)** | `ts/__tests__/smide.test.ts` (`npm test`) | Sampler draws π w.p. `exp(logProb)` (self-consistent) at budgets ∞/1; per-path `logProb` matches the full-matrix traceback to 9 dp + two-sample χ² distribution match; transpose orientation. DB-grade: `score(sample)==logProb` bit-identical, `Σ exp(score)==1` over the enumerated support, unreachable→−∞. |
| **Rust (f64)** | `rust/src/kernels/smide.rs` tests (`cargo test`) | Self-consistent at budgets ∞/1 + transpose; budget-invariant `logProb`; `logProb` equals the analytic full-matrix posterior `pathprob/forward` to 1e-9 (`linspace_logprob_matches_analytic_posterior`). |
| **WGSL (f32)** | `ts/webgpu/scripts/run-smide-linspace-parity.ts` (`npm run test:gpu`) | `score(sample)==logProb` (f32, maxDiff 0); `Σ exp(score)==1` (8.9e-16); f32-GPU vs f64-CPU path distribution χ²/dof 0.57; 280×300 chunk-swept end-to-end. |

All three pin the **same** analytic posterior, so the tiers agree with each
other.  The Rust tier is validated **natively** (`cargo test`) — a WASM build
was unnecessary for the distributional claim.

## Site-class substitution mixtures — multi-tier parity (doc/archive/site-class-mixtures.md)

Fast tests (not `test:stat`).  Validate that immutable site-class mixtures
(`BlockyRateMatrix`: `C` classes, weights `w_c`, per-class `A×A` rate matrices)
are computed correctly AND efficiently — pruning confined to the source state's
class block, **O(C·A²)** not O((C·A)²) — across all tiers, with a zero-overhead
C=1 shim (`getConnectedComponents().length == 1`).

| Tier | Where (command) | What it checks |
|---|---|---|
| **TS (f64)** | `ts/__tests__/felsenstein.test.ts` (`npm test`) | `BlockyRateMatrix` `ColumnLogProb` == `Σ_c w_c · P_c` (C=2 vs independent per-class pruning); existing C=1 (JC, LG08-vs-Historian) are bit-equivalent regressions of the block-aware loop. |
| **Rust (f64, native)** | `cargo test --lib felsenstein` | block-aware pruning + cross-class leaf expansion; C=1 fixtures bit-equivalent. |
| **WASM (f64)** | `felsenstein.test.ts` "C=2: WASM batched Felsenstein matches the TS fallback" | the batched Rust/WASM kernel (`block_size` threading + leaf expansion) == TS fallback for C=2; LG08 C=1 now runs through the rebuilt wasm. |
| **WGSL (f32)** | `ts/webgpu/scripts/run-felsenstein-parity.ts` (`npm run test:gpu`) | single-class + C=2 block-diagonal mixture match the CPU oracle (atol 1e-3). |

Latent bug fixed en route: the wasm/WGSL leaf init previously set only the
class-0 augmented state (wrong for mixtures — pinned every leaf to class 0);
it now expands the observed residue to its local state in every class block,
matching the TS inverted-observation map.  Native `rust/src/wgpu` Felsenstein is
single-class for now (block_size == A); the mixture-capable WGSL path is the TS
dispatcher.

## Dynfield column-changing (alignment-move) repair DB (2026-06-30)

`_stat_db_dynfield_column_changing.test.ts` (→ `ts/experiments/stat-dynfield-column-changing-exact.ts`):
exact-oracle single-chain gate for the latent-field born-only repair (`dynfield-repair.ts`).  Field
params fixed ⇒ discrete revisitable state (alignment ⊕ n-ary partition ⊕ per-column site-class);
emits visit counts + exact logπ from the runner's own target; asserts `TV(empirical, exact) < 0.085`
(correct repair ~0.043 @120k / ~0.061 @60k, decreasing with N).  Discriminates the two load-bearing
corrections the design pass first missed — the SINGLETON-DIFFERENCE (`fSub_LF − base`, since the
covarion-like latent-field singleton ≠ base TKF92, unlike cap-2) and the DESTROYED half of the
site-class proposal ratio: the env-gated broken form (`DYNFIELD_REPAIR_AGENT_VERSION=1`) raises the
TV to ~0.096 with an over-accept/over-explore bias signature.

## Dynfield parameter SBC (2026-06-30) — generative end-to-end calibration

`_stat_dynfield_sbc.test.ts` (→ `ts/experiments/stat-dynfield-sbc.ts`): the strongest end-to-end
correctness gate for the field-parameter moves.  Draw θ ~ prior, simulate data ~ dynfield(θ) with the
EXACT generative simulator (`ts/cluster/dynfield-simulator.ts`: the augmented (θ, residue) F81-on-DP
forward process — validated to ~3·SE against the exact-oracle block marginal), infer θ | data by the
param-only chain (`piClassGibbs`/`piFieldSlide`/`rhoBetaSlide`/`rhoChainSlide` + the site-class Gibbs
sweep, runner's exact accept rule — Gibbs ops accepted deterministically), and check the rank of the
true θ is uniform (Talts 2018; 8 bins, χ²(7) gate).  **CRITICAL design choice — a 2-leaf CHERRY**: the
production scorer is the moment-matching ELBO, EXACT only at depth-1, and a cherry is depth-1
(`dynfieldHistoryBlockLogLikMM == dynfieldHistoryBlockLogLik`, the A^m oracle, to ~1e-15 nat — the
driver VERIFIES this per replicate and the test asserts `maxDepth1Dev < 1e-9`).  A star is ~0.03 nat
off (≥3-message MRCA combine projects) and would conflate model-approximation with sampler bias.
Single coupled block of m=12 columns, K_c=2 classes, L=2 fields, DNA; priors drawn-from == scored-by
(piClass~Dir(2), each piField row~Dir(2), stick β~Beta(2,2), ρ_chain~Gamma(2,1); S, η fixed).  R=60,
chain=3500.  Two corrections during bring-up: (1) the driver accepts `kind:'gibbs'` ops
DETERMINISTICALLY (the runner's exact rule — running the piClass / site-class Gibbs draws through the MH
test would wrongly reject them, biasing the chain); (2) an early chain=2500 run flagged the piField freq
move UNDER-MIXING (right-edge-peaked rank histogram, χ²≈21 — the same Dirichlet-proposal-in-a-short-chain
artifact the mixdom π SBC hit, NOT a bug: `dynfield-field-moves.test.ts (D)` proves the move targets the
correct conditional), fixed by the longer chain + lower initial piField proposal concentration (κ=30 ⇒
bigger π steps) + per-op burn-in step adaptation (piField χ² 21→3).  With both fixes every summary
calibrates: max χ²(7) = 9.3 (seed 20260630) / 9.6 (independent seed 777001).  Asserts `maxChi < 24.32`
(99.9% χ²(7) crit).  Shell-out via `tsx` (~25-30 min).

## Dynfield + phylogeography param-move DB (2026-06-30) — FAST analytic-target gates

These are **FAST** detailed-balance gates (part of the routine `npm test`, NOT `test:stat`) — listed
here because they are empirical DB checks.  Each MH field-/trait-parameter move is driven against an
ANALYTIC log-target (a Gamma / Beta / Dirichlet — no ELBO/Felsenstein); a correct MH acceptance
(`logHR` = proposal log-ratio incl. Jacobian) leaves ANY target invariant, so the sampled mean must
match the analytic mean.  This isolates the move's Hastings ratio (the only thing that can be buggy)
from the expensive likelihood (separately validated), exactly as `_stat_cluster_moves` does for the
α_z slice / Potts slide.  An earlier chain-vs-IS-from-prior variant was retired: it cost ~850 s
(54k MM-ELBO evals) and was finite-sample-noisy on the weakly-identified stick β (the analytic
target gives β's exact mean and confirms the move is unbiased).

| Test (FAST) | Move → analytic target | mean check |
|---|---|---|
| `dynfield-field-moves.test.ts` (D) | `rhoChainSlide` → Gamma(3,2) | 1.5 |
| | `rhoBetaSlide` → Beta(2,3) | 0.4 |
| | `piFieldSlide` → Dirichlet([2,3,4,5]) row | 2/14 |
| `trait-ctmc.test.ts` (4) | `trait.rateSlide` → Gamma(3,2) | 1.5 |
| | `trait.exchMove` → Dirichlet([2,3,4]) | 2/9 |
| | `trait.freqMove` → Dirichlet([3,2,1]) | 0.5 |

Plus: the exact conjugacy of `dynfield.piClassGibbs` (`Dir(α+counts)`, mean+variance) in
`dynfield-field-moves.test.ts`; the trait likelihood vs a brute-force Felsenstein in
`trait-ctmc.test.ts`.

## Current suite (25 tests as of 2026-05-24)

Organised by category. "Status" = empirical outcome at the seed/iter
documented at the top of the file. **PASS** means the assertion holds.
**DIAG** means the test is a soft-assert diagnostic (reports only).

### Foundation / oracle agreement

| File | Status | What it checks |
|---|---|---|
| `_stat_makeTKFLogLikelihood_vs_boss.test.ts` | PASS | Deduplicated brute-force enumeration of evolmoves Histories matches boss `--tkf92-*` and `--evolmoves-*` oracles to ~3 mn for log Z. Pins `makeTKFLogLikelihood` to the standard TKF92 marginal. |

### Per-component proposal-density correctness

| File | Status | What it checks |
|---|---|---|
| `_stat_sigma_invariance.test.ts` | PASS | `Compose(\psi_{lm}, \psi_{mn}) = Compose(\statepath_{lm}, \statepath_{mn})` as SMIDE state paths — the σ-invariance that the augmented-MH involution rests on. Empirically holds for every sample. |
| `_stat_kernel_q_density.test.ts` | PASS | `SamplePaths`, `SampleMidpoint`, and `AlignNodes` empirical sampling frequencies match their analytical `log p` formulas (regression pin: any drift in Q would now fail). |
| `_stat_atomic_alignnodes_gibbs.test.ts` | PASS | Atomic single-branch `AlignNodes` Gibbs chain converges to the ν-singlet evolmoves-preset oracle. |
| `_stat_alignsubtree_hr_consistency.test.ts` | PASS | The kernel's returned `logHastingsRatio` matches the LaTeX formula component-by-component to 1e-9. |
| `_stat_alignsubtree_always_accept.test.ts` | PASS | `AlignSubtree`-as-Gibbs (M-H disabled): chain stationary close to the proposal distribution. |
| `_stat_involution_per_iter_density.test.ts` | PASS | Per-iter `log h_2` evaluated by the code at `splits[i].history_0` equals the per-iter density at the manually-constructed matched-reverse state (Δ = 0). |
| `_stat_empirical_hr.test.ts` | PASS | Tier 2.5(b): for 2-leaf joint HMM at fixed `t`, enumerate every alignment, compute `Q_analytical(path \| leaves)` via `logPathProb` + Forward marginal Z, and check it matches `AlignNodes` empirical sampling frequencies. Independent code path from `logAlignNodesProb`. |
| `_stat_alignsubtree_mh_vs_exact.test.ts` | PASS | Tier 1.5 (strongest single-fixture correctness check): AlignSubtree-only MCMC with proper M-H accept/reject vs. exact alignment posterior from the boss phylo-HMM oracle.  3-leaf 01v10v1 fixture, 100k iter, MT19937 seed 20260524.  TV(empirical, exact) = 0.0512, max single-cell deviation on reliable cells = 0.0267.  Catches bugs that DB and per-move H-R tests both miss (e.g., wrong target-likelihood evaluation paired with a self-consistent kernel).  Implemented as a jest shim around `ts/experiments/stat-alignsubtree-mh-vs-exact.ts` — see "Shell-out pattern" below. |
| `_stat_alignsubtree_envelope_consistency.test.ts` | PASS | First Tier-2 (envelope) test: two AlignSubtree-only chains on length-8 3-leaf binary, one at `bandWidth: ∞` and one at `bandWidth: 4` (binding at length 8).  Verifies that `π_K = π_∞ \| reachable_K` — i.e., the envelope is unbiased on its accessible subspace.  100k iter, MT seeds 20260524 and 20260525.  tvConditional = 0.094 < threshold 0.10 (within MC noise on ~1275 cells).  truncation = 0.053.  Implemented as jest shim around `ts/experiments/stat-alignsubtree-envelope-consistency.ts`. |

### Per-move DB diagnostics (isolation)

| File | Status | What it checks |
|---|---|---|
| `_stat_db_3leaf_Kinf.test.ts` | PASS | AlignSubtree alone, 3-leaf 01v10v1, K=∞, 200k iter: N(i→j_acc) ≈ N(j→i_acc) at marginal + per-rootNode level. |
| `_stat_db_3leaf_finiteK.test.ts` | PASS | AlignSubtree alone, length-8 binary 3-leaf, K=2/4/∞: DB ratios at top cell pairs all close to 1. Model-free. |
| `_stat_db_prunegraftalign.test.ts` | PASS | PruneGraftAlign alone, max \|log DB-ratio\| = 0.051 over reliable pairs. |
| `_stat_db_prunegraft.test.ts` | PASS | PruneGraft alone (alignment-free SPR), ratios at 1.000/1.000 after `tryPruneGraftMove` was patched to enforce the LaTeX root-side / j-side convention. |
| `_stat_db_beast_mode_topology.test.ts` | PASS | **F1.7 BEAST fast mode** tree sampler DETAILED BALANCE. A `--beast-mode` NNI chain (indelOff, fixed alignment, gaps-as-missing) on a 4-taxon unrooted tree with conflicting signal (spread ~0.94/0.03/0.02 topology posterior) is LUMPED by topology (branch lengths, a continuous within-lump coordinate, excluded — DB preserved under any lumping; the `_stat_db_tkfdp_topology` idiom) and checked for per-pair flux `N(i→j)≈N(j→i)`. GOLD @120k: all 3 topologies visited, 3 reliable pairs, maxDev **0.035** (<0.5). The second, DB half of the F1.7 make-or-break gate; the FIRST (that the target IS the pure-Felsenstein posterior) is the bit-exact `beast-mode-felsenstein.test.ts`. Together ⇒ the beast-mode chain samples the pure-substitution posterior correctly. ~8 min. |
| `_stat_chain_vs_oracle_3leaf.test.ts` | PASS | AlignSubtree alone, direct-chain π_emp matches target oracle on top cells (relErr ~1.5%); DB at top pair (ratio 1.004) on 01v10v1, seed 20260522, 200k iter. |
| `_stat_alignsubtree_db_visit_ratio.test.ts` | PASS (2026-05-30) | AlignSubtree-only 200k-iter free chain on bimodal direct-repeat fixture `marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json`. Compares visit ratios (top state vs each of top 20) to `exp(Δlogπ)` with **simultaneous approximate 95%** CIs using pilot selection and each held-out log-ratio's lugsail variance (see the 2026-09-08 corrections above). Visit-ratio comparison is **Z-invariant**: cancels the chain-incomplete-support normalization gotcha that surfaced during the 2026-05-30 bimodal-bias investigation. Guards commit 7a6db4d. Runtime ~40 min (jest VM overhead on 200k iter; could shell out to halve). |
| `_stat_column_crp_gibbs_invariance.test.ts` | PASS (2026-06-25) | **DP-3 TKF-DP** gold DB check: the `cluster.reassignColumns` Gibbs sweep (`\algoref{tkfdp-reassign}`, deterministic-accept Extension-E op) vs the EXACT enumerable cap-2 partition posterior on a fixed gap-free 5-column DNA MSA (26 partitions). GOLD (H≠0, α_z=1.4, 80k full sweeps): empirical-vs-exact maxDev = 0.0014 (≪ 0.015), 0 invalid partitions. Coupling-off (H≡0): likelihood exactly partition-invariant (dev = 0), sweep → renormalised CRP-cap2 prior, maxDev = 0.0027. Shell-out around `ts/experiments/stat-column-crp-gibbs-invariance.ts` (~28s tsx vs ~120s in-jest). Fast-suite mechanism + bookkeeping checks in `column-crp-reassign.test.ts`. |
| `_stat_cluster_moves.test.ts` | PASS (2026-06-25) | **DP-4 TKF-DP** Potts entry slide + CRP-concentration slice (`\secref{tkfdp-other-moves}`). (1) **α_z slice** (Gibbs, log-α_z slice on the closed-form Ewens×Gamma conditional): empirical α_z vs a 1-D exact grid, maxDev = 0.0010 (≪ 0.02). (2) **Potts slide** (per-entry symmetric-MH): INDEPENDENT-SAMPLER agreement — the `cluster.pottsSlide` operator chain and an independent all-3-entry reference RW (k=2, C=1, fixed 1-pair partition; both M-H on `exp(LL+N(0,σ²))`, different proposals) share a stationary: binned-marginal maxDev = 0.004, mean dev ≤ 0.009, std dev ≤ 0.006 (all ≪ 0.025/0.03). **NB the cap-2 Potts posterior is identifiable only up to an additive constant (a (1,1,1) ridge), so a brute-force 3-D Riemann grid is a resolution-unstable reference (per-entry mean −0.33@G=31 vs ~0@G=41 while both MCMC = −0.53) — independent-sampler agreement is used instead; the generative joint SBC is DP-4b.** Shell-out `ts/experiments/stat-cluster-moves.ts` (~150s). Fast mechanics in `column-crp-moves.test.ts`. |

### Forward simulator

| File | Status | What it checks |
|---|---|---|
| `_stat_simulator.test.ts` | PASS | `SampleRootLength` matches analytic `\rootlengthprob`. `ForwardSampleBranch` degenerates to identity at ℓ=0,r=0; descendant length matches path's M+I count. `SimulateHistory` produces structurally valid histories with finite log-likelihood under `makeTKFLogLikelihood`. Reproducibility under fixed seed. |

### Chain coverage / ergodicity

| File | Status | What it checks |
|---|---|---|
| `_stat_ergodicity.test.ts` | PASS | Tier 1.4: 4-leaf chains pinned at each of 3 unrooted topologies all visit the other two within N steps under `pruneGraft`-only, `pruneGraftAlign`-only, and mixed kernels. Coarse reachability, not stationarity. |

### Tier 2 — Simulation-based calibration

| File | Status | What it checks |
|---|---|---|
| `_stat_sbc.test.ts` | PASS | R=30 synthetic problems drawn from prior, 2k iter / chain. Ranks of truth-value in posterior pool to uniform under exact sampling (Talts et al. 2018); chi-squared on K=5 binned ranks with α=0.005. AlignSubtree only (topology + brlens fixed). |
| `_stat_calibration_recovery.test.ts` | PASS (2026-07-10) | **F3.3 calibration-density RECOVERY** (`\secref{nodecalibration}`; Heled-Drummond correction `\secref{calibratedtreeprior}`). Prior-only (betaPower=0) node-time-only Mode-2 chain, fixed-Ne coalescent × ROOT-age lognormal calibration (calibration has NO sampled hyperparameter ⇒ a node-age-recovery harness, not the param-SBC one). (1) CORRECTED (`--calibrate-correction`, divides out the coalescent's own root-age hypoexponential marginal) recovers the lognormal: mean 1.124 vs 1.133, var 0.360 vs 0.365, quartiles within 0.12. (2) NAIVE reproduces the double-counted PRODUCT density (mean 0.890 vs the numerically-integrated 0.895), pulled >0.1 off the lognormal mean — the correction does real work. 400k/200k iter, seeds 20260710/11. |
| `_stat_tkfdp_sbc.test.ts` | PASS (2026-06-25) | **DP-4b TKF-DP** gold joint SBC: the cap-2 fixed-alignment sampler (reassign + pottsSlide + alphaZSlice) recovers the joint (partition B, Potts H, concentration α_z) under its own prior. R=80, k=2/C=2/M=6, χ² on K=6 binned ranks vs χ²₅(0.995)=16.75 for α_z, H00, H01, P=#pairs.  Includes a **TKF-DP forward simulator** (draw priors → simulate singleton/pair CTMCs down the tree; self-check leaf marginal≈stationary).  **MODEL (decided w/ IHH):** the partition prior is the FULL projective CRP + Gamma; cap-2 is a SAMPLER approximation, so the chain's stationary is the full model CONDITIONED on {B cap-2} — and the truth-draw conditions by JOINT rejection on the full CRP (renormalising cap-2 *into* the model would be non-projective, losing de Finetti + size-K generality).  This run **caught a real issue** the self-consistent DP-4a α_z grid missed (the α_z truth-draw must hit the chain's actual cap-2-tilted marginal).  Shell-out `ts/experiments/stat-tkfdp-sbc.ts` (~15 min); fast mechanics in `column-crp-moves.test.ts`. |

| `_stat_db_tkfdp_column_changing.test.ts` | PASS (2026-06-27, born-only) | **DP-6 TKF-DP** column-changing repair (`\secref{tkfdp-column-changing}`, born-only amendment) DETAILED BALANCE on the JOINT (alignment ⊕ cap-2 partition) posterior, via the EXACT-ORACLE across-chain gate (tau-FREE).  Spawns K=8 independent chains of `stat-tkfdp-column-changing-exact.ts` (each emits per-visited-state visit count + EXACT unnormalised logπ from the runner's own target), then `analyze-tkfdp-exact.ts` compares each chain's empirical freq to the exact normalised π̂ and sizes MC error from the across-chain spread (no Geyer τ anywhere).  Asserts: `maxLogPiDisagree`<1e-9 (determinism — catches a born-only created/persisting mis-key), aggregate `TV`<0.025 (n=0 floor 0.0138; born-only n=0 0.011/n=1 0.011 at 8×240k), `maxAbsZReliable`<5 (no gross per-state bias; broken n>0 double-count was TV 0.044), support>200 + ≥8 reliable (mostly coupled PAIR) states for non-vacuity.  **Replaced** the prior within-chain visit-ratio driver (`stat-tkfdp-column-changing-db.ts`), whose per-state τ is under-estimated 1.4–7× and manufactured a borderline single-seed false-positive once born-only's 3.4×-higher acceptance changed the mixing (the tau-free oracle confirms DB holds).  `STAT_ANNEAL_RUNGS` env switches DP-6a (n=0) ↔ DP-6b (n>0).  Shell-out (parallel chains + analyzer), ~5 min. |

| `_stat_db_tkfdp_topology.test.ts` | PASS (2026-06-27) | **DP-6 #230 TKF-DP** TOPOLOGY co-sampling (the third leg: alignment + partition + TREE) DETAILED BALANCE via per-pair FLUX (reversibility) — `tkfdpTopology` (`mcmc-runner.ts tryTkfdpTopology`: symmetric NNI + decoupled realign through the born-only column-changing repair).  Flux not exact-oracle: the move resamples branch lengths continuously (routes through PruneGraftAlign) ⇒ no discrete revisitable state (decided w/ IHH).  Driver `stat-tkfdp-topology-flux-db.ts` runs a 5-leaf TKF-DP chain (tkfdpTopology + reassign + alignBranch, Potts-ON), bins by a deterministic CANONICAL joint key (topology bipartitions ⊕ canonical column set ⊕ partition; branch lengths excluded — DB preserved under any lumping), checks `N(i→j)≈N(j→i)` over well-sampled (≥100-transition) pairs.  STAT_SHORT=1 (2-char leaves) so the FINE key EQUILIBRATES (on 4-char the slow full-alignment d.o.f. shows transient non-stationarity even though the move is DB-correct — the coarse-key lumping is balanced there).  GOLD: maxDev **0.059**, every reliable pair **\|z\|<1** (well-sampled pairs ~6900 transitions at dev 0.003–0.008), topoAccept ~12%, 249 states.  Asserts maxZ<4, maxDev<0.25, reliablePairs≥4.  Shell-out ~3 min. |

### Mixed-move DB diagnostics (interaction)

| File | Status | What it checks |
|---|---|---|
| `_stat_db_mixed_moves.test.ts` | PASS (post-2026-05-24 fixes) | Production mix (alignSubtree:1.0, PGA:0.5, PG:0.5, treeScale:0.5, branchSlide:0.5), 100k iter.  Pre-fix: max \|log DB-ratio\| = 1.638.  Post-fix (commits e1291e2, b8bd4fa, 5277d10): max \|log\| = 0.636 on a single 52-event pair (MC noise); 16 of 17 pairs <0.2.  Test threshold should be updated to reflect this; until then re-evaluation needed. |
| `_stat_db_mixed_labeled.test.ts` | DIAG | Same as above but with per-iter `(moveType, accepted)` recording. Post-fix the per-move breakdown shows balanced flux across all five moves; previously the imbalance had concentrated in alignSubtree/PGA at state_A↔B and state_E↔F. |
| `_stat_db_isolation_no_brlen.test.ts` | DIAG | Discrete-state moves only (treeScale + branchSlide DISABLED, alignSubtree + PGA + PG with logScaleBound=0): tests whether the continuous-aux moves are the source of mixed-move DB imbalance. |
| `_stat_db_multichain.test.ts` | DIAG | 4 chains × 50k iter from same h_0, different seeds. Per-state π_emp CV < 7%, per-pair DB-ratio CV 0.03–0.24. Consistent across chains is concerning (= either deep metastability from shared h_0 or kernel bug). |
| `_stat_db_mixed_labeled_long.test.ts` | DIAG | 1M-iter version of `_stat_db_mixed_labeled` with checkpoints every 100k iter. Discriminates slow-mixing (DB ratios tighten with N) from kernel bug (stay stuck). **IN FLIGHT.** |
| `_stat_db_mixed_labeled_brlen.test.ts` | DIAG | Same chain as `_stat_db_mixed_labeled` but reports DB at TWO projections side-by-side: `(topo, align)` (matches the original) and `(topo, align, blbin)` (adds binned branch lengths). If the apparent violation is slow-mixing on the unobserved branch-length coordinate, the joint projection should be balanced even when the marginal projection looks unbalanced. |

## Mixed-move DB violation resolution (2026-05-24)

Pre-fix, `_stat_db_mixed_moves.test.ts` failed the DB diagnostic at
max \|log\| = 1.638, but every per-move-type DB test
(`_stat_db_3leaf_Kinf`, `_stat_db_prunegraftalign`,
`_stat_db_prunegraft`, `_stat_chain_vs_oracle_3leaf`) passed.  The
per-move tests have their OWN inline (i, j, x, l, n) sampling that
mirrors the runner — they invoke `PruneGraftAlign` / `PruneGraft`
directly, not via `runMCMC`, so they verify the LaTeX H-R formula
under one specific sampling scheme but did not verify that
`runMCMC`'s scheme satisfies DB at the mixed-chain level.

Hypothesis #3 from the original investigation — "Real kernel bug in
one of the mixed-move kernels that doesn't manifest when run alone" —
turned out to be the cause.  **Two distinct bugs, plus an architectural
issue:**

1. **`ComputeTKFProbs` returned `gamma = NaN` at branch lengths
   ~1e-15** (commit e1291e2).  `mu * t` below `ulp(1.0)` made
   `exp(-mu*t)` round to 1.0 exactly, so `1 - alpha = 0` and
   `gamma = 1 − 0/0 = NaN`.  The NaN propagated into the triad HMM
   transition matrix, and `TriadRestoreNullState`'s Geometric(1−q)
   sampler became a non-terminating loop with `q = NaN`.

2. **`SampleMidpoint` fed a `SmideStateIndex` path to the post-6-
   state-migration `CondPairHMM`** (commit b8bd4fa).  The state-index
   reinterpretation caused alignments with out-of-range y-positions
   (SmideStateD=3 read as CondPairStateI=3; SmideStateE=4 read as
   CondPairStateD=4), which in turn produced negative-`d`/`s` blocks
   in `sumGapBlockProbs` and a TypeError in `TriadGapBlockMatrix`.

3. **`runMCMC` silently swallowed move-kernel exceptions** (commit
   5277d10).  Both bugs above caused thrown errors inside PG/PGA
   kernels; the `try/catch` in the runner counted them in
   `errorCounts` and rejected the move as if it had been a legitimate
   M-H rejection.  Asymmetric flux from this silent rejection is what
   produced the 1.638-nat DB violation.  Default RNG was also flipped
   from LCG to Mersenne-Twister in this commit.

**Post-fix empirical result** (`profile-mixed-chain.ts`, 100k iter,
seed 20260523):
- `(topo, align)`: max \|log\| = 0.636 (on a 52-event pair = MC noise);
  16 of 17 reliable pairs <0.2, mean 0.102.
- `(topo, align, blbin)`: max \|log\| = 0.693 (45-event pair = MC noise);
  mean 0.181 over 19 pairs.
- Distinct states explored: 67 (vs ~8 pre-fix), confirming that the
  silent rejections had been blocking most of the state space.

## What "DB diagnostic" means

For a Markov chain at stationary π satisfying detailed balance:

```
π(a) · P(a → b) = π(b) · P(b → a)
```

Empirically, over N iterations:

```
N(a → b accepted)  ≈  N(b → a accepted)
```

(because both sides are ≈ N · π(a) · P(a→b) by stationarity).

So the DB-diagnostic tests record `N(i→j accepted)` for top
state-pairs and check the ratio is close to 1. This is
**model-independent**: it doesn't require an oracle, just enough
chain iterations to get tight Monte Carlo error on the counts.

The advantage: a DB violation at the empirical level signals a
kernel bug regardless of mixing speed, target distribution, or
fixture choice. The disadvantage: it only fails on bugs that
break detailed balance (which is most kernel bugs but not all —
e.g., a wrong target distribution that the kernel correctly
samples from would pass DB but fail chain-vs-oracle).

## State fingerprinting for DB

All DB tests use a discrete-state fingerprint:

```
stateKey = topologyKey(history) :: alignmentKey(history)
```

where `topologyKey` is the sorted bipartition set (unrooted tree
shape) and `alignmentKey` is the multi-leaf partial-order MSA cell
key (set of all 2+-leaf match-column tuples with leaf positions).
This marginalises away the continuous auxiliary variables (branch
lengths) and the internal-node sequence states, leaving only the
target's marginal posterior on (topology × alignment).

## Planned schedule

### Next 1–2 days (in flight)

- **`_stat_db_mixed_labeled_long`** (1M iter, ETA ~14:07 PDT
  2026-05-23). When done: report per-checkpoint DB ratio trajectory.
  If ratios tighten toward 1 with N, mixed-move failure was mixing;
  if they stay stuck near current values, it's structural.

### Conditional on long-iter result

If long-iter **tightens** → close the investigation, document mixing
limits in `SESSION-HANDOFF.md`, mark `_stat_db_mixed_moves` as
expected-to-pass-at-N=10M (and adjust the test or add a wider-tolerance
variant). Move to test schedule "Future".

If long-iter **stays stuck** → escalate:
- **`_stat_db_pga_plus_pg`**: pairwise isolation. Run mixed
  (PGA + PG only, no treeScale/branchSlide/alignSubtree). If clean,
  the interaction is between alignSubtree and one of PGA/PG; if
  broken, the interaction is between PGA and PG.
- **`_stat_db_alignsubtree_plus_pga`**: alignSubtree + PGA only.
  Similar logic.
- **`_stat_db_alignsubtree_plus_treescale`**: alignSubtree +
  TreeScaling only. Tests interaction between continuous aux and
  alignment-rewind.
- **`_stat_db_alignsubtree_plus_branchslide`**: alignSubtree +
  BranchSliding only. Same.

Combinatorial coverage (rounds of 2-move tests) will localise to a
single offending pair.

### Future (separate tracks)

#### Convergence / mixing diagnostics
- **`_stat_rhat_per_state`**: Gelman–Rubin R-hat per top state across
  4 chains. Numerical R-hat > 1.1 on any state = unconverged.
- **`_stat_ess_per_state`**: per-state effective sample size from the
  binary `inState` indicator series. Combined with autocorrelation
  decay timescale, gives per-state mixing time estimates.

#### Stress / robustness
- **`_stat_db_4leaf`**: 4-leaf fixture(s) for per-move DB. Are the
  3-leaf passes a small-state-space artifact?
- **`_stat_db_long_sequences`**: same 3-leaf topology but length ~50.
  Tests numerics under longer triad gap blocks and larger alignment
  spaces.
- **`_stat_db_no_indels`**: indel rate ≈ 0; reduces problem to
  alignment-fixed sequence sampling, isolates substitution-only DP.

#### Targeted correctness pins
- **`_stat_treescale_db_alone`**: TreeScaling alone on a fixture with
  branch-length-only posterior structure.
- **`_stat_branchslide_db_alone`**: BranchSliding alone, same.
- **`_stat_simulator_prior_match`**: forward simulator draws match
  prior marginals at moderate N.

#### Tier 2 (effectiveness) experiments
- **Synthetic recovery grid**: tracked under task #15.
- **BAliBASE / posterior-predictive**: documented in
  `doc/plans/experimental-plan.md`.

## When to run

- Locally: before merging anything that touches `AlignSubtree`,
  `AlignNodes`, `SampleMidpoint`, `SamplePaths`, `logSplitAndAlignProb`,
  `logSampledMidpointPathProb`, `MakePairGuide`, `MakeEnvelope`, or
  the H-R machinery in `mcmc.ts` / `mcmc-runner.ts`.
- CI: nightly or on PRs tagged `mcmc-touched`.

## Adding a new statistical test

1. Name it `_stat_<topic>.test.ts` (the underscore + `_stat_` prefix
   keeps it out of the default `npm test`).
2. Document the seed, iter count, fixture, and expected runtime at
   the top of the file.
3. Prefer DB-style assertions (model-independent) over chain-vs-oracle
   assertions (which require an oracle and are sensitive to mixing).
4. If you need a chain-vs-oracle assertion, document the finite-N
   limitations and use bounds wide enough to accommodate Monte Carlo
   noise + slow mixing.
5. Add the test to the appropriate section of this document.

## Shell-out pattern for compute-heavy stat tests

For tests with hot loops that run millions of cross-module calls
(MCMC chains, DPs, Forward + traceback), jest's per-iter overhead is
~4× the native tsx runtime even with the SWC transformer.  The cause
is jest's per-test vm.Context module isolation (not the TypeScript
transformer; verified by ts-jest → swc-jest swap closing only ~15%
of the gap; commits 49e24cb / 28b6eee).

**Pattern:**
- Put the chain + analysis in a standalone tsx driver under
  `ts/experiments/stat-<topic>.ts`.  Emit human-readable progress to
  stderr; emit one final machine-readable line on stdout, prefixed
  with a sentinel like `---STAT-RESULT--- {...json...}`.
- The jest test file (`_stat_<topic>.test.ts`) becomes a thin
  wrapper that `execFileSync('npx', ['tsx', SCRIPT], ...)`, parses
  the JSON, and runs `expect()` on it.
- Reference example: `_stat_alignsubtree_mh_vs_exact.test.ts` /
  `ts/experiments/stat-alignsubtree-mh-vs-exact.ts`.

When NOT to use the shell-out pattern: small statistical tests
(<10k iter, <1 min) — the jest startup overhead becomes a larger
fraction than the per-iter overhead saves.
