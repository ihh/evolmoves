# Competitive-platform roadmap: from research kernel to production sampler

Status: draft, 2026-06-03.

Companion documents (read first):
- `doc/plans/experimental-plan.md` — Tier 1–3 correctness/effectiveness
  outline (oracle harness, SBC, synthetic recovery, BAliBASE).
- `doc/plans/jax-port.md` — strongly typed JAX/GPU port of the DP kernels.
- `doc/plans/rust-port.md` — Rust crate workspace for CPU/WASM.
- `doc/plans/replica-ladder-and-kernel-mix-survey.md` — current
  tempering + kernel-mix survey across DNA/protein fixtures.
- `doc/tex/main.tex` — algorithmic specification (do not edit without
  explicit prior approval; see `CLAUDE.md`).

This plan complements those documents. It does NOT restate per-kernel
verification, port-level vectorisation, or the tempering survey; it
asks the orthogonal question, *what does EvolMoves need to be a tool
phylogeneticists choose over BEAST / BAli-Phy / RevBayes / MrBayes /
PhyloBayes*, and lays out a multi-year delivery in phases.

The user is a one-person team (with periodic help from this agent and
sporadic contributors). Effort tiers below are accordingly honest:
S ≈ 0.5–1 PM, M ≈ 1–3 PM, L ≈ 3–6 PM, XL ≈ 6–12+ PM. The plan is
written assuming sub-50% sustained engineering allocation; on those
terms it is a 3–5 year roadmap.

---

## 0. Where we start

What EvolMoves already does well (per `CLAUDE.md` "Implementation
Status"):
- Joint sampling of tree topology, branch lengths, ancestral
  sequences, and MSA under TKF92, with the proposal kernels
  verified against Machine Boss to ≥ 7 decimals on small fixtures.
- A LaTeX-first specification (`doc/tex/main.tex`) line-for-line
  cross-referenced to the TS code.
- Replica-exchange + separable-tempering (`ts/replica-mcmc.ts`)
  with hard length-cap.
- Diagnostics: ESS, R̂, ASDSF, RNG-replay.
- Forward simulator (`ts/simulator.ts`) and recovery-experiment
  harness (`ts/experiments/benchmarks/recovery.ts`).

What EvolMoves does NOT do, broadly:
- Mostly one substitution model (LG/JTT/user-supplied). No GTR
  for DNA, no codon model, no +Γ / +I, no site-heterogeneous
  mixtures, no partitions.
- No coalescent / birth-death tree priors; no relaxed clock;
  no calibration / tip-dating.
- No marginal-likelihood estimation; no MCC tree, no consensus
  alignment with per-column reliability, no HPD export.
- No plugin API; no NEXUS input; no BEAST XML import; no
  BEAST/BAli-Phy/MrBayes-compatible traces.
- TypeScript only (JAX and Rust ports planned per their plans).
- No GUI.

The road to "drop-in alternative" is long; the plan makes that
explicit.

---

## 0bis. Progress as of 2026-06-11

The §0 "Where we start" snapshot above is dated; the table below is the
audited current state per a code+memory pass on 2026-06-11.  Status
codes: ✓ done, ~ partial, ✗ not started.

**Headline shipments since the 2026-06-10 audit:**
- F5.5 extensions A–G (seven plugin-framework hooks): all landed (commits
  `ca74f2a` + `122f947`).  See `doc/plugin-author-guide.md`.
- F3.2 Phase 1 migration: branch lengths via canonical `'tree.branchLengths'`
  slot + factory + extraPatch flow (commits `611ebfd` → `125df75`).  All
  operators migrated; attachment-point logic factored out; bit-identicality
  regression test pins post-migration trajectory.  See
  `doc/migration-playbook.md`.
- F1.6 foundational: per-leaf annotation registry + validator + sidecar
  TSV loader (commit `9058462`).
- F2.5b: LaTeX Appendix B (`\secref{tkfdp}`) is the definitive TKF-DP spec;
  marginalised over per-column class assignments.
- F3.6 roadmap: phylogeography (Lemey discrete CTMC + MASCO structured
  coalescent with skyline-N_e).
- F6.1 GUI: decision resolved — EvolPlans (web-based manifest dashboard).

Test count: 725 → 740 (15 new F1.6 tests).

| Phase | Sub-item | Status | Evidence |
|---|---|---|---|
| F1.1 | NEXUS reader | ✓ | `ts/io/nexus.ts` (TAXA, DATA/CHARACTERS, TREES+TRANSLATE+metadata, CHARSET); `io-nexus.test.ts`. |
| F1.1 | BEAST XML import (partial) | ✓ | `ts/io/beast-xml.ts` covers the BEAST-tutorial taxa/alignment/subst/site/clock shape; `io-beast-xml.test.ts`. |
| F1.1 | Newick + BEAST `[&…]` metadata | ✓ | `ts/io/newick-meta.ts`; `io-newick-meta.test.ts`. |
| F1.1 | FASTA | ✓ | CLI `parseFasta` in `ts/cli/evolmoves.ts`. |
| F1.2 | Tracer `.log` writer | ✓ | `renderBeastLog` in `ts/io/writers.ts`. |
| F1.2 | TreeAnnotator `.trees` | ✓ | `renderTreeAnnotatorNexus`. |
| F1.2 | BAli-Phy MAP alignment + reliability side-car | ✓ | `renderBaliPhyMAP`. |
| F1.2 | MrBayes `.t` / `.p` | ✓ | `renderMrBayesT`, `renderMrBayesP`. |
| F1.3 | Silent-failure elimination | ✓ | Forward-density underflow guard (`4ed688f`); `displaceHistory` async no-op fix (`38b9259`); recovery + SBC stale-key fixes (`afcdc26`, `20c79ef`, `db3de6d`); strict-moves + `errorCounts`. |
| F1.3 | `manifest.json` writer + `evolmoves rerun <manifest>` | ✓ | `ts/cli/evolmoves.ts` — `--manifest <file>` option on `mcmc` writes a `RunManifest` (manifestVersion, evolmovesVersion, gitSha, timestamp, options, resolved input/output absolute paths); new `rerun` subcommand dispatches verbatim and produces bit-identical Stockholm + trace TSV.  5 new fast tests under `cli.test.ts`. |
| F1.3 | Seed-swept replicates as first-class CLI mode | ✗ | Done in experiments harnesses; not surfaced as CLI flag. |
| F1.4 | ESS, R̂, autocorrelation, ASDSF, alignment-trace ESS | ✓ | `diagnostics.ts` (`effectiveSampleSize`, `rHat`, `autocorrelation`, `averageStdDevSplitFrequencies`, `alignmentTraceESS`). |
| F1.4 | Multivariate R̂ (Vats-Knudson 2021) | ✓ | `vatsKnudsonRHat`, `lugsailBatchMeansVariance`, `lugsailESS` in `diagnostics.ts`. |
| F1.4 | Auto burn-in (Geweke) | ✓ | `geweke`, `autoBurnIn`, `convergenceReport` in `diagnostics.ts`. |
| F1.4 | Topology-trace ESS | ✓ | `topologyTraceESS`, `distanceTraceESS`. |
| F1.5 | TKF92 oracle harness + 4-leaf SBC | ✓ | bl-saturation closure 2026-06-04; mixing resolved — alignment via the odds-emission fix (`findings/alignment-mixing-conclusion.md`), topology via NNI (`findings/m3-topology-mixing.md`). |
| F1.5 | GTR oracle case | ✗ | No `*gtr*` fixture; depends on F2.1. |
| F2.1 | GTR for DNA (Dirichlet exchange + freq ops) | ✗ | `DenseRateMatrix` supports non-uniform π; no GTR parameter-sampling moves. |
| F2.2 | Protein matrices (LG, JTT, WAG, Dayhoff, mtREV24, HIVb, HIVw) | ✓ | `ts/io/protein-matrices.ts` + `applyEmpiricalFrequencies` for `+F` variants. |
| F2.3 | Codon models (M0/M1a/M2a/branch-site) | ✗ | — |
| F2.4 | +Γ rate categories, +I | ✗ | Per-rate-category Felsenstein columns benefit ~K× from F5.10's column cache. |
| F2.5 | CAT (PhyloBayes-style) | ✗ | Per-(class, column) Felsenstein needs F5.10's column cache to make DP reassignment moves O(1) per column. |
| F2.5b | Dirichlet-process column clustering (incl. coevolution) | ✗ | New item — user has prior work in `~/tkfdp` to port.  Architecturally a `LogTargetTerm` over per-column class assignments + per-class params; the proposal kernels (split, merge, swap) all require F5.10's per-(class, column) likelihood cache to be tractable.  Captures observed coevolution between columns via shared class assignments. |
| F2.6 | Partitioned models | ✗ | — |
| F2.7 | ModelFinder-style sweep | ✗ | — |
| F3 | Time-trees, relaxed clock, FBD/Yule/birth-death, calibration, tip-dating | ✗ | No `treepriors/`, `clock/`, `calibration.ts`, `timetree.ts`. |
| F3.6 | Phylogeography (Lemey discrete CTMC + MASCO structured coalescent) | ✗ | New item — added 2026-06-11.  (a) trait CTMC fits F5.5 framework + extensions A–G without new hooks; (b) MASCO requires F3.2 time-trees / Extension H.  Both need `History.leafAnnotations?` (per-leaf static input data, ~30 LOC).  Tree-prior factor override via Extension C with new factor name `'tree-prior'` to enforce single-ownership against Yule/BD/FBD.  MASCO sampled state: tree + per-deme $N_e^{(k)}$ (constant) or $N_e^{(k)}(t)$ (skyline, $K \times T$ scalars in a flat `RealArray` slot) + $K \times K$ migration matrix $M$.  Lineage deme states marginalised in the ODE (point of the approximation).  Ancestral states for diagnostics emitted by post-hoc stochastic mapping in `ts/postproc/`. |
| F4.1 | MCC tree (TreeAnnotator-equivalent) | ✓ | `ts/postproc/mcc.ts` (`maximumCladeCredibility`, `mccToNewick` with BEAST `[&prob=…]`); `postproc-mcc.test.ts`. |
| F4.2 | Consensus MSA with per-column reliability | ✓ | `ts/consensus.ts` is a DAG-MEA decoder (Herman, Novák, Lyngsø, Szabó, Miklós & Hein 2015, *BMC Bioinformatics* 16:108, DOI 10.1186/s12859-015-0516-1) generalising the pairwise MEA decoder of Holmes & Durbin (1998, *J Comput Biol* 5(3): 493–504, DOI 10.1089/cmb.1998.5.493). Plus `ts/fsa/*` = full FSA-style pipeline (BioNJ + Fitch + pair-FB + AMAP + derivatives). |
| F4.3 | Posterior-predictive checks | ✓ | `ts/postproc/posterior-predictive.ts` — 7 default summary stats, two-sided Bayesian p-values, TSV + static HTML; `postproc-posterior-predictive.test.ts`. |
| F4.4 | Stepping-stone marginal-likelihood (Xie 2011) | ✓ | `ts/posterior/stepping-stone.ts` — `betaLadder`, `steppingStoneEstimator`, `steppingStoneBootstrapSE`, `runSteppingStone`.  Runner gained `MCMCConfig.betaPower` so each rung targets the power posterior `π_β(θ) ∝ p(D|θ)^β · p(θ)`.  16 fast tests under `posterior-stepping-stone.test.ts` (analytical constant-logL case; ladder properties; bootstrap SE; betaPower=0/0.5/1 branch behaviour; end-to-end smoke).  Generalised stepping-stone (Fan 2011) and a CLI subcommand are the residual follow-ups. |
| F4.5 | Cross-tool benchmark suite (Snakemake) | ✗ | — |
| F4.6 | Checkpoint/resume (runner infra) | ✓ | `runOrResumeMCMC` + periodic checkpoint / death-snapshot in `mcmc-runner.ts`. |
| F4.6 | CLI surface for checkpoint/resume | ~ | Infra exists; CLI flag wiring not yet verified end-to-end. |
| F5.1 | WGSL SMIDE Forward (strip / xodds / logmatch / reverse) | ✓ | `webgpu/kernels/wgsl/smide_*.wgsl`; production default for SMIDE per `project_rust_port_initial_2026_06_04.md`. |
| F5.1 | WGSL Felsenstein + gap-block + prefix-scan | ✗ | Deferred to issue #160. |
| F5.2 | Rust→WASM SMIDE + Felsenstein column + PSWM | ✓ | Production WASM defaults; same memory pointer. |
| F5.2 | Rust→WASM remaining kernels (triad gap, triad forward) | ~ | Triad-gap retired entirely in PG Pass-2 (`fbd0f9e`/`56464b5`); only SMIDE + Felsenstein survive. |
| F5.3 | JAX port | ✗ | Deferred per project-local tier hierarchy (`project_tier_hierarchy_override.md`). |
| F5.4 | BEAGLE opt-in backend | ✗ | Decision point §10.2 unresolved. |
| F5.5 | Plugin-system architecture (`LogTargetTerm`, `ChainState`, `applyHistoryProposedHooks`) | ✓ | `ts/priors.ts` — typed interface, hook helper, codec registry sketch; first concrete term `exponentialBranchLengthPrior`. |
| F5.5 Stage 1 | Wire `onHistoryProposed` into the runner | ✓ | `ts/mcmc-runner.ts::tryPruneGraftMove` calls `applyHistoryProposedHooks` after PG/PGA kernels return, folds returned `logHR` into M-H acceptance.  2 tests under `priors-onHistoryProposed-wire.test.ts`. |
| F5.5 Stage 2 | `ChainState.extra` tracking through runner + snapshot/resume | ✓ | `currentExtra: Map<string, StateSlot>` tracked in `runMCMC`; initialised from `term.sampleInitial`, patched by accepted PG/PGA's `proposedExtra`, persisted to `MCMCSnapshot.extra` via `serializeExtra`/`deserializeExtra`, restored on `resumeMCMC` via `MCMCConfig.resumeExtra`.  4 tests under `priors-extra-state.test.ts` (sampleInitial population, accept-time patch survival, snapshot/resume round-trip, back-compat for legacy snapshots without `extra` field, no-op for terms without `onHistoryProposed`).  Unblocks F3.4 relaxed clock. |
| F5.5 Phase 3a | Canonical slot registry — sampled-state slots fold into TKF92Params | ✓ | **Refactored 2026-06-10** from the original `LogTargetTerm.paramsOverlay` method to a model-specific canonical slot registry.  `ts/tkf.ts` exports `TKF92_SLOT_SPECS` (currently `'indel.multiplier'`, `'gtr.exchangeabilities'`, `'gtr.frequencies'`) + `tkf92ParamsFromState(extra, baseParams) → TKF92Params` reader (returns baseParams by identity when no canonical slot is set — zero overhead).  `ts/priors.ts` exports `validateCanonicalSlotOwnership(terms, registry)` invoked at chain start to catch kind mismatches and multi-term ownership conflicts.  Runner drops the `currentParams` cache + accept-time rebuild logic entirely; `evalLL` re-derives via `tkf92ParamsFromState` on every call.  Improvements over the old paramsOverlay: (a) order-dependence eliminated, (b) ownership conflicts caught at chain start, (c) slot kinds validated, (d) discoverable for external plugin authors, (e) self-documenting via the `doc` field.  17 tests under `priors-sampled-params.test.ts`. |
| F5.5 Stage 2B | Scheduling term-provided operators alongside built-in move types | ✓ | `Operator.weight?: Real` added; runner flattens `terms.flatMap(t => t.operators)` at startup, sums weights into `totalWeight`, dispatches via a discriminated `MoveSelection`.  When a term-op is selected: call `op.propose(chainState, rng)`, assemble newParams via Phase 3a, evaluate new logL + logPrior, M-H accept on `logHR + targetDelta`.  New `MoveType` variant `'termOperator'` (lumped) + `MCMCResult.termOpAcceptanceCounts: Map<termName.opName, ...>` (per-op breakdown).  4 tests under `priors-term-operators.test.ts`.  This is the LAST F5.5 piece — F2.1 GTR is now a single-file addition (Dirichlet operators on exchangeabilities + frequencies, paramsOverlay assembling Q). |
| F5.5 ext A | Named tempering-axes registry | ✓ | Landed 2026-06-11 (`ca74f2a`).  `TKF92Params.temperatures: Map<string, Real>` + `getTempAxis(p, axisName)`.  Built-in `'sub'` / `'indel'`; plugins register `'coup'`, `'clock'`, etc.  Backward compat via fallback. |
| F5.5 ext B | Decomposed logProb | ✓ | Landed 2026-06-11 (`ca74f2a`).  Optional `LogTargetTerm.logProbDecomposed?(state) → Map<axisName, Real>`.  Per-axis tempering via `sumTermLogProbsTempered`. |
| F5.5 ext C | Likelihood-factor override registry | ✓ | Landed 2026-06-11 (`ca74f2a`).  `LogTargetTerm.likelihoodFactorOverrides`, `'substitution-felsenstein'` first; `makeTKFLogLikelihood(params, factorOverrides?)`; `validateLikelihoodOverrideOwnership`. |
| F5.5 ext D | StringMap + RealMap slot codecs | ✓ | StringMap `ca74f2a` (2026-06-11); RealMap `bf3eb1a` (2026-06-11).  RealMap powers F3.2 `'tree.branchLengths'` canonical slot. |
| F5.5 ext E | Gibbs operator variant | ✓ | Landed 2026-06-11 (`ca74f2a`).  `Operator.kind?: 'gibbs'` accepts deterministically; NaN logAccept still throws. |
| F5.5 ext F | Operator adaptation hook | ✓ | Landed 2026-06-11 (`122f947`).  `Operator.adapt?({acceptanceRate, iter, isBurnIn})` called every 100 iters during burn-in.  Unblocks F5.6 (auto-adaptation for every existing slide op via the hook). |
| F5.5 ext G | Topology-validity hook | ✓ | Landed 2026-06-11 (`122f947`).  `LogTargetTerm.isValidHistory?(history)`; runner force-rejects accepted moves on violation.  Unblocks F3.3 calibration + F3.5 tip-dating constraint shortcuts. |
| F5.5 | BEAST XML → plugin importer | ✗ | — |
| F5.5 | Worked third-party plugin example (Ka/Ks) | ✗ | — |
| F5.5 | Plugin author guide (one-page A–G reference) | ✓ | `doc/plugin-author-guide.md` (2026-06-11). |
| F1.6 | Per-leaf annotation data plumbing (foundational subset) | ~ | Foundational landed 2026-06-11 (`9058462`): `History.leafAnnotations` field + `LEAF_ANNOTATION_SPECS` registry + `validateLeafAnnotations` + `loadLeafAnnotationsTSV` + `mergeLeafAnnotations`.  Deferred to plugin consumers: CLI flag wiring, Stockholm `#=GS` parser, Newick `[&kind=…]`, BEAST XML `<attr/>`/`<date/>`, manifest schema extension. |
| F1.7 | Verifiable whole-DP-operation receipts (via plugin) | ✗ | New item 2026-06-11.  Scoped to TWO atomic operation kinds: (a) unbanded 2D SMIDE Pair HMM Forward + stochastic traceback with PSWM emissions including matrix exp; (b) Triad HMM traceback with stochastic null-state restoration.  Both LaTeX-specified + deterministic given `(inputs, RNG)`.  Receipt = self-contained Machine Boss description + RNG state + full deterministic output + SHA-256 + optional ed25519 signature.  Receipts ARE resumable snapshots.  Sampled at ~1/1024 cadence via RNG-derived predicate.  Implementable as a **runner-observer plugin** (`@evolmoves/receipt-emitter`) via new F5.5 Extension H (`RunnerObserver` hook on the SMIDE + Triad kernels) — ~50 LOC core change for the dispatch surface, ~M-tier (3–5 PM) for the plugin itself.  Plugin is external to the engine; runner never imports Machine Boss; verification is a separate standalone tool.  Unlocks distributed verifiable MCMC (volunteer compute, contributor credit) as a future workstream.  Roadmap-only; not implemented. |
| F5.5 ext H | RunnerObserver hook (atomic-operation dispatch) | ✗ | New item 2026-06-11.  Required by F1.7 receipt-emitter plugin; potentially useful for future profiling, telemetry, debug-tracing plugins.  ~50 LOC core change: `RunnerObserver` interface (separate from `LogTargetTerm` — observers don't contribute to the target, they listen), per-atomic-operation dispatch in the SMIDE + Triad kernels, `MCMCConfig.runnerObservers?` registration.  Zero overhead when no observers registered. |
| F3.2 Phase 1 | Branch-length migration to canonical slot | ✓ | Landed 2026-06-11 (`611ebfd` → `125df75`, 4 commits).  Canonical `'tree.branchLengths'` slot via `branchLengthsFromState` factory; all operators (TS/BS/PG/PGA/NNI/NNIAlign/AS/AB/AN) write via `proposedExtra`; attachment-point logic factored.  Bit-identicality regression test (`branch-length-migration-bit-identical`) pins post-migration trajectory.  See `doc/migration-playbook.md` for the four-stage template (reusable for F2.6 seqLen migration). |
| F3.2 Phase 2 | Time-tree representation (Mode 2) | ✗ | Deferred to alongside F3.1 tree priors + F3.4 relaxed clock.  `branchLengthsFromState` factory extension point + state-aware `proposeAttachmentPoint` seam are both in place. |
| F6.1 | EvolPlans web dashboard (v1 → v2 → v3 tiered) | ✗ | Decision resolved 2026-06-11.  Three-tier roadmap: v1 BEAUti-faithful config-builder (~2000 LOC, M-tier); v2 in-browser launcher + live dashboard via WASM (+500 LOC, S-tier); v3 checkpoint-edit-resume (+1000 LOC, M-tier — marquee feature, no competing Bayesian phylo tool offers it).  Proposal: `doc/plans/evolplans-dashboard.md`.  Depends on F1.6 manifest schema extension + ≥3 plugin descriptors for v1; v2 needs F5.2 WASM engine (already shipped); v3 leverages F1.3 snapshot/resume + F5.5 extension F adaptation hook (both shipped). |
| F5.6 | Adaptive operator scaling (Atchadé-Roberts-Rosenthal) | ~ | Replica-swap targets 0.234 already adopted; per-operator step-size adaptation not generalised. |
| F5.7 | Auto-tune operator weights | ✓ | M3 PB-12 screen complete (F-std/F-hard/F-big); production config = alignBranchFull workhorse + NNI default-on, band irrelevant, treeScale small-tree-only (`findings/m3-alignbranchfull-screen.md`). |
| F5.8 | IUPAC ambiguity + missing data | ? | Not audited this pass. |
| F5.9 | Codon-aware frame-preserving indels | ✗ | Ties to F2.3. |
| F5.10 | Content-addressable column + tree cache | ✗ | User-specified 2026-06-10.  Two column hash families (coordinates + data, gaps by omission) + tree hash with canonical 1,2,3 node IDs.  Unblocks efficient F2.4/F2.5/F2.5b (per-rate / per-class column lookups); speeds up alignments with repeated columns (conserved sites, gap-flap boundaries); enables porting `~/tkfdp` DP-clustering work. |
| F6 | GUI / docs / validation campaigns | ✗ | — |

**Roll-up.**  Shipped: F1.1, F1.2, F1.4, F4.1, F4.2, F4.3, F4.6 runner-side, F5.1 SMIDE, F5.2 SMIDE + Felsenstein, F2.2 (protein); plus the F5.5 plugin architecture stubbed.  In progress: F5.7 (M3 screen).  Highest-leverage residual NEXT items, ranked by leverage-per-PM:

1. **Wire the F5.5 `onHistoryProposed` hook into the runner** — the architecture is paid for and the injection point is already marked in `mcmc.ts:1273`.  Unblocks F3.4 relaxed clock as the first non-trivial user; closes the F5.5 contract before any external plugin author touches it.
2. ~~**F4.4 stepping-stone marginal-likelihood estimator**~~ — SHIPPED 2026-06-10 in `ts/posterior/stepping-stone.ts` (estimator + bootstrap SE + β-power runner + driver + 16 tests).  Generalised stepping-stone (Fan 2011) and CLI surface are the residual sub-items.
3. ~~**F1.3 `manifest.json` + `evolmoves rerun`**~~ — SHIPPED 2026-06-10.  `--manifest <file>` on `mcmc` writes a `RunManifest`; new `rerun` subcommand dispatches verbatim with bit-identical Stockholm + trace TSV.  `--replicates N --seed-base S` flag is the remaining F1.3 residual.
4. ~~**F5.5 Stage 2 — `ChainState.extra` tracking through runner + snapshot/resume**~~ — SHIPPED 2026-06-10.  `currentExtra` threaded through runner, persisted in `MCMCSnapshot.extra` via the codec registry, restored on `resumeMCMC`.  4 fast tests.
5. ~~**F5.5 Phase 3a — canonical slot registry (refactor of paramsOverlay)**~~ — SHIPPED 2026-06-10, then refactored same-day.  Original `LogTargetTerm.paramsOverlay` method replaced with model-specific `TKF92_SLOT_SPECS` registry + `tkf92ParamsFromState` reader in `ts/tkf.ts`, plus `validateCanonicalSlotOwnership` at chain start (catches kind mismatches and multi-term ownership conflicts).  Runner drops `currentParams` cache entirely.  17 fast tests under `priors-sampled-params.test.ts`.  Unblocks F2.1 GTR (canonical slots already defined), F3.4 relaxed clock, codon ω.
6. ~~**F5.5 Stage 2B — scheduling term-provided operators alongside built-in move types**~~ — SHIPPED 2026-06-10.  `Operator.weight`, term-op flatten in runner, M-H dispatch with target delta, lumped + per-op acceptance counts.  4 fast tests under `priors-term-operators.test.ts`.  This was the LAST piece of F5.5 plumbing.
7. **F5.10 Content-addressable column + tree cache** — *user-prioritised 2026-06-10*.  Two column hash families (`Map<Node, SeqPos>` for coordinates, `Map<Node, Character>` for data, gaps by omission) + a tree hash, all canonicalised by relabelling nodes to `1, 2, 3, …` in a fixed traversal.  Memoises Felsenstein column likelihoods keyed by `(tree_hash, column_hash)`; bit-exact equivalence with the no-cache path (option-b float-exact branch lengths).  Unblocks efficient F2.4 +Γ (per-rate-category column scoring), F2.5 CAT, and F2.5b Dirichlet-process column clustering (the user's `~/tkfdp` prior work).  See §F5.10 for the full design.
8. **F2.5b Dirichlet-process column clustering (incl. coevolution)** — new item, depends on F5.10.  Port the user's `~/tkfdp` DP-clustering work into the EvolMoves plugin architecture; class assignments live in `ChainState.extra` as a `Map<ColumnId, ClassId>` slot, per-class params are paramsOverlay-folded into TKF92Params, and split/merge/swap operators propose reassignments using F5.10's per-(class, column) cache for tractable proposal scoring.
9. **F2.1 GTR for DNA (parameter-sampling moves)** — now a single-file addition.  Define `gtrSubstitutionPrior(K)` in `ts/substmodels/gtr.ts` with: `stateSchema: [exchangeabilities, frequencies]`, `sampleInitial` drawing Dirichlet, `logProb` summing Dirichlet log-densities, `paramsOverlay` assembling a `DenseRateMatrix` from the slots, `operators: [mvExchangeabilitySlide, mvFrequencyDelta]` (Dirichlet random-walk).  Unblocks F1.5 GTR oracle case and the entire DNA-side adoption story.

The Phases F2.3 (codon), F2.5 (CAT), F2.6 (partitions), F3 (time-trees + relaxed clock), F6 (GUI / docs / validation) remain at zero progress and dominate the residual PM count.

---

## 1. Phase overview

Five phases, sequential but with internal parallelism between the
language-port track (JAX, Rust/WASM) and the algorithmic-breadth
track (models, priors, moves):

| Phase | Theme | Tier | Months | Parallelisable with |
|---|---|---|---|---|
| **F1** | Foundational correctness + I/O parity | L | 6–10 | — |
| **F2** | Model breadth (subst, indel, sites, partitions) | XL | 10–18 | F3 |
| **F3** | Tree priors + relaxed clock + dating | L | 8–12 | F2 |
| **F4** | Posterior summaries + model comparison + adoption ecosystem | L | 6–10 | F5 (start) |
| **F5** | Performance + plugin system + ports (WebGPU + Rust/WASM; JAX optional) | XL | 12–24 | (some pieces overlap F4) |
| **F6** | Polish, GUI, real-world validation campaigns | M | 4–8 | — |

End-to-end honest estimate: **48–82 person-months of focused work**,
i.e. 3–5 calendar years at the user's expected allocation. The
prioritisation heuristic in §11 says what to drop if N years isn't
enough.

Each phase below is structured: **Goal · Scope · Effort · Dependencies
· Validation criteria**.

---

## 2. Phase F1 — Foundational correctness, I/O, and reproducibility

**Goal.** Ship a CLI that reads standard formats, writes traces other
tools can read, never silently fails, and whose statistical
correctness is verified against an external oracle on a richer fixture
set than what `experiments/oracle/` covers today.

### F1.1 Standard input formats (S)
- **NEXUS reader** (Mesquite-compatible subset): DATA, TREES,
  CHARSET, partition definitions, taxon translation tables.
- **FASTA reader** for unaligned input (with optional NJ initial
  alignment via existing TS code paths).
- **Newick** with metadata-comment extensions
  (`[&support=…,length=…,height_95_HPD={a,b}]`) for reading BEAST /
  TreeAnnotator output back in.
- **BEAST XML import** (read-only, partial): "round-trip the
  BEAST tutorial example" is the bar, not full coverage.

### F1.2 Standard output formats (S–M)
- **BEAST-compatible `.log` trace** (Tracer-compatible TSV).
- **TreeAnnotator-compatible `.trees`** (NEXUS TREES block with
  `[&prob=…]`).
- **BAli-Phy-compatible MAP alignment** (FASTA + per-column
  reliability side-car).
- **MrBayes-compatible `.t` / `.p`** for pipeline consumers.
- All opt-in by flag; native Stockholm stays default.

### F1.3 Error-handling and reproducibility hardening (S)
- Eliminate the remaining bare `try/catch` proposal swallowers.
- Single config-file convention (JSON or YAML) that fully
  determines a run; `evolmoves rerun config.yaml` produces
  byte-identical traces from the same seed and data.
- Seed-swept replicates as a first-class CLI mode
  (`--replicates 8 --seed-base 20260603`); outputs go to
  `runs/<run_id>/chain_<n>/` with a `manifest.json` recording
  config + git sha + tool version.

### F1.4 Convergence diagnostics (M)
- **Multivariate R̂** of Vats & Knudson 2021 (improved variance
  estimator; usable on a single chain). *Citation note: Vats &
  Knudson, "Revisiting the Gelman–Rubin Diagnostic", Statistical
  Science 36(4), 2021; verify quote before adding to `refs.bib`.*
- Per-parameter and joint R̂ + ESS in the trace header.
- **Auto burn-in detection** by Geweke-style sliding-window tests,
  with "drop first 10%" fallback. Opt-in via `--auto-burn-in`.
- Topology-trace ESS via symmetric-difference autocorrelation
  (already in `diagnostics.ts`; surface it).
- **Alignment-trace ESS** — not standard in BEAST land; a
  distinctive value-add because joint inference makes alignment
  ESS a first-class diagnostic.

### F1.5 Oracle harness extension (M)
- Extend `experiments/oracle/` to GTR for DNA and LG for protein,
  plus 4- and 5-leaf topologies (emit `RateMatrix` → Machine Boss
  JSON, then compose).
- Resolve the SBC blocker (`SampleSubtree` / `AlignSubtree`
  small-tree mixing failure noted in `experimental-plan.md`) and
  run Tier 1.6 SBC on the full TKF92 4-leaf case.

**Effort tier.** L (≈ 6–10 PM). I/O is mostly mechanical but BEAST
XML import has long tails; convergence diagnostics need careful
testing; SBC needs the kernel-mixing fix from the experimental plan.

**Dependencies.** None external; the
`experiments/oracle/` and `recovery.ts` harnesses already exist.

**Validation criteria.**
- Read in BEAST XML for the BEAST tutorial primates dataset; run
  EvolMoves; load output `.log` in Tracer; ESS / trace plots
  display correctly.
- SBC histogram (`R = 1000` replicates) flat for all scalar
  parameters at the 4-leaf cell.
- Round-trip: NEXUS-in → run → NEXUS-out → re-read produces an
  identical `History` value.
- `evolmoves rerun config.yaml` produces bit-identical traces from
  the same seed across two runs.

### F1.6 Per-leaf annotation data plumbing (S–M)

Cross-cutting input-data infrastructure required by F3.3 calibration
nodes, F3.5 tip-dating, F3.6 phylogeography (Lemey trait CTMC + MASCO
demes), and any future plugin that needs per-leaf static input data
not part of the sequence alignment.  Equivalent in role to BEAST's
BEAUti-emitted `<taxon><date/><attr/></taxon>` blocks in the XML
config: per-leaf static data carried into the chain at start, never
sampled, available to LogTargetTerms via a stable read interface.

**Architectural choice — manifest as the canonical artifact.**  The
existing F1.3 `manifest.json` + `evolmoves rerun <manifest>` work
already establishes the manifest as the per-run canonical artifact
(records resolved options, input paths, parameters, git SHA,
EvolMoves version).  We extend it with a `data.leafAnnotations`
field carrying every per-leaf annotation the chain consumes.  The
manifest is BEAST XML's role-equivalent — one file, all run state,
versionable, runnable verbatim via `evolmoves rerun manifest.json`.
The `rerun` round-trip must preserve every annotation byte-exact.

**History extension.**  One new optional field:

```typescript
interface History {
  // ... existing fields
  /** F1.6 — per-leaf static input data, keyed by annotation kind name
   *  (e.g. 'phylogeography.deme', 'sampling.date', 'trait.location').
   *  Plugins read; never written during the chain.  See
   *  LEAF_ANNOTATION_SPECS for registered kinds + per-kind value types. */
  leafAnnotations?: Map<string, Map<Node, unknown>>;
}
```

The inner map's value type is `unknown` because different annotation
kinds carry different value types (strings for demes / traits;
numbers for dates; structures for paired-site coordinates).  The
registry (below) declares the per-kind type and validates at chain
start.

**Annotation kind registry (`LEAF_ANNOTATION_SPECS`).**  Analogous
to `TKF92_SLOT_SPECS` and `TREE_STATE_SLOT_SPECS`: declares each
annotation kind name, its value type, optional validation rules,
and the plugin that consumes it.  At chain start a validator walks
loaded annotations against the registry, catching typos (`'phylo.deme'`
vs the registered `'phylogeography.deme'`), wrong value types, and
required-but-absent annotations (a MASCO chain without a deme for
every leaf fails fast).

```typescript
export const LEAF_ANNOTATION_SPECS = {
    'phylogeography.deme':  { valueType: 'string',  consumer: 'masco-prior + lemey-ctmc' },
    'sampling.date':        { valueType: 'number',  consumer: 'tip-dating + relaxed-clock-priors' },
    'trait.location':       { valueType: 'string',  consumer: 'lemey-ctmc' },
    'trait.host':           { valueType: 'string',  consumer: 'lemey-ctmc' },
    // ... future kinds register here
} as const satisfies Record<string, LeafAnnotationSpec>;
```

**Input paths — multiple sources, one internal representation.**
CLI users author by whichever path is most convenient; all paths
populate the same `History.leafAnnotations` map at chain start.
Plugins never see which source was used.

| Source | Format | Used for | Implementation note |
|---|---|---|---|
| Manifest `data.leafAnnotations` | JSON | Canonical / `rerun` reads | New manifest schema field; round-trip preserves byte-exact |
| Sidecar TSV via CLI flag | `taxon\tvalue` | Quick CLI use, one TSV per kind | `--annotation phylogeography.deme=demes.tsv` |
| Stockholm `#=GS` line | `#=GS taxon DE kind=value` | Embed in alignment file | Extend existing Stockholm reader |
| Newick `[&kind=…]` on leaves | tree metadata | Embed in tree file | `ts/io/newick-meta.ts` already exists |
| BEAST XML `<date/>` + `<attr/>` | XML element | Import BEAUti analyses | Extend `ts/io/beast-xml.ts` |
| Regex parse of taxon names | `--parse-dates '(\d{4})'` | The BEAUti Tip Dates pattern | Small CLI helper |

**Source precedence (conflict resolution).**  When multiple sources
populate the same `(kind, leaf)` cell, precedence is:

1. Manifest `data.leafAnnotations` (authoritative; `rerun` truth).
2. Explicit CLI flags (`--annotation kind=file.tsv`,
   `--parse-dates '…'`).
3. File-embedded annotations (Stockholm `#=GS`, Newick `[&…]`,
   BEAST XML `<attr/>`).

Any conflict is logged loudly at chain start (a warning line per
disagreement, listing kind / leaf / source-1-value / source-2-value).
The manifest written for `rerun` always contains the resolved value;
re-running from a manifest is deterministic.

**Effort.**  ~250 LOC total, mostly in `ts/io/` and `ts/history.ts`:

- `History.leafAnnotations` field + ts-level `Map<…>` machinery: ~30 LOC.
- `LEAF_ANNOTATION_SPECS` registry + chain-start validator: ~30 LOC.
- Manifest schema extension + `rerun` round-trip: ~50 LOC.
- Per-input-format readers (Stockholm `#=GS`, Newick `[&…]`,
  BEAST XML `<attr/>`/`<date/>`, sidecar TSV, regex parser): ~80 LOC
  spread across the existing readers.
- CLI flag wiring (`--annotation kind=file.tsv`,
  `--parse-dates`): ~30 LOC.
- Conflict-resolution + log lines: ~30 LOC.

**Foundational subset (can land independently of plugin work).**
The first ~90 LOC — History field + registry + validator + sidecar
TSV loader + CLI flag — is foundational and unblocks all downstream
F3.x plugin work without requiring any specific plugin's
existence.  Empty annotation kinds register fine; plugins extend
the registry when they land.

**Dependencies.**  None.  Foundational subset can land any time;
input-format extensions can land alongside each downstream
plugin's first use.

**Validation criteria.**
- Round-trip: manifest with `data.leafAnnotations` round-trips
  byte-exact through `rerun`.
- Stockholm `#=GS` + sidecar TSV + manifest each independently
  produce the same `History.leafAnnotations` map for the same
  underlying data.
- Chain-start validator throws on (a) unregistered kind names, (b)
  wrong value types, (c) annotations referencing leaves that don't
  exist in the tree, (d) required-but-absent annotations
  (MASCO without deme labels, tip-dating without any dated leaf).
- BEAST XML import round-trips a published BEAUti-generated
  phylogeographic analysis: posterior summaries within MC noise of
  the BEAST-published values.

### F1.7 Verifiable DP-operation receipts (M)

A tamper-evident, signable, third-party-verifiable correctness
assertion for randomly-sampled **whole atomic DP operations** in an
MCMC chain.  Receipts are scoped to ONE complete operation (one
2D Forward+traceback or one 1D Triad+null-restoration), sampled at
~1 in 10³ operation cadence via an RNG-derived predicate (e.g. top
10 bits of the per-op RNG state zero), and stored alongside the
chain trace.  Receipts can be exchanged independently of the runner
— they're a **completely separate verifiability layer** that
should not tangle, gnarl, or block production code in any way.

**Scope — the two atomic operations covered.**  EvolMoves's
time-consuming numerical work is dominated by two operation kinds,
both fully specified by the LaTeX:

  (a) **Unbanded 2D SMIDE Pair HMM Forward + stochastic Forward
       traceback** with PSWM emissions (Felsenstein-generated from
       MSAs), including the matrix-exponentiation needed to
       construct the HMM at the requested branch length.
       Linear-space or full-matrix implementation gives the same
       result; either is fine.

  (b) **Triad HMM traceback with stochastic null-state
       restoration**, conditional on a sampled mid-alphabet path.

Both operations are deterministic given `(inputs, RNG state)`.  The
runner already needs to be deterministic for `(manifest, seed)`;
this property — which should already be there — is the only
production-code property the receipt layer relies on.

**The runner needs Machine Boss neither at runtime nor as a build
dep.**  All it needs is the ability to **emit Machine Boss
description files** (text format per machineboss.org) for the two
operation kinds.  These are mechanical serializations of the LaTeX-
specified machines: the SMIDE Pair HMM transducer, the Triad HMM,
PSWM emission machines built from Felsenstein column profiles.  No
inference at runtime via MB; just a writer.

**Receipt content.**

```typescript
interface OperationReceipt {
    op: 'smide-2d-forward-traceback' | 'triad-1d-restore-null';

    // Self-contained Machine Boss description of the operation.
    // Writeable straight from the runner; readable by anyone with
    // an MB binary.
    mb_description: string;       // text-format MB composition

    // Full RNG state at the start of this operation.  Combined with
    // the operation kind and the MB description, the RNG state
    // determines the entire output deterministically.  This makes
    // the receipt simultaneously a resumable chain snapshot — a
    // chain can be re-launched from any receipt's RNG state and
    // will reproduce the rest of the trajectory bit-exactly.
    rng_state: string;            // serialised seededRNG state

    // The complete deterministic output of the operation, as it
    // appeared in the chain that emitted the receipt.  Verifier
    // re-runs the operation (via MB or any other implementation)
    // and compares.
    output: {
        log_forward_likelihood: string;       // hex-encoded f64
        sampled_state_path: number[];         // for (a) or (b)
        // ... other deterministic outputs of the operation
    };

    // SHA-256 of the canonicalised receipt content.  Acts as a
    // content-addressable key for the receipt; can be used as a
    // reference handle in any external tracking system.
    content_hash: string;

    // Optional digital signature over content_hash.  Allows a
    // public-key-identified contributor (volunteer compute node,
    // institution, individual researcher) to attest "I computed
    // this".  Reputation, credit, and statistical verification
    // protocols build on top of this signature layer.
    signature?: {
        algorithm: string;        // e.g. 'ed25519'
        public_key: string;
        signature: string;
    };
}
```

**Receipt selection — RNG-derived predicate.**  Every operation
gets a "should I receipt this?" check that's cheap and reproducible:
when the operation's starting RNG state has its top 10 bits zero,
emit a receipt.  Expected cadence: 1 in 1024.  Because the runner
is deterministic, the same chain produces receipts at the same
operations across re-runs — receipts are part of the verifiable
trajectory, not external decoration.

Implementation tunable: the predicate width is a runtime config
(`--receipt-cadence-bits 10` for 1/1024; `--receipt-cadence-bits 0`
to receipt every operation for publication archival).

**Storage.**  Per-receipt size is dominated by the MB description
itself, which embeds PSWMs at endpoints + HMM machines.  Order
of 10–100 KB per receipt depending on alignment length.  At 1/1024
cadence over a chain with 10⁸ atomic operations, ~10⁵ receipts ×
~50 KB ≈ ~5 GB receipt sidecar — non-trivial; zstd-compresses
well; can be tier-sharded for archival.

This is much bigger than the previous F1.7 sketch because the
receipt is now a **self-contained verifiable artifact** — anyone
with an MB binary can verify it without access to the original
chain or its trace.  That self-containedness is what makes
downstream distributed-verification protocols possible.

**Verification — one Machine Boss invocation per receipt.**  The
verifier reads a receipt, hands `receipt.mb_description` to MB,
runs MB's Forward + (for stochastic-traceback ops) traceback under
the supplied `receipt.rng_state`, and compares the result against
`receipt.output` bit-exactly.  MB does the math; the runner did
the original computation; the receipt is the contract between
them.  No special verifier code beyond an MB-invocation wrapper.

**Receipt-IS-a-snapshot.**  A receipt's `rng_state` and the chain
manifest together suffice to relaunch the chain from this
operation.  This means the existing F1.3 snapshot infrastructure
and the F1.7 receipt sidecar are the same kind of artifact at
different cadences — receipts are micro-snapshots emitted via the
RNG-predicate, with verifiability metadata attached.

**Layering — implementable as a plugin via a new Extension H.**
The whole receipt machinery sits outside the production runner via
a new F5.5 framework extension: a **runner-observer hook**.  Brief
sketch:

```typescript
// Extension H — runner-observer hook (separate plugin shape from
// LogTargetTerm; observers don't contribute to the target, they
// just listen).
interface RunnerObserver {
    name: string;
    onAtomicOperationStart?(event: AtomicOperationStartEvent): void;
    onAtomicOperationEnd?(event: AtomicOperationEndEvent): void;
}

interface AtomicOperationStartEvent {
    opKind: 'smide-2d-forward-traceback' | 'triad-1d-restore-null';
    inputs: {                          // everything needed to write the MB description
        pswms?: PSWM[];                // for SMIDE; Felsenstein-derived
        midAlphabetPath?: number[];    // for Triad
        hmmParams: TKF92Params;
        branchLength: Real | [Real, Real, Real];  // 1 for SMIDE, 3 for Triad
    };
    rngStateAtStart: SerializedRNGState;
    iter: number;
    dpIdInIter: number;
}
interface AtomicOperationEndEvent {
    opKind: …;
    output: { logForwardLikelihood, sampledStatePath, … };
}
```

Runner contact surface (the *only* production-code change F1.7
requires):

```typescript
// Inside SMIDE Forward+traceback kernel, Triad kernel:
if (observers.length > 0) {
    const ev = buildEvent(opKind, inputs, rng);
    for (const obs of observers) obs.onAtomicOperationStart?.(ev);
}
// ... existing computation ...
if (observers.length > 0) {
    for (const obs of observers) obs.onAtomicOperationEnd?.(...);
}
```

The receipt-emitting F1.7 plugin (`@evolmoves/receipt-emitter`)
implements `RunnerObserver`, applies its own RNG-derived predicate,
serialises events to MB-format text, writes the sidecar, optionally
signs.  Everything F1.7-specific — predicate, MB writer, sidecar
format, signing scheme, storage backend — lives in the external
plugin package.  The runner never imports MB, never imports
signature libraries, and is unaware whether any observer is
recording anything.

When no `RunnerObserver` is registered, the runner has one extra
length-check per atomic operation (`if (observers.length > 0)`).
Otherwise zero overhead.

This is strictly cleaner than core-embedded receipts because:
- Third parties can ship competing receipt-emitter plugins
  (alternative MB-equivalent verifiers, alternative signature
  schemes, alternative storage layers).
- The F1.7 receipt-emitter plugin can be developed, tested, and
  released independently of the EvolMoves engine.
- The runner stays focused on chain dynamics; verifiability
  ergonomics stay in the plugin.

**Forward-looking — distributed verifiable MCMC.**  The signed,
self-contained, content-addressable receipt unlocks a substantial
secondary architecture: an MCMC trajectory can in principle be
decomposed into a series of ~thousand-operation chunks dispatched
to volunteer compute nodes, each chunk verified by spot-checking
its receipt-tagged operations, contributors credited via the
signature layer.  Like SETI@home or Folding@home, but for
Bayesian phylogenetic inference, with cryptographic per-operation
proof.  Practical mechanics — chunk assembly, dispatcher,
reputation scoring, verification policies, credit aggregation —
are deferred to a future roadmap entry (see comments in the
F1.7-followup work, TBD).  None of that downstream
machinery requires changes to F1.7's receipt format.

**CLI (sketched; not implemented).**

```
evolmoves run manifest.json --receipts <path>.jsonl.zst
    Emits receipts at the configured cadence alongside the trace.

evolmoves verify <receipts.jsonl.zst> [--sample 0.01]
    Standalone tool, separate from the runner.  Reads receipts,
    hands each one's mb_description + rng_state to Machine Boss,
    compares MB's output against receipt.output.  Reports per-receipt
    PASS/FAIL.  Honours --signature-policy for signed receipts.

evolmoves sign <receipt.json> --key <private-key>
evolmoves verify-signature <receipt.json> [--known-keys <file>]
    Receipt signing tools, separate from verification of the
    operation's correctness.  Compose: a receipt is "trustworthy" iff
    its operation verifies AND its signature is from a trusted key.
```

**Use cases.**

1. **CI sanity.**  Every PR runs a short chain with full receipts;
   cross-tier drift (TS vs WASM vs WGSL) caught immediately.
   Replaces some of `experiments/oracle/`'s manual fixture
   management with auto-generated receipts.
2. **Cross-tier validation.**  When the WGSL Felsenstein dispatcher
   ships (issue #160), receipt comparison shows bit-equivalence to
   the TS reference across thousands of real-chain operations.
3. **Publication archive.**  Manifest + trace + receipts uploaded as
   one bundle.  Reviewers verify any subset without re-running.  A
   2026 chain's receipts remain verifiable by a 2036 MB build even
   if EvolMoves itself has evolved.
4. **Distributed verifiable MCMC (future).**  Signed receipts unlock
   contributor-attributed volunteer compute; see "Forward-looking"
   above.

**Caveats.**

- Receipt verification cost is dominated by Machine Boss's
  Forward computation on the embedded MB description — slower than
  EvolMoves's optimised tiers but well-suited to audit-style spot
  checks at 1/1024 cadence.
- Receipts catch errors that EvolMoves makes AND Machine Boss
  doesn't.  If both have the same bug they both pass.  Mitigation:
  MB is structurally simpler than EvolMoves; trust budget well-
  spent.  The σ-mismatch + PG/PGA length-correction-sign bugs from
  May 2026 would both have been caught (MB had neither).
- Receipt size (~10–100 KB each, dominated by embedded PSWM
  transducers in `mb_description`) makes 1/1024 cadence the sweet
  spot.  Full-receipts mode is publication-only.

**Effort.**  Two-part: ~½ PM in the core for Extension H, then ~M
(3–5 PM) for the receipt-emitter plugin itself.  Plugin work is
external to the EvolMoves engine.

- **Core (Extension H — runner observer hook).**  ~50 LOC:
  `RunnerObserver` interface in `ts/priors.ts` (or a new
  `ts/observers.ts`); per-atomic-operation dispatch in the SMIDE
  + Triad kernels; `MCMCConfig.runnerObservers?: RunnerObserver[]`
  registration.  Mechanical; no chain-dynamics impact.

- **Plugin (`@evolmoves/receipt-emitter`).**
  - Receipt selection predicate via RNG state inspection (~20 LOC).
  - MB-description writers for the two operation kinds
    (~150 LOC; mechanical serialisation of TKF92 SMIDE + Triad
    transducers per machineboss.org text format).
  - Receipt schema + zstd-compressed sidecar writer (~80 LOC).
  - Optional ed25519 signature layer (~60 LOC).
  - Standalone `evolmoves verify` tool (`@evolmoves/receipt-verifier`
    or part of the same package) — runs MB on each receipt,
    compares output bit-exactly (~150 LOC).
  - Reference roundtrip + reproducibility tests (~50 LOC).

**Dependencies.**  Machine Boss installation for the verifier tool
(already used by `experiments/oracle/`).  The EvolMoves engine has
no runtime MB dependency — the receipt-emitter plugin only writes
MB-format files; only the verifier tool executes MB.

**Status.**  Roadmap-only.  Not implemented.

**Validation criteria** (when implemented).
- Receipt round-trip: generate-then-verify a fresh chain's
  receipts; all PASS.
- Mutation detection: tamper with a receipt's output; verification
  reports FAIL.
- Cross-tier: TS-tier-generated receipts pass when verified against
  MB; WASM-tier-generated receipts pass when verified against MB.
- Reproducibility: receipts from a chain generated on machine A are
  verifiable on machine B with no platform-dependent numerical
  artifacts.
- Signature round-trip: signed receipt verifies signature against
  the contributor's public key.

---

## 3. Phase F2 — Model breadth: substitution, indel, site classes,
partitions

**Goal.** EvolMoves should support the substitution-model menu that a
working phylogeneticist expects in 2026, with TKF92 still as the
indel layer (and `r → 0` recovering TKF91). Without this, no real
biological dataset can be analysed properly.

### F2.1 DNA substitution models (M)
Full **GTR** with the standard nested subset: HKY85, F84, K80,
K81/K3ST, JC69, F81 — each as a constraint of GTR with shared
rates / fixed freqs. Equilibrium freqs sampled (Dirichlet, default
α=1) or fixed via `--fix-freqs`; GTR exchangeabilities sampled as
a Dirichlet 6-vector with one rate anchored for identifiability.
*The matrix infrastructure already exists in `submat.ts`
(`DenseRateMatrix` with non-uniform π); the gap is the
parameter-sampling moves.*

### F2.2 Protein substitution models (S–M)
- Existing LG, JTT, WAG; add **Dayhoff**, **mtREV**, **HIVw**,
  **HIVb** as standard fixtures.
- **Empirical-frequency variants** (LG+F etc.): sample protein
  freqs from data, keep LG exchangeabilities.

### F2.3 Codon models (L)
- **M0** (single ω = dN/dS), **M1a/M2a** (selection inference),
  **branch-site** (foreground branches).
- **Frame-preserving TKF92 indel mode** (mandatory): indels in
  multiples of 3. Specify the model in codon-alphabet space
  directly — each codon is an indel-emitting alphabet symbol;
  the 61-codon Q matrix is tractable in `DenseRateMatrix` with
  eigendecomposition + per-branch matrix-expm cache.
- Ka/Ks generalises to "ω as a sampled parameter at any
  partition level" — concretely answering the user's
  "additional parameters and kernels for sampling them"
  requirement.

### F2.4 Site mixtures and rate heterogeneity (M)
- **Discretised-Γ rate multipliers** (Yang 1994 quantile
  discretisation, 4-category default); α sampled (Exp(1) prior).
- **Invariable-sites class** `+I`. The `+I+Γ` identifiability
  concern is warned about at config-load but not refused
  (matches mainstream tools).
- **Site-heterogeneous mixtures**:
  - **C10/C20 protein profile mixtures** (Quang et al. 2008)
    as fixed-mixture `BlockyRateMatrix`.
  - **CAT** (PhyloBayes-style Dirichlet-process mixture) is a
    far larger undertaking — see F2.5.

### F2.5 CAT / Dirichlet-process site mixtures (XL, optional)
Proper CAT needs per-site latent class assignment, DP
splitting/merging moves, shared exchangeabilities across classes.
This is PhyloBayes' moat. Options: (a) full CAT-GTR; (b)
CAT-Poisson (uniform exchangeabilities, freq vectors only —
captures most of CAT's empirical gain on deep phylogeny); (c)
skip and recommend PhyloBayes. Recommended: (b) first; escalate
to (a) only on user demand.

Implementation prerequisite: **F5.10** (content-addressable
column + tree cache) — without it, every DP split/merge proposal
re-Felsensteins every column in the affected classes; with it,
proposals score in O(1) per column lookup.

### F2.5b Dirichlet-process column clustering for coevolution (XL, depends on F5.10)

_Specified by user 2026-06-10._

A distinct DP-mixture model from F2.5 CAT: the latent classes are
COLUMN-WISE clusters (groups of columns whose joint posterior reflects
covariation), not pure substitution-class assignments.  Each cluster
shares a per-cluster parameter set (substitution params, +Γ rate, ...);
the assignment posterior captures observed coevolution between columns.

The user's prior implementation lives in `~/tkfdp` and predates the
EvolMoves codebase; the port consists of (a) factoring out the
canonical-hash + cache layer (F5.10), (b) defining a
`columnDpClusteringTerm` `LogTargetTerm` whose `stateSchema` includes
the column-to-class assignment slot and the per-class params slots,
(c) writing the standard DP split/merge/swap operators on the
assignment slot, (d) `paramsOverlay` returning a partition-tagged
TKF92Params whose Felsenstein consumer reads the per-class params at
each column.

### F2.6 Partitioned models (M)
Partition columns (codon position, genes, structural classes)
and assign different models, with **linked vs unlinked params**
per partition. The target log-density factors cleanly but
proposal kernels must respect partition boundaries. Without
this many real-world analyses are impossible.

**Plugin framework adequacy.**  Fits the F5.5 plugin framework
+ extensions A–G + Extension C's likelihood-factor override
(per-partition substitution-Felsenstein hooks).  No new hooks.

**`seqLen` ownership migration (concurrent with F3.2's
branch-length migration).**  `history.seqLen` is currently a
direct field that topology moves mutate.  Under F2.6, the
canonical sequence-length state is partition-aware (per-partition
sequence lengths); the same pattern as `'tree.branchLengths'`
applies — define a canonical slot (e.g.
`'sequence.lengths'` for a single global partition, or
`'sequence.partitionedLengths'` for the partitioned case),
write a `seqLenFromState(extra, tree, baseSeqLen)` factory,
migrate operators to write to `extraPatch` instead of mutating
`history.seqLen` directly.  This is the same migration
mechanically as the one F3.2 does for branch lengths; doing both
under one canonical-slot framework is what makes the
substitution-model parallel hold for downstream consumers.

### F2.7 Substitution-model selection (S)
ModelFinder-style AIC/BIC/AICc sweep via ML pre-fits on a
starting tree. Output: `evolmoves modeltest input.fasta`
subcommand recommending a model. Cheap, reduces friction.

**Effort tier.** XL (≈ 10–18 PM, depending on CAT scope). Codon
models alone are M-to-L; partitions are M; CAT-full is L on its
own.

**Dependencies.** F1 (need config + I/O before sweeping models).
Cross-references F5 (each model needs JAX/Rust ports if those land
before F2 finishes).

**Validation criteria.**
- Per-model unit tests for the rate-matrix builder vs known
  reference values from BEAST / MrBayes outputs on a single
  fixed alignment.
- Oracle harness (F1.5) extended to GTR+Γ on the 4-leaf cell.
- Per-model recovery experiments (extend
  `ts/experiments/benchmarks/recovery.ts`) at sufficient
  sequence length that the model is identifiable.
- For each codon model, a positive-selection test on a known
  dataset (e.g. the Tang et al. HIV envelope alignment) reproduces
  PAML / HyPhy's per-site ω classification.

---

## 4. Phase F3 — Tree priors, relaxed clock, calibration

**Goal.** Time-trees, divergence-date estimation, viral phylodynamics.
These are what BEAST is for and where BAli-Phy is weak; with
F2 + F3 we have feature parity for the classical applications
plus the alignment-uncertainty story BEAST cannot tell.

### F3.1 Tree priors (M–L)
- **Yule** (pure-birth, λ), **birth-death** (λ, μ, ρ-sampling),
  **birth-death sampling** (Stadler 2010, explicit tip-sampling
  fraction), **fossilised birth-death** (Heath, Huelsenbeck,
  Stadler 2014 — modern default for tip-dated analyses; requires
  sampled-ancestor moves).
- **Coalescent priors**: constant-Ne (Kingman), exponential-
  growth, Bayesian skyline (Drummond et al. 2005,
  piecewise-constant), and Skygrid (Gill et al. 2013, smooth
  temporal Ne).
- Each prior has its own normalised `logPriorTree`; some need
  new operators (sampled-ancestor moves for FBD; Ne / λ / μ
  parameter-sampling moves; group-size moves for BSP).

### F3.2 Time-tree representation and operators (M)

Introduce a **time-tree mode** as a plugin-driven alternative to
the current free-branch-length tree representation, with NO new
core data-model concepts (no `treeMode` flag, no new History
fields beyond what already exists, no parallel TimeTree type).
The mechanism is the existing F5.5 Phase 3a canonical-slot
registry + factory-function pattern, extended to tree state.

**Architectural design (the substitution-model parallel).**  We
already handle multi-parameterisation in the substitution model:
canonical slots in `extra` (e.g. `'gtr.exchangeabilities'`,
`'gtr.frequencies'`, `'rates.gammaAlpha'`) declare the
"ingredients", a factory function `tkf92ParamsFromState(extra,
baseParams) → TKF92Params` reads the slots and assembles a fresh
params object with a concrete `RateMatrix`, and consumers
(Felsenstein, Pair-HMM) receive the assembled object and use it
without knowing how it was constructed.  We extend the same
pattern to branch lengths:

| Concept | Substitution model (today) | Tree state (under F3.2) |
|---|---|---|
| Canonical slots in `extra` | `'gtr.exchangeabilities'`, `'gtr.frequencies'`, … | `'tree.branchLengths'` (Mode 1) OR `'tree.nodeTimes'` + `'tree.clockRates'` (Mode 2) |
| Slot kinds | `RealArray`, `RealMap` (F3.2 prerequisite) | `RealMap` (BranchKey→Real), `RealArray` |
| Factory function | `tkf92ParamsFromState(extra, baseParams)` | `branchLengthsFromState(extra, tree, baseBranchLengths)` |
| Consumer signature | `params.sub: RateMatrix` (assembled object) | `history.branchLength: Map<BranchKey, Real>` (assembled map) |
| Ownership validation | `validateCanonicalSlotOwnership` | (same validator, generalised to tree-namespace slots) |

The pattern guarantees that consumers don't change — every piece
of code that reads `history.branchLength.get(b)` keeps working
unchanged.  The work is concentrated on the WRITE side: operators
that today mutate `history.branchLength` directly migrate to
proposing changes via `extraPatch['tree.branchLengths']`, and the
runner regenerates `history.branchLength` from `extra` via the
factory after each accepted move.

**No `treeMode` flag.**  The chain's tree-state mode is implicit
in which canonical slots are populated: `'tree.branchLengths'`
present → Mode 1; `'tree.nodeTimes'` + `'tree.clockRates'`
present → Mode 2.  `validateCanonicalSlotOwnership` enforces
mutual exclusion at chain start.  Adding a future third
representation (divergence-time parameterisation, root-anchored
substitution distances, etc.) is just another canonical-slot
schema + factory extension.

**Migration plan (the F3.2 implementation order).**

Phase 1 (no time-tree; just refactor).  Land the canonical-slot +
factory + extraPatch pattern for branch lengths, keeping Mode 1
the only mode.  No `nodeTimes`, no `clockRates`, no root, no
coalescent prior.  Concrete steps:

1. Add a `RealMap` (Map<string, Real>) slot codec to
   `ts/priors.ts`.
2. Declare `'tree.branchLengths'` as a system-owned canonical
   slot (no `LogTargetTerm` owns it; the runner populates it at
   chain start from `history.branchLength`).
3. Implement `branchLengthsFromState(extra, tree,
   baseBranchLengths) → BranchLengthMap` factory.  For now,
   trivially reads the `'tree.branchLengths'` slot.  When Mode 2
   lands, the factory dispatches on which slots are present.
4. Factor the attachment-point proposal out of PG / PGA / NNI /
   NNIAlign.  The factored function has a mode-aware signature
   `proposeAttachmentPoint(history, extra, subtreeRoot, rng) →
   {b, f, logQ}` but the Mode-1 implementation ignores `extra`
   (every $(b, f)$ outside the detached subtree is valid with
   uniform density).
5. Migrate every `history.branchLength.set(b, ℓ)` callsite (PG,
   PGA, NNI, NNIAlign, TreeScaling, BranchSliding, and any
   ancillary kernels) to write the new value to `extraPatch`
   instead.  After accept, the runner applies `extraPatch` to
   `extra` and regenerates `history.branchLength` via the factory.
6. Existing tests must pass unchanged (consumers don't change).

Phase 2 (Mode 2 implementation).  Add the time-tree slots,
operators, and tree-prior consumer.  Concrete steps:

7. Declare `'tree.nodeTimes'` (`RealArray` indexed by Node) +
   `'tree.clockRates'` (`RealMap` BranchKey→Real) as canonical
   slots.  Mutual-exclusive with `'tree.branchLengths'`.
8. Extend `branchLengthsFromState` to dispatch: present
   `nodeTimes` + `clockRates` → derive branch lengths via
   `ℓ_b = clockRate(b) · (t_parent − t_child)`.
9. Implement Mode-2 attachment-point proposer (state-aware:
   skips target branches whose time interval can't accept the
   detached subtree's root; uniform-on-valid-time-range density).
10. Implement Mode-2 state resampler at attachment (samples new
    node times for affected internal nodes + clock rates for
    affected branches, returns `extraPatch` with updates to
    `'tree.nodeTimes'` and `'tree.clockRates'` slots).
11. Implement Mode-2 versions of TreeScaling (becomes
    TimeScaling) and BranchSliding (becomes NodeTimeSliding).
    These are term-ops owned by a built-in `timeTreeStateTerm`.
12. Wire calibration / tip-date / tree-prior LogTargetTerms (F3.1
    consumers) to read `'tree.nodeTimes'` slot.

**Reversibility note (important).**  TKF92 + substitution model
are reversible, so alignment moves (AlignSubtree, AlignBranch,
AlignNode, SplitAndAlign) are mode-agnostic — they read branch
lengths via the assembled `history.branchLength` and never
mutate either source.  The tree prior in Mode 2 is NOT reversible
(Yule / BD / Kingman / MASCO all care about rooting + node times)
but alignment moves don't change topology or node times, so the
tree-prior contribution is invariant under alignment moves
regardless.  This is what makes the move-set migration tractable:
only topology-changing operators (PG, PGA, NNI, NNIAlign,
TreeScaling, BranchSliding) need mode-aware implementations.

**Rate-vs-time non-identifiability calibration menu (Mode 2
only).**  Molecular data only ever sees the product `μ_b · Δt_b`.
A Mode-2 chain without calibration wanders along the rate-time
manifold and never converges on either dimension.  Mode 2 chain-
start validator must enforce at least one calibration source:
(a) tip dates loaded as static input data (F3.5); (b) a
node-age prior on at least one internal node (F3.3); (c) a
prior on the overall clock rate; (d) an informative tree prior
with parameters constraining tree height (F3.1: $N_e$ for
coalescent, $\lambda, \mu$ for BD).

**Effort.**  Phase 1: ~2 PM (refactoring; concentrated on PG/PGA/
NNI/NNIAlign attachment-point factoring + operator migration; all
existing tests must keep passing).  Phase 2: ~3–5 PM (time-tree
operators + tree-prior consumers + Mode-2 attachment-point
proposer; depends on F3.1 tree priors and F3.4 relaxed clock).

**Validation criteria.**
- Phase 1: zero test regressions across the full fast suite.
  Operator behaviour (per-move acceptance rates, posterior
  observables) bit-identical to pre-migration baseline on a few
  reference fixtures.
- Phase 2: time-tree operator empirical-HR tests, analogous to
  the existing `empirical-hr.test.ts` for `AlignNodes`.
  Time-tree-aware NodeSlide / SubtreeSlide / WilsonBalding /
  TreeHeightScale pass detailed-balance tests on small fixtures.
  Cross-mode consistency check: a chain in Mode 2 with strict
  clock and uniform tree prior should converge on the same
  rescaled tree-topology posterior as a Mode 1 chain on the
  same fixture.

### F3.3 Calibration nodes and monophyly constraints (M)
- **Calibration**: prior (usually lognormal or offset-gamma) on
  the time of a specified MRCA.
- **Monophyly constraints**: enforced at *proposal-construction*
  time (not at acceptance) so rejected proposals don't waste
  cycles.
- BEAST XML import (F1.1) maps these directly.

### F3.4 Relaxed clock (M)
- **Strict clock** (baseline).
- **UCLN** (Drummond et al. 2006): iid lognormal per-branch rates.
- **UCED**: iid Γ per-branch rates.
- **Random local clock** (Drummond & Suchard 2010):
  rate-change-points sampled along the tree.
- Local-clock operators: per-branch rate-slide, whole-clade
  rate-slide, swap-two-branches-rates.

**Architectural role.**  The relaxed clock is the canonical
worked example of a state-expanding `LogTargetTerm` under the
plugin contract in F5.5: per-branch rates live as a `RealMap`
slot in `ChainState.extra`, term-local operators
(`mvClockRateSlide`, `mvClockRateSwap`) propose moves on that
slot, and the term's `onHistoryProposed` hook fires whenever a
core topology-changing move (PruneGraft, PruneGraftAlign,
NodeSlide) introduces or removes branches — sampling fresh
rates at new branches and contributing the corresponding
Hastings-ratio terms.  Validating this hook with the relaxed
clock as the first non-trivial user is a deliberate F3-stage
milestone before F5.5 opens to external plugins.

**Auxiliary-rate proposal distribution: UCLN vs autocorrelated.**
The choice of `q` inside `onHistoryProposed` depends on the
clock model.  Under **UCLN** (iid lognormal per-branch),
adjacent-branch rates are independent under the prior, so
drawing a new branch's rate from the marginal prior is
*Gibbs-optimal*: the proposal density exactly matches the
target factor for that auxiliary, and the rate piece of the
M-H ratio reduces to 1 by construction (the prior-cancellation
shown in F5.5 worked example 3).  Acceptance for the move
becomes governed by the topology piece alone — the principled
behaviour, and what BEAST's continuous-rate IGR-style clocks
implement.  (BEAST's *default* UCLN further discretises rates
into N quantile categories per Drummond & Suchard 2008 and
sidesteps the question by permuting category assignments via
separate operators rather than resampling on topology change;
the continuous-rate version here is closer to MrBayes' IGR and
to BEAST 2's continuous-rate parameterisations.)  Under
**autocorrelated clocks** (Kishino & Thorne 2001; Thorne-Kishino
BM-on-log-rate; PhyloBayes' autocorrelated lognormal;
MULTIDIVTIME), the prior couples rates at adjacent
nodes/branches, so the marginal prior on a new node's rate is
much broader than the conditional given its neighbours.
Sampling from the marginal prior would tank acceptance.  The
principled `q` is the **Brownian-bridge full conditional** at
the new interior node — Gaussian (in log-rate) with mean
weighted by the bridge times `(t_mid − t_parent)/(t_child −
t_parent)` and variance reduced accordingly.  This is
Gibbs-optimal under the autocorrelated prior, restoring the
same cancellation property in F5.5 worked example 3.  Either
way the architecture is unchanged: only the inner `q` and the
matching target factor differ.

### F3.5 Tip-dating (S–M, on top of F3.1–F3.4)
Per-sequence sampling dates in the input. For FBD, fossil
sequences without molecular data (morphological-character-only
tips) need partial-data handling. Output **node-age 95% HPD**
on the consensus tree.

### F3.6 Phylogeography (M, on top of F3.2/F3.4)

Two complementary models, both biologically standard in BEAST /
RevBayes / PhyloBayes:

(a) **Discrete-state trait CTMC** \[Lemey, Rambaut, Drummond, Suchard
    2009, *Bayesian Phylogeography Finds Its Roots*, PLoS Comp Biol
    5(9):e1000520; DOI 10.1371/journal.pcbi.1000520\].  Each leaf
    carries an observed discrete trait (geographic location, host
    species, ...).  The trait evolves along the existing phylogeny as a
    CTMC with a $D \times D$ rate matrix $\Lambda$, where $D$ is the
    number of trait states.  Ancestral states at internal nodes are
    \emph{marginalised} via Felsenstein pruning on a one-column trait
    "alignment" (cf. F2.5b's class-marginalisation pattern: never
    sample the latent, sum it out at evaluation time).  BSSVS
    (Bayesian Stochastic Search Variable Selection: Bernoulli
    indicators on each off-diagonal entry of $\Lambda$) lets the
    posterior identify a sparse migration topology.  Standard
    diagnostic output: posterior root-state probabilities + a
    "transition Markov reward" trace per state-pair edge.

(b) **MASCO structured coalescent**  \[Müller, Rasmussen, Stadler
    2017, *The Structured Coalescent and Its Approximations*, Mol Biol
    Evol 34(11):2970–2981; DOI 10.1093/molbev/msx186\].  Generalises
    the Yule / Kingman coalescent of F3.1 to populations partitioned
    into $K$ demes.  Lineages coalesce only within demes (at
    per-deme rates $1/N_e^{(k)}$); migration between demes is governed
    by a $K \times K$ rate matrix $M$.  The exact log-density is
    exponential in lineage × deme combinations; MASCO marginalises
    lineage-deme probabilities by their per-deme marginals,
    delivering near-exact accuracy at $O(N_{\text{lineages}} \cdot K
    \cdot N_{\text{intervals}})$ cost.  Replaces the
    (unstructured-coalescent) tree prior; the migration matrix $M$
    plays the same algebraic role as $\Lambda$ from (a), but acts on
    lineage state in continuous time, not at branchpoints.

    \emph{What is sampled vs marginalised in MASCO}:
    \begin{itemize}
    \item \textbf{Sampled} as MCMC state: (i) the phylogenetic tree
      (topology + node times); (ii) per-deme effective population
      sizes $N_e^{(k)}$ — \emph{either} one scalar per deme (constant)
      \emph{or} the time-varying skyline variant $N_e^{(k)}(t)$
      (piecewise-constant on $T$ time intervals per deme, giving
      $K \times T$ sampled scalars — the structured analogue of
      Heled-Drummond Bayesian skyline); (iii) the $K \times K$
      migration rate matrix $M$.  Constant $N_e$ is the default;
      skyline-$N_e$ is opt-in via a `--skyline-intervals T` flag.
      Time-varying $M$ (skyline-$M$) is permitted by the same ODE
      machinery but is rarely identifiable from typical phylogeographic
      data; we ship constant-$M$ as the default and gate skyline-$M$
      behind an explicit flag.
    \item \textbf{Marginalised} in the likelihood: per-lineage
      per-instant deme assignments $\{z_\ell(t)\}$.  This is the
      load-bearing approximation of MASCO — each lineage's marginal
      probability vector $p_\ell^{(k)}(t)$ evolves independently via
      the forward ODE, decoupling what would otherwise be an
      exponential-in-lineages joint.  Ancestral states at internal
      nodes (e.g.\ "which deme was the MRCA in?") are produced
      automatically as a byproduct: the per-node marginal-deme
      distribution is just $p_\ell^{(k)}(t_{\text{node}})$ for the
      coalescing pair.  No explicit sampling needed.
    \item \textbf{Optional post-hoc stochastic mapping}: for trace
      output that paints individual branches with a sampled
      deme-assignment trajectory (rather than a marginal probability
      distribution), run Müller et al.\ §3.3-style stochastic mapping
      conditional on the converged $(\text{tree}, N_e, M)$ — drawn
      from the posterior, not as MCMC state.  This is a posterior
      summary, akin to TreeAnnotator's branch-coloring of a Lemey
      analysis; lives in `ts/postproc/stochastic-mapping.ts`, not in
      the MCMC chain.
    \end{itemize}

Per-leaf trait / deme labels are static input data (loaded
alongside the alignment), not sampled state — they belong in
History as immutable annotations.  Plumbing: see §F1.6 *Per-leaf
annotation data plumbing*, which carries the canonical machinery
(`History.leafAnnotations`, `LEAF_ANNOTATION_SPECS` registry,
manifest extension, multi-source-with-precedence loader) shared
across F3.3 / F3.5 / F3.6.

**Effort tier.** M (≈ 7–12 PM combined).  (a) is ~3 PM as a
LogTargetTerm + 2 operators.  (b) breaks down as: ~5 PM for the
core constant-$N_e$ MASCO term (depends on F3.2 time-trees and
re-implements the F3.1 tree-prior surface); +1–2 PM for the
skyline-$N_e^{(k)}(t)$ extension (analogous to existing skyline
work on the unstructured side) and the `--skyline-intervals` flag;
+1 PM for `ts/postproc/stochastic-mapping.ts` (post-hoc
deme-assignment trajectory sampling for diagnostic output).

**Dependencies.** (a) is independent — only needs F2's substitution
machinery as a model for Λ's prior + F5.5 plugin framework.  (b)
requires F3.2 (time-trees) and replaces F3.1 as the active tree
prior when MASCO is enabled.

**Plugin framework ramifications.** Both models fit the F5.5 plugin
framework (with extensions A–G already landed) without new hooks,
modulo one small History-level data extension and one slot kind for
the skyline-$N_e$ vectors:

- **Per-leaf annotation data slot on History.**  Specified in §F1.6;
  not duplicated here.  Both (a) and (b) consume
  `History.leafAnnotations.get('phylogeography.deme')` and (for tip-
  dated chains) `History.leafAnnotations.get('sampling.date')`.  The
  F1.6 chain-start validator catches missing or malformed
  annotations before the phylogeography chain starts a single
  iteration.
- **Ancestral state marginalisation.**  Following the F2.5b
  precedent, the trait CTMC term marginalises ancestral states at
  internal nodes rather than sampling them.  No per-internal-node
  slot needed.  Posterior root-state probabilities are read off
  at trace time from the per-iter root-PSWM (Felsenstein already
  computes this).
- **Tree-prior factor override (Extension C).**  When MASCO is
  active, no other tree prior should contribute.  This is the
  canonical use case for extending Extension C's factor registry
  with a new factor name `'tree-prior'`: MASCO registers an
  override; the framework's existing single-ownership validator
  prevents a Yule + MASCO double-count.
- **MASCO requires F3.2 / Extension H (time-trees).**  Already
  planned for F3.2 (Extension H = `sampleHistoryComponents`
  extended to contribute node times).  No additional surface
  needed beyond F3.2's existing scope.
- **Skyline-$N_e$ slot representation.**  The constant-$N_e$ MASCO
  variant uses a `RealArray` slot of length $K$ (one $N_e$ per
  deme) — fits the existing slot kinds.  The skyline-$N_e^{(k)}(t)$
  variant wants a `RealArray` of length $K \times T$ logically
  shaped as `[deme][interval]`; we ship it as a flat `RealArray`
  with shape-metadata in the slot's docstring, since the existing
  codec round-trips `RealArray` losslessly regardless of logical
  shape.  No new slot kind required — the existing `RealArray`
  codec handles arbitrary-length flat arrays, and per-deme /
  per-interval operators (`mvSkylineNeSlide` per cell;
  `mvSkylineNeShift` shift-and-rescale across all cells of one
  deme) work on the flat layout.
- **Operators all fit Stage 2B.**  Λ-entry slides, BSSVS bit flips,
  per-deme / per-interval $N_e$ slides, migration-matrix slides —
  all are standard term-provided operators.  Extension F gives
  BSSVS bit flips adaptive proposal rate adjustment for free.
- **Ancestral state output is a post-hoc deliverable, not chain
  state.**  Per-node marginal-deme distributions come free out of
  the MASCO ODE evaluation (no extra state needed).  For
  single-trajectory deme-coloured branches (TreeAnnotator-style),
  `ts/postproc/stochastic-mapping.ts` runs after the chain, reads
  the converged posterior, and emits a NEXUS/Newick file with
  `[&deme=…]` branch annotations.  No plugin hook needed — it's a
  posterior-summary tool, consumed downstream of the MCMC.

The aggregate is one ~30-LOC History extension (leaf annotations) +
one new factor name (`'tree-prior'`) in Extension C's registry.
No further plugin-framework hooks beyond the seven already landed
(A–G) plus the planned Extension H (F3.2 time-trees).

**Validation criteria.**
- (a) Trait CTMC: replicate Lemey et al. 2009's H5N1 / rabies
  result on the published dataset — posterior root-state
  probabilities + Markov-reward edge ranks within MC noise of
  the published values.
- (b) MASCO: replicate Müller et al. 2017 SI's H3N2 trans-deme
  ancestry pattern — posterior per-deme $N_e$ + migration matrix
  $M$ entries match within published HPDs.
- Cross-tool: parse the same BEAST XML phylogeographic analysis
  via the F5.5 BEAST-XML importer; run EvolMoves end-to-end;
  match BEAST's posterior summaries within MC noise.
- Validation against the simpler Lemey discrete CTMC (a) is the
  cleanest correctness test because the rate matrix has an
  analytic stationary; for MASCO (b), forward-simulation tests
  against the analytic structured-coalescent likelihood at
  small $K, N_{\text{lineages}}$ are the gold standard.

**Effort tier.** L (≈ 8–12 PM). Time-tree representation is the
big architectural change; the rest plugs into the operator framework.

**Dependencies.** F1 (config + I/O). F2 partially (clock models
multiply substitution rates, so substitution models must be in
place). F5 is independent.

**Validation criteria.**
- For each tree prior, a forward-simulation test: simulate
  10⁴ trees from the prior, check the empirical distribution
  of tree height / number of fossil ancestors / etc. matches
  the analytical mean/variance.
- For FBD specifically: replicate the result of a published
  FBD analysis (e.g. Heath et al. 2014 penguin dataset) to
  within MC noise.
- For tip-dated SARS-CoV-2 phylogeny (or HIV, etc.): infer
  root date, compare to BEAST-published estimates.
- Time-tree operator empirical-HR tests, analogous to the
  existing `empirical-hr.test.ts` for `AlignNodes`.

---

## 5. Phase F4 — Posterior summaries, model comparison, ecosystem

**Goal.** Make the *output* of EvolMoves a first-class citizen of the
phylogenetics tooling ecosystem. The MCMC chain is useless if
nobody can extract a publishable tree, a consensus alignment, or
a Bayes factor.

### F4.1 Consensus tree (MCC) (S–M)
TreeAnnotator-equivalent: pick the posterior-sampled tree
maximising the product of clade posteriors. Annotate with
per-clade posterior support, per-node age 95% HPD (time-trees),
per-branch rate posterior + HPD (relaxed clock). Output NEXUS
with BEAST-style `[&…]` metadata, viewable in FigTree / DensiTree.

### F4.2 Posterior alignment consensus with per-column reliability (M)
**This is the flagship distinctive output.** Joint inference
makes the alignment posterior a first-class object; a consensus
alignment with calibrated per-column reliability is something
BEAST literally cannot produce. Two streams to support:

- **(a) DAG-MEA consensus** (Herman, Novák, Lyngsø, Szabó,
  Miklós & Hein 2015, *BMC Bioinformatics* 16:108, DOI
  10.1186/s12859-015-0516-1, generalising the pairwise MEA
  decoder of Holmes & Durbin 1998, *J Comput Biol* 5(3):
  493–504, DOI 10.1089/cmb.1998.5.493): for K posterior-sampled
  MSAs, build a column-DAG (columns merged by residue-mapping
  equivalence, edges from sampled column adjacencies), run the
  longest-weighted-path DP over weights = posterior column
  frequencies, traceback yields the consensus MSA with per-column
  reliability ∈ [0, 1] as the node weight.  **SHIPPED** at
  `ts/consensus.ts` (`buildColumnDAG`, `decodeConsensus`,
  `decodeMEA`).  The 2-leaf reduction recovers the Holmes &
  Durbin (1998) pairwise grid recursion exactly.
- **(b) MAP/consensus alignment with annotated reliability**
  (FSA, Bradley et al. 2009, *PLOS Computational Biology* 5(5):
  e1000392): MAP column at each position plus its posterior
  probability; output FASTA + side-car TSV/GFF.  Not yet
  shipped — and per `feedback_no_invented_algorithm_variants.md`,
  do NOT manufacture a "MAP via log-product of MEA weights" shim
  and attribute it to Bradley et al.; the published FSA method
  is computed offline from per-pair posteriors (the machinery
  `ts/fsa/pair_posteriors.ts` already supplies) and should be
  implemented as such or skipped.

Both computable offline from a chain trace; exposed as
`evolmoves consensus-alignment trace.stk --method {mea,map}`.

*Citations to verify before pinning in `refs.bib`*: Novák et al.
2008 ("StatAlign", *Bioinformatics* 24(20): 2403–2404) for
joint-inference consensus; Lunter, Miklós, Drummond, Jensen &
Hein 2005 ("Bayesian coestimation of phylogeny and sequence
alignment", *BMC Bioinformatics* 6:83) for the canonical
Bayesian-coestimation framing; Herman et al. 2015 and Holmes &
Durbin 1998 for the DAG-MEA decoder actually shipped at
`ts/consensus.ts`; Bradley et al. 2009 for the per-column-
reliability convention.

### F4.3 Posterior-predictive checks (S, extends `experimental-plan.md` §3.3)
Draw `K = 100–1000` posterior histories; simulate forward from
each via `ts/simulator.ts`; compute summary statistics
(alignment length, gap-column fraction, indel-length
distribution, tree depth, mean pairwise identity); report
Bayesian p-value per statistic. Output TSV + a static
`posterior_predictive.html`.

### F4.4 Marginal-likelihood estimation (M)
**Stepping-stone / generalised stepping-stone** (Xie, Lewis,
Fan, Kuo & Chen 2011, *Systematic Biology* 60(2): 150–160).
Explicitly avoid the harmonic-mean estimator — it is
deprecated in the field.

Implementation: a power-posterior chain framework over rungs
`β ∈ [0, 1]` interpolating prior → posterior. The existing
replica-exchange infrastructure already does power posteriors;
the additional work is the stepping-stone estimator +
thermodynamic integration. Add **generalised stepping-stone**
(Fan, Wu, Chen, Kuo, Lewis 2011) for the reference-distribution
acceleration case. Output: log marginal likelihood with
bootstrap SE; supports `BF = exp(logML_1 − logML_2)`.

### F4.5 Standard test-suite for adoption (M)
Cross-tool benchmarks vs **BEAST, BAli-Phy, MrBayes, RevBayes,
PhyloBayes** on standard fixtures. "We match tool X on dataset
Y" is what drives adoption. Candidate datasets:
- **HIV envelope** (gp120): canonical codon-model selection
  benchmark.
- **Ribosomal RNA** (SILVA 18S/16S subsets): structurally
  conserved, alignment-uncertain in loops — exactly where
  joint inference pays off.
- **BAliBASE RV11** subset: hand-curated truth, SP / column-
  score ground truth.
- **Tip-dated viruses** (SARS-CoV-2, influenza HA, HIV-1):
  divergence-time estimation against BEAST results.
- **Yang 1997 small mammal mt dataset**: standard
  DNA-substitution benchmark.

Each gets a Snakemake pipeline under `experiments/baselines/`;
diagnostic-comparison scripts emit plots
(pTopo, SP-score, log-ML gaps, wall-clock).

### F4.6 Run management (S)
**Resume from checkpoint** (already in `runOrResumeMCMC`;
surface to CLI per user memory `feedback_always_use_
checkpoint_resume.md`). **Trace dashboard**: simple static HTML
post-run with trace plots, ESS, R̂, acceptance rates, per-move
wall-clock breakdown.

**Effort tier.** L (≈ 6–10 PM).

**Dependencies.** F1, F2, F3 substantially — most posterior
summaries presume the parameter has been sampled in the first
place. F4.4 (marginal likelihood) needs the replica-exchange
infrastructure plus power-posterior chains.

**Validation criteria.**
- Consensus alignment from a known-truth synthetic dataset has
  per-column reliability that correlates (Pearson `r > 0.7`)
  with the indicator "this column is in the truth alignment".
- Stepping-stone marginal likelihood on a known model agrees
  with BEAST's path-sampling implementation to within 2 nats
  on a small problem.
- Cross-tool benchmarks: EvolMoves recovers the published
  topology with `> 0.9` posterior support on every tutorial
  fixture in `experiments/baselines/`.

---

## 6. Phase F5 — Performance, plugin system, language ports

**Goal.** Make EvolMoves fast enough to run real biology, and
extensible enough that the community can plug in models without
forking the TS source.

### F5.1 WebGPU port (L, per `doc/plans/webgpu-port.md`)
WGSL kernels for `smide_forward`, `triad_forward`,
`triad_gap_forward`, `felsenstein_logprob`.  One shader source
runs from TS-in-browser (`navigator.gpu`), TS-in-Node (`webgpu`
npm + Dawn), and Rust natively (`wgpu` crate).  Per-row log-
rescale at f32 precision; TS↔WGSL parity at `atol≈1e-3`.
**Paired with F5.2** — together they are the production
acceleration tier.

### F5.2 Rust → WASM + native port (L, per `doc/plans/rust-port.md`)
Single-crate dual-target (`crate-type = ["cdylib", "rlib"]`)
following subby's `~/subby/subby/wasm/` pattern.  Same four
kernels as WebGPU; f64 precision; TS↔Rust parity at `atol≈1e-9`.
WASM build = browser CPU fallback when no WebGPU + faster
TS-equivalent everywhere.  Native build = future CLI (deferred)
+ optional GPU host via `--features gpu` calling the same WGSL
shaders.  Paired with F5.1.

### F5.3 JAX port (XL, per `doc/plans/jax-port.md`, OPTIONAL)
**Now scoped as a research/extensibility port, not the primary
reference** (per the project-local tier hierarchy in `CLAUDE.md`).
Audience: TPU users, ML-extensibility researchers, gradient-
based parameter inference.  Same kernel set as F5.1/F5.2 with
JAX-native vectorisation (`jax.lax.scan` + `associative_scan`).
Independent of the production acceleration path; can run in
parallel or be deferred entirely.

### F5.4 BEAGLE integration evaluation (S, then decision point)
BEAGLE (Ayres et al. 2012, *Systematic Biology* 61(1): 170–173)
is the de-facto standard GPU/CPU/SIMD API for phylogenetic-
likelihood computation in BEAST/MrBayes. Two options:
- (a) Link to BEAGLE as an optional likelihood backend.
- (b) Stay self-hosted on WebGPU/WASM (+ optionally JAX) per
  the project-local tier hierarchy.

Recommended: (b) primary, (a) as low-effort opt-in via
`--likelihood-backend=beagle`. **Decision point for user (§10).**

### F5.5 Plugin system: pure functions on first-class state (L)
The user's verbatim requirement: "BEAST-like plugin system for
registering additional parameters and kernels for sampling them
(e.g. Ka/Ks)".

#### Design space (decision point, §10)
- **(a) BEAST-style XML.** Most familiar to phylogeneticists,
  but verbose and TypeScript needs an XML parser. Conventions
  carry over but writing extensions requires Java-shaped
  thinking.
- **(b) RevBayes-style Rev DSL.** A custom interpreted
  language for model specification. Powerful, but we'd be
  building an interpreter — major scope inflation.
- **(c) TS/JSON API.** Plugins are TypeScript modules that
  conform to interfaces.  Configs are JSON.  Most TS-native,
  easiest to integrate with the existing codebase, but
  unfamiliar to BEAST users.

Recommended: **(c) primary, with a (a)-to-(c) BEAST XML
importer for adoption**.

#### Architectural commitment: pure functions on first-class state

Plugins extend the chain by introducing **state** (new
parameters / latent variables), **likelihood terms** that read
that state, **operators** that propose state changes, and
**proposal densities** so the runner can compute Hastings ratios.
Plugin state must round-trip losslessly through JSON for trace
output, checkpoint/resume, and replica-swap fork semantics.

We considered, and rejected, a closure-over-state design (each
term carries its own `_value` and exposes `getValue()` /
`propose()` methods).  Rejected because closures don't serialise,
chains can't be cleanly forked for replica exchange (closures
alias hidden state), term and state are entangled (you can't
unit-test the logProb without instantiating the closure), and
the same term cannot be applied to multiple `ChainState`s.

The committed design: **stateless `LogTargetTerm` objects acting
on a first-class JSON-serialisable `ChainState`**.

```ts
/** Whole-chain state.  Owned by the runner; passed by value to
 *  all pure functions.  Serialises losslessly as JSON. */
interface ChainState {
  history: History;
  /** Term-introduced state, keyed by slot name.  Each value
   *  carries its `kind` tag so deserialisation knows how to
   *  reconstruct it. */
  extra: Map<string, StateSlot>;
}

interface StateSlot {
  kind: string;       // e.g. 'NeArray', 'BranchRates', 'ChangePoints'
  value: unknown;     // narrowed by `kind` via SLOT_CODECS
}

/** Stateless definition of a log-density contribution + the
 *  operators that modify its state slots.  Re-applicable to any
 *  ChainState — no captured per-chain state. */
interface LogTargetTerm {
  name: string;

  /** Static schema: which state slots this term reads or writes.
   *  Empty when the term reads only `state.history`. */
  stateSchema: { slotName: string; kind: string }[];

  /** Pure: ChainState → Real.  Reads `state.history` and the
   *  slots declared in `stateSchema`. */
  logProb(state: ChainState): Real;

  /** Operators contributed by this term.  Registered alongside
   *  the core operator pool. */
  operators: Operator[];

  /** Draw initial values for this term's `extra` slots, given
   *  any state already populated by upstream terms. */
  sampleInitial(
    rng: RandomNumberGenerator,
    partial: ChainState
  ): Map<string, StateSlot>;

  /** Optional: contribute to drawing the initial History.
   *  Multiple terms may contribute different pieces; the runner
   *  composes them in a deterministic order (e.g. a
   *  branch-length prior fills in `branchLength`, then
   *  `SimulateHistory` fills in the alignment/sequences). */
  sampleHistoryComponents?: (
    rng: RandomNumberGenerator,
    partial: Partial<History>
  ) => Partial<History>;

  /** Constraints this term *requires* the tree state to
   *  maintain (e.g. `ultrametric: true` for the coalescent).
   *  The runner validates these at startup. */
  requiredConstraints: Partial<TreeConstraints>;

  /** Optional forward-compat hook: when a core move changes the
   *  topology / branch structure of `state.history` (PruneGraft,
   *  PruneGraftAlign, NodeSlide, …), term-introduced state may
   *  need to be patched — e.g. a relaxed clock must sample a
   *  fresh rate at a reattachment point.  Returns the patch
   *  applied to `extra` and the Hastings-ratio contribution that
   *  goes alongside it.  The runner sums these contributions
   *  into the core move's `logHR` before M-H acceptance. */
  onHistoryProposed?: (
    oldState: ChainState,
    proposedHistory: History,
    rng: RandomNumberGenerator
  ) => { extraPatch: Map<string, StateSlot>; logHR: Real };
}

interface Operator {
  name: string;
  constraints: MoveConstraints;

  /** Pure: state in → proposed state + M-H log Hastings ratio.
   *  `proposed` is a fresh object (no shared references with
   *  `state` beyond immutable sub-objects).  `logHR` is the
   *  proposal-density log-ratio + Jacobian; the runner adds the
   *  full target log-ratio (sum of `term.logProb` differences)
   *  on top. */
  propose(
    state: ChainState,
    rng: RandomNumberGenerator
  ): { proposed: ChainState; logHR: Real };
}

/** Registry: `kind` → (serialise, deserialise) pair.  The trace
 *  logger, checkpoint loader, and replica-swap protocol all use
 *  this to round-trip arbitrary slot values without having to
 *  know about specific plugins. */
const SLOT_CODECS: Map<string, {
  serialize(value: unknown): unknown;
  deserialize(serialized: unknown): unknown;
}>;
```

#### Worked example 1: branch-length prior (no `extra` state)

```ts
function exponentialBranchLengthPrior(rate: Real): LogTargetTerm {
  return {
    name: 'exponentialBL',
    stateSchema: [],   // rate is a hyperparameter, not a slot
    logProb: (state) => {
      let s = 0;
      for (const ell of state.history.branchLength.values()) {
        if (ell <= 0) return -Infinity;
        s += Math.log(rate) - rate * ell;
      }
      return s;
    },
    operators: [],     // existing TreeScaling/BranchSliding mutate bls
    sampleInitial: () => new Map(),
    sampleHistoryComponents: (rng, partial) => {
      const bl = new Map<BranchKey, Real>();
      for (const b of partial.tree!) {
        bl.set(b, sampleExponential(rate, rng));
      }
      return { branchLength: bl };
    },
    requiredConstraints: {},
  };
}
```

Branch lengths live in `state.history.branchLength`, not in
`state.extra`, so the term contributes via
`sampleHistoryComponents` (used by SBC and chain init), not via
`sampleInitial`.  The existing `TreeScaling` and `BranchSliding`
operators already mutate the relevant slice of
`history.branchLength`; this term adds the log-density that
anchors those moves' M-H acceptance ratio.  Until this term
lands, the chain's implicit prior on branch lengths is uniform
on positive reals, which is improper.

#### Worked example 2: skyline coalescent (term-introduced state)

```ts
function skylineCoalescent(
  opts: { K: int; NeHyperprior: ScalarPrior }
): LogTargetTerm {
  return {
    name: 'skylineCoalescent',
    stateSchema: [
      { slotName: 'skyline.Ne',           kind: 'RealArray' },
      { slotName: 'skyline.changePoints', kind: 'RealArray' },
    ],
    logProb: (state) => {
      const Ne  = state.extra.get('skyline.Ne')!.value as Real[];
      const cps = state.extra.get('skyline.changePoints')!.value as Real[];
      return skylineLogDensity(state.history, Ne, cps);
    },
    operators: [
      mvSkylineNeSlide(opts),
      mvSkylineSplitInterval(opts),
      mvSkylineMergeInterval(opts),
    ],
    sampleInitial: (rng, partial) => {
      const K  = opts.K;
      const Ne  = Array.from({ length: K },     () => opts.NeHyperprior.sample(rng));
      const cps = Array.from({ length: K - 1 }, () => /* draw from prior */ 0);
      const m = new Map<string, StateSlot>();
      m.set('skyline.Ne',           { kind: 'RealArray', value: Ne });
      m.set('skyline.changePoints', { kind: 'RealArray', value: cps });
      return m;
    },
    requiredConstraints: { ultrametric: true, tipDated: true },
  };
}

function mvSkylineNeSlide(opts): Operator {
  return {
    name: 'skylineNeSlide',
    constraints: { preserves: [
      'ultrametric', 'tipDated',
      'fixedTotalBranchLength', 'rooted', 'binary',
    ]},
    propose: (state, rng) => {
      const Ne = state.extra.get('skyline.Ne')!.value as Real[];
      const k     = Math.floor(rng() * Ne.length);
      const delta = (rng() - 0.5) * 2;
      const NeNew = Ne.slice();
      NeNew[k] = Math.exp(Math.log(Ne[k]) + delta);
      const extraNew = new Map(state.extra);
      extraNew.set('skyline.Ne', { kind: 'RealArray', value: NeNew });
      return {
        proposed: { history: state.history, extra: extraNew },
        logHR: 0,   // symmetric log-uniform step
      };
    },
  };
}
```

#### Worked example 3: relaxed clock composing with PruneGraft

This is the canonical case for the `onHistoryProposed` hook.  A
UCLN relaxed clock (per F3.4) keeps a per-branch rate slot; when
`PruneGraft` (or any topology-changing core move) introduces
new branches and removes others, the clock plugin patches its
own slot and contributes the corresponding Hastings density.
The core SPR / SPRA kernel in `mcmc.ts` stays agnostic about
which plugins are loaded.

The example as written is the **UCLN (iid lognormal per-branch
rate) case** — adjacent-branch rates are independent under the
prior, so the Gibbs-optimal auxiliary proposal is to sample new
rates from the marginal prior itself.  The autocorrelated
relaxed-clock case (Kishino & Thorne 2001; Thorne-Kishino BM in
log-rate; PhyloBayes-style autocorrelated lognormal) needs the
*conditional* prior given the rates at the surrounding endpoints
— typically the Brownian-bridge full conditional `log r_mid |
log r_parent, log r_child, t_parent, t_mid, t_child ∼
Normal(weighted mean, reduced variance)`.  The architecture is
the same; only the inner `q` changes.  See F3.4 for the
distinction.

```ts
function uclnRelaxedClock(sigma: Real): LogTargetTerm {
  return {
    name: 'uclnRelaxedClock',
    stateSchema: [{ slotName: 'clock.branchRates', kind: 'RealMap' }],
    logProb: (state) => {
      const r = state.extra.get('clock.branchRates')!.value
        as Map<BranchKey, Real>;
      let s = 0;
      for (const rate of r.values()) {
        s += logLognormalPdf(rate, /*mu=*/0, sigma);
      }
      return s;
    },
    operators: [ mvClockRateSlide(), mvClockRateSwap() ],
    sampleInitial: (rng, partial) => {
      const rates = new Map<BranchKey, Real>();
      for (const b of partial.history.tree) {
        rates.set(b, sampleLognormal(0, sigma, rng));
      }
      const m = new Map<string, StateSlot>();
      m.set('clock.branchRates', { kind: 'RealMap', value: rates });
      return m;
    },
    requiredConstraints: { tipDated: true },

    onHistoryProposed: (oldState, proposedHistory, rng) => {
      const oldRates = oldState.extra.get('clock.branchRates')!.value
        as Map<BranchKey, Real>;
      const newBranches = setDiff(proposedHistory.tree, oldState.history.tree);
      const removed     = setDiff(oldState.history.tree, proposedHistory.tree);
      const newRates = new Map(oldRates);
      let logHRcontrib = 0;

      // Reverse-move proposal density of the auxiliary rates that
      // are DESTROYED in the forward move (i.e. would have to be
      // re-sampled by the reverse SPR to recreate the removed
      // branches).  Enters logHR with a plus sign.
      for (const b of removed) {
        const rOld = oldRates.get(b)!;
        logHRcontrib += logLognormalPdf(rOld, 0, sigma);
        newRates.delete(b);
      }

      // Forward-move proposal density of the auxiliary rates that
      // are CREATED at new branches.  Enters logHR with a minus
      // sign.  Together with the +log q(removed) leg above this is
      // the standard Green (1995) rjMCMC accounting for an
      // auxiliary-variable embedding.
      for (const b of newBranches) {
        const r = sampleLognormal(0, sigma, rng);
        newRates.set(b, r);
        logHRcontrib -= logLognormalPdf(r, 0, sigma);
      }

      const patch = new Map<string, StateSlot>();
      patch.set('clock.branchRates', { kind: 'RealMap', value: newRates });
      return { extraPatch: patch, logHR: logHRcontrib };
    },
  };
}
```

The runner's `PruneGraft` operator, after sampling the new
topology, walks the registered terms and calls
`onHistoryProposed` on each, accumulating `extraPatch`es into
the proposed `state.extra` and summing `logHR` contributions
into the operator's returned `logHR`.

**Prior-cancellation property (a sanity check, not an
assumption).**  Because the UCLN auxiliary is drawn from the
*marginal prior itself*, the rate piece of the M-H ratio cancels
exactly with the target ratio the runner adds:

- Target gain from new branches: `+Σ_{b ∈ A} log p_Lognormal(r_b^new)`
- Target loss from removed branches: `−Σ_{b ∈ B} log p_Lognormal(r_b^old)`
- `onHistoryProposed.logHR` (above): `+Σ_{b ∈ B} log p_Lognormal(r_b^old) − Σ_{b ∈ A} log p_Lognormal(r_b^new)`

Sum: zero.  The acceptance probability reduces to the topology
piece alone (the core SPR's `logHR`), which is the principled
Gibbs-from-prior behaviour for UCLN.  This is exactly the
identity the per-move HR-consistency test should check, and is
the acceptance bar referenced in the F3.4 milestone.  An
autocorrelated clock with `q` = Brownian-bridge conditional
satisfies the analogous cancellation against the conditional
prior — the structural identity is the same, only the `q` and
the matching target factor change.

#### Comparison

| Property | This design (pure on first-class state) | Closure-over-state (rejected) | BEAST (stateful `Parameter`) | RevBayes (stateful DAG) |
|---|---|---|---|---|
| `ChainState` is JSON-serialisable | ✓ trivially | ✗ closures can't serialise | heavyweight Java serialisation | heavyweight DAG snapshot |
| Fork a chain (replica exchange) | structural clone of one `Map` | undefined; closures alias | `Parameter.clone()` | DAG copy |
| Term and state independently testable | ✓ | ✗ entangled | ~ (Parameter ↔ Operator coupled) | ~ (DagNode ↔ value coupled) |
| Same term reusable across multiple `ChainState`s | ✓ (stateless) | ✗ one closure = one chain | ~ (operators are state-bound) | ~ |
| Operators see whole state; joint moves clean | ✓ | awkward | ~ | DAG-mediated |
| Serialisation localised | ✓ (`SLOT_CODECS` registry) | scattered across each term | per-`Parameter` `write()` | per-`DagNode` |
| Joint moves over history + plugin state | ✓ (`onHistoryProposed` hook) | awkward | n/a (no alignment state) | n/a (no alignment state) |

RevBayes' DAG is more expressive than what we need — it caches
derived quantities and auto-invalidates on dependency changes.
Our terms read directly from `state.history` and their own
slots; we have no derived-quantity-caching problem and so we
choose the simpler design deliberately.

**Cost.** Every operator structurally clones the
`Map<string, StateSlot>`.  For realistic plugin counts (a few
dozen terms, slot values typically `Real` or `Real[]`), the
clone is < 1 µs per `propose` — negligible against an O(L²)
Forward DP per branch.

#### Registration mechanics

Plugins register at startup via a `plugins/` directory or
explicit `--plugin path/to/plugin.ts` flags.  The runner:

1. Calls each term's `sampleHistoryComponents` in deterministic
   order to compose the initial `history` (topology, branch
   lengths, alignment, sequences).
2. Calls each term's `sampleInitial` in deterministic order
   (later terms see earlier-populated slots) to compose the
   initial `extra`.
3. Validates the union of `requiredConstraints` against the
   constructed `history`.
4. Builds the operator pool from
   `core_operators ∪ ⋃term.operators`.
5. Runs MCMC.  On every `propose`:
   a. Operator returns `{ proposed, logHR }`.
   b. If `proposed.history !== state.history`, the runner
      walks registered terms with `onHistoryProposed`,
      merging `extraPatch`es into `proposed.extra` and
      summing the per-term `logHR` contributions.
   c. Computes `Δ(Σ term.logProb)` between `proposed` and
      `state`; that is the target log-ratio added on top of
      `logHR` for the M-H decision.
6. Serialises `ChainState` via `SLOT_CODECS` for trace,
   checkpoint, and replica swap.

#### Forward-compatibility status

The pure-functions-on-first-class-state architecture is
designed to land incrementally.  In rough order:

- **F1.x — `ChainState` introduction.**  Refactor
  `mcmc-runner.ts` to thread a `ChainState` by value instead
  of the current ad-hoc `History` + per-call args.  Cost:
  bounded; existing kernels already accept a `History`.
- **F1.x — first `LogTargetTerm`: `exponentialBranchLengthPrior`.**
  Lands the term machinery against a stateless example.  Closes
  the improper-prior gap on branch lengths.
- **F3.x — first non-trivial `onHistoryProposed`: relaxed clock.**
  Per-branch rates as a `RealMap` slot, with the topology hook
  resampling rates on new branches under PruneGraft / NodeSlide.
  Validates the forward-compat hook before any external plugin
  has to use it.
- **F5.5 — harden + open.**  Codify the registry, write the
  contract docs, build the BEAST XML importer, ship a worked
  third-party plugin example (Ka/Ks codon-omega) end-to-end.

Doing F1/F3 in this shape *before* opening F5.5 to third
parties ensures the contract is exercised by in-tree terms
with full test coverage before external authors depend on it.

#### Implementation notes (synthesis, 2026-06-07)

Reconciling this design with the in-tree code and the replica-ladder
parallelization plan:

- **The `onHistoryProposed` injection seam is now stubbed in code.**
  `ts/priors.ts` carries the optional `LogTargetTerm.onHistoryProposed` field
  and a pure `applyHistoryProposedHooks(terms, oldState, proposedHistory, rng)
  → { extra, logHR }` helper (walks terms in registration order, merges
  `extraPatch`es copy-on-write, sums `logHR`).  It is a **no-op for every
  current term** (none defines the hook) and is **not yet called from
  `mcmc.ts`** — the structural moves still operate on `History`, not
  `ChainState`.  `PruneGraft` / `PruneGraftAlign` carry a marked
  FORWARD-COMPAT INJECTION POINT comment at their return showing exactly where
  the call lands once they thread a `ChainState` (the F1.x refactor).
- **Hastings accounting for dimension-changing moves — RESOLVED 2026-06-07
  (test still at F3.4).**  When a move both CREATES and DESTROYS branches (SPR
  conserves the count but swaps *which* branches exist),
  `onHistoryProposed.logHR` must include the reverse move's proposal density
  of the auxiliary state it DESTROYS (e.g. the rates on removed branches),
  not only `−log q` of the auxiliary state it creates — the standard rjMCMC
  dimension-matching.  Worked example 3 above now carries both legs (`+log
  q(removed)` and `−log q(new)`), together with a prior-cancellation sanity
  check that the rate piece of the M-H ratio collapses to zero against the
  target's `Σ log p_Lognormal` contributions — the principled
  Gibbs-from-prior behaviour for UCLN, and the identity the F3.4 per-move
  HR-consistency test will check.  F3.4 also distinguishes UCLN (iid;
  marginal-prior auxiliary is Gibbs-optimal) from autocorrelated clocks
  (Kishino-Thorne and friends; the Gibbs-optimal `q` is the Brownian-bridge
  *conditional* given neighbouring rates) — same architecture, different `q`.
- **Determinism.** The hook consumes `rng`, so the runner walks terms in fixed
  registration order; RNG-replay diagnostics then reproduce augmented moves.
- **Replica ladder.** The unit the ladder carries per rung is the whole
  `ChainState` (history + `extra`), not just `History`
  (`replica-ladder-parallelization.md` caveat 9).  `onHistoryProposed` fires on
  MOVES (which change the history), never on a replica SWAP — a swap exchanges
  states/labels and leaves each history intact — so the parallel ladder design
  is orthogonal to this hook.

### F5.6 Adaptive operator scaling (S)
Per Atchadé-Roberts-Rosenthal (cf. existing
`AtchadeRobertsRosenthal2011` entry): adaptive during burn-in,
fixed after (to preserve detailed balance). Target acceptance
~0.234 for random-walk moves, ~0.44 for one-dimensional moves.
The user already adopted 0.234 for replica swap-acceptance per
`replica-ladder-and-kernel-mix-survey.md`.

### F5.7 Auto-tuning of operator weights (M)
Operator weights affect ESS-per-second (per `replica-ladder-
and-kernel-mix-survey.md` §3, the figure of merit is
`ESS_LL_per_second`). An adaptive scheme that periodically
re-allocates weight to higher-yield operators during burn-in
reduces the "tune your operators" friction.

### F5.8 IUPAC ambiguity codes and missing data (S)
Standard handling: leaf vector at an ambiguity-coded site is
the indicator over compatible residues; missing data (`-`,
`?`, `N`) is the uniform indicator (marginalises over residue).
Felsenstein-pruning handles this naturally. Verify and complete
the current code paths.

### F5.9 Codon-aware (frame-preserving) indel mode (M, ties to F2.3)
Per F2.3: indels in multiples of 3 codons; the TKF92 model is
codon-alphabet. Default-off flag, with explicit "only meaningful
for protein-coding alignments" warning.

### F5.10 Content-addressable column + tree cache (M)

_Specified by user 2026-06-10.  High-leverage infrastructure for
site-class mixtures (F2.4 +Γ, F2.5 CAT), Dirichlet-process column
clustering, and Felsenstein speedups on alignments with repeated
column content._

**Goal.**  Memoise per-column likelihoods (and other tree+column-valued
quantities) by `(tree_hash, column_hash)` so that repeated lookups
across rungs, chains, classes, and DP cluster reassignments cost
O(1) instead of an O(N_nodes · |Q|²) Felsenstein pruning pass.

**Hash design (user-specified).**

Two distinct hashes per column, both over `Map<Node, X>` shapes where
gaps are encoded by *omission* of that node's entry from the map (the
user prefers omission over an explicit gap symbol — it's faster to
construct, and the natural canonical form for any per-column subset of
nodes):

| Hash | Domain | Use |
|---|---|---|
| Column-coordinates hash | `Map<Node, SeqPos>` — which leaves/internals have a residue at which sequence position | Indel-pattern caching (which leaves have a residue here); column-equivalence for MSA-DAG operations (`ts/consensus.ts:columnKey` is a string-keyed precursor) |
| Column-data hash | `Map<Node, Character>` — what residue at each non-gap node | Substitution-likelihood caching (Felsenstein column-prob given a tree); CAT / DP-class assignment scoring |

A **tree hash** lives alongside (one per (topology, branch-length-bucket)
key — branch lengths must be quantised or hashed as float bits, see
"Branch-length sensitivity" below).

**Canonicalisation.**  All three hashes use canonical node-ID
relabelling: integers `1, 2, 3, …` assigned in a fixed traversal order
of the tree (e.g. post-order from the root, breaking ties by leaf-name
when relevant).  This makes the hash *content-addressable* — two
columns with the same residue pattern under the same tree topology
hash identically regardless of the project-specific node numbering.

**Use cases.**

1. **F2.4 +Γ rate categories** — cache `Felsenstein(tree, branch_lengths
   × γ_k, column)` per rate-category `k`.  Saves a factor of `K_γ` on
   column scoring per likelihood eval.
2. **F2.5 CAT mixtures** — per-class Felsenstein likelihoods cached
   keyed on `(tree, class_id, column)`.  DP class-reassignment moves
   become O(N_columns · K) lookups instead of full recomputes.
3. **Dirichlet-process column clustering for coevolution** — per the
   user's prior work in `~/tkfdp`, sample column-class assignments
   under a DP prior, with per-(class, column) likelihoods cached by
   (tree, column-content) hash.  Cluster splits/merges reassign
   columns between classes; the cache makes the proposal step O(1)
   per column.
4. **Within-chain Felsenstein speedup** — biological alignments
   commonly have many identical or near-identical columns (conserved
   sites, all-gap columns at insertion-flap boundaries).  Caching
   collapses those to a single computation per (tree, column).
5. **Stepping-stone + replica exchange** — multiple chains / β values
   visit the same (tree, column) pairs frequently when the data
   dominates; cache hits cut the per-rung cost.

**Branch-length sensitivity.**  Likelihoods depend on continuous
branch lengths.  Two design options:

- **(a) Quantise** branch lengths into a small number of bins per branch
  (e.g. log-scale buckets ~10⁻³ apart) before hashing; cache entries
  share across bins.  Lossy but fast.
- **(b) Bit-exact** branch-length hashing (float bits in IEEE 754).
  Lossless; cache hits only when the chain returns to identical
  numerical state.  Lower hit rate but no approximation.

The user's prior `tkfdp` work uses option (b) — exact branch-length
keys are fine when the chain stays on a discrete grid of operator
proposals.  Default to (b); offer (a) as a `--cache-quantise <bins>`
flag for users who prefer the speedup.

**Invalidation.**  Cache slots are keyed by tree-hash so any topology
or branch-length change invalidates only the entries for the previous
tree.  Substitution-model parameter changes invalidate the substitution
slice but not the indel slice (separate hash spaces).  An LRU eviction
policy with a configurable budget bounds memory.

**Implementation order.**

1. `ts/cache/canonical-hash.ts` — `canonicaliseTree(tree, root) →
   { canonicalTree, nodeIdMap }`; `columnCoordsHash(map, nodeIdMap)`;
   `columnDataHash(map, nodeIdMap)`; `treeHash(canonicalTree,
   branchLength, mode)`.  Pure, no side effects.  Use a fast non-
   cryptographic hash (xxhash, FNV-1a, or just multiplicative
   string-hash) — security isn't a concern, only collision rate.
2. `ts/cache/column-cache.ts` — `ColumnCache<V>` map class with LRU
   eviction.  Generic over the cached value `V` (column log-prob,
   per-class breakdown, etc.).  `lookup(treeKey, columnKey) → V | undefined`,
   `store(treeKey, columnKey, value)`.
3. **Felsenstein wrapper**: `ts/felsenstein.ts: ColumnLogProb` gains
   an optional `cache` parameter; when set, look up before computing,
   store after.
4. **Validation**: a parity test — Felsenstein with cache disabled
   matches Felsenstein with cache enabled to bit-equality on a chain
   trace.
5. **Benchmark**: end-to-end ESS/sec on a fixture with many duplicate
   columns; expect a sizeable speedup (factor depends on alignment).

**Effort tier.**  M (~ 2–3 PM).  The hash + cache plumbing is small;
the integration with Felsenstein + benchmark validation is the bulk
of the work.

**Dependencies.**  F5.5 Stage 2 (extra-state tracking) — cache itself
lives outside `ChainState` (it's a run-scoped accelerator, not chain
state), but if the cache surface area grows to include
parameter-conditioned slices (per-class likelihoods), those slices
will be keyed off term-extra-state slot values that already round-trip
via Stage 2.

**Validation criteria.**

- Bit-exact equivalence with the no-cache code path on a chain trace
  (sufficient correctness; the cache is a memoiser, not an
  approximator — option (b) above).
- Measured ESS-per-second speedup on a representative dataset with
  duplicated columns (e.g. 100-leaf 16S rRNA where conserved positions
  dominate).
- Prior-art parity: column likelihoods match those produced by the
  user's `~/tkfdp` cache on overlapping inputs (sanity check that
  canonicalisation conventions agree).

**Effort tier.** XL (≈ 12–24 PM). The ports alone are L each;
plugin system is L; the rest are S–M.

**Dependencies.** F1 (CLI/config first). F2/F3 only loosely:
ports must keep up with new models, but the porting strategy can
be "port the kernel, add models incrementally". F5.4 (plugins) has
no dependency and could move earlier if a contributor needs it.

**Validation criteria.**
- JAX port matches TS to 1e-5 in log-likelihood across the
  full oracle fixture set.
- Rust port matches TS to 1e-9 in deterministic functions.
- Rust → WASM build runs in the browser on the existing
  evolmoves website fixtures (browser-native demo is a
  marketing asset, not a research deliverable).
- A worked plugin example (Ka/Ks codon-model parameter, full
  with proposal kernel) registers cleanly and produces
  posterior estimates matching a hand-coded version.
- ESS-per-second improvement of ≥ 10× on the 8-leaf DNA fixture
  vs the current TS implementation, on a single GPU.

---

## 7. Phase F6 — Polish, GUI, validation campaigns

**Goal.** Reduce the activation energy for a new user to "I want to
use EvolMoves on my data" from "read the LaTeX, understand the
operator framework, write a config from scratch" to "click here,
upload your FASTA, get an answer".

### F6.1 GUI strategy (decision point — RESOLVED 2026-06-11)

Decision: **EvolPlans** — a web-based dashboard that grows from a
static config-builder (v1) into a live in-browser chain monitor (v2)
into a checkpoint-edit-resume workflow (v3).  Full proposal:
`doc/plans/evolplans-dashboard.md`.

**Architectural strategy:** EvolPlans is a panel-based UI that
produces an `evolmoves rerun`-compatible manifest.json — the BEAST
XML equivalent.  The manifest is the single canonical artifact
(matches F1.3 framing); no proprietary save format.  Plugin discovery
is via per-plugin `PluginDescriptor` metadata, so third-party plugins
appear in EvolPlans without per-plugin dashboard code.  A simple
read-only MSA + tree view is just one of the plugin panels (not a
separate tool).

**Tiered roadmap:**
- **v1 — BEAUti-faithful.**  Static config-builder.  Walk panels,
  download manifest, run separately via CLI.  ~2000 LOC frontend,
  ~80 LOC TS-backend.  M-tier (≈ 4–8 PM).
- **v2 — In-browser launcher + live dashboard.**  WASM engine runs
  chains in the same tab; trace plots / ESS / per-op acceptance
  rates update live.  +500 LOC.  S-tier (≈ 2–3 PM) incremental.
- **v3 — Checkpoint-edit-resume.**  Pause running chain, see observed
  per-op rates, edit operator weights, resume from checkpoint.
  Branch-and-keep workflow; `editLog` field in the manifest records
  the edits for reproducibility.  Marquee feature — no competing
  Bayesian phylo tool offers it.  +1000 LOC.  M-tier (≈ 3–5 PM)
  incremental.  Leverages F1.3 snapshot/resume + F5.5 extension F
  adaptation hook.

Sequencing: v1 lands after F1.6 manifest schema extension + ≥3
plugins with descriptors.  v2 lands after v1 has user traction.  v3
lands after v2 has stabilised.  Remote-run-submission backend (AWS /
cluster orchestration) is a separate post-v3 workstream, NOT a tier.

**Validation criteria:**
- v1: BEAST-tutorial-parity demo (H5N1 phylogeography through
  EvolPlans → posterior match within MC noise).
- v2: posterior from a v2-driven chain bit-identical (within MC
  noise) to the same manifest run via CLI engine.
- v3: pause-resume-without-edit produces bit-identical trajectory to
  the unpaused chain (F3.2 bit-identicality pattern).  `editLog`
  replay via `evolmoves rerun` reproduces the edited-chain posterior
  bit-identically.  Operator-weight edits don't bias the eventual
  posterior (verify on simulated ground-truth fixture).

### F6.2 Documentation (S–M)
- **Tutorials** for the standard use cases (DNA + GTR+Γ,
  protein + LG+C20, FBD divergence-time, virus phylodynamics
  with Skygrid, HIV envelope codon-model selection); each a
  Jupyter notebook + config in `examples/`.
- **API docs** via TypeDoc (configured) + auto-extracted spec
  from the LaTeX (`CLAUDE.md` cross-reference table is the seed).
- **Methodology paper** describing the joint-inference advantage,
  positioned against BEAST / BAli-Phy / StatAlign.

### F6.3 Real-world validation campaigns (M)
Beyond `experiments/baselines/` — pick 2–3 published Bayesian
phylogenetic analyses and reproduce end-to-end (BEAST tip-dated
virus; BAli-Phy joint-inference reanalysis; PhyloBayes CAT if
F2.5 lands). Solicit collaboration with a working
phylogeneticist for each.

**Effort tier.** M (≈ 4–8 PM).

**Dependencies.** Everything above.

**Validation criteria.**
- A new graduate student can install EvolMoves and produce a
  publishable phylogeny in under 4 hours from the tutorials.
- At least one published reanalysis where EvolMoves agrees with
  / improves upon the original.

---

## 8. Gap analysis per competitor

### 8.1 vs BEAST 2

| Capability | EvolMoves status | Closes in |
|---|---|---|
| Time-trees, calibration, tip-dating | absent | F3 |
| Relaxed clock (UCLN, random local) | absent | F3.4 |
| FBD, Yule, birth-death priors | absent | F3.1 |
| BEAGLE-backed GPU likelihood | absent | F5.1 (own GPU stack) / F5.3 (BEAGLE opt-in) |
| BEAUti GUI | absent | F6.1 |
| Tracer-compatible `.log` files | absent | F1.2 |
| BEAST XML import | absent | F1.1 |
| Mature codon, partition, model suite | absent | F2 |
| **Joint indel + alignment inference** | **present** | — (existing advantage) |
| **Alignment uncertainty in output** | **present (joint MCMC)** | F4.2 surfaces it |

**BEAST is the dominant Bayesian phylogenetic platform.** EvolMoves'
distinctive value vs BEAST is the principled indel model + joint
alignment inference. BEAST cannot give honest alignment uncertainty
because it conditions on a fixed input alignment; this is the
positioning we lead with.

### 8.2 vs BAli-Phy (Redelings & Suchard)

| Capability | EvolMoves status | Closes in |
|---|---|---|
| Joint MCMC over tree + alignment | **present** | — (the central feature; existing parity) |
| Mature substitution-model suite (codon, etc.) | absent / partial | F2 |
| Time-trees, dating | absent | F3 |
| Tracer-compatible output | absent | F1.2 |
| GPU acceleration | absent | F5.1 |
| BAli-Phy command compatibility | absent | F1.2 (output side) |
| Real-data benchmark validation | absent | F4.5 |
| Modern type-checked codebase | **present (TypeScript + strict)** | — (advantage in maintainability) |
| Plugin / extensibility | absent | F5.4 |

**BAli-Phy is the closest competitor by methodology.** It does joint
inference, has been validated extensively, and has codon models
and selection inference (Redelings 2014). EvolMoves' positioning vs
BAli-Phy is: (a) modern stack (TypeScript + JAX/Rust ports +
GPU vs BAli-Phy's mature C++), (b) cleaner LaTeX-first spec,
(c) extensible plugin system, (d) web-deployable via WASM.
BAli-Phy will win on "decades of testing" for years; we win on
"contributor-friendly architecture".

### 8.3 vs RevBayes (Höhna et al.)

| Capability | EvolMoves status | Closes in |
|---|---|---|
| Graphical model specification (Rev DSL) | absent | F5.4 (decision: TS/JSON API vs Rev DSL clone) |
| Wide model menu (substitution, demographics) | absent / partial | F2, F3.1 |
| Robust model-comparison via stepping-stone | absent | F4.4 |
| Joint indel-alignment inference | **present** | — |
| Time-trees with FBD | absent | F3 |
| GUI | absent | F6.1 |
| Mature ecosystem (tutorials, papers) | absent | F6 |

**RevBayes is the new-generation tool focused on flexibility.** Its
Rev DSL is genuinely powerful for users who specify exotic models,
and it has overtaken MrBayes in many "I want to customise the
model" niches. EvolMoves' plugin system (F5.4) is the analog;
the decision-point is whether to clone Rev DSL syntax or stay
TS/JSON.

### 8.4 vs MrBayes

| Capability | EvolMoves status | Closes in |
|---|---|---|
| Mature, stable, widely deployed | absent | F6.3 (validation campaigns) |
| BEAGLE-backed GPU | absent | F5.1 / F5.3 |
| Standard model menu | absent / partial | F2 |
| Auto burn-in, multi-chain MCMC, swap criterion | partial (replica-exchange exists) | F1.4 + existing |
| Convergence diagnostics | partial | F1.4 |
| Joint indel-alignment inference | **present** | — |

**MrBayes is the textbook choice for taught Bayesian phylogenetics.**
Its position is the conservative middle-ground tool; we won't
displace it on stability, but we beat it conceptually on
alignment uncertainty (it conditions on a fixed alignment) and
on time-trees + relaxed clocks (BEAST territory it lags on).

### 8.5 vs PhyloBayes (Lartillot et al.)

| Capability | EvolMoves status | Closes in |
|---|---|---|
| CAT site-heterogeneous mixture | absent | F2.5 (optional / scope-flexible) |
| Long-branch attraction robustness | partial (CAT is the field's answer) | F2.5 |
| Deep phylogeny (animal/plant/fungal phyla) | absent | F2.5 + F6.3 |
| Joint indel-alignment | **present** | — |
| Time-trees | absent | F3 |
| Mature ecosystem | absent | F6 |

**PhyloBayes has a real moat on CAT.** Their site-heterogeneous
mixture is the field's standard for resolving deep evolutionary
divergences where homogeneous LG/JTT models fail (long-branch
attraction). Without F2.5, EvolMoves is not competitive for
deep-phylogeny applications.

---

## 9. Strategic narrative (the elevator pitch)

When a phylogeneticist evaluates a new Bayesian inference tool,
they're trading away years of accumulated BEAST/BAli-Phy/MrBayes
expertise, tutorial libraries, and validation papers. The new
tool has to offer something the incumbents can't. EvolMoves'
distinctive value, articulated after F1–F6, runs:

**One: joint inference with honest alignment uncertainty.** BEAST
and MrBayes treat the input MSA as fixed truth, even though every
phylogeneticist knows it isn't. BAli-Phy and StatAlign attempted
joint inference but never reached BEAST-level model breadth.
EvolMoves combines joint inference (à la BAli-Phy) with the model
suite and divergence-time machinery (à la BEAST). The consensus
alignment with per-column reliability (F4.2) is the deliverable
that no other tool can produce honestly.

**Two: a modern, type-checked, contributor-friendly codebase.** The
LaTeX-first specification + TypeScript reference + JAX/GPU port
+ Rust/WASM CPU build means every algorithmic claim has a
machine-checked counterpart, and every model addition has a
clean path through the pipeline. BAli-Phy's C++ and BEAST's Java
are both mature but unwelcoming; the EvolMoves plugin system
(F5.4) lowers the bar for adding new models from "modify the
core" to "write a 200-line plugin".

**Three: web-deployable via WASM.** A Rust→WASM build means
small phylogenetic analyses (under a few minutes of compute)
can run client-side in the browser, with no installation. This
is genuinely new for the field — no Bayesian phylogenetic
inference tool today does this.

**Four: principled indel model, not affine gaps.** TKF92 and its
GGI extensions are real evolutionary models, with the proposal
kernels (`AlignSubtree`, `PruneGraftAlign`) and tempering
machinery validated against an external transducer oracle
(Machine Boss) to ≥ 7 decimals of precision on small fixtures.
The alignment "treatment" is principled, not heuristic.

**What EvolMoves cannot credibly do as well as the incumbents
even after the full roadmap:**

- **Decades of testing.** BEAST has fifteen years of
  user-discovered bugs fixed. We won't have that body of evidence
  for years.
- **Mature specialised models.** RY recoding, CAT-GTR, doublet
  RNA models, amino-acid recoding — many take years to implement
  well. We'll have GTR+Γ+I, codon M0/M1a/M2a, LG/C10/C20; not
  everything PhyloBayes does.
- **GUI familiarity.** BEAUti is decades old. A great web GUI
  still faces activation cost.
- **Cited validation.** F6.3 starts building it; only time
  accrues it.

The honest pitch: *EvolMoves is the right choice today if you
care about indels and alignment uncertainty; it will be the right
choice for standard cases over the 3–5 year roadmap; don't
abandon BEAST for tip-dated SARS-CoV-2 until F3 lands and is
validated.*

---

## 10. Decision points / open questions

These are choices the user has to make explicitly; the plan
above states recommendations but the user's input may revise
the trajectory.

### 10.1 Plugin system DSL: BEAST XML vs RevBayes Rev DSL vs TS/JSON API?
Recommendation: **TS/JSON API primary, BEAST XML importer as
adoption ramp.** Minimises scope (no interpreter), keeps the
codebase consistent, and lets BEAST users bring configs. A Rev
DSL clone is seductive but multi-PM and adds nothing for users
who don't already think in Rev. **Question**: how much weight
on "BEAST refugee ergonomics" vs "TS-native consistency"? If
the former wins, F5.4 becomes L → XL.

### 10.2 BEAGLE integration?
Recommendation: **self-hosted on JAX/WebGPU/WASM** per the
reference-algorithm mandate; `--likelihood-backend=beagle` as
low-effort opt-in (~1 PM). Requiring BEAGLE means a C-library
dependency, its own build/version management, and a non-WASM
backend (precluding F5.2's web-deploy story). **Question**: is
the "BEAGLE-compatible" sticker worth the build-system
complexity? If yes, F5.3 becomes M (~2–3 PM).

### 10.3 Unified config format vs format-per-competitor?
Recommendation: **one unified YAML/JSON config**, plus a
one-way BEAST XML import path. Avoids format-translation hell.
**Question**: should we also *export* BEAST XML and MrBayes
block format for users who want to run the same model in
multiple tools? Each adds ~1 PM to F1.2.

### 10.4 GUI strategy
Recommendation: **web app at evolmoves.org leveraging the WASM
build (F5.2)**. Genuinely novel for the field; BEAUti-clones
are common and don't differentiate. **Question**: is web-deploy
a priority, or "no GUI, just good docs" (S)? Web-app is M–L.

### 10.5 BEAST `Operator` taxonomy: clone or rename?
BEAST has a large `Operator` hierarchy (SubtreeJumpOperator,
WilsonBaldingOperator, ScaleOperator, UpDownOperator, …).
Recommendation: **map the essential 10–15 operator types
directly; invent fresh names for the rest.** The user is the
expert here. **Question**: match BEAST names exactly for
adoption, or freedom to rename (e.g. `BranchSliding` is clearer
than `UniformOperator(branchLengths)`)?

### 10.6 CAT vs CAT-Poisson vs no CAT?
F2.5 is large; PhyloBayes' moat is real. Options: full CAT
(XL), CAT-Poisson (L, captures most empirical gain), no CAT
(recommend PhyloBayes). **Question**: is deep phylogeny
(animals, fungi, plants at phylum level) a target use case, or
are we focused on within-species / divergence-time / virus /
alignment-uncertain use cases?

### 10.7 Time-trees vs subs/site as the default mode
F3 introduces time-trees as a parallel mode. **Question**:
default to time-trees (BEAST convention; what most 2026
phylogeneticists want) or subs/site (BAli-Phy / current
EvolMoves convention)? UX call depending on target audience.

---

## 11. Prioritisation heuristic (~100 words)

Given finite engineering time, build *in the order that
maximises adopters per PM invested*. Three rules:

1. **Ship F1 before anything else.** A tool that can't read NEXUS,
   write `.log` for Tracer, or be `rerun config.yaml` is not
   usable, regardless of how good the kernel is. F1 takes ~ 8 PM
   and is the single most adoption-leveraged spend.
2. **F2 substitution-model breadth and F4.2 alignment-consensus
   come next**, in parallel if possible. Models unblock use
   cases; consensus alignment is the distinctive output story.
3. **F5 ports, F3 time-trees, F4.4 marginal-likelihood, and F6
   polish are roughly tied** for next-priority and should be
   ordered by which user (collaborator, reviewer, grant) is
   making the loudest request.

If the user only gets two years of focused work: aim for F1
+ F2 (GTR + Γ + LG + codon-M0) + F4.2 + F5.2 Rust/WASM. Skip
F3 (time-trees) and tell users to use BEAST until F3 lands.
This delivers a defensible "joint-inference alternative for
non-time-tree analyses" — the minimum viable product.

---

## 12. Cross-references to existing planning

| This plan section | Existing-plan reference | Relationship |
|---|---|---|
| F1.5 (oracle harness extension) | `experimental-plan.md` §2.2 | Extends the same harness to GTR + protein. |
| F2.4 (rate heterogeneity) | none | Net-new. |
| F3 (time-trees, relaxed clock) | none | Net-new. |
| F4.2 (consensus alignment) | `experimental-plan.md` §3.2 | Extends the BAliBASE benchmark with FSA-style output. |
| F4.4 (marginal likelihood) | none directly; reuses replica-exchange infrastructure | Stepping-stone needs power-posterior chains, which already exist. |
| F5.1 (JAX port) | `jax-port.md` entire | Cites and adopts. |
| F5.2 (Rust → WASM port) | `rust-port.md` entire | Cites and adopts. |
| F5.5 (adaptive operator scaling) | `replica-ladder-and-kernel-mix-survey.md` §1bis | Adopts the same 0.234-target heuristic. |
| F6.3 (validation campaigns) | `experimental-plan.md` §3.2 | Expands beyond BAliBASE. |

The plans are mutually supporting: `experimental-plan.md`
verifies the kernel; this plan extends the platform; the JAX
and Rust port plans translate the kernel; the tempering survey
tunes the operator mix; this roadmap is the umbrella that
schedules all of them together.

---

## 13. Bibliography notes (verify before pinning)

Citations referenced in the plan, to be added to
`doc/tex/refs.bib` only after the global citation rule is
satisfied (fetch paper, find quote, store in `note`). All have
been confirmed to exist; only the supporting-quote step remains.

| Proposed key | Paper |
|---|---|
| `NovakEtAl2008` | Novák, Miklós, Lyngsø, Hein 2008, *Bioinformatics* 24(20): 2403–2404, "StatAlign". |
| `LunterEtAl2005` | Lunter, Miklós, Drummond, Jensen, Hein 2005, *BMC Bioinformatics* 6:83, "Bayesian coestimation of phylogeny and sequence alignment". |
| `HermanEtAl2015` | Herman, Novák, Lyngsø, Szabó, Miklós & Hein 2015, *BMC Bioinformatics* 16:108 (DOI 10.1186/s12859-015-0516-1), "Efficient representation of uncertainty in multiple sequence alignments using directed acyclic graphs". |
| `HolmesDurbin1998` | Holmes & Durbin 1998, *J Comput Biol* 5(3): 493–504 (DOI 10.1089/cmb.1998.5.493), "Dynamic programming alignment accuracy". |
| `BradleyEtAl2009` | Bradley et al. 2009, *PLOS Computational Biology* 5(5): e1000392, "Fast statistical alignment". |
| `AyresEtAl2012` | Ayres et al. 2012, *Systematic Biology* 61(1): 170–173, "BEAGLE". |
| `XieEtAl2011` | Xie, Lewis, Fan, Kuo, Chen 2011, *Systematic Biology* 60(2): 150–160, "Improving marginal likelihood estimation". |
| `VatsKnudson2021` | Vats & Knudson 2021, *Statistical Science* 36(4), "Revisiting the Gelman–Rubin Diagnostic". |
| `HeathHuelsenbeckStadler2014` | Heath, Huelsenbeck, Stadler 2014, *PNAS* 111(29): E2957–E2966, "The fossilized birth-death process". |
| `DrummondEtAl2006` | Drummond, Ho, Phillips, Rambaut 2006, *PLOS Biology* 4(5): e88, "Relaxed phylogenetics and dating with confidence". |

Existing `refs.bib` entries re-used unchanged:
`RedelingsSuchard2005/2006/2007`, `Redelings2014/2021`,
`HolmesBruno2001`, `WestessonEtAl2012`, `RedelingsEtAl2024`,
`AtchadeRobertsRosenthal2011`, `HukushimaNemoto1996`,
`ThorneEtAl91/92`, `Holmes2017/2020`, `green1995reversible`,
`Durbin98`, `MolerVanLoan2003`, `DormandPrince1980`.

---

## Appendix A. Phase-by-phase deliverable matrix

| Phase | New files / dirs | Modified subsystems | Net-new TS modules (approx) |
|---|---|---|---|
| F1 | `ts/io/nexus.ts`, `ts/io/beast-xml.ts`, `ts/diagnostics/multivariate-rhat.ts`, `experiments/oracle/cases/gtr_*.json` | `cli/evolmoves.ts`, `mcmc-runner.ts` (error handling), `diagnostics.ts` | 4–6 |
| F2 | `ts/substmodels/gtr.ts`, `ts/substmodels/codon.ts`, `ts/substmodels/rate-het.ts`, `ts/substmodels/partition.ts`, `ts/substmodels/cat.ts` (optional) | `submat.ts`, `mcmc.ts` (likelihood), `felsenstein.ts` (rate categories) | 6–10 |
| F3 | `ts/treepriors/yule.ts`, `ts/treepriors/birth-death.ts`, `ts/treepriors/fbd.ts`, `ts/treepriors/coalescent.ts`, `ts/treepriors/masco.ts`, `ts/clock/relaxed.ts`, `ts/calibration.ts`, `ts/timetree.ts`, `ts/phylogeo/trait-ctmc.ts` | `history.ts` (timetree mode + `leafAnnotations?` field), `mcmc-runner.ts` (new operators) | 10–14 |
| F4 | `ts/posterior/mcc.ts`, `ts/posterior/consensus-align.ts`, `ts/posterior/post-pred.ts`, `ts/posterior/stepping-stone.ts`, `experiments/baselines/Snakefile` | `cli/evolmoves.ts` (new subcommands) | 4–6 |
| F5 | `jax/evolmoves_jax/*` (per `jax-port.md`), `rust/evolmoves-*/*` (per `rust-port.md`), `ts/plugins/*` | `mcmc-runner.ts` (adaptive scaling, plugin loading) | 4–8 TS + JAX + Rust crates |
| F6 | `web/*` (web app), `docs/tutorials/*`, `examples/*` | docs (TypeDoc), CI (web build) | 0–2 TS |

Net-new TS modules total: ~30–50 across the full roadmap.
JAX and Rust ports are tracked by their own plans.

---

End of plan.
