# EvolMoves roadmap — the single forward-looking plan

> ⇒ **Sequencing is now governed by `doc/plans/rust-endgame.md` §6.** That plan is the active
> programme (Rust-native for everything below the web layer, no capability losses); read an item
> here only through its §7 mapping table, and take the next increment from §6.

**What this is.** The one living roadmap for EvolMoves / EvolBrew: a "where everything
stands" feature-status snapshot plus the remaining work, organised by stream. It is the
successor to and **supersedes five older planning docs**, now archived (linked below for
their history and design rationale):

- `doc/archive/competitive-platform-roadmap.md` — the former master roadmap + its §0bis
  ✓/~/✗ feature-status audit table (folded in below, §2).
- `doc/archive/evolbrew-roadmap.md` — the EvolBrew web-UI + ledger backlog.
- `doc/archive/evolbrew-agentic-interface.md` — the agentic vision, six-layer design,
  build order, and two-host scoping.
- `doc/archive/foundational-work-plan.md` — the BEAST-compatibility / BEAST-fast-mode /
  MCP-registry sequencing plan.
- `doc/archive/post-webgpu-experimental-plan.md` — the correctness / mixing / BAliBASE
  experimental campaign.

**What this is NOT.** The detailed *design/implementation* plans still live in
`doc/plans/` and are linked from the streams below as the "how" — this roadmap points to
them rather than restating them:
`compatibility-by-default.md`, `plugin-registry.md`, `wasm-everywhere.md`,
`dp6b-annealed-repair.md`, `parametric-models-alphabets-proposal-init.md`,
`nn-kernel-kickoff.md`, `aws-execution.md`, `replica-ladder-and-kernel-mix-survey.md`,
`experimental-plan.md`, and the tier port plans `rust-port.md` / `webgpu-port.md` /
`jax-port.md`. The definitive algorithmic spec remains `doc/tex/main.tex` (+ the
quarantined `phylodynamics.tex` / `substitution.tex` / `nn-kernel.tex` / `batch-reattach.tex`
appendices). Current shipped-status truth source: `CLAUDE.md` "Current state".

_Last updated 2026-09-27._

---

## 1. Reading this document

- **§2 Feature-status matrix** — the folded audit table, one row per feature, ✓/~/✗/⊘,
  updated to current shipped reality. This is the snapshot.
- **§3 Remaining work, by stream** — every open item as a concise line (what + rough
  priority/size + a pointer to its detail doc). Comprehensive: this replaces the backlog
  content of all five archived docs.
- **§4 Living-doc note.**

Status codes: **✓** done · **~** partial · **✗** not started · **⊘** wontfix/dropped.
Sizes: S (small) · M · L · XL.

---

## 2. Feature-status matrix (folded §0bis, updated 2026-07-09)

Evidence cells are condensed to a status + a pointer; the full per-feature detail lives in
`CLAUDE.md` "Current state" and (for history) `doc/archive/competitive-platform-roadmap.md`.

### F1 — Foundational correctness, I/O, reproducibility

| Feature | Status | Evidence / pointer |
|---|---|---|
| F1.1 NEXUS / BEAST-XML / Newick-meta / FASTA readers | ✓ | `ts/io/{nexus,beast-xml,newick-meta}.ts`; `parseFasta`. |
| F1.2 Output writers (Tracer `.log`, TreeAnnotator `.trees`, BAli-Phy MAP, MrBayes `.t`/`.p`) | ✓ | `ts/io/writers.ts`. Export round-trip hardening still open (§3 BEAST). |
| F1.3 Silent-failure elimination + `manifest.json` + `launch` | ✓ | strict-moves + `errorCounts`; `RunManifest` + `evolmoves launch`; calibrated weights paths are absolute for cross-directory replay (`cli-manifest-weights.test.ts`). |
| F1.3 Seed-swept replicates as first-class CLI mode | ~ | multi-seed `--chains` (ASDSF autopilot) shipped; per-seed replicate-OUTPUT mode still in experiment harnesses. |
| F1.4 ESS / R̂ / ASDSF / multivariate-R̂ / Geweke auto-burn-in / topology-trace ESS / autopilot | ✓ | `diagnostics.ts`; `mcmc --auto` / `--target-ess`. (Was the M1 experimental item — now shipped.) |
| F1.5 TKF92 oracle harness + 4-leaf SBC | ✓ | bl-saturation + mixing closures. |
| F1.5 GTR oracle case | ~ | GTR term DB-validated; a dedicated `*gtr*` oracle fixture + (ρ,π) SBC still TODO. |
| F1.6 Per-leaf annotation data plumbing | ✓ | `History.leafAnnotations` + `--leaf-annotations`/`--dates`; survives History ops. |
| **F1.7 Electric Monk Mode** (fixed-alignment / take-the-alignment-on-faith profile — gaps-as-missing-data + indel-off; NOT BEAST-specific) | ✓ | **PLUGIN RE-ARCHITECTURE SHIPPED (2026-07-10, task #35).** Name (Ian, 2026-07-10): Douglas Adams' Electric Monk was built to believe things so you didn't have to — a phylo program that fixes the MSA believes it on faith, so BEAST is just the most famous believer. The old 3 ad-hoc core seams are REPLACED by composable declarative machinery: (1) an `ownsIndel` `FactorPluginDescriptor` `electric-monk` (`ts/factor-registry.ts`) whose `electricMonkIndelTarget()` (`ts/substmodels/electric-monk.ts`) registers an `indel-pairhmm` override → constant `logIndel=0` (base TKF92 pair-HMM never built; auto mutually-exclusive with `--mixfrag`/`--sample-indel`/`--summed-out-msa`/MixDom via `checkFactorExclusivity` + `validateComposition`; composes with any substitution owner GTR/CAT/+Γ/+I/codon); (2) declarative `PluginDescriptor.ingestGapsAsMissing?` (gaps→wildcard; consumed in `ts/evolbrew/build-run.ts`); (3) declarative `PluginDescriptor.disablesMoves?` (= `ELECTRIC_MONK_DISABLED_MOVES`; applied in `ts/run-analysis.ts`); (4) a rectangular-alignment precondition (ingest-time, `assertRectangularFixedAlignment`). Owns `--electric-monk` (primary); `--beast-mode` kept as a documented back-compat alias (`normalizeElectricMonkAlias`, old manifests unchanged). ★ bit-exact Felsenstein-only gate (`electric-monk-felsenstein.test.ts`) + descriptor-driven move-disable membership pin (`electric-monk-moves.test.ts`) + tree-sampler DB gate (`_stat_db_electric_monk_topology.test.ts`). **Remaining:** Phase 2 incremental dirty-node CLV cache in `felsenstein.ts` (the real BEAST-parity speed lever; a SEPARATE follow-up). Fixed-input connectivity and tree-less gaps-as-missing are covered by the independent JC69 oracle in `electric-monk-input.test.ts` (2026-09-08). §3.7. |

### F2 — Model breadth: substitution, indel, site classes

| Feature | Status | Evidence / pointer |
|---|---|---|
| F2.1 GTR (DNA + protein), exch/freq sampling | ✓ | `ts/substmodels/gtr.ts`; unit-rate-normalized default (#163). |
| F2.2 Protein matrices (LG/JTT/WAG/Dayhoff/mtREV/HIVb/HIVw + `+F`) | ✓ | `ts/io/protein-matrices.ts`. |
| F2.3 Codon models (empirical ECM + parametric ω) | ✓ | KGH07 ECM + prefix-code alphabet + Goldman-Yang M0. |
| F2.4 +Γ rate categories, +I | ✓ | `ts/substmodels/{gamma,invariable}.ts`. |
| F2.5 CAT (PhyloBayes-style DP site mixture) | ~ | CAT-Poisson SHIPPED + DB-validated (`--sample-cat`), co-samples the alignment via the born-only column repair (`\secref{cat-moving-align}`) + topology (`\secref{cat-topology}`) + CAT-GTR (`\secref{cat-gtr}`) + the data-informed profile move (`\secref{cat-datainformed-profile}`, `--weight-cat-profile-informed`, DB-gated `_stat_db_cat_informed_profile`). Remaining: cross-eval per-(column,class) cache (⊘ deferred — perf only, F5.10). §3 Substitution. |
| F2.5b DP column clustering / coevolution (cap-2 Potts + cap>2 dynfield) | ✓ | `--sample-tkfdp` / `--sample-dynfield`; archetype-DP + Γ+I + Jain-Neal split-merge, DB+SBC. Named deferrals (adaptive-τ, multi-sweep JN, etc.) in `CLAUDE.md`. |
| F2.6 Partitioned models | ✓ | Locus partitions via `--shared-tree` (F2.8). Within-locus category partitions: `--partition` (given-label per-column selector; `ts/substmodels/partition-rate.ts`, `\secref{partitionrate}`) — per-category relative rate (linked-rate), OR `--partition-model unlinked-gtr` (each category its OWN GTR frequencies + exchangeabilities, `\secref{partitionunlinked}`). DB-gated (`_stat_db_partition_unlinked`). Per-partition model selection SHIPPED (F2.7 `--partition`). Remaining (named): per-category +Γ shape α_k. |
| F2.7 ModelFinder-style model-selection sweep | ✓ | `evolmoves model-finder <msa> [--ic aic\|aicc\|bic]` (`ts/model-finder.ts`): fits a menu (nucleotide JC69/K80/HKY85/GTR, protein LG/WAG/JTT/Dayhoff) × {base, +G, +I, +I+G} on a fixed BioNJ guide tree by coordinate-golden-section ML, ranks by IC. Empirical π (+F), n = #sites. Prints ranked table + winner; `--emit-model` writes a winner hint. **`--partition codon\|<ranges>` selects a best model+scheme PER partition SHIPPED** on one shared guide tree (IQ-TREE-style); combined IC = Σ per-partition IC; reduces bit-for-bit to the single-partition sweep. Tests: `model-finder.test.ts` (recovery + IC pins + per-partition reduction/assignment/recovery) + `cli-model-finder.test.ts` (e2e incl. `--partition`). §3 Substitution. |
| F2.8 Multi-family / hierarchical fitting | ~ | **TypeScript only.** Engine + both linkage modes + cross-family override-sharing + parallel `FamilyWorkerPool` (`--family-workers`, uncoupled path, byte-identical) + `--shared-tree` × PER-FAMILY override-plugin compose (per-locus `--sample-gy-omega`; POOLED overrides + override×topology-moves stay guarded) SHIPPED **in TS**. ★ **RUST: `--families` SHIPPED 2026-12-19/20** (F-1 the UNCOUPLED cut, F-4 coupled shared-INDEL, F-5 coupled shared-GTR with BOTH of its movers), each byte-identical to the reference on `-o` AND the full trace; gate `ts/__tests__/native-cli-families.test.ts` (23). ⚠ The earlier "RUST: 0% ported" line is RETIRED — it had also gone stale in four W12/W5 register rows, one of which was hiding an already-ported subject (`engine/linkage.rs`). ⬜ STILL REFUSED natively, each by name and none of them effort: the COUPLED `--sample-cmixture` path (its shared state is a per-class profile set, so the pooled conditional is a different object), a rate mixture on a coupled `--gtr` run (the mixture's LINKAGE question), `--family-workers` (the native driver is SERIAL — a PARALLELISM gap only, re-sized XL→S, and a serial run samples the same chains). ★★ **`--shared-tree` AND THE WHOLE `--shared-topology-*` FAMILY ARE NOW SHIPPED, and the "STILL REFUSED" entry that stood here was stale on four counts**: `--shared-tree` 2026-12-20, `--shared-topology-moves` with it, `--shared-topology-beta` 2026-12-28 (byte-identical cross-tier at β = 0/0.1/0.2/0.3 on both family outputs) and `--shared-topology-mtm K` 2026-12-28 (9 of 9 cross-tier cells byte-identical at K ∈ {1,2,3,4,5} × β ∈ {0,0.2,0.5}, with 9 of 9 reaching a different topology than the input, so the move demonstrably accepted). Gates: `ts/__tests__/native-cli-shared-topology.test.ts` + `native-cli-shared-tree.test.ts`. Remaining besides those: cross-family override-SHARING (`prepare_override_sharing`/`split_override_term`, measured ABSENT) and hierarchical/global SBC. §3 Kernel. |
| F2.9 Ancestral-sequence sampling + summed-out-MSA target | ✓ | `withAncestralSeqs` / `--summed-out-msa`. No LaTeX section yet (deferred). |
| F2.10 Minimal envelopes for topology-change realignment | ✓ | Both parts WIRED into live SPRA/NNIA + **DEFAULT-ON (2026-07-10)**, toggle off with `--no-realign-only-when-necessary` / `--no-minimal-realign-envelope`. Part 1 (`realignOnlyWhenNecessary`) + Part 2 (`minimalRealignEnvelope`, frame-invariant symmetric pins). DB-validated: `_stat_db_realign_only_when_necessary` (maxDev 0.192), `_stat_db_minimal_envelope` NNIA + combined-both-flags + PGA 4-taxon flux gates (all maxZ<4). §3 Kernel. |
| F2.11 Neural-guided MCMC proposals (RLOO) | ~ | **PARKED again 2026-07-12; the FIXED-policy productization is the banked win.** Seam + trajectory logging shipped (always-off/bit-identical, load-bearing for BMTR). The *learned*-policy investigation is parked on branch `nn-kernel`. This round: the earlier "MLP ≈ fixed" verdict was under-powered (topo-ESS at ~1000 iters, window-8 reward); τ_corr was measured at **~70–560 (mean ~362)** so the window was ~45× too short. A τ_corr-matched-window re-run was PROMISING but INCONCLUSIVE (one 8-leaf rep MLP−fixed +6.8 vs the *weak* ESJD-trained fixed; the test vs the *strong* `C_topology=3` fixed at scale never finished). **Blocker: the MLP featurizer's ~250–500 ms/move Felsenstein cost** makes long-chain MLP experiments impractically slow on ≥12-leaf fixtures (NOT a length blowup — the 2× `maxInternalSeqLenRatio` cap was on). Built-but-unrun: the reversible **energy-reservoir moveState** (`nn-kernel:reservoir.ts`, DB-correct, energy reservoir NOT ballistic momentum). Lifted/non-reversible momentum: not pursued. **The durable outcome: `calibrate-weights`** (topology-ESS calibration; `C_topology=3` default ~2×'s topo-ESS; `--emit-weights` / `mcmc --weights`) — shipped to main. To resume: optimize the featurizer (carried-CLV) first, then MLP + reservoir vs the strong fixed baseline at scale. Findings: `doc/findings/nn-movetype-kernel-2026-07-11.md`; DB design: `doc/proposals/nn-aux-momentum-movestate.md` (on nn-kernel). §3 Kernel. |
| F2.12 Branch-specific parameters (plugin machinery) | ✓ | Route-A prefels splice; branch-ω + branch-SITE ω shipped. |
| F2.13 Substitution-axis selection / heterotachy (S0/S1) | ~ | Codon site-ω (FUBAR), RASER global-ν + per-site ν, branch-ω, branch-site-ω all shipped; **trace-averaged OutputType→renderer plumbing** + **expected switch-count** (Van Loan `node-quantity`) shipped; **Rate4Site per-site rate posterior** (`--rate4site`) + **MutSel mutation-selection codon model** (`--sample-mutsel`, `\secref{mutsel}`) shipped; **branch-site-ω generative SBC + moving-ALIGNMENT shipped** (`_stat_branch_site_omega_sbc` + born-only column repair `branch-site-omega-repair.ts` + `_stat_db_branch_site_omega_moving` + `--branch-site-omega-moving`). Remaining: branch-site moving-TOPOLOGY (⊘ documented deferral — foreground-clade monophyly across topology moves). §3 Substitution. |

### F3 — Tree priors, clocks, calibration, phylodynamics

| Feature | Status | Evidence / pointer |
|---|---|---|
| F3 core: Mode-2 time-trees, coalescent, strict + UCLN clocks, calibration mandate, time-valid moves | ✓ | F3 increments 1–6, all DB-validated. |
| F3.1 Tree priors: Yule, constant-rate birth-death, FBD | ✓ | `ts/timetree/{yule,birth-death,fbd}.ts`; generative SBC for Yule/crBD. |
| F3.1 FBD sampled ancestors (r<1, degree-2 + SA moves) | ~ | **CLI `--weight-fbd-sa>0` is refused (2026-09-26, #54): the toggle lacks a clock-rate RJ density and an alignment involution on real clocked multi-residue runs — needs a `\secref{fbdsa}` amendment.** Density + RJMCMC toggle + **end-to-end degree-2-node substitution/alignment likelihood integration SHIPPED** (`ts/timetree/fbd.ts` `fbdLogDensitySA`/`makeSampledAncestorToggle`; `ts/history.ts` `observedInternalNodes`; `\secref{fbdsa}`, `_stat_db_fbd_sa`, `fbd-sa-likelihood.test.ts`; no-SA bit-identical + WASM parity) + **generative SA SBC** (`_stat_fbd_sa_sbc.test.ts`: the (d,ε,ψ) slides RUN WITH the SA toggle; truth drawn from the conditional posterior `p(θ,SA-status,t_p | sampling times)`; χ² d 4.29 / ε 0.83 / ψ 3.12, all ≪ 16.27). `--fbd-removal-prob`/`--weight-fbd-sa`. Deferred: the self-contained RJMCMC alignment integral for multi-residue full DB; a fully generative SBC over the SA-structured TREE (trans-dimensional IS — the SBC calibrates the params + toggle, the tree-structure prior is DB-gated). `\cite{Gavryushkina2014}`. |
| F3.2 Time-tree representation + operators (Mode 2) | ✓ | `ts/tree-state.ts`; canonical `nodeTimes`/`clockRates`/`root` slots. |
| F3.3 Calibration nodes + monophyly constraints | ✓ | `monophylyConstraintTerm` + `nodeAgeCalibrationTerm` (Extension I pluggable attach). **Recovery test + Heled-Drummond correction SHIPPED (2026-07-10):** `--calibrate-correction` divides out the tree prior's own node-age marginal (opt-in ⇒ default bit-identical); root-age (`coalescentRootAgeMarginalLogDensity` hypoexponential) AND EXACT non-root internal-clade (`coalescentMonophyleticCladeAgeMarginalLogDensity`, `\eqref{eq:coalmonoclademarginal}` — the monophyly-conditioned clade-MRCA age via ranked-history combinatorics) under the constant coalescent; other tree priors refused. Spec `\secref{calibratedtreeprior}` (phylodynamics appendix). Gated: `calibration-hd.test.ts` (root + internal-clade closed-form pins incl. n=3/m=2⇒Exp(3/Ne) + m=n⇒root, integrate-to-1, MC cross-check, corrected−naive=−marginal + default bit-identical pin) + `_stat_calibration_recovery.test.ts` (corrected recovers the density; naive = the product). |
| F3.4 Relaxed clock (strict + UCLN) | ✓ | Strict up-down Jacobian κ↓=1 fix DB-gated. Strict is fixed-topology in Mode-2 v1. |
| F3.5 Tip-dating (serial coalescent) | ✓ | `--dates` heterochronous coalescent + sampled tip-date UNCERTAINTY (`--date-uncertainty`: per-tip leaf-age prior + bounded slide move, DB-gated `_stat_db_tip_date`) + calendar-date string parsing (`ts/io/decimal-year.ts`: `YYYY-MM-DD`/`YYYY-MM`/`YYYY` → decimal year, leap-aware; bare decimal byte-identical) all shipped. §3 Phylodynamics. |
| F3.6 Phylogeography (Lemey trait CTMC + MASCO structured coalescent, serial) | ✓ | Both shipped (`--trait-ctmc`, `--masco`; serial MASCO); **skyline `Ne(t)` SHIPPED** (`mascot-skyline.test.ts`, `--masco-ne-intervals`/`--masco-ne-change-times`) + **`--trait-ctmc`×`--masco` compose SHIPPED** (distinct annotations; `trait-ctmc-masco-compose.test.ts`) + **generative SBC gate SHIPPED** (`_stat_masco_sbc.test.ts`; (Ne, migration) slides recover the prior posterior, ranks pool to Uniform, all χ² ≪ 16.27). **Multi-chain (`--replica`) SERIAL rung path SHIPPED (task #37, general Mode-2 seam — `ReplicaMCMCAsyncConfig.initialExtra`, `replica-mode2.test.ts`); parallel-rung path deferred** (see below). §3 Phylodynamics. |
| F3/P0 BDSKY (R_e(t) skyline) | ✓ | `ts/timetree/bdsky.ts`, DB-validated. |
| F3/P1a BDSIR (mechanistic R_e(t)) | ✓ | `ts/timetree/bdsir.ts`, DB-validated. |
| F3/P1b Parametric growth coalescent (exp + logistic) | ✓ | `ts/timetree/growth-coalescent.ts`, DB-validated. |
| F3/P2 BDMM (multi-type structured birth-death-migration) | ✓ | `ts/timetree/bdmm.ts`, DB-validated; **BDMM-Prime trajectories + ancestral-type reconstruction + per-type time-skyline R_e(t) SHIPPED** (`bdmmPrevalenceTrajectory`, `bdmmNodeTypePosteriors`; `\secref{bdmmskyline}`, `--bdmm-intervals`, L=1 Object.is-reduction + `_stat_db_bdmm_skyline`). Sampled origin-frequency vector and skyline δ/s/migration are also shipped (`--bdmm-origin-freq`, `--bdmm-skyline-delta`, `--bdmm-skyline-s`, `--bdmm-skyline-mig`). §3 Phylodynamics. |
| F3/P3a PhyDyn (ODE-structured SIR coalescent) | ✓ | `ts/timetree/phydyn.ts`, DB-validated; **I(t) trajectory rendering shipped** (trace-averaged `trajectory` report via the OutputType→renderer plumbing). **Structured/multi-deme SEIR PhyDyn SHIPPED** (`ts/timetree/seir-phydyn.ts`, `--seir-phydyn`; shares the structured-coalescent binary-tree requirement — see the tree-arity item in §3). §3 Phylodynamics. |
| F3/P3b EpiInf | ✓ (density-dependent ⊘) | `ts/timetree/epiinf.ts` — the EXACT stochastic-epidemic tree likelihood, v1 the tractable LINEAR birth-death limit via the EpiInf master-equation ODE integration (`\secref{epiinf}`), reduces to `bdskyLogDensity`/`fbdLogDensity` (`epiinf.test.ts`), DB-gated (`_stat_db_epiinf`). `--epiinf` (registry-auto-wired). **⊘ WONTFIX (Ian, 2026-07-10):** the genuinely stochastic density-dependent SIS/SIR case (finite N, β·S·I/N couples the lineages ⇒ no closed form) needs a particle-filter / pseudo-marginal likelihood, which is fundamentally incompatible with this project's exact-logProb / detailed-balance kernel — out of scope. §3 Phylodynamics. |

### F4 — Posterior summaries, model comparison, ecosystem

| Feature | Status | Evidence / pointer |
|---|---|---|
| F4.1 MCC tree (TreeAnnotator-equivalent) | ✓ | `ts/postproc/mcc.ts`. |
| F4.2 Consensus MSA with per-column reliability (DAG-MEA) | ✓ | `ts/consensus.ts` + `ts/fsa/*`. |
| F4.3 Posterior-predictive checks | ✓ | `ts/postproc/posterior-predictive.ts`; the CLI simulates from each posterior draw's sampled parameters (`#=GF param.<slot>` in `--samples`, #46). |
| F4.4 Stepping-stone marginal likelihood | ✓ | `ts/posterior/stepping-stone.ts`. Follow-ups: generalized stepping-stone (Fan 2011) + a CLI subcommand. §3 Experiments. |
| F4.5 Cross-tool benchmark suite | ~ | **Multi-tool harness SHIPPED (2026-07-11, `ts/benchmarks/` + `benchmarks/`)**: a shared `BenchmarkCase` spec → per-tool adapters (EvolMoves/BEAST2/RevBayes/BAli-Phy) that emit each tool's config + run command, a shared Tracer-`.log` parser (all four write Tracer-readable logs), and two metrics — **ESS/second** (perf, via `effectiveSampleSize`) + **posterior CONSISTENCY** (pairwise `\|Δmean\|/√(MCSE²+MCSE²)` per shared quantity). Runs installed tools, emits-and-skips the rest. Each adapter declares its `iterationUnit` (EvolMoves/BEAST2 = one proposal, RevBayes = one move schedule, BAli-Phy = one full sweep), and the report prints it beside the per-iteration table with a warning not to compare that table across tools (2026-09-24, `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`). `npm run bench -- <case.json>`; smoke `npm run bench:smoke` (EvolMoves e2e green). **Remaining:** the 3 external emitters are v1 (correct column maps; NOT yet validated against a live BEAST/RevBayes/BAli-Phy run — none installed on the dev box); Snakemake orchestration optional. §3 Experiments. |
| F4.6 Checkpoint/resume (runner infra) | ✓ | `resumeMCMC` + periodic checkpoint. |
| F4.6 CLI surface for checkpoint/resume | ✓ | `--checkpoint`/`--resume`/`--snapshot-interval` SHIPPED (single-chain, free-branch-length): full resumable state (history + sampled extra + move-adaptation + exact MT19937 position) via the existing MCMCSnapshot serialization (`serializeExtra`/`mtStateToHex`/cigartree) + a run-identity fingerprint; bit-identical continuation gated by `cli-checkpoint-resume.test.ts`. §3 EvolBrew. |
| F4.6 trace-dashboard HTML (task #26) | ✓ | `--trace-dashboard <file.html>` SHIPPED: one self-contained HTML file (inline CSS/JS + trace as a JSON blob, no network) — logL/logPosterior trace with the burn-in cut marked, ESS/R-hat tiles, per-parameter trace + running-mean plots (from the thinned `sampledExtras`, gated on the flag ⇒ DB-neutral), per-move acceptance rates. Browser-safe renderer `ts/trace-dashboard.ts`; replica summarises cold rung. Gated by `trace-dashboard.test.ts` + `cli-trace-dashboard.test.ts`. |

### F5 — Performance, plugin system, language ports, agentic

| Feature | Status | Evidence / pointer |
|---|---|---|
| F5.1 WGSL SMIDE Forward | ✓ | `webgpu/kernels/wgsl/smide_*.wgsl`, production default. |
| F5.1 WGSL Felsenstein + prefix-scan | ~ | Felsenstein + prefix-scan shipped; the gap-block GPU kernel is an orphaned draft (triad gap-block runs TS-only). |
| F5.2 Rust→WASM SMIDE + Felsenstein + PSWM | ✓ | Production WASM defaults. |
| F5.2 Rust→WASM triad gap/forward kernels | ⊘ | Wontfix — stay on TS reference tier (algorithm not retired, only its accelerated port). |
| F5.3 JAX port | ⊘ | Dropped from critical path. `doc/plans/jax-port.md` retained for the optional research tier. |
| F5.4 BEAGLE integration | ⊘ | Dropped. |
| F5.5 Plugin system (`LogTargetTerm`, `ChainState`, canonical slots, extensions A–G, author guide) | ✓ | `ts/priors.ts` + `doc/plugin-author-guide.md`. |
| F5.5 BEAST XML → plugin importer | ~ | `beastToBuilderConfig`, `import_beast`, and `evolmoves import` CLI shipped; manifest round-trip corpus and launch covered by `beast-roundtrip-corpus.test.ts` / `cli-beast-import.test.ts`. Generic `StructuredCoalescent` maps to MASCO before the broad coalescent match, with deme-sidecar import/launch coverage. Import guidance uses `--electric-monk` for fixed alignment with the indel likelihood off. Remaining: wider XML coverage (see the compatibility matrix). §3 BEAST. |
| F5.5 Worked third-party plugin (Ka/Ks) | ✓ | `goldmanYangKaKsPrior`. |
| F5.6 Adaptive operator scaling | ⊘/~ | ext-F `Operator.adapt` hook self-tunes every param-move slide. treeScale/branchSlide adaptive versions wontfix (not a bottleneck). |
| F5.7 Auto-tune operator weights | ✓ | M3 PB-12 screen; production config documented. |
| **F5.7-MCP Auto-generated MCP registry / agent tool surface** | ~ | **Both hosts shipped this session.** Host A `ts/mcp/` (stdio server) + Host B browser "Assistant" (`web/src/agent/`); `ts/agent/tools.ts` = host-agnostic capability API, **9 tools incl. `import_beast`**. Remaining: `emit-mcp` schema serializer, MCP streaming, **Google (Gemini) + OpenAI provider keys on the Assistant page** (only `AnthropicClient` concrete today), the reasoners. §3 Agentic. |
| F5.8 IUPAC ambiguity + missing data | ✓ | `ts/iupac.ts`, all three tiers. |
| F5.9 Codon-aware (frame-preserving) indel mode | ⊘ | Dropped (codons are atomic tokens). |
| F5.10 Content-addressable column + tree cache | ✓ | Core shipped; cross-history tree-hash memo wontfix. |

### F6 — GUI, docs, validation; agentic layers

| Feature | Status | Evidence / pointer |
|---|---|---|
| F6.1 EvolBrew web dashboard (config-builder → WASM launcher → checkpoint-edit-resume) | ~ | In-browser WASM MCMC + live dashboard SHIPPED (deployed to GitHub Pages); config/results/ledger-admin page polish + v3 edit-resume remain. §3 EvolBrew. |
| F6a Graphical UI / config builder | ~ | EvolBrew config page exists + is being polished. §3 EvolBrew. |
| F6b Documentation, tutorials, validation campaigns | ~ | Docs + findings extensive; end-user tutorials / getting-started guide remain. §3 Experiments. |
| Agentic Layer 1 `buildRunFromConfig` + `validateComposition` (S2) | ✓ | `ts/evolbrew/{build-run,manifest-builder}.ts`; browser-safe. |
| Agentic Layer 2 NL → `BuilderConfig` | ~ | Generic LLM tool-calling loop (Host B) composes configs; a grounded NL→config reasoner is the "genuinely new" piece. §3 Agentic. |
| Agentic Layer 3 run control (launch/monitor/stop) | ✓ | Host A `NodeRunHost` + Host B `WorkerRunHost`. |
| Agentic Layer 4 diagnose → propose-delta tuner (`propose_tuning`) | ✗ | Not started. Safe-delta-bounded. §3 Agentic. |
| Agentic Layer 5 results narration (`summarize_results` reasoner) | ✗ | Tool wrapper exists; the narration reasoner is unbuilt. §3 Agentic. |
| Autonomous mode (closed loop to convergence) | ✗ | Not started. §3 Agentic. |
| Verifiable crowdsourcing ledger (client crypto + reproducibility firewall) | ~ | State-digest + Ed25519 + signed blocks + browser contributor identity + reproducibility firewall + **`buildBlock`/`runEpoch` wiring (`web/src/ledger/post-epoch.ts`) + L0/L1 server (`lambda`/`dispatch`/`storage`/`dynamodb-store`) + EigenTrust reputation + rank formula (forfeit-on-burn, `rank.ts`) + anti-spam (PoW-lite, `antispam.ts`)** all SHIPPED (`ts/ledger/`); dispute/bisection game + full audit-tier bit-exactness remain. §3 EvolBrew. |

---

## 3. Remaining work, by stream

Every open item below is a concise line: **what** · *(size)* · pointer. Grouped near-term
vs later where it helps.

### 3.1 Kernel / MCMC

**Near-term**
- ~~**F2.8 parallel `FamilyWorkerPool`**~~ **SHIPPED (2026-07-10)** — the UNCOUPLED
  (independent-families) path now runs across a bounded Node worker-thread pool
  (`--family-workers <n>`); `ts/family-worker{,-pool,-boot}.ts` + `ts/family-pool-config.ts`.
  Byte-identical: per-family seeds are index-derived (schedule-independent), the pool is
  fully byte-identical across concurrencies (gate `ts/experiments/diag-family-pool-equiv.ts`),
  and reproduces serial under the same compute tier; a pool-incompatible config
  (function-valued hooks / un-serialized terms) transparently falls back to serial.
- ~~**F2.8 `--shared-tree` × override-plugin compose**~~ **SHIPPED (2026-07-10)** — per-family
  substitution/indel overrides (per-locus `--sample-gy-omega`, fixed `--mixdom`, per-family CAT)
  now compose with the shared tree (`ts/multifamily-sharedtree.ts`); POOLED overrides
  (`--sample-mixdom`/`--sample-tkfdp`) + override×`--shared-topology-moves` stay loud-guarded.
- **Dollo option for warm-start ancestral presence** (Ian, 2026-09-25) · *(S)* · ✗ open. The
  warm-start's step D (`ts/fsa/fitch.ts:fitchPresence`, used by `ts/fsa/pipeline.ts` and
  `ts/fsa/bionj-history.ts`) imputes internal-node presence per MSA column with **Fitch**
  parsimony. Fitch allows a character to be regained, so a column can come out as two
  independent insertions: on `((A,B),(C,(D,E)))` with residues only in A and D, every
  ancestor is absent. The history then treats the A and D residues as non-homologous,
  silently disagreeing with the input MSA's column. **Dollo** (one gain per column: present
  on the minimal connected subtree spanning the present leaves) keeps every column one
  homology. Add a Dollo presence mode alongside Fitch (Fitch stays the default until the
  comparison says otherwise; Rust/WASM `fitchPresenceWasm` backend needs the matching variant),
  then (1) count how often Fitch splits columns on the standard fixtures and (2) compare the
  two warm starts by initial TKF92 log-likelihood and burn-in length. Also relevant to a
  fixed-MSA, TKF92-scored RAxML-style tree search, where the presence reconstruction
  defines the objective.
- **The quick→rigorous analysis ladder** (Ian, 2026-09-26) · *(M)* · ✗ open. Design proposal:
  `doc/proposals/evolbrew-mega-lessons-ui.md`. The product framing is a continuum of methods sharing
  ONE modeling framework — align (`ts/fsa/pipeline.ts`) → model selection (`ts/model-finder.ts`) →
  **ML point estimate (the one missing rung)** → substitution-only MCMC (`--electric-monk`) → joint
  MCMC — so a quick answer can be compared systematically to a rigorous one on the user's own data.
  Four of the five rungs already ship; three are unsurfaced (L0 is an internal warm-start step, L1 is
  CLI-only, `--electric-monk` is filed as an indel model rather than as the fast mode). The missing
  rung's TKF92-scored variant is the fixed-MSA RAxML-style search named in the Dollo entry above, and
  shares its presence-reconstruction prerequisite. Also proposes the cross-rung comparison report
  (where the ML estimate sits in the posterior; how much alignment uncertainty moved the answer).
- **Offline desktop EvolBrew (Electron), on the native engine** (Ian, 2026-09-26) · *(M)* · ✗ open.
  Design: `doc/proposals/evolbrew-mega-lessons-ui.md` §4. Package the existing renderer as a desktop
  app and run the Rust port's native binary as a **sidecar process** — the boundary is crossed once per
  RUN (the existing `manifest.json` + `launch` contract is already the IPC protocol), which sidesteps
  the per-call FFI cost that ruled out an in-process napi-rs addon in `rust-port.md` §4.1. Bundled WASM
  stays the per-run fallback via the `nativeSupported` flag. Offline is already nearly free: every
  runtime asset is local and the only network dependencies (structure services, ledger, assistant) are
  opt-in, so it is four graceful-degrade messages plus packaging — **that part is not blocked on the
  Rust port and could ship over the WASM engine first**. Electron-vs-Tauri is an open trade-off
  (§4.6: Tauri's host is Rust so it could link the crate as an `rlib` with no FFI at all, but uses the
  per-platform system webview, which matters for the WebGPU and 3-D surfaces; Electron bundles one
  Chromium) — but the native-GPU ambition does NOT bear on that choice: heavy compute runs in the
  sidecar (an ordinary native process, full wgpu) under either shell, and only renderer-side WebGPU is
  webview-constrained. The four things the desktop build would need FROM the Rust work live in
  **`doc/plans/desktop-native-engine-requirements.md`** (capabilities query · streaming per-sample
  sink · exec mode recorded in output+checkpoint · engine-agnostic `MCMCSnapshot`); they are for that
  plan to accept, defer or reject. Nothing in either file amends `rust-port.md`.

**Later**
- **F2.8 hierarchical / global-parameter SBC** (Inc-5) · *(M)*.
- **F2.11 neural-guided proposals** — PARKED again (2026-07-12) on branch `nn-kernel`. This round
  measured τ_corr (~70–560; window-8 was ~45× too short) and got a promising-but-inconclusive
  τ_corr-matched-window rep (MLP−fixed +6.8 vs the weak ESJD-trained fixed); the definitive test vs the
  strong `C_topology=3` fixed never finished — **blocked by the MLP featurizer's ~250–500 ms/move cost**.
  The energy-reservoir moveState is built (DB-correct) but unrun. To resume: optimize the featurizer
  first, then MLP + reservoir vs the strong fixed baseline at scale. **The banked win is
  `calibrate-weights`** (fixed-policy topology-ESS calibration, shipped). Finding:
  `doc/findings/nn-movetype-kernel-2026-07-11.md`.
- **BMTR deep hot-loop integration** of the sampled-pendant path + candidate-batched
  Felsenstein combine kernel · *(L)* · named deferrals in `CLAUDE.md` BMTR section;
  design record `doc/archive/proposals/bmtr-deferred-pendant-derivation.md`.
- **DEG-exclusion productivity test** (`excludeDegRewindCuts`) · *(S)* · experimental,
  `doc/archive/post-webgpu-experimental-plan.md` §M4.
- **Generalize MSA tokenization + central gap config** (Ian, 2026-07-10; task #36) · **✓ SHIPPED
  (2026-07-11)**. (1) ONE generic fixed-width column tokenizer `sequence.ts:tokenizeFixedWidth(row,N)`
  + `alphabetTokenWidth(alphabet)` (throws unless all tokens same length): single-char = N=1, codon =
  N=3, any custom set = N=k. The `tolerantInput` codon special-case is GONE — `build-run.ts` /
  `warm-init-input.ts` (`tokenizerFor`) / `codon.ts` (`tokenizeCodonRow` now a 3-line delegate) all
  route through it. (2) A token column mixing gap + non-gap chars (e.g. `'A-A'`) throws naming the row
  + column; ragged final column throws (`/whole number/`); all-gap column = gap; `'***'`/`'*'`
  placeholder pass-through preserved. (3) ONE central gap config `gap-config.ts` (`DEFAULT_GAP_CHARS`
  = `{-,.,~}` default, `setGapChars`/`resetGapChars`/`isGapChar`/`isGapToken`); every hardcoded
  `['-','.','~']` set / `=== '-'` gap test (iupac, build-run, warm-init, cli `encodeCodonWithGaps`,
  msa-score, model-finder) now routes through it; `iupac.GAP_CHARS` re-exports the central default.
  BYTE-IDENTICAL: single-char keeps the default `Array.from` splitter (tokenizeRow undefined), codon
  ingest unchanged — pinned by `tokenize-gap-config.test.ts` (15 tests) + the full codon/warm-init
  suites green. The fixed-width-N rule IS Electric Monk Mode's same-char-length precondition (task #35).

### 3.2 Phylodynamics

**Near-term**
- **F3.1 FBD sampled ancestors** (r<1, degree-2 nodes + SA moves) · *(M)* ·
  `\cite{Gavryushkina2014}`. **Tree-prior level SHIPPED** (`\secref{fbdsa}`: `fbdLogDensitySA`
  removal-probability density + the `makeSampledAncestorToggle` RJMCMC leaf↔SA move; r=1
  bit-reduces to `fbdLogDensity`; DB-gated `_stat_db_fbd_sa`; `--fbd-removal-prob`/`--weight-fbd-sa`).
  **Generative SA SBC SHIPPED (2026-07-10)** — `_stat_fbd_sa_sbc.test.ts`: the (d,ε,ψ) slides run
  ALONGSIDE the SA toggle + a t_p resample; the truth (θ,SA-status,t_p) is drawn from the CONDITIONAL
  posterior `p(θ,structure | sampling times)` (the dated tips are DATA ⇒ no θ-normaliser subtlety),
  ranks pool to uniform (χ² d 4.29 / ε 0.83 / ψ 3.12 ≪ 16.27; `snisResample` added to
  `__test_helpers__/tree-prior-sbc.ts`; truths retained under `test-results/`).
  **Remaining (deferred, named):** the self-contained RJMCMC alignment integral for multi-residue full
  DB; a fully generative SBC drawing the SA-structured TREE itself from the joint (trans-dimensional IS
  over the SA/serial-sample counts + ages — the tree-structure prior is DB-gated by `_stat_db_fbd_sa`,
  this SBC calibrates the parameters + the toggle).
- ~~**F3/P3b EpiInf**~~ **v1 SHIPPED (2026-07-10)** — `ts/timetree/epiinf.ts` `epiinfTerm`
  (`\secref{epiinf}`): the EXACT stochastic-epidemic tree likelihood in its tractable LINEAR
  birth-death limit, computed by the EpiInf master-equation ODE integration (`integrateEpiinfEQ`
  RK4 of the E/logQ carriers, never memoised), assembled into the serially-sampled BD density and
  reducing to the shipped `bdskyLogDensity` (L=1, ρ=0) / `fbdLogDensity` (ρ=1) to integration
  accuracy. Reparam (R_e, δ, s) with the BDSKY/BDSIR slides; `--epiinf` (registry-auto-wired).
  Gates: `epiinf.test.ts` (reduction anchors + an INDEPENDENT forward-Euler ODE cross-check +
  RK4 order-4 convergence), `_stat_db_epiinf` (DB flux vs IS). **⊘ WONTFIX (Ian, 2026-07-10):** the
  genuinely stochastic density-DEPENDENT SIS/SIR case (finite N, β·S·I/N couples the lineages ⇒ no
  closed form; Vaughan et al. use a PARTICLE FILTER — a pseudo-marginal likelihood incompatible with
  the deterministic exact-logProb DB kernel without a pseudo-marginal MCMC treatment). Out of scope
  for the exact kernel — not a gap.
- ~~**BDMM-Prime incidence/prevalence trajectories** — the multi-type trajectory sibling~~ ✓
  SHIPPED 2026-07-10: `bdmmPrevalenceTrajectory` (deterministic mean-field per-type prevalence ODE
  `dI/dτ=[diag(λ−μ−ψ)+Gᵀ]I`, seeded at the origin type-prior; incidence = λ·I) → a per-type
  `trajectory` ReportSource (`--bdmm` writes `<out>.bdmm-prevalence.tsv`, one series per type). DB-neutral
  (a trace readout). `\secref{bdmm}` `\eqref{eq:bdmmprevalence}`; `bdmm.test.ts` + `trace-reports.test.ts`.

**Later**
- **✓ Structured / multi-deme SEIR PhyDyn** (coalescent analog of BDMM) — SHIPPED: `ts/timetree/seir-phydyn.ts` (per-deme SIR pins Ne_i(t); MASCO structured coalescent; per-deme R_0, γ, prevalence), wired via `--seir-phydyn` / `--seir-phydyn-deme-data`. v1 = SIR (no exposed compartment), independent per-deme SIRs coupled only through the genealogy's migration; density-only. Shares the structured-coalescent **binary-tree requirement** with MASCO/BDMM — see the tree-arity compatibility item below.
- **✓ Tree-shape (arity) plugin-compatibility declaration — SHIPPED**: `PluginDescriptor.requiresBinaryTree` (set on MASCO / SEIR-PhyDyn / BDMM) drives 3-layer framework enforcement — (L1) `ts/timetree/root-binary.ts` `insertBinaryRoot` root-normalises the unrooted BioNJ warm-start (inserts a genuine binary root via an identity-copy edge split) before the first density eval; (L2) the structured densities clean-reject a non-binary node with −∞ instead of throwing; (L3) arity-breaking moves are disabled for such priors. Arity-tolerant interval/age priors (coalescent/Yule/BD/BDSKY/…) leave it unset ⇒ byte-unchanged. Regression: `root-binary.test.ts`; MASCO/SEIR/BDMM now run end-to-end without crashing.
- **✓ BDMM per-type time-skyline R_e(t)** — SHIPPED: `bdmmLogDensitySkyline`/`bdmmEsystemSkyline`/
  `flowBranchSky` (`\secref{bdmmskyline}`); `bdmm.Re` now length L·K (interval-major), δ/s/migration
  shared. CLI `--bdmm-intervals`/`--bdmm-change-times` (default L=1 ⇒ byte-identical). L=1 Object.is
  reduction (`bdmm-skyline.test.ts`) + `_stat_db_bdmm_skyline` (L=2, 7 marginals TV<0.05).
- **✓ BDMM ancestry and origin-frequency sampling**: ancestral node-type reports,
  `--bdmm-origin-freq`, and optional skyline δ/s/migration are shipped. Review XML
  conversion settings manually; these options are not all inferred by the importer.
- **F3.6 skyline Ne(t)** for MASCO; `--trait-ctmc` × `--masco` compose · **SHIPPED**.
  **SBC gate SHIPPED (2026-07-10)**: `_stat_masco_sbc.test.ts` — the phylogeography sibling of the
  Yule/crBD generative SBC. Draws truth `(Ne⁰, migration⁰, tree⁰)` from `T ∝ exp(mascotTerm.logProb)`
  by the `tree-prior-sbc.ts` self-normalised-importance-resampling harness (valid even though MASCOT
  is an *approximation* — truth and posterior come from the SAME `T`; the structured-coalescent density
  is proper over the node ages so no root-age prior enters), then runs the `mascot.NeSlide` +
  `mascot.migSlide` Metropolis moves against the fixed tree⁰ + fixed demes (the demes are data) and
  ranks each Ne_k / M_kl. All χ² ≪ 16.27 (χ²_{3,0.999}) · *(S)*.
- **F3.6 multi-chain (`--replica`) — SERIAL rung path SHIPPED (2026-07-10, task #37); parallel path
  deferred *(M)***. All eleven Mode-2 tree priors (yule/bd/fbd/bdsky/bdsir/phydyn/growth/bdmm/**masco**/
  seir-phydyn/epiinf) now run under `--replica` (MC³) on the **SERIAL rung path** (`--rung-concurrency 1`,
  the default). **The seam**: `ReplicaMCMCAsyncConfig.initialExtra` — the CLI threads the warm-start-derived
  Mode-2 tree-state (`tree.nodeTimes`/`tree.clockRates`/`tree.root`, the same `resumeExtra` the single-chain
  path builds) into every rung; `runReplicaMCMC` seeds each rung's initial `chainExtras` with an INDEPENDENT
  deep clone (`deserializeExtra(serializeExtra(initialExtra))` — no inner-Map aliasing between rungs), folded
  with each term's `sampleInitial` param slots by the runner's partial-resume path. The old `run-analysis.ts`
  refusal + the MASCO-specific `cli/evolmoves.ts` refusal are relaxed to fire ONLY for the parallel path.
  **Gates** (`replica-mode2.test.ts`): (1) TARGET PRESERVATION — a 1-rung single-block replica cold chain is
  **bit-identical** (`Object.is`) to a single-chain `runMCMC` with the same `resumeExtra` (the cold rung's
  sub-config IS the single-chain config); (2) NO ALIASING — the per-rung deep clone gives independent
  tree-state (mutating one rung's node ages never touches another's), unit + integration; (3) a multi-rung
  constant-coalescent×UCLN run completes, stays finite, proposes swaps. **Parallel path (`--rung-concurrency
  > 1`) still refused with a clear error** — the tree priors are function-valued `priorTerms` and the
  worker-pool boundary (cigar state-transport) needs a term-codec spec for every Mode-2 tree prior to rebuild
  them worker-side; that spec work is the remaining increment (a self-contained follow-up per tree prior).
- ~~**F3.3 calibration**: a calibration-density recovery/SBC test; the Heled-Drummond
  calibrated-tree-prior double-count correction (v2)~~ **SHIPPED (2026-07-10)** — `--calibrate-correction`
  (opt-in, default bit-identical) conditions the tree prior on the calibrated node age; root-age
  (exact) AND **non-root internal-clade — EXACT monophyly-conditioned marginal SHIPPED (2026-07-10)** —
  `coalescentMonophyleticCladeAgeMarginalLogDensity(n,m,Ne,age)` (`\eqref{eq:coalmonoclademarginal}`,
  ranked-history / coalescent-interval combinatorics: the clade-MRCA age conditioned on monophyly is a
  polynomial-DP mixture of hypoexponentials over the `{C(k,2)/Ne}` levels; `--calibrate-correction` uses
  it for internal clades, superseding the `coalescentInternalAgeMarginalLogDensity` sub-genealogy
  approximation which is retained as the `cladeSize`-only form). Pins n=3/m=2⇒Exp(3/Ne), m=n⇒root marginal,
  + an independent MC cross-check; non-coalescent tree priors refused · *(S)*.
- **F3.5 tip-dating**: ~~sampled tip-date uncertainty (leaf-age prior + bounded move)~~
  **SHIPPED (2026-07-10)** — `--date-uncertainty`, `\secref{tipdateuncertainty}`, DB-gated;
  ~~calendar-date string parsing~~ **SHIPPED (2026-07-10)** — `ts/io/decimal-year.ts`
  (`--dates`/`--date-uncertainty` accept `YYYY-MM-DD`/`YYYY-MM`/`YYYY`) · *(S)*.
- ~~**I(t) / trajectory rendering** for BDSIR / PhyDyn / growth-coalescent~~ **SHIPPED
  (2026-07-10)** — trace-averaged `trajectory` reports (R_e(age) for BDSIR, prevalence I(t)
  for PhyDyn, Ne(age) for the growth coalescent) via the shared OutputType→renderer plumbing
  (`ts/output-renderers.ts` + `ts/plugin-reports.ts`); CLI writes `<output>.<name>.tsv`.

### 3.3 Substitution models

**Near-term**
- **F2.5 CAT remaining** (`\secref{cat-scope}`): moving-alignment column repair
  (`\secref{cat-moving-align}`), topology co-sampling (`\secref{cat-topology}`), CAT-GTR
  (`\secref{cat-gtr}`), and the data-informed uniformization-Dirichlet profile move
  (`\secref{cat-datainformed-profile}`, `--weight-cat-profile-informed`) are all SHIPPED + DB-gated;
  still open — cross-eval per-(column,class) likelihood cache · *(L)*.
- ~~**F2.13 trace-averaged OutputType→renderer plumbing** for per-site/per-node reports~~
  **SHIPPED (2026-07-10)** — `ts/output-renderers.ts` (`OUTPUT_RENDERERS` = the
  `Map<OutputType, Renderer>` dispatch: `site-quantity`/`site-label`, `node-label`/`node-quantity`,
  `trajectory`) + `ts/plugin-reports.ts` (per-plugin `ReportSource` builders); codon site-ω
  (per-site ω̄), per-site RASER (per-site ν̄ + per-branch expected shifting-site count), branch-site
  ω (per-site P(positive)) now render FROM THE TRACE (post-burn-in thinned `extra` via
  `MCMCConfig.recordSampledExtras`). Remaining: `coupling-matrix` + `scalar-posterior` renderers
  (no trace-averaged plugin needs them yet).

**Later**
- **F2.13**: ~~expected switch-count via full Nielsen-2002 stochastic mapping~~ **SHIPPED
  (2026-07-10)** (Van Loan block-exponential expected count → `node-quantity` report).
  ~~branch-site SBC + moving-alignment~~ **SHIPPED (2026-07-10)**: `_stat_branch_site_omega_sbc`
  (rank-uniformity over ω0, ω2, the 4 class weights) + the born-only column repair
  (`ts/substmodels/branch-site-omega-repair.ts`, `\secref{branchsite-moving-align}`, born columns
  re-seated from the Cat(w) prior; DB-gated by `branch-site-omega-repair.test.ts` exact born-seat
  identity + `_stat_db_branch_site_omega_moving` synthetic-toggle flux gate; `--branch-site-omega-moving`).
  **Moving-TOPOLOGY is a ⊘ documented deferral**: the foreground clade is a taxon set resolved through
  the tree and is only well-defined where it stays monophyletic, so a topology move can break it —
  co-sampling topology needs an added monophyly guard on the regraft (a named later increment; the
  `cat-topology` pattern does NOT transfer because CAT classes carry no topology dependence) · *(M–L)*.
- **F2.13 Rate4Site per-site rate** — SHIPPED (2026-07-10): `--rate4site` (`ts/substmodels/rate4site.ts`)
  is an empirical-Bayes per-site relative-rate posterior over the +Γ discretised-rate grid (Pupko et al.
  2002 / Mayrose et al. 2004), rendered as a `site-quantity` trace report (posterior-mean rate + 95%
  band). A pure DB-neutral readout, fixed-alignment. LaTeX `\secref{rate4site}`.
- **F2.13 MutSel mutation-selection codon model** — SHIPPED (2026-07-10): `--sample-mutsel`; HKY
  mutation × Halpern-Bruno fixation on per-amino-acid scaled fitness; `\secref{mutsel}`;
  flat-fitness→neutral bit-check + reversibility + `_stat_db_mutsel`.
  - **CODON-LEVEL fitness** SHIPPED (`--mutsel-fitness codon|aa`, default `aa` byte-identical):
    60 free sense-codon fitnesses (synonymous codons may differ ⇒ codon-usage selection, FMutSel);
    AA-fitness == codon-fitness-with-synonymous-shared Q is Object.is-exact; codon-level reversibility
    <1e-12; `_stat_db_mutsel_codon` (synonymous AAA/AAG recovery).
  - **SITE-HETEROGENEOUS fitness profiles (MutSel-CAT)** SHIPPED (`--sample-mutsel-sites <K>`,
    `ts/substmodels/mutsel-sites.ts`, `\secref{mutselsites}`): FIXED-K mixture of K sampled
    amino-acid fitness profiles, per-column class Gibbs + conjugate Dirichlet weights + per-class
    fitness slides + per-site empirical-Bayes profile readout (codon-site-ω / CAT pattern); K=1
    bit-identical to global MutSel (Object.is); `_stat_db_mutsel_sites` (closed-form class-pair
    posterior + K=1 fitness recovery). **Deferred (named):** a full Dirichlet-process over the
    profiles (unbounded K, the exact Rodrigue-Philippe-Lartillot 2010 model — a large increment over
    the fixed-K MVP); codon-level per-site profiles; moving alignment (v1 fixed).
- **F2.6 within-locus category partitions** — SHIPPED: `--partition` (linked-rate) +
  `--partition-model unlinked-gtr` (per-category own GTR, `\secref{partitionunlinked}`).
  Remaining (named): per-category +Γ shape α_k · *(M)*.
- **F2.7 ModelFinder-style model-selection sweep**: single-partition + PER-PARTITION both SHIPPED
  (`evolmoves model-finder [--partition codon|<ranges>]`, `ts/model-finder.ts`). Per-partition
  reuses F2.6's `parsePartition`, fits+ranks the full menu independently per category on one shared
  BioNJ guide tree (IQ-TREE-style), reduces bit-for-bit to the single-partition sweep. Remaining
  (deferred): per-partition guide tree + per-partition empirical frequencies (v1 shares both).

### 3.4 EvolBrew platform (web UI, ledger, results)

**Near-term — config/runner page polish**
- **Indel back in Parameters** (remove separate panel; auto-appear in "what to sample");
  **substitution radio subdivided by alphabet**; **sub-param collapse transitions**
  (uniform across all containers) · *(S each)* · App.tsx, blocked on Trees-restructure merge.
- ~~**Value-flag plugin input labels**~~ **SHIPPED** — human labels for the opaque value flags
  (`branch-omega`/`branch-site-omega` → "Foreground taxa", `trait-ctmc` → "Trait states",
  MASCO/BDMM deme-data → "Per-leaf types (TSV)", `exponential-branch-length` → "Prior rate",
  MixFrag optional `[file]`) via `OPTION_LABELS` + `humanizeOptionLabel` in
  `web/src/panels/model-helpers.ts`, consumed by every `OptionField` (`PluginOptions`) — wiring
  gated by `web/src/__tests__/config-flags.test.ts` · web.
- **Round-2 UI feedback** (Ian 2026-07-03): "Empirical model (from -m)" **RESOLVED** — the base
  radio now names the RESOLVED base model ("Model file: X" / "Auto-detected …" / "Built-in
  model" / "Substitution model"), never a generic "empirical model" (`SubstitutionPanel.tsx`).
  Remaining round-2 items already landed in prior EvolBrew merges: add
  Jukes-Cantor/F81/GTR for ANY alphabet with data-warm-init π; GTR all-unchecked warning;
  Jukes-Cantor "no free parameters" message; sweep manifest-pane build errors + error-style
  empty required inputs; re-categorise "Summed-out MSA" as an indel scheme; lowercase
  "branch-site"; ungrey TKF-DP coupling-matrix output; drop alphabet spell-outs;
  cross-group hint text; aligned option grids; then naive-user QA · *(S each, one M sweep)*.
- ~~**Strict-clock UI toggle**~~ **SHIPPED** — the Trees/clock panel's "Molecular clock" radio
  offers UCLN (default) vs Strict; selecting Strict emits `--strict-clock` (`strictClock: true`,
  implies `--time-tree`) via the `strict-clock` plugin descriptor (`TreesPanel.tsx`). Emit wiring
  gated by `web/src/__tests__/config-flags.test.ts` · web.
- ~~**`-m` model-file semantics UX**~~ **SHIPPED** — a helper line under the base-model radio
  spells out that the base model (the `-m` file when loaded) is the FIXED starting + alignment-
  proposal model, distinct from the sampled-model plugins (the factors below + the Parameters
  sampling toggles for GTR/ω/…) (`SubstitutionPanel.tsx`) · web.

**Near-term — deploy / CI**
- ~~**★ Browser-parity CI** (Playwright build+run smoke on WebKit *and* Chromium)~~ **SHIPPED
  (2026-07-10)** — `.github/workflows/browser-ci.yml` (wasm-web build → `web` build → `playwright
  install chromium webkit` → smoke) + `web/playwright.config.ts` (chromium+webkit projects, `vite
  preview` webServer) + `web/e2e/smoke.spec.ts` (loads the app → asserts the config page renders →
  loads the Globins built-in example → dials iterations down → runs the in-browser WASM MCMC →
  asserts the live dashboard shows progress AND a finished-run result). `npm run test:e2e` (from
  `web/`). Selectors are the REAL ones (h1 "EvolBrew", Panel `<h2>` "Inputs and Outputs"/"Live
  sampler", the `.source-btn` example button, `#opt-iterations`, `.run-cta`). LOCALLY GREEN on both
  engines (2 passed, ~36 s on macOS: Chromium 15.9 s + WebKit 16.2 s); CI run confirms on Linux.
  WebKit coverage is essential (iOS).
- **Remove `noindex` meta + robots.txt** when going public · *(S)*.

**Near-term — kernel/CLI adjacent**
- ~~**strict-clock DB validation**~~ **SHIPPED (2026-07-03)** — `--strict-clock` WIRED +
  DB-validated (`_stat_strict_clock_prior.test.ts` prior-only recovery + `timetree-strict-clock.test.ts`;
  the up-down Jacobian κ↓=1 fix). Shared-rate-move question RESOLVED: up-down IS the shared-rate mover
  (~50–60% accept alongside node-time moves), no dedicated move needed. Fixed-topology in Mode-2 v1.
- **F4.6 checkpoint/resume CLI flags** (`--checkpoint`/`--resume`/`--snapshot-interval`)
  — **SHIPPED** (single-chain, free-branch-length; bit-identical continuation gated). Deferred:
  `--adapt-weights`/`--time-tree`/`--replica` resume (refused with a clear message) · *(M)*.
- **F4.6 trace-dashboard HTML** (`--trace-dashboard <file.html>`, task #26) — **SHIPPED** (2026-07-11):
  self-contained offline HTML diagnostics page (logL/logPosterior + burn-in cut, ESS/R-hat tiles,
  per-parameter trace+running-mean, per-move acceptance); browser-safe `ts/trace-dashboard.ts`; DB-neutral
  (per-param traces gated on the flag). Replica summarises the cold rung.
- **CLI reframe** — Model-vs-Sampler help groups (#16 ✓ SHIPPED 2026-07-10) +
  `--subst-model`/`--indel-model` structure selectors (#18 ✓ SHIPPED 2026-07-10) +
  "Mode 1/2" scrub (✓): `applyOptionSpecs` (`ts/cli/evolmoves.ts`) projects each options-spec
  `group` to a `MODEL — … / SAMPLER — … / OUTPUT — …` help heading via `HELP_GROUP_TAXONOMY`
  (commander `optionsGroup`, mcmc sorted so MODEL clusters first; help-only — the `group` data
  field stays the web-form subheading). `ts/model-selectors.ts` `applyModelSelectors` translates
  `--subst-model <name>` (fixed matrices jc69/hky85/… pass through; families gtr/cat/mutsel/m0/…
  enable the plugin) and `--indel-model <name>` (tkf92/mixfrag/electric-monk) into plugin flags as
  DEFAULTS (explicit flags win; idempotent). `--subst-model gtr` byte-identical to `--gtr`,
  `--indel-model electric-monk` to `--electric-monk` (verified). Tests: `model-selectors.test.ts`
  + cli.test group/jargon assertions. **Remaining:** data-fit proposal π via
  `warm-init.resolveProposalQ` in init; restructure the `cli/evolmoves.ts` `mcmc` monolith +
  extract `App.tsx` components · *(S)*.

**Later — page suite (Ian 2026-07-08)**
- **✓ Config page — Sampler-panel intent-redesign SHIPPED (2026-07-11, incs 1-4)** (`doc/archive/proposals/sampler-intent-redesign.md`):
  the MCMC-sampler section reorganised around INTENT (Goals / Moves / Tuning). **Inc 1** (data) —
  `MoveDescriptor.policyDeps` + `canPreserveAlignment` + the `GLOBAL_POLICIES` registry +
  `visibleGlobalPolicies` derived-visibility (`ts/moves/move-{descriptor,registry}.ts`). **Inc 2**
  (class×move weights) — the product model was already in the kernel; wired the four `--class-weight-*`
  levers (`options-spec.ts` → `run-analysis.ts`/`cli` → `MCMCConfig.classWeights`, absent ⇒ byte-identical)
  + a Goals tier (intent presets → concrete `C_class` + an effort-lever strip) in `web/src/panels/MovesSection.tsx`.
  **Inc 3** (global-policy surfacing) — a shared "Sampler tuning" area rendering only the policies an active
  move depends on (band width / attachment rule / β + the headline "Preserve alignments when DB-safe").
  **Inc 4** (per-class ESS guidance, SHIPPED 2026-07-11) — a live-dashboard "Mixing efficiency" strip: the
  ALREADY-tracked structure/scalar ESS **per move class as ESS-per-second** + a plain-language "a class is
  starving → raise its effort lever" line. DB-NEUTRAL diagnostics READOUT (byte-identical runs). The worker
  (`sampler.worker.ts:computeClassEss`) combines per-class ESS (alignment/topology trace ESS guarded against
  frozen quantities, branch-length tree-length ESS, param bottleneck ESS) with per-class wall-clock (grouped
  `trace.wallClockByMoveType`) into an additive `RunSummary.classEss`; the pure `web/src/panels/ess-guidance.ts`
  (`buildClassEssRates`/`deriveEssGuidance`, flags a class ≥2× below the median of the others + names its
  `--class-weight-*` lever) renders via `DashboardPanel.tsx:ClassEssPanel`. ONLY "Auto-balance classes"
  (off-by-default cross-class adaptation) remains deferred.
  Gates: `web` vitest (`config-flags.test.ts`: default-byte-identical manifest + preset→C_class + derived-visibility;
  `ess-guidance.test.ts`: 8 lag-derivation tests), `ts/__tests__/move-policy-visibility.test.ts`, root tsc +
  web tsc + web build green.
  **Negation-boolean encoding — FIXED (2026-07-11):** the web previously emitted `--no-…` negation booleans
  (`realignOnlyWhenNecessary`, `minimalRealignEnvelope`, `gtrNormalize`, `cmixtureNormalize`) as literal `false`
  (`!!undefined`), so the "preserve alignments" toggle was reflective and the DEFAULT manifest silently disabled
  those default-on features on `launch` (`opts.x !== false`). Fix: `options-spec.ts:isNegationBoolean` +
  `coerceOption` (absent negation ⇒ `true`) and `manifest-builder.ts` omits a negation boolean at its default,
  emitting `false` only when flipped OFF ⇒ default omits the keys (default-on preserved) and the toggle now
  changes the run. Gate: `config-flags.test.ts` negation-boolean block. `--class-weight-*` + band/attachment
  policies were already fully functional.
- **Config page (remaining)**: import-manifest (reproduce/continue a run); drag-and-drop input + model/param
  files with autodetect · *(M)*.
- **✓ Results-analysis page — SHIPPED (this session)**: `web/src/panels/ResultsView.tsx`
  + `ResultsPanel.tsx` + `ConsensusTreeView.tsx` + `ConfidenceMsa.tsx` — consensus
  alignment/tree with per-column/per-branch confidence, posterior visualizations via the
  `OutputType` renderer grid, trace export; wired into `App.tsx`. Remaining polish: fuller
  popgen/phylodynamic renderer coverage. `doc/proposals/results-analysis-page.md`.
- **✓ Ledger-admin page — SHIPPED (this session)**: `web/src/panels/AdminPanel.tsx`
  (create chains, scheduling + finished-threshold, progress, signer allowlist,
  close/reopen), wired at `view==='admin'`. `doc/proposals/ledger-admin-page.md`.
- **EvolBrew input UX** (task #29): multi-format autodetection, paste-in trees/alignments,
  baked-in worked examples per alphabet+model, drag-and-drop with hints · *(M)*.
- **Stockholm codec → trace outputs**: connect the `#=GC/#=GS/#=GR` codec to plugin
  trace-averaging via `OutputType`→renderer; add a `site-node-*` OutputType cell for the
  per-(site,branch) `#=GR` grain · *(M)*.
- **★ Integrated viewer → rate-colored 3-D structure pipeline — SHIPPED (2026-07-11).**
  Opt-in "Load 3-D structure" affordance in the Results view (`web/src/structure/`):
  resolves an accession from the input Stockholm `#=GS` (`resolveAccessionsFromStockholm`, reuses the
  `decodeStockholmAnnotations` codec), else — **entry-name fix (2026-07-11)** — a **UniProt entry-name /
  mnemonic lookup** (`searchUniProtByEntryName`, the `id:` query field) when the row name is a mnemonic like
  `MYG_HUMAN`/`LGB1_LUPLU` (the globin examples: entry names, not accessions ⇒ needed the `id:`→accession
  step), else a UniProt **sequence search** (`searchUniProtBySequence`, now **gap-stripped** via the central
  `ts/gap-config.ts:isGapChar` before querying). A pasted accession / PDB id / entry name all resolve
  (`StructurePanel.tsx`). LIVE-FETCHES the reference mmCIF from **AlphaFold** (`AF-<acc>-F1-model_v4.cif`)
  or **RCSB PDB**, and paints the structure by the per-column posterior support via a **lazy-loaded
  NGL** viewer (`StructureViewer.tsx`, `React.lazy` ⇒ its OWN Vite chunk, ~1.3 MB, absent from the entry
  bundle — verified). The column→reference-ungapped-residue→structure-residue map (`mapping.ts`) reuses
  the SAME `supportColor` ramp as the MSA track (`color.ts`). Fetches fail gracefully (404/429/offline).
  Vitest unit tests (`web/src/__tests__/structure-pipeline.test.ts`, 31, fetch mocked). CSP `connect-src`
  allowlist documented (`STRUCTURE_CONNECT_SRC`); the app sets no CSP today so none was added.
- **★ react-msaview MSA↔structure LINKED viewer — SHIPPED (2026-07-11).** `LinkedMsaStructureView.tsx`
  imports **react-msaview 5.5.0** (+ its `@jbrowse/core` / `@jbrowse/mobx-state-tree` / `@mui` / `mobx` /
  `tss-react` graph) ONLY inside a `React.lazy` component ⇒ its OWN Vite chunk (`LinkedMsaStructureView-*.js`,
  676 kB / 220 kB gz). **Chunk-split VERIFIED against built assets**: jbrowse/mobx-state-tree/tss-react/@mui
  signatures 0× in `main-*.js`, present in the lazy chunk; entry bundle 621.16 → 623.19 kB (+2.03 kB = the
  view toggle + pure mapping only). A `StructurePanel` View toggle picks `linked` (default) vs `ngl` (the NGL
  panel kept as the plain-3-D fallback). The link uses react-msaview's documented `model.mouseCol` /
  `setMousePos` hover contract ↔ NGL `highlightResno`/`onHoverResno`, via the pure unit-tested
  `linked-selection.ts` (`columnToResidueNumber`/`residueNumberToColumn` inverse pair, `msaToFasta`). Gates:
  `cd web && npm run build` + `npx tsc --noEmit` + `npx vitest run` all pass. **Deferred:** chain-offset
  auth-numbering from the mmCIF; a Playwright smoke for the DOM-mounted hover wiring · *(L)*.

**Later — verifiable crowdsourcing ledger** (client crypto + firewall + server + block
wiring SHIPPED this session — `ts/ledger/`; see `doc/archive/evolbrew-roadmap.md`
"Verifiable crowdsourcing ledger" + `doc/archive/ledger-server.md` for the full design)
- **✓ Kernel-hash + platform provenance in manifest — SHIPPED**:
  `ts/ledger/kernel-provenance.generated.ts` (build-baked) + `plugin-provenance.ts` +
  `platform.ts` attestation; deterministic-tier enforcement via `exec-mode.ts` (GPU-f32
  declines to post). See the `block_code_platform_attestation` / `project_reproducibility_firewall`
  memory.
- **✓ `buildBlock` wiring + L0/L1 server — SHIPPED**: `buildBlock`
  (`ts/ledger/transition.ts`) wired via `runEpoch`/`epoch.ts` → `web/src/ledger/post-epoch.ts`
  (`sampler.worker` submits each signed epoch); server (`lambda.ts`/`dispatch.ts`/`storage.ts`/
  `dynamodb-store.ts`) + EigenTrust reputation (`reputation.ts`) + capability URLs + mutual
  KeyClaim. DynamoDbStore is the remaining AWS deploy piece.
- **✓ Rank formula (forfeit-on-burn) — SHIPPED**: `ts/ledger/rank.ts` `computeRanks` =
  EigenTrust reputation × verified-work accrual × forfeit-on-burn, per consolidated key-cluster
  (`rank = reputation·verifiedWork·burnPenalty^{#burns}`; verified work = `steps` credited to
  confirmers + confirmed discoverers, wasm-f64 only). Burns are append-only ledger state
  (`StoragePort.putBurn`/`listBurns`, all three stores + the SAM `BurnsTable`), written by the
  deferred dispute/bisection protocol; read routes `GET /rankboard` + `/rank?signer=` (`dispatch.ts`;
  `LEDGER_BURN_PENALTY`, default 0 = total forfeit). Tests `ledger-rank.test.ts`.
- **✓ Anti-spam (PoW-lite) — SHIPPED**: `ts/ledger/antispam.ts` hashcash leading-zero-bits
  challenge bound to `(blockId, signer)`, verified server-side in `postBlock` (`LEDGER_POW_BITS`,
  default 0 = disabled ⇒ backward-compatible). Stateless, cheap to verify, no rank dependency (does
  not gate zero-rep newcomers). `SignedBlock.powNonce` rides alongside (not in blockId/signature).
  Tests `ledger-antispam.test.ts`.
- **Dispute/bisection fraud-proof protocol** (the burn PRODUCER); **log substrate** · *(L)* · *(remaining)*.
- **Audit tier** = the full Rust/WASM kernel + shared-libm (`ts/detmath.ts`) routing of all
  state-affecting exp/log/pow, for bit-exact cross-engine fraud proofs (mass tier ships
  first; measured V8-vs-JSC divergence documented in
  `doc/findings/ledger-determinism-measurement-2026-07-05.md`) · *(XL)* · overlaps
  Performance/ports (§3.7) and `doc/plans/wasm-everywhere.md`.

### 3.5 Agentic interface

Design record: `doc/archive/evolbrew-agentic-interface.md` (six layers, §7 build order,
§10 two-host scoping). Layers 1 & 3 + both hosts' plumbing shipped this session; the
remaining work is the "genuinely new" reasoners.

**Near-term**
- **Layer 2 — grounded NL → `BuilderConfig` reasoner** · *(M)* · beyond generic
  tool-calling: registry-grounded model choice + explain-back.
- **`import_beast` end-to-end** through Host B chat (tool shipped; exercise the round-trip) ·
  *(S)*.
- **Add Google (Gemini) and OpenAI provider keys to the Assistant page** — the browser
  LLM client (`web/src/agent/llm-client.ts` `makeLlmClient`) has only `AnthropicClient`
  concrete today; add `GoogleClient` / `OpenAIClient` + the paste-key UI options
  (`web/src/panels/LlmKeyPanel.tsx`) so contributors can bring a Gemini or OpenAI key · *(M)*.
- **MCP streaming** for the browser LLM client · *(S)*.
- **`emit-mcp` schema serializer** (`scripts/emit-mcp.ts` + snapshot drift test) · *(S)*.

**Later**
- **Layer 4 — diagnose → propose-delta tuner** (`propose_tuning`, safe-delta-bounded);
  validate heuristics against `doc/findings/*mixing*` before unattended use · *(L)*.
- **Layer 5 — results narration** reasoner over `OutputType` semantics (`summarize_results`
  tool exists; the narrator does not) + `apply_edit` checkpoint-edit-resume within the
  safe-delta boundary · *(M)*.
- **Autonomous mode** — the closed loop run unattended to a convergence target, rail-bounded
  by `--asdsf`/`--target-ess` · *(M)*.
- **Ledger human-gate** for agent writes (READ tools autonomous; POSTING requires a per-post
  human-confirmation token the agent cannot mint) · *(S–M)*.
- **RevBayes-script ingestion** (importer, or let the agent read Rev directly) · *(M)*.
- **Credit-card / paid compute** — DEFERRED (out of scope until the free pasted-key path is
  proven).

### 3.6 BEAST compatibility

Sequencing + design: `doc/archive/foundational-work-plan.md`; the shared legality/run layer
is `doc/plans/compatibility-by-default.md`. S1 (`beastToBuilderConfig`) + the two code-gap
fixes shipped this session.

**Interface audit (#54, findings 1–4, 8–14, 17–19 and 21–25):** validates manifest shapes and
iteration counts before output, keeps help/version free of compute initialization,
wires BDMM types, and reports unsupported epidemic/datatype conversion. EvolBrew
uses inline dates/model JSON, validates active sources, locks configuration during
runs, preserves results on worker/viewer failures, and exposes truthful key-storage
status. Engine/GPU and statistical harness changes are reviewed separately.
General sampled-ancestor alignment/rate proposals (finding 5) remain deferred.

**Near-term**
- **`evolmoves import <xml>` CLI subcommand** ✓ SHIPPED — wraps `beastToBuilderConfig`, writes
  `manifest.json` + `input.sto` + `dates.tsv`/`trait.tsv` sidecars (option values repointed at
  the written files so the manifest is runnable via `evolmoves launch`), prints
  warnings/unsupported to stderr, refuses cleanly if `validateComposition` fails. E2E test
  `ts/__tests__/cli-beast-import.test.ts`. CAP1.3; the "library-only" caveat is removed.
- **S3 round-trip fixture corpus + harness** ✓ SHIPPED — `ts/__tests__/beast-roundtrip-corpus.test.ts`:
  every `doc/examples/beast/*.xml` → `beastToBuilderConfig` → `validateComposition` (asserts OK)
  → `buildRunManifest` → RunManifest export golden (byte-stable JSON round-trip), cross-checked
  against each `.expected`'s asserted-flags line. Added fixture `m` (coalescent + UCLN relaxed
  clock, dated). The correctness backbone for import/fast-mode/MCP.
- **Export round-trip hardening (F1.2)** — confirm `renderBeastLog`/`renderTreeAnnotatorNexus`
  round-trip vs Tracer/TreeAnnotator; add missing columns (e.g. tree-prior hyperparameters) ·
  *(S)* · CAP1.5.

**Later**
- **Widen XML coverage** (opt-in): translate recognized BDSIR/PhyDyn models (currently explicitly unsupported automatic conversion); structured `conversion.unsupported` report · *(M)* · CAP1.4.
  Calendar-date XML extraction is shipped (#42), including declared date formats and backward dates.
- **Deferred (named)**: RevBayes-script import; multi-partition joint import beyond
  `--families`; sampled-ancestor FBD (`SABirthDeathModel`); non-parametric skylines
  (SkyGrid/EBSP); UCED/RLC clocks — all matrix-tracked ✗ with fallbacks.

**Electric Monk Mode (F1.7) — the make-or-break track** (formerly "BEAST fast mode";
`doc/proposals/beast-fast-mode.md`; the fixed-alignment / take-the-alignment-on-faith profile, NOT
BEAST-specific, so named for Douglas Adams' Electric Monk that believed things so you didn't have
to). **PLUGIN RE-ARCHITECTURE SHIPPED (2026-07-10, task #35)** — the three ad-hoc core seams
(`TargetConfig.indelOff`, the ingest gating, `BEAST_MODE_DISABLED_MOVES`) are REPLACED by composable
declarative machinery:
- **(1) Indel → constant** ✓ — the `ownsIndel` `FactorPluginDescriptor` `electric-monk`
  (`ts/factor-registry.ts`); `electricMonkIndelTarget()` (`ts/substmodels/electric-monk.ts`)
  registers a `LikelihoodFactorOverride('indel-pairhmm')` returning constant `logIndel=0` (like
  MixFrag but constant); replaces base TKF92 ⇒ the per-branch pair-HMM is never built (the perf
  win). As an `ownsIndel` owner, `checkFactorExclusivity` + `validateComposition` AUTO-refuse
  `--electric-monk` with `--mixfrag`/`--summed-out-msa`/MixDom; `--sample-indel` is refused too (the
  indel model is off ⇒ no rates to sample). Composes with substitution owners (GTR/CAT/Γ/+I/codon).
- **(2) Gap-wildcard alphabet** ✓ — declarative `PluginDescriptor.ingestGapsAsMissing?`, consumed by
  `ingestGapsAsMissingActive(opts)` in `ts/evolbrew/build-run.ts` (`decodeResidue(gapsAsMissing)` +
  `extendedObservedAlphabet` wildcard). Precondition: alphabet tokens all one char-length. *(new seam)*
- **(3) Rectangular-alignment check** ✓ — an ingest-time precondition (`assertRectangularFixedAlignment`,
  all rows incl. gaps equal length; `validateComposition` is a config-time gate with no alignment data).
- **(4) Disable realigning moves** ✓ — declarative `PluginDescriptor.disablesMoves?` (the
  `requiresBinaryTree` pattern), applied in `ts/run-analysis.ts`, = the effect-derived
  `ELECTRIC_MONK_DISABLED_MOVES` (`ts/mcmc-runner.ts`; pinned by a membership test). *(new seam)*
- The plugin owns `--electric-monk`; `--beast-mode` kept as a documented back-compat alias
  (`normalizeElectricMonkAlias`; old manifests carrying `beastMode:true` unchanged). Gates:
  `electric-monk-felsenstein.test.ts` (★ bit-exact Felsenstein-only), `electric-monk-moves.test.ts`
  (descriptor-driven disable + override), `_stat_db_electric_monk_topology.test.ts` (tree-sampler DB).
- **Phase 2 (REMAINING)** · *(M)*: incremental dirty-node CLV cache in `felsenstein.ts` (the real
  BEAST-parity speed lever) + a per-move CLV-reuse equivalence check.
- **Fixed-input ingest corrected (2026-09-08):** tree-less BioNJ warm starts re-read the original
  columns with gaps as missing data; leaf-only inputs with a tree get complete internal-node column
  connectivity. Production ingest matches an independent JC69 oracle (`electric-monk-input.test.ts`).

### 3.7 Performance / ports

- **Rust production engine + native binary** (the deferred native tier, re-planned 2026-09-24; **P0–P3
  SHIPPED as of 2026-10-21, P4–P5 remaining**): one Rust source → WASM (browser/Node) + a native CLI; TS stays
  the definitive reference. The boundary moves down in phases, each gated on measured RF/s and ESS/s: **P0 ✓**
  (root-PSWM probspace, batched det-math, mathjs off the hot path) → **P1 ✓** (regraft-candidate machinery +
  incremental CLV reuse) → **P2 ✓** (History resident in Rust + the full move set + subst/indel/Mode-2
  params, all bit-identical) → **P3 ✓** (the §I1 runner + a native `evolmoves` CLI — 13 subcommands, ~45
  `native-cli-*.test.ts` gates, `evolmoves mcmc` byte-identical to the TS CLI incl. resume + serial replica;
  build `cargo build --release --features cli`) → P4 (plugin waves — the §A0 substitution/cluster/indel +
  phylodynamics + trait plugins are already ported; the deferred-by-name tail = owner/Mode-2/trait
  resume+replica rungs, CAT-topology, periodic snapshot, TS-exact manifestDigest) → P5 (native-only GPU
  extras behind the WGSL baseline). Targets the measured BAli-Phy gap, which is runtime per attempt, not
  acceptance. Unblocks the ledger audit tier (native and WASM bit-identical via `libm`, no FMA) · *(XL)* ·
  `doc/plans/rust-port.md`, `doc/plans/wasm-everywhere.md`, `doc/proposals/incremental-subst-clv.md`.
- **WGSL gap-block GPU kernel** — currently an orphaned draft; triad gap-block runs TS-only ·
  *(M, low priority)* · `doc/plans/webgpu-port.md`.
- **JAX port** — optional research/TPU tier, off the critical path · *(XL)* ·
  `doc/plans/jax-port.md`.
- **Multi-class site-mixture GPU adoption** — deferred until after the first BAliBASE eval
  (experiments use single site class) · *(M)*.

### 3.8 Experiments & validation

The full campaign (hardware allocation, per-phase gates, $0-AWS plan) lives in
`doc/archive/post-webgpu-experimental-plan.md`; the standing experiment surface is
`doc/plans/experimental-plan.md`. F1.4 diagnostics (Geweke / Vats-Knudson / auto-burn-in /
alignment-trace ESS) — the old M1 code items — shipped and are ✓ in §2.

**Phase V — correctness** (gate before Phase M): V1 linear-space integration **PASS**; remaining
**V2** DNA SBC re-baseline through WGSL, **V3** protein-scale SBC (R=1000, `forwardMemoryBudget=1e5`),
**V4** per-state DB (all five moves, both budgets), **V5** three-tier numerical parity
(`npm run test:gpu`) · *(M, GPU-hours)*.

**Phase M — mixing** (figure of merit ESS_LL/sec): **M2** replica-ladder protein followups
(`doc/plans/replica-ladder-and-kernel-mix-survey.md`); **M3** multi-stage hyperparameter
screen (Plackett-Burman → focused grid → 12-leaf holdout); **M4** DEG-exclusion (see §3.1) ·
*(M–L)*.

**Phase B0/B — accuracy**: **B0** intermediate Pfam validation; **B1** BAliBASE harness
(SP/CS scores, `ts/experiments/balibase.ts`); **B2** RV11 (4-leaf); **B3** RV12 (8–12-leaf,
Ada-only); baselines (MAFFT/BAli-Phy/consensus); **B4** comparison table + Pareto plot (the
headline paper figure) · *(L, multi-day)* · AWS escape hatch needs g5/g6 entries in
`scripts/aws/launch-sbc.sh` (`doc/plans/aws-execution.md`).

**Model-comparison / ecosystem follow-ups**: F4.4 generalized stepping-stone (Fan 2011) + a
CLI subcommand; F4.5 Snakemake multi-tool benchmark suite; F6b end-user tutorials /
getting-started guide · *(S–M each)*.

**LOW PRIORITY — consensus-decoder comparison** (Ian, 2026-11-09: "may merit a downstream
experiment but it's far from an immediate priority"). Once the progressive-MEA decoder of
`\secref{decoding}` exists (plan: `doc/plans/decoding-warm-start-and-consensus.md`), compare the
two ways of producing a consensus alignment from a posterior sample: the current column-DAG
beam search of `\secref{mea}`, which can only emit columns some sample actually contained, versus
summarising the trace down to pairwise residue posteriors and running progressive MEA +
refinement, which can construct a column no sample contained. The unrestricted search attains a
strictly better value of the stated expected-accuracy objective; the restricted one cannot invent
homology the posterior never visited; and summarising to pairwise marginals discards the joint
column structure the DAG retains — so the three-way trade (objective value, conservatism,
information loss) is what the experiment has to measure, and the deciding measurement is not yet
specified · *(S once the decoder exists; blocked on it)*.

---

## 4. Living-doc note

This roadmap is a **living exception**: like the `doc/archive/competitive-platform-roadmap.md` it
replaces, it stays in `doc/plans/` permanently and is **never archived**. Keep it in sync as
work ships — flip §2 rows to ✓ with evidence, and move §3 items out as they land — per the
"keep the project in sync" checklist in `CLAUDE.md`. When a *detailed* plan it links fully
ships, archive that plan and repoint the link here; this roadmap itself only ever grows and
gets edited, never moves.

### Engine/GPU and statistical validation review (#54)

The separate engine change carries findings 6–7, 15–16 and 20: pinned realignment
certain-reject handling, complete column-memo keys, current GPU harness APIs and
host cleanup, and the statistical methodology documented in `ts/__tests__/STAT_TESTS.md`.
These changes require bit-identity, resume-invariance, hook-RNG and methodology review.
