# Rust-port completeness audit (2026-10-11)

**Source:** comprehension workflow wf_5235c724-e23 (9 auditors). Answers: (1) LaTeX∩TS→Rust impl+tested, (2) EvolBrew web wasm-vs-TS, (3) exposed-surface port inventory. Per-family specs in the workflow journal.

# EvolMoves TS→Rust Port — Definitive Completeness Audit

Scope: Phase-1 goal = every LaTeX-specced + TS-implemented algorithm is also implemented in Rust **and** gated bit-identically (0.00e+0). "DONE" below requires BOTH a Rust impl AND a parity gate; I separate strict-0.00e+0 gates from machine-precision (<1e-9/1e-12) gates where the distinction is real.

---

## AUDIT 1 — LaTeX∩TS → Rust (impl + tested)

### Status by family (consolidated)

**Core MCMC moves** — DONE (Rust impl + 0.00e+0 final-state gate): alignBranch, alignNode, alignSubtree, PruneGraft/SPR, PruneGraftAlign/SPRA, NNI, NNIA, TreeScaling, BranchSliding, reattachMtm, sliceBranch, slideNode, slideNodeAlign. Plus all the supporting kernels (Felsenstein peel + root PSWM, gap-prob/2F1, GapTraceback, AlignTraceback, StatePathToPairAlign, MostProbableStatePath, banded + minimal + local envelopes, TriadElim/Forward/RestoreNull, SMIDE Forward + traceback + linspace, TKF91/92 matrices + triad + eqm-length, BuildMSA + all history surgery, SampleSubtree/SamplePaths/SampleMidpoint, AlignNodes/SplitAndAlign, slice sampler). **GAP-IMPL:** BMTR/batchReattach + deferred-pendant.

**Substitution models** — DONE: single-class Felsenstein (JC69/K80/HKY/F81/LG/WAG/JTT/Dayhoff/mtREV/HIVb all peel through the generic engine as fixed dense Q), GTR construction + block-Gibbs (single-class + ×mixture pooled E-step), +I/+Γ/+I+Γ + pInvSlide/alphaSlide, GY94-M0, codon-site-ω (FUBAR), RASER global-ν, branch-ω, branch-site-ω, MutSel (aa+codon), MutSel-sites, CAT-Poisson DP + CAT-GTR, C-mixture, partitions (linked + unlinked-GTR), Rate4Site, MixDom. **GAP-IMPL:** RASER per-site ν, CAT moving-align repair, CAT moving-topology, CAT data-informed profile move, branch-site-ω moving-align repair.

**Indel models** — DONE: base TKF92 (joint/triad/root-length/indel-assembly/λμr sampling), Electric Monk (indel-off, strict 0.00e+0), MixFrag fixed mixture (strict 0.00e+0). **GAP-IMPL:** MixFrag fragtype-mixture *sampling* (`--sample-mixfrag`), geometric-gap target plugin, tabulated-likelihood. **TS-ONLY-BY-DESIGN:** GGI model (deliberately approximated by TKF92).

**Tree-prior / phylodynamics (Mode-2)** — ALL 25 DONE (0.00e+0 final-state): coalescent (contemporaneous+serial)+neGibbs, Yule, crBD, FBD(r=1), FBD-SA(r<1)+RJ toggle, BDSKY, BDSIR, PhyDyn, SEIR-PhyDyn, EpiInf, growth-exp, growth-logistic, BDMM + skyline + origin-freq, MASCO + skyline, node calibration (naive + Heled-Drummond), monophyly constraint, tip-date uncertainty, strict + UCLN clocks, all dated node/time moves, timeValidSlide/-Mtm. **No port gap**; one *spec* gap (SEIR-PhyDyn `\secref{seirphydyn}` is cited by code but never written in any .tex). **Spec-placeholder (not in TS either):** nonparametric Bayesian-skyline Ne coalescent; other clocks (UCED/Thorne-Kishino/random-local).

**Cluster/DP + phylogeography + ancestral** — DONE: TKF-DP cap-2 (likelihood + prior + reassign + pottsSlide + alphaZSlice, all 0.00e+0), trait-CTMC data factor + 4 moves + ×topology (0.00e+0), MASCO, ancestral-sequence Gibbs term (single-class, isolated chain, 0.00e+0). **DROPPED:** TKF-DP cap>2 dynfield (Ian, 2026-10-11 — stays TS-only; only the LF-6 perf kernel exists in Rust). **GAP-IMPL:** TKF-DP T_coup tempering axis, TKF-DP column-changing/born-repair, TKF-DP annealed + tkfdpTopology, trait prior-fold in accept delta (#101/#102), ancestral mixed-chain onHistoryProposed redraw, ancestral under +Γ/CAT, logAncestralSequencesProb, withAncestralSeqs summed-out target. **GAP-GATE:** standalone generic withIndelOrdering (ψ ported inside MixDom only; chain logHR at <1e-9 floor, not 0.00e+0).

**TS-ONLY-BY-DESIGN (post-run tooling / infra, deliberately not ported):** MEA consensus, posterior summary/MCC, ledger + rank + antispam, phylodynamics/substitution trace readouts (plugin-reports).

### Flat gap list

**A. Genuinely unported (GAP-IMPL) — no Rust impl at all**

Production-reachable (CLI flag or web config exposes it):
- RASER per-site ν — `--sample-raser-persite` (the single biggest production-reachable missing substitution model)
- MixFrag fragtype-mixture sampling — `--sample-mixfrag`
- CAT moving-alignment repair / CAT moving-topology / CAT data-informed profile move
- branch-site-ω moving-alignment repair — `--branch-site-omega-moving`
- TKF-DP column-changing (born-repair / moving-align) + tkfdpTopology + T_coup coupling axis
- BMTR / batchReattach + deferred-pendant — `--weight-batch-reattach` (DEFERRED-BY-NAME rust-port.md:633)
- tabulated-likelihood — `--tabulate-time-grid` (also has no TS behavioral test — fix TS first)
- Multi-family / multi-locus linkage (shared tree)
- Replica exchange / MC³ (runner level)

Programmatic-only / research / peripheral:
- geometric-gap target plugin (#157, seam demonstrator, not CLI-reachable)
- Forward TKF92 simulator (SBC use)
- withAncestralSeqs summed-out-MSA target + examples + alignment-auxiliary (F2.9, un-specced)
- logAncestralSequencesProb density companion; ancestral mixed-chain redraw; ancestral under +Γ/CAT
- trait prior-fold in accept delta under bl-prior/Mode-2 (#101) — ✅ SUPERSEDED: closed 2026-11-01 as T0.1 of `doc/plans/rust-port-ts-retirement.md` (gate §A5e) + Dirichlet +∞ op_hr (#102)
- NN attachment-residual candidateScorer + featurizer/reward/net (always-off research seam)

Spec-placeholders (not in TS either — no port owed): Bayesian-skyline Ne coalescent; UCED/Thorne-Kishino/random-local clocks.

**B. Impl'd-but-ungated (GAP-GATE) — Rust exists, no 0.00e+0 bit-identity gate**
- Native MCMC runner shell (runner.rs inc 1-3 gated 0.00e+0; the full MCMCResult/trace/ESS/adaptive-weight assembly is unported — 19-inc ladder #82 mostly open)
- Warm-start fsa module (BioNJ/Viterbi/pair-FB/pair-posteriors/Newton/AMAP/Fitch/distance) — ported + WASM-wired but gated at machine precision (<1e-9/1e-12) / golden fixtures, not Rust==TS 0.00e+0
- Production WASM kernels (SMIDE Forward, Felsenstein) — gated at machine precision by design (probspace ~1e-12, DB-safe); several bit-identical by construction (P0.3 reversible-exp, same-libm detmath) but tests don't assert it
- Standalone generic withIndelOrdering (ψ 0.00e+0 inside MixDom; standalone chain floor <1e-9)

**C. Dropped**: TKF-DP cap>2 dynfield (explicit Ian decision 2026-10-11).

---

## AUDIT 2 — EvolBrew web app

### Verdict

**The web app runs path (a): TypeScript `runMCMC`, NOT the whole-chain Rust engine.**

Trace: `web/src/sampler.worker.ts:238` runOneEpoch → `ts/ledger/epoch.ts:193` runEpoch → `ts/mcmc-runner.ts:3751 runMCMC`. Confirmed by grep: **zero** `engine_move_chain`/`engine_handle_new` calls anywhere in `web/` or in `ts/mcmc-runner.ts`/`ts/mcmc.ts` (the only non-test hit is a comment in factor-registry.ts:52).

What IS Rust in a live web run: the inner numeric kernels only — SMIDE Forward (all tiers), Felsenstein pruning + up-down, reversible exp(Q·t), Holmes-Rubin E-step, MixDom/dynfield/mixfrag kernels, and the detmath transcendentals (fdlibm) — reached as per-kernel WASM shims under TS orchestration. Move selection, history surgery, HMM construction, proposal densities, accept/reject, prior evaluation, and I/O all run in TS/JS.

The complete, bit-identical (0.00e+0 across Classes A–F), 4–6.5× faster whole-chain Rust engine (`engine_move_chain` / `EngineHandle`, wasm_api.rs:1805/2558) **exists and is validated but is unwired** — its only callers are `ts/experiments/engine-vs-ts-bench.ts` and the parity tests. So: engine = DONE-but-UNUSED; web/CLI runner = GAP-IMPL. (Note: `engine_run_mcmc` named in prompts does not exist; the entries are `engine_move_chain` [batch] and `EngineHandle`/`engine_handle_new` [resident].)

### What must change to make the web MCMC run the Rust engine (I8 streaming wiring)

1. **Extend `EngineHandle` to emit a full per-sample payload.** Today `step()` returns only `[move_type, log_hr, accepted]` + `branch_lengths_json()` + `indel_rates()`. The worker's `LiveSnapshot`/`onSampleState`/`onThinnedSample` callbacks need, per thinned sample: a serialized `History` (topology + pairwise alignments), all sampled `extra` scalar slots (GTR/ω/α/etc., not just λ/μ/r), and logL/logPrior. `engine_move_chain` already assembles exactly this into `MoveChainOut` (engine.rs:21054), so the batch path is close — the streaming path just needs the same payload emitted incrementally.
2. **Re-point `ts/ledger/epoch.ts:runEpoch`** (or add an engine-backed variant) to drive `engine_handle_new` + `handle.step()` (or one `engine_move_chain` crossing per epoch), decoding the returned serialized History back into a TS History for `buildSnapshot`/`computeConsensus` — instead of calling TS `runMCMC`. Checkpoint/RNG/ledger-block machinery can stay (MT19937 is already byte-compatible, rng.rs).
3. **Promote `web/src/sampler-protocol.ts` FromWorker into the public streaming API** per [[all-rust-engine-public-protocol]], keeping the existing setup/sample/msa/results/done message shapes the dashboard renders.
4. **Coverage parity**: the engine currently refuses some combos the TS path allows (e.g. `--sample-gy-omega` + +Γ/+I). A full cutover needs the engine to cover every model the web config page can emit, or the worker to fall back to TS `runMCMC` for the unsupported subset.

This is deliberately Phase-4 work per [[rust-port-governing-phase-plan]] (runner 0% Rust, retire TS) — a known deferral, not an oversight. The gap is pure integration/wiring; numerical correctness is already proven 0.00e+0.

---

## AUDIT 3 — Exposed surface: honest % Rust vs TS

**At the user-invocation level: ~0% is native Rust.** There is no `rust/src/main.rs` and no `[[bin]]` in `rust/Cargo.toml` (cdylib+rlib only; sole `[[example]]` is gpu_probe). All 11 CLI subcommands + MCP server + ledger server run as TypeScript under Node/tsx. Orchestration of every command is 100% TS.

Surface-by-surface:

| Surface | Rust status |
|---|---|
| Native binary | **GAP-IMPL** — does not exist (P3 unstarted) |
| CLI `mcmc`/`launch` orchestration | TS `runMCMC`; bit-identical Rust engine exists but **UNWIRED** (GAP-GATE for production path) |
| Per-kernel WASM inside a run (SMIDE/Felsenstein/reversible-exp/HR/MixDom/dynfield/mixfrag) | **DONE at machine-precision** (<1e-9/1e-12, not 0.00e+0) — the live Rust backend |
| detmath transcendentals (fdlibm) | **DONE** — live backend, bit-identical by same-libm construction |
| CLI `init` warm-start | **PARTIAL** — FSA numeric kernels ported + WASM-wired (machine-precision gates); pipeline/input-assembly is TS |
| CLI `import` (BEAST XML) | **GAP-IMPL** — entirely TS |
| CLI `consensus-alignment`/`-tree` (MEA, `\secref{mea}`) | **GAP-IMPL** — TS |
| CLI `score-msa` / `posterior-predictive` / `marginal-likelihood` / `model-finder` / `calibrate-weights` | **GAP-IMPL** — TS analytics/tooling |
| I/O Newick r/w, decimal-year, Stockholm annotations | **DONE** — Rust + 0.00e+0 parity |
| I/O FASTA/Stockholm→History, NEXUS r/w, BEAST XML, trace writers | **GAP-IMPL** — zero Rust |
| Native runner shell (MCMCResult assembly) | **PARTIAL/GAP-GATE** — inc 1-3 gated 0.00e+0; ESS/adaptive-weights/error-tallies/trace-export unported |
| sampler-protocol streaming API | **GAP-IMPL** — no Rust, no ts-rs `bindings` feature |
| Replica (MC³) + worker pool | **GAP-IMPL** — zero Rust |
| Checkpoint / resume | **GAP-IMPL** — zero Rust |
| MCP + ledger servers | **TS-ONLY-BY-DESIGN** |

**Honest verdict:** the *hot arithmetic* of a production run is Rust (via WASM); *everything orchestrational and I/O* is TypeScript. The Rust engine is DONE as a validated artifact (0.00e+0, 4–6.5× faster) but is NOT the thing any user runs. Only 3 of ~9 I/O pieces are Rust+gated. Native binary, replica, checkpoint, streaming API, and all 7 analytics subcommands have zero Rust.

---

## Prioritized remaining-port list (critical-path first)

1. **Wire the Rust engine into the production runner** (highest leverage). The engine is complete and 0.00e+0-gated; connecting `run-analysis.ts`/`mcmc-runner.ts` to `engine_move_chain`/`EngineHandle` captures the measured 4–6.5× win and de-risks everything downstream. Prerequisite: coverage-parity fallback for engine-refused model combos. *(Phase-4 per plan; not in flight.)*
2. **Native runner shell R4–R8** (#82 ladder — *in flight*, inc 1-3 landed). Full MCMCResult/MCMCTrace assembly: ESS/R-hat, adaptive move weights, error tallies, thinning/trace export — the shell any native or web-engine path reduces into.
3. **Native Rust binary** (P3). No `main.rs`/`[[bin]]` yet; the blocker for a non-Node CLI. Depends on #2.
4. **I/O layer completion** (*partially in flight*, [[rust-port-io-layer]]). FASTA parse + Stockholm/FASTA→History assembly (the named next increment) → NEXUS r/w → BEAST XML import → trace writers. Newick/decimal-year/Stockholm-annotations already DONE.
5. **Web-app engine wiring** (I8 / sampler-protocol streaming — AUDIT 2 items 1-4). Depends on #1 + the EngineHandle payload extension.
6. **Production-reachable model gaps** (correctness-visible to users): RASER per-site ν; MixFrag fragtype-mixture sampling; the moving-alignment/born-repair cluster (CAT-repair, CAT-topology, branch-site-ω-moving, TKF-DP column-changing) — all blocked on the unbuilt engine `onHistoryProposed` hook, the single biggest shared dependency; BMTR + deferred-pendant.
7. **Niche §A indel targets**: tabulated-likelihood (add a TS behavioral test first — it currently has none), geometric-gap target (low priority, seam demonstrator).
8. **Analytics subcommands** (MEA consensus, score-msa, posterior-predictive, marginal-likelihood, model-finder, calibrate-weights) — lowest priority; post-run TS tooling, arguably TS-ONLY-BY-DESIGN unless a native binary needs them.
9. **Replica (MC³) + checkpoint/resume + sampler-protocol ts-rs codegen** — Phase-4 orchestration.

**Explicitly deferred / out of scope (not gaps to close):** TKF-DP cap>2 dynfield (DROPPED, Ian 2026-10-11); NN kernel (research, always-off); MEA/posterior-summary/ledger/trace-readouts (TS-ONLY-BY-DESIGN); GGI model (approximated by TKF92 by design); Bayesian-skyline Ne + UCED/Thorne-Kishino/random-local clocks (spec placeholders, not in TS).

**Two honesty flags on "0.00e+0" claims:** (i) CLAUDE.md's blanket "whole engine-logsub-parity suite = 0.00e+0" is literally true for final-state assertions (MSA/BL/topology/params all `toBe(0)`) and for the later gates' logHR, but ~13 earlier §29 gates + several single-class substitution gates still assert the *scalar logHR* with loose `toBeLessThan(1e-9)` thresholds (never tightened post-residual-elimination); the sampling outcome is bit-identical but the logHR assertion itself would not trip on a future 1e-14 regression — a canary-rule loose end worth tightening. (ii) The single-class Felsenstein logSub carries a deliberate ~1e-12 probspace-peel residual (P0.1 design choice, not an unported fast path) and is gated ≤1e-9, not strict 0.

Report files referenced (absolute paths): `/home/yam/evolmoves/doc/plans/rust-port-phase1-closeout.md`, `/home/yam/evolmoves/doc/plans/rust-port.md`, `/home/yam/evolmoves/doc/findings/rust-port-residual-elimination-2026-09-27.md`, `/home/yam/evolmoves/ts/__tests__/engine-logsub-parity.test.ts`, `/home/yam/evolmoves/rust/src/engine.rs`, `/home/yam/evolmoves/rust/src/wasm_api.rs`, `/home/yam/evolmoves/web/src/sampler.worker.ts`, `/home/yam/evolmoves/ts/ledger/epoch.ts`, `/home/yam/evolmoves/ts/mcmc-runner.ts`.