# Rust port: from WASM hot kernels to a native engine

> ⇒ **Sequencing is now governed by `doc/plans/rust-endgame.md` §6.** That plan is the active
> programme (Rust-native for everything below the web layer, no capability losses); read an item
> here only through its §7 mapping table, and take the next increment from §6.

Status: **revised 2026-09-24** (previous revision 2026-06-04). The June plan's immediate goal, WASM hot
kernels called from TS, has shipped, and so has the probability-space kernel conversion
(`doc/findings/probspace-conversion-2026-07-13.md`). This revision answers three questions: what it would
take to port the rest of the TypeScript to Rust and ship a native binary alongside the WASM build; whether
that would close the performance gap to BAli-Phy; and how a native build could make better use of the GPU
than WebGPU allows without breaking the web version. Companion docs: `webgpu-port.md`, `wasm-everywhere.md`,
`jax-port.md`, `roadmap.md` §3.7, `doc/proposals/incremental-subst-clv.md`.

## Governing phase plan (Ian, 2026-09-26 — the sequence of record)

The port proceeds in FOUR ordered phases. Do NOT interleave a later phase's work into an earlier one
(e.g. no perf/native-style changes while Phase 1 is incomplete).

- **Phase 1 — Rust bit-identical to TypeScript in ALL cases.** Make every ported path byte-identical to
  `runMCMC`/the TS reference. **No discrepancy is too small to investigate** — zero-or-nonzero is the only
  distinction; magnitude only sets priority. As discrepancies surface, **canonicalize non-canonical orders
  (sort/summation) and fix other silent/hidden issues** (the child-order fix and the logIndel/prior
  summation-order fix are of this kind). Golden re-baselines that arise HERE come from correctness fixes
  (canonicalization) and are allowed when their origin is precisely understood and verified harmless.
  **Also a Phase-1 guiding principle: be asymptotically performance-identical to TS** — never port an O(L)
  algorithm to O(L²) (or O(V)→O(V²), etc.); the whole point of the port is to improve performance, so a
  complexity-class regression defeats it. This is harder to enforce than bit-identity (it is a guiding
  principle here, with the full guarantee delivered in Phase 2), but any ASYMPTOTIC regression vs TS
  introduced by the port is a Phase-1 concern to fix (they are bit-neutral); pure CONSTANT-FACTOR perf
  (scratch pooling, alloc churn, redundant same-complexity rebuilds) is deferred to Phase 2.
  **Exit criterion: every existing TypeScript test passes in Rust, bit-identical.** This is LARGE — it
  is the whole TS surface, not just the core moves already in the engine: ALL plugins (codon site-ω,
  RASER, branch-site ω, MutSel, CAT/CAT-GTR, MixDom, MixFrag, TKF-DP/dynfield, Rate4Site, partitions),
  ALL tree priors + phylodynamics (Yule, crBD, FBD/FBD-SA, BDSKY, BDSIR, PhyDyn, EpiInf, growth-coalescent,
  BDMM, MASCO), Mode-2 dated time-tree (clocks, calibration, tip-dating, dated moves), the trait CTMC, the
  replica/multi-family runners, warm-start, and I/O — each ported and driven to bit-identical. The
  engine today covers only the core kernel + moves + substitution params + GTR/+I/+Γ; the rest is the bulk
  of Phase 1.
- **Phase 2 — Re-baseline on Rust.** Keep everything bit-identical but now favour PERFORMANCE, then
  NATIVE-RUST STYLE, over keeping the TypeScript untouched (TS follows Rust). Tiny golden/test changes are
  acceptable ONLY when their origin is precisely understood and verified harmless. This is the audit's
  re-baseline themes (`doc/findings/rust-parity-awkwardness-audit-2026-09-26.md`): alloc/loop hygiene,
  align→probspace, vectorized reductions, incremental carried-CLV, etc. **EXPLICITLY (Ian, 2026-09-28):
  Phase 2 also does a dedicated pass to REMOVE the awkward round-trips + baked-in weirdnesses we KEPT
  during Phase 1 solely to stay TS-bit-identical** — log→exp(→log) ping-pong (build a log matrix then
  exp it straight back in a prob-space pullUp), the align-proposal base-vs-current `scorer_q` conditional
  (task #49), TS-mimicry clamps/orderings that aren't genuine numerical safety, JS-provenance micro-detours.
  Rule: keep constructs that are there for CORRECTNESS/numerical-safety; drop the ones that exist ONLY to
  byte-match TS. See the finding's §6 mandate for the running list.
- **Phase 3 — Catch up to `main`.** Bring the port up to date with recent commits to `main` plus incoming
  PRs to `main`. **Moving-target assessment (2026-09-26):** the port mirrors the MOVE-KERNEL surface
  (`mcmc.ts` move logic, `mcmc-runner.ts` runner, `felsenstein.ts`/`tkf.ts`, `priors.ts` prior TERMS,
  `substmodels/*`, `timetree/*`). A PR is only a moving target if it touches that surface.
  - **PRs #55 / #56 / #57 — NOT moving targets; safe to merge anytime.** #55 (MASCO import naming) +
    #57 (fixed-alignment semantics for BEAST import) touch `io/beast-import.ts`/`evolbrew/build-run.ts`/
    `io/warm-init-input.ts` — INGEST + warm-start, not the move kernel; #56 (calibrated-weight manifest
    replay) touches `cli/evolmoves.ts` — CLI path resolution. None touch any file the Rust engine mirrors.
    The only overlap is docs (`CLAUDE.md`/`roadmap.md`/`README.md`) — resolvable text conflicts, not engine
    conflicts. They also don't collide with this branch's Phase-1 TS canonicalizations (`tree.ts`
    `computeDirectedTopology`, `mcmc.ts` `computeLogIndel`, `priors.ts` `exponentialBranchLengthPrior`).
    Recommendation: merge them; then merge `main` into the port branch to keep docs in sync (cheap now,
    a bigger doc conflict if left).
  - **PR #58 — IN FLUX, do NOT merge; CHECK WITH IAN FIRST (2026-09-26).** It IS a moving target: +1384/−475
    touching `mcmc-runner.ts` + `wasm/felsenstein-wasm.ts` + `cache/column-memo.ts` (the runner + felsenstein
    shim + column memo — all engine surface), plus many `_stat_`/web tests. **Ian has sent #58 back to the
    contributor to be SPLIT into two PRs — one for CLI/UI, one for the ENGINE (the latter requiring closer
    review).** So by the time Phase 3 reaches it, #58 may no longer exist, or may exist in reduced form with a
    second PR carrying the rest. **Do not merge the engine PR without checking with Ian first** — treat any
    current #58 diff as non-final and re-scope against whatever the split produces.
  - **Merge cadence:** #55/#56/#57 merged to `main` 2026-09-26; `main` merged into the port branch the same
    day to keep docs in sync (they collided only in `CLAUDE.md`/`roadmap.md`/`README.md`, resolved as text).
- **Phase 4 — Switch over.** Make Rust the main version, including porting evolbrew.org to use Rust. Retire
  the TypeScript version (perhaps maintained a while solely to debug further discrepancies). **Scope note
  (2026-09-26, §16):** "port evolbrew.org" is an iceberg — under the all-Rust decision the engine also
  becomes the public STREAMING API (`sampler-protocol.ts`), which requires the full **runner** port (P3:
  burn-in/thinning/ESS-stopping/adaptive-weights/replica/checkpoint/epoch — 0 % Rust today) PLUS three
  derived-payload subsystems (ResultsMsg consensus = MEA/MCC/Newick; LiveSnapshot boil; classEss) and
  generated protocol types (`ts-rs`). See §16's Phase-4 scope-expansion + the §14 boundary fork.

**Current position: Phase 1.** The logHR exact-0 diagnosis
(`doc/findings/rust-port-loghr-exact-zero-diagnosis-2026-09-26.md`) is Phase-1 work; the audit's
performance themes are Phase-2 and are DEFERRED until Phase 1's exit criterion is met.

## 0. Summary

1. **What a full port would take.** About 75k lines of production TypeScript are in scope: the kernel,
   the moves, the likelihood, the runner, and the plugins. Tooling, the ledger server, the web app and
   experiments are not (§1). Writing all of it a second time is not the recommendation, because every new
   plugin would then have to be built twice. Instead, **make Rust the production engine for both builds.**
   The same crate would compile to WASM for the browser and Node, and to a native binary for the CLI.
   TypeScript stays what `CLAUDE.md` already says it is: the definitive, spec-faithful reference that Rust is
   checked against (§4). Porting happens one layer at a time, pushing the TS↔Rust boundary downward, and
   each phase has to pay for itself in measured throughput before the next one starts (§5).
2. **Would it close the gap to BAli-Phy?** It targets the gap we have actually measured. That gap is
   **runtime per topology attempt**, not acceptance: on globins BAli-Phy produces about 8× more RF change
   per wall-second, while the per-attempt topology-change rates are comparable
   (`doc/findings/baliphy-movesec-timing-2026-07-14.md`). The recurring claim that we "mix worse" is a false
   alarm (`doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`). The cost comes from recomputing
   per-branch likelihoods (CLVs) for every candidate. Closing it needs **both** BAli-Phy-style incremental
   CLV reuse (`doc/proposals/incremental-subst-clv.md`), which is algorithmic and independent of language,
   **and** the move loop running natively rather than in TypeScript, which is this plan (§3).
3. **A better GPU path on native without hurting the web.** Yes, as long as the WGSL kernels remain the
   portable baseline and every native-only capability is added behind adapter feature detection. The
   native-only extras are larger buffers, push constants, f64 on Vulkan/DX12, timestamp queries, a
   GPU-resident engine state, and optionally a CUDA backend for the two hottest kernels. The web build never
   compiles or depends on any of them (§7).

## 1. Where we are (September 2026)

### 1.1 What is already in Rust

`rust/src/`, about 13k lines, one crate with `crate-type = ["cdylib","rlib"]`, plus the `wasm` feature for
wasm-bindgen and the `gpu` feature for the wgpu host:

| Area | Rust | Wired as |
|---|---|---|
| SMIDE Forward, **probability space** (full, linear-space, band), plus the log-space kernels and the divide-and-conquer traceback | `smide.rs`, `smide_probspace*.rs` | WASM production default |
| Felsenstein, probability space and log space; root PSWM; paired; IUPAC expansion | `felsenstein*.rs` | WASM (the root-PSWM batch path is still **log space**, §2) |
| Deterministic `exp(Qt)` and the det-math scalar transcendentals (`det_exp`, …) | `matexp.rs`, `wasm_api.rs` | the ledger's bit-exactness substrate (`ts/detmath.ts`) |
| FSA pipeline, MixDom, dynfield, Holmes-Rubin, TKF92 probabilities | `fsa/`, … | WASM |
| wgpu host running the **same** WGSL files as the browser | `wgpu_host.rs`, `wgpu/` | parity tests; native GPU probe |

The GPU tier deliberately stays in **log space**: probability space in f32 was measured to be numerically
unusable (`probspace-conversion-2026-07-13.md`).

### 1.2 What is still TypeScript

Production TypeScript by area, in lines, excluding tests:

| Area | Lines | Needed for a native binary? |
|---|---:|---|
| Core (`ts/*.ts`: mcmc, mcmc-runner, history, msa, tkf, carried-clv, reattach-peel-probspace, replica, run-analysis, options, …) | 39.3k | yes; this is the engine |
| `substmodels/` | 9.2k | per plugin |
| `timetree/` | 7.9k | per plugin |
| `cluster/` (TKF-DP, dynfield, CAT) | 7.7k | per plugin |
| `io/`, `fsa/`, `moves/`, `cache/`, `phylogeo/`, `posterior/`, `postproc/` | ~11k | mostly yes |
| `cli/` | ~3k | replaced by a Rust CLI |
| `ledger/`, `mcp/`, `agent/`, `evolbrew/`, `benchmarks/`, `experiments/`, `webgpu/` dispatchers | ~29k | no: these stay TS (host tooling), or their wgpu counterparts already exist |

That makes about **75k lines of engine and plugin code** for a feature-complete native binary. There are
also ~75k lines of tests, including 100+ `_stat_*` DB/SBC gates. §8 explains why those tests do **not**
need rewriting: they can be pointed at the Rust engine through its WASM build.

## 2. Where the wall-clock goes now (2026-09-24 profile, `main`)

**Workload:** `evolmoves mcmc`, the globins benchmark (10 sequences × ~150 aa, LG, tree-less input so a
BioNJ warm start is used), default move mix (topology through the SPRA+pendant MTM), 400 iterations,
seed 1. Intel Xeon W-3223, Node 20.8, `--cpu-prof`. Wall time: 89.7 s. WASM loads correctly, as of the
Node-ESM loader fix `2650c1e1`.

| Bucket | Share | What it is |
|---|---:|---|
| **TypeScript** (total) | **~60%** | everything below that isn't WASM |
| TS probability-space regraft peel (`reattach-peel-probspace.ts`: `insideProbspace`, `outsideProbspaceRestAtP`, `pullUp*`) | **25% self** | the amortized per-candidate peel for the reattach weight; TS-only |
| Regraft candidate scoring (`scoreEdge`, carried-CLV) | 28% inclusive | likelihood-weighted attachment selection; TS-only |
| `BuildMSA` + msa/pairalign bookkeeping | ~10% inclusive | history → MSA reconstruction, repeated per candidate |
| mathjs `DenseMatrix` (matrix exponentials in TS) | ~5% | `precomputeFelsensteinParams` and friends |
| **WASM** (total) | **~26%** | the shipped kernels |
| `felsenstein_batch_columns_log_profile` (root PSWM, **log space**) | biggest single WASM consumer | root profile for AlignNodes; not yet probability space |
| `det_exp` / `det_ln` called one scalar at a time from TS | ~9% | the det-math seam inside TS `logSumExp` |
| GC | 3.5% | |

**What this implies for the port:**
- The WASM kernels are now about a quarter of the time. Making them faster again, including natively,
  caps out around 1.3× end-to-end.
- The dominant cost is **TypeScript code that does kernel-shaped work**: the regraft peel, candidate
  scoring and BuildMSA. That is exactly the per-candidate recomputation that makes BAli-Phy about 8× faster
  per attempt (§3). It is also where the JS↔WASM boundary costs accumulate.
- So the first port target is not another kernel. It is **the regraft-candidate machinery**:
  `reattach-peel-probspace.ts` + `carried-clv.ts` + the flat tree/MSA views they read (§5, phase P1).
  Ideally it arrives together with the incremental-CLV design.

## 3. Would a native build close the gap to BAli-Phy?

**Measured facts** (`doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md` is the canonical summary):
- Both samplers run the same algorithm: Gibbs-∝-likelihood SPR over all edges, scored by the same
  full-tree substitution likelihood, with the alignment marginalized at accept.
- Per topology *attempt*, the rates at which topology actually changes are comparable. The older "BAli-Phy
  SPR accepts 22–30%, ours 0–1%" figure compared BAli-Phy's any-move-accepted statistic `X0` with our
  topology-change rate, and per-sample lag-RF compared one full BAli-Phy sweep with single EvolMoves moves.
  Neither is a like-for-like comparison.
- The real gap is throughput: about 8× more RF per wall-second on globins. BAli-Phy caches per-branch CLVs,
  so scoring a candidate costs an incremental delta, while we re-peel per candidate
  (`baliphy-movesec-timing-2026-07-14.md` "ROOT CAUSE").

**Assessment:**
- The ~8× splits into two levers that multiply: **(a) doing less work per candidate** (incremental CLV
  reuse, which is algorithmic and language-independent) and **(b) doing that work faster** (this plan).
  §2 shows (b) matters: ~60% of the time is TS executing kernel-shaped loops.
- **Estimate, not yet measured:** moving the move loop into Rust should give 2–4× over the current
  WASM-plus-TS state for the Rust engine running in WASM, plus 1.2–2× for native over WASM (AVX2/NEON versus
  `simd128`, no WASM bounds checks, native threads). The phased plan measures each step, so these estimates
  get replaced by numbers as the work proceeds.
- **Order of operations:** (1) build the incremental-CLV cache in TS first, because it's the reference and
  the port carries it over; (2) port the regraft-candidate machinery (P1) and measure; (3) continue down the
  phases only while each one pays off. Report progress with the F4.5 harness as **RF/s and ESS/s**, never
  per-iteration numbers across tools.

## 4. Strategy: Rust as the production engine, TS as the executable spec

### 4.1 Options considered

| Option | Result | Verdict |
|---|---|---|
| **A. Two full implementations** (port all TS; keep both evolving) | Every plugin written twice, forever. The plugin cadence (dozens of plugins, several per week) makes that unaffordable. | No |
| **B. Native Node addon** (napi-rs) under the existing TS runner | Native SIMD, threads, and full wgpu for the kernels. But the per-call FFI cost is about the same as WASM, so the §2 boundary costs remain, and the browser gains nothing. | Only a stopgap for Node-side GPU; not the plan |
| **C. Rust engine, one source, two builds** (native binary + WASM for browser/Node); TS stays the reference; the boundary is pushed down step by step | The browser gets faster too. Native and WASM can be bit-identical because they compile from the same source (§6), which is exactly what the ledger audit tier needs (`wasm-everywhere.md`). New plugins stay spec-first in TS and are ported when they are used in production. | **Recommended** |

### 4.2 What C means for the tier hierarchy

`CLAUDE.md`'s hierarchy does not change. TS remains the **definitive correctness reference**;
Rust becomes the **production engine** instead of only the production kernels. When they
disagree, TS (and above it the LaTeX spec) wins. The native CLI row ("deferred") becomes
phase P3 of this plan.

### 4.3 How plugins cross the boundary during the transition

The plugin API is the `LogTargetTerm` / `Operator` / slot-codec / `FactorPluginDescriptor`
surface. It becomes a Rust trait set, with a **JS-callback bridge** for the WASM build: a
Rust runner hosted in Node or the browser can call a TS term's `logProb` / `propose` through
wasm-bindgen. That is slow, but it works, so unported plugins keep running in the web app
and the Node CLI. The **native binary** runs only Rust plugins. Its plugin registry uses a
`nativeSupported` descriptor flag, checked in `validateComposition` the same way
`exclusiveGroup` is, so an unported plugin gets a clear refusal: "not yet in the native
engine; use `evolmoves` (Node)". Plugins get ported in order of production use: base TKF92,
GTR/+Γ/+I, indel-rate sampling, the Mode-2 tree priors and clocks, and then the rest.

## 5. Phased plan

Each phase ends with a measured end-to-end number (RF/s and ESS/s from the F4.5 harness) on globins and
BB12029, and the next phase starts only if the previous one paid off.

| Phase | Scope | Gate | Expected gain |
|---|---|---|---|
| **P0 — close the kernel gaps** *(S)* — **(1) + (3) SHIPPED, (2) measured-skip; 2026-09-24, `doc/findings/rust-port-p0-2026-09-24.md`** | (1) ✓ Move the root-PSWM batch path (`felsenstein_batch_columns_log_profile`) to probability space; the Rust probability-space Felsenstein already exists. **[SHIPPED — probspace profile read-out; 2.73×/col at A=20; drop-in, two logHR goldens re-baselined at the ULP.]** (2) ✗ A vectorized det-math entry point (`det_log_sum_exp(&[f64])`, batch `exp`/`log`), so TS `logSumExp` crosses the boundary once per array. **[SKIPPED — measured 1.3–2.3× SLOWER: the per-call `number[]`→`&[f64]` alloc/copy/free exceeds the fewer-crossings saving; per-scalar `det_exp` allocates nothing. P0.3 already moved the biggest per-cell `det_ln` source into Rust. A zero-copy pointer variant could win but isn't worth it now.]** (3) ✓ Replace the mathjs matrix exponentials on the hot path with the deterministic Rust `exp(Qt)`. **[Eigensolve was already Rust (d8de9501); SHIPPED the residual: `ReversibleExp::log_exp_at` = `ln(max(exp(Qt),0))` in one crossing, `RateMatrix.logExpBlocks`; BIT-IDENTICAL, 3.61× on the log-transition build.]** | Parity at the probspace tolerance; bit-identity where the ledger requires it (§6) | ~1.2–1.3× (≈ the WASM + det-math + mathjs shares in §2) |
| **P1 — regraft-candidate machinery in Rust** *(M)* — **the up-down SWEEP is now in Rust (2026-09-24, `doc/findings/rust-port-p0b-2026-09-24.md`); carried-clv combine + reverse-density remain** | `reattach-peel-probspace.ts` + `carried-clv.ts` (`scoreEdge`, `insideOutsideMessages`, `pullUp`) together with the incremental-CLV reuse of `doc/proposals/incremental-subst-clv.md` (built first in TS as the reference — Phases 0+1 shipped). **[SHIPPED: the inside+outside sweep — the ~25% "regraft peel" — is now `felsenstein_batch_updown` in the Rust crate, wired into `contentKeyedWholeTreePeel`; BYTE-IDENTICAL to the TS sweep (parity 0.00e+0), 3.67× on the peel.]** Still TS: the per-candidate carried-CLV combine, the reverse density (`logSplitAndAlignProbDecomposed`), and the flat tree/MSA views crossing once per move. | Existing peel/whole-tree parity (≈6e-15) + `attach-locus-ratchet` + reattach DB gates | the 25–28% hot spot plus the ~8× per-attempt lever |
| **P2 — History resident in Rust** *(L)* — **FOUNDATION SHIPPED 2026-09-24 (`doc/findings/rust-port-p2-2026-09-24.md`): the full target logL + MT19937 + the resident handle + branch-length moves + the `--bl-prior-rate` prior + the `--sample-indel` parameter move, all in Rust (each bit-parity vs `runMCMC`); the align/topology moves remain** | `History` / BuildMSA / pairalign / msa / envelopes / AlignNodes / SplitAndAlign / SamplePaths / SampleMidpoint as a Rust object behind a **handle**. TS reads it through accessors. Core moves become single calls: `move(handle, rngState) → {logHR, proposedHandle}` | Per-move trajectory-hash parity versus TS; the DB stat gates re-run against the Rust backend (§8) | most of the remaining TS share |
| &nbsp;&nbsp;↳ *shipped so far* | `rust/src/engine.rs` (History + `BuildMSA` + **full TKF92 target logL** + `log_bl_prior` = the iid `Exp(rate)` per-branch prior, `--bl-prior-rate` + `log_indel_rates_prior` + the three indel-rate slides κ/rate/r, `--sample-indel`) + `rng.rs` (MT19937 **byte-compatible** with npm `mersennetwister`) + `branch_slide`/`tree_scale` + `EngineState` (resident History+RNG+params+logL, `step()` dispatching core moves THEN term-ops in `selectMove` order) + `engine_move_chain` + the wasm **`EngineHandle`** (`engine_handle_new`/`step`/`current_log_target`/`branch_lengths_json`/`indel_rates`) — a resident engine TS drives move-by-move (**one boundary crossing per move**, History never re-serialized = the `move(handle,rng)` API). The whole engine also runs a real chain **NATIVELY** (no WASM, no boundary — `engine_move_chain_runs_natively`/`engine_indel_move_runs_natively` cargo tests). **The alignBranch REALIGN MOVE — the first move over the ALIGNMENT space in Rust, bit-identical to runMCMC end-to-end** (`align_branch_move` = the AlignSubtree single-branch augmented-MH, built on the bit-validated kernels `log_history_root_pswm` [gap B], `align_nodes`+`log_align_nodes_prob` [SMIDE Forward + full-matrix `smide_traceback` + reverse density], `sample_paths`+`log_sampled_paths_prob` [`gap_traceback`], `state_path_to_pair_align` + `delete_branch`; `w_align_branch` selection arm forking the move rng). | logTarget Δ=0.00e+0 vs TS; multi-move N=60 vs the **real `runMCMC`**: 0/0 selection/accept mismatches, logHR Δ≤5.7e-14, final lengths Δ 0.00e+0; handle step-by-step **bit-identical** to the batch chain; **slice 3** (`exponentialBranchLengthPrior(10)`) 0/0 + changes 17–18/60 accepts; **slice 4** (`indelRatesPrior`, `--sample-indel`, `burnIn:0`) 0/0 mismatches, **final `[λ,μ,r]` Δ=0.00e+0 (bit-identical, incl. the Box-Muller cos/exp/ln via the shared wasm libm)** + moves the params off the start; **align kernels** — per-node PSWM / sampled AlignNodes path / SamplePaths path all **BIT-IDENTICAL** to TS (Δ 0.00e+0), reverse densities == sampler densities (DB firewall); **alignBranch MOVE** — 40-iter chain vs the real `runMCMC {alignBranch:1}`: 0/0 selection/accept mismatches, logHR Δ≤1.4e-14, **final MSA BIT-IDENTICAL**. | — |
| &nbsp;&nbsp;↳ *remaining* | the align/topology moves as `EngineState` methods (AlignNodes/SplitAndAlign/NNI/reattachMtm — the intricate bulk, needing the pair-HMM Forward+traceback in Rust); substitution/indel PARAMETER moves; the `--bl-prior-rate` branch-length prior; IUPAC/mixtures; a fixed shared summation order for byte-identical audit parity. | — | — |
| **P3 — runner + native CLI (core)** *(L)* — **SHIPPED (native-CLI closeout, 2026-10-21; `rust/src/bin/evolmoves/main.rs`, 13 subcommands, ~45 `native-cli-*.test.ts` gates; build `cargo build --release --features cli`)** | `runMCMC` (the §I1 R1–R8 runner), serial replica MC³ (base + folded sub/indel + +Γ/+I rungs), checkpoint/resume (11 families straight==resume byte-identical), options/manifest parsing, Stockholm/FASTA/Newick I/O, writers; `evolmoves mcmc …` runs BYTE-IDENTICALLY to `ts/cli/evolmoves.ts mcmc`. **Deferred-by-name tail:** owner/Mode-2/trait resume+replica rungs, CAT-topology move, periodic snapshot write, TS-exact manifestDigest, CAT data-informed profile. | Byte-identical output to `ts/cli/evolmoves.ts` for the same manifest and seed; `--resume` interoperates across builds **[MET for the shipped surface]** | first native binary **[DONE]** |
| **P4 — plugin waves** *(XL, ongoing)* | Port plugins by production use (§4.3). Each port brings its own parity golden and re-runs its `_stat_*` gate against the Rust backend | per-plugin | coverage |
| **P5 — native GPU extras** *(M–L)* | §7 | WGSL-baseline parity | workload-dependent |

Rough size: P0 is days; P1 about two weeks, including the TS incremental-CLV reference; P2 and P3 together
are the bulk of the engine, about 40k TS lines ported. P4 grows with the plugin catalogue (~25k lines today,
and increasing).

## 6. Determinism: native and WASM bit-identical, and TS parity

The ledger's audit tier requires the whole state transition to be a pure function of
(manifest, checkpoint), bit-identical on every engine (`wasm-everywhere.md`). A single Rust
source makes this *achievable* for native and WASM, subject to these rules:

- **Transcendentals: always `libm::*`, never `f64::exp` / `ln`.** On `wasm32` the std
  functions resolve to the pure-software libm, which is deterministic. **On native they
  call the platform libm** (glibc, Apple, MSVC), whose results differ in the last ulp. The
  current `wasm_api.rs` `det_*` functions use `x.exp()`, which is only safe because they
  are compiled to wasm; a native engine must call the `libm` crate explicitly. Enforce this
  with a clippy `disallowed-methods` lint, the Rust counterpart of the TS
  native-transcendental linter.
- **No FMA contraction and no reassociation.** Rust does not contract `a*b+c` by default.
  Keep `-C target-feature` from enabling `fma` implicitly on the audit build, and use no
  `fast-math` intrinsics. SIMD may only be used where lane-wise results equal the scalar
  results, so **no horizontal reductions that reorder a sum**. Log-sum-exp keeps the TS
  left-to-right order on the audit build. A throughput build (`ExecMode` non-audit) may
  reorder.
- **One RNG and one call order.** MT19937 lives in Rust, and both TS and Rust draw from it
  in the same order. The June plan's "fixture-based tests instead of RNG parity" is no
  longer enough: the ledger needs genuine cross-engine trajectory identity, and trajectory
  hashing is also the cheapest move-level parity oracle.
- **Iteration order.** Wherever TS relies on `Map` insertion order, Rust uses `IndexMap`
  or sorted `Vec`s, never `FxHashMap` iteration.
- **Threads.** Parallel work (columns, replica rungs, BMTR candidates) must reduce in a
  fixed order, for example per-thread partial results combined in index order, so that
  thread count does not change results.

TS↔Rust parity is **bit-exact** for the deterministic engine. The June plan's `< 1e-9`
tolerances still apply only to non-audit kernels, such as GPU f32, which stays out of the
audit tier.

## 7. GPU: beyond what WebGPU allows, without harming the web

### 7.1 What limits the current WGSL path

These are all measured in `doc/findings/gpu-smide-forward-benchmarks-2026-06-07.tex`:
- The **row-scan Forward is a single workgroup**, so it occupies at most about 12% of the
  SMs on an RTX 2080 Ti. The anti-diagonal wavefront spreads across SMs but needs
  `O(L_x+L_y)` dispatches, because WebGPU has no grid-wide barrier.
- Per-dispatch and readback overhead is measured in milliseconds, because of `mapAsync`.
  The GPU wins single-chain Forward only above √(LxLy) ≈ 64 for protein.
- Under a 20-process swarm, one GPU serves contending streams at only about 2.2× its
  single-process rate, so the CPU swarm wins below √(LxLy) ≈ 160.
- WGSL has **no f64**, so the GPU is barred from the audit ledger and M-H acceptance stays
  on the CPU.

### 7.2 What the browser WebGPU spec rules out

WebGPU as shipped in browsers has no f64; subgroup operations and f16 only as optional
features whose availability varies by browser; no push constants; conservative default
limits (storage-binding size, workgroup storage, invocations per workgroup) unless the page
explicitly requests the adapter's higher limits; no forward-progress guarantee, so no
persistent-thread or grid-sync kernels; a single queue with no concurrent streams; and
readback only through async buffer mapping.

### 7.3 Native options, in order of payoff per unit of effort

1. **A GPU-resident engine.** This is the biggest lever, and most of it is API-neutral.
   CLVs, profiles and DP scratch stay on the device across moves. Candidates, replica
   rungs, chains and families are batched into single dispatches; BMTR's batched Forward
   (6979-candidate batches sized by linear-space memory) shows the pattern. There is one
   submit per move and scalars are read back only at the M-H decision. This is easier to do
   well once the engine and its history are in Rust (P2), because the host bookkeeping and
   the device buffers then live in one address space. The browser inherits most of the gain
   through the same WGSL.
2. **wgpu native with capability-gated variants of the *same* WGSL.** At adapter creation,
   request the features that exist natively: `PUSH_CONSTANTS`, subgroups, `SHADER_F64` (on
   Vulkan and DX12; Metal has no f64), `TIMESTAMP_QUERY` inside passes, higher buffer and
   workgroup limits, a pipeline cache, and indirect dispatch for GPU-driven loops.
   Variants are selected with WGSL `override` constants plus a small preprocessing step,
   `#if NATIVE_F64` for example. **Every variant has a baseline twin**, and fixture-parity
   packs check each against the other. Caveat: consumer GPUs run f64 at 1/32 to 1/64 of
   f32 speed, so native f64 is for *precision-sensitive validation*, not throughput. It is
   still not bit-identical to the CPU because GPU reductions don't have a fixed order, so
   the GPU still cannot be audit tier.
3. **A vendor backend for the two hottest kernels only** (SMIDE Forward, Felsenstein),
   through `cudarc` (CUDA) and possibly Metal. This brings cooperative-groups grid sync (a
   single-launch wavefront Forward), streams and CUDA graphs (low per-move overhead and
   concurrent replica rungs), warp shuffles, and full-rate f64 on datacenter parts. The cost
   is a second kernel source and a three-way parity set. **Do this only if** profiling after
   (1) and (2) shows the WGSL ceiling is what limits us. A single-source alternative worth
   evaluating is **CubeCL** (Rust kernels compiled to WGSL, CUDA, ROCm and Metal). If it
   holds up, it would replace hand-written WGSL with one Rust kernel source for both web and
   native. It is a larger bet, because the existing 20 shaders would need re-validating.

### 7.4 Guardrails that keep the web build safe

- **The WGSL baseline is the contract for the web.** Native-only code sits behind
  `#[cfg(not(target_arch = "wasm32"))]` and the `gpu`/`cuda` features. The `wasm` build
  never links it.
- Any native kernel must match its WGSL-baseline twin, and the TS f64 reference, on the
  shared fixture packs (`webgpu-port.md` §4) within the f32 tolerances.
- GPU results never feed the audit ledger (`ExecMode`). M-H acceptance, the proposal
  density's Hastings terms and the RNG stay on the deterministic CPU engine. The GPU
  supplies Forward and Felsenstein values only in throughput mode, as it does today.
- The dispatch policy (`ts/gpu-policy.ts`: `neither` / `felsenstein` / `both`) carries
  over to the Rust engine unchanged, so swarm-mode runs can still pin the Forward to the CPU.

## 8. Testing across implementations

- **Point the existing suites at the Rust engine instead of rewriting them.** The engine's
  WASM build exposes the same function signatures as the TS modules. A backend switch
  (`EVOLMOVES_ENGINE=ts|rust`, test-only, outside the kernel firewall) runs the Jest suites,
  including the 100+ `_stat_*` DB/SBC gates, against either backend. The DB proof then lives
  in one place.
- **Trajectory-hash parity per move and per plugin.** A fixed seed, N iterations, and a
  hash of every move's `logHR` and resulting state, compared TS against Rust. This is how
  BMTR Phase B was shown to inherit Phase A's DB.
- Fixture parity for the kernels (the existing `rust/tests/*_parity.rs`) is kept.
- **Bug propagation** (reference-algorithm standard): a bug fixed in either tier gets a
  regression test in both. The June table (below, §12) still applies.
- The native CLI gets end-to-end golden tests: the same manifest and seed must produce
  byte-identical Stockholm and trace output, and cross-build `--checkpoint`/`--resume`.

## 9. Crate layout

The June plan's "single crate, no workspace" was right for a kernel library. A native
binary with CLI dependencies (clap, file I/O) and an optional CUDA backend justifies a
workspace **at P3**:

```
rust/
  Cargo.toml                 # workspace
  evolmoves-core/            # engine: math (libm-only), tree, history, msa, hmm, smide, tkf,
                             #   envelope, felsenstein, carried_clv, moves/, runner, replica,
                             #   plugin traits + ported plugins.  no I/O, no threads required.
  evolmoves-wasm/            # wasm-bindgen API + JS-callback plugin bridge (current wasm_api.rs)
  evolmoves-gpu/             # wgpu host (current wgpu_host.rs + wgpu/), capability-gated variants;
                             #   optional `cuda` feature
  evolmoves-cli/             # native binary: options/manifest, io, writers, rayon, checkpoint
```

Until P3 the current single crate stays (P0 to P2 fit inside it). The WGSL sources remain
in `webgpu/kernels/wgsl/`, shared by all three hosts. `wasm-pack build --target nodejs` for
Node, `--target web` for the browser, as today.

## 10. Type translations (updated)

| TS | Rust |
|---|---|
| `Real` (f64) | `f64` |
| `Node = Integer` | dense `u32` |
| `BranchKey` (branded packed `min·2²⁶+max` number) | `u64` packed `(min<<32)\|max` internally; converted at the wasm boundary. **Do not persist the Rust packing**: snapshots and cigartrees use node pairs. |
| `Tree = Set<BranchKey>` | parent-index array + child adjacency + cached postorder, versioned |
| `Map<Node,X>` | `Vec<X>` indexed by node |
| insertion-ordered `Map` / `Set` | `IndexMap` / `IndexSet` (never an unordered hash map where iteration order is observed) |
| `History` | an owned struct behind a handle (P2); immutable-ish copy-on-write for proposed states |
| `ChainState.extra` slots (`RealArray`, `RealMap`, `StringMap`, `IntegerArray`) | an enum `Slot` with the same serialization as `serializeExtra`, so checkpoints interoperate |
| `RandomNumberGenerator` | MT19937 (32-bit, byte-compatible with the npm `mersennetwister`) owned by Rust |
| throw / `strictMoves` / `errorCounts` | `Result<_, MoveError>`; the runner tallies errors per move type (never swallows them) |
| async likelihood / proposals | synchronous in Rust; GPU calls are awaited at the WASM boundary only |

## 11. Performance techniques (carried over, still valid)

Intern nodes and branch keys; keep a versioned directed-adjacency cache and postorder; reuse
DP buffers (a thread-local scratch sized by geometric bin); stack-allocate small alphabets
(`[f64; 4]`, `[f64; 20]`; const-generic `A`); cache branch matrix exponentials keyed on
(Q-version, branch length); use a bitset envelope; build every transition matrix in log
space. **New:** do column-parallel Felsenstein and candidate-parallel BMTR scoring with
rayon on native, with fixed-order reductions (§6). In the browser, WASM threads need
cross-origin isolation (COOP/COEP headers) and are optional; the single-threaded build
remains the default there.

## 12. Bug-propagation table (from June; still binding on the port)

| TS commit | Bug | Rust regression |
|---|---|---|
| `3113111` | TKF92 γ cancellation at small `(μ−λ)t`.  ⚠ The June fix (a two-term Taylor below `(μ−λ)t = 1e-6`) is itself RETIRED as of 2026-11-20 (#193/#196): it was accurate only to `O(t²)`, so it moved the answer across its own threshold.  The binding requirement is now the branch-free `expm1` identity of `\secref{logspace}` — see `doc/plans/jax-port.md` §15 for the statement a new tier must implement, and do NOT port the Taylor form. | `tkf92.rs` `compute_tkf_indel_logs` + the `tkf91-joint-log` oracle cell |
| `bfd13cf` | Real-space transition underflow at extreme branch lengths | every transition matrix built in log space |
| `c25f524` | Banded-envelope connectivity | `envelope.rs` |
| `16a5a59` | `ComposeTriadPath` ambiguity → NaN logHR | NaN returns `Err`, never `f64::NAN` |
| `b5a39b0` | NaN logHR auto-rejected silently | every `log_hr` asserted finite or `Err` |
| `19807f5` | PG/PGA RJMCMC length-Jacobian sign | `prune_graft*` |
| `7a6db4d` | AS rewind passed the wrong `phi_ln` | σ-invariance round trip |
| `347b32a` | Simulator unary exactness (joint versus marginal HMM) | `simulator.rs` |
| (2026-07) | Strict-clock up-down κ↓ = 1, not 2N−2 | Mode-2 up-down Jacobian |
| (2026-07-05) | `bandWidth` Infinity → NaN through JSON | option coercion; `u32` band marshalling (`ToInt32(∞)=0`) |
| `3719abc1`, `2650c1e1` | Node ESM loader silently fell back to TS (then failed on Node < 20.16) | a native-CLI test that asserts the engine tier actually used |
| PR #61 (issue #48) | `logGapProb` prefactors formed in LINEAR space underflowed to 0 at extreme branch lengths → gap `−∞` vs a finite path → SPR/SPRA H-R = finite−(−∞) = +∞ → NaN; also `(j−1)·log g` = `0·(−∞)` = NaN at `j=1`, `g` underflowed | `engine.rs log_gap_prob` per-factor log fallback (read `logT` when the linear value < `f64::MIN_POSITIVE`; `k·log x`≡0 at k=0; cross term via `logSumExp`) + `gap_traceback` pDelete `ln_or_logt` fallback; cargo `log_gap_prob_*` (independent log-space DP), TS↔Rust parity `gap-prob-rust-parity.test.ts` (maxΔ=0 extreme+moderate), e2e #48 (seed 20260523, 1200 iters, strictMoves, 0 errorCounts) |

## 13. Risks

- **Two sources for everything that has been ported.** Mitigations: trajectory-hash CI parity; the
  plugin-port wave stays gated on production use; new work stays spec-first in TS.
- **The JS-callback plugin bridge could be slow enough** that mixed runs in the browser regress. Measure at
  P2; if needed, keep the TS runner for plugin-heavy compositions until those plugins are ported.
- **Platform libm and FMA leaking into the audit build** (§6). Enforce with lint and a cross-engine
  determinism harness (`ts/ledger/determinism-harness.ts`, extended to native).
- **Probability space versus log space bit-identity.** The CPU kernels moved to probability space, which is
  machine-precision equal but not bit-identical to log space. The engine must pick **one** representation
  per ledger tier and never mix them within a tier (`probspace-conversion-2026-07-13.md`, consolidation
  decision).
- **Browser WASM size.** Currently about 0.5 MB. The full engine will grow it; keep `opt-level="s"` for
  `wasm-release`, and split plugin code into lazily loaded modules if the size is measured to matter.
- **Mismeasuring the gap.** Cross-tool claims must use per-attempt or per-wall-second units
  (`baliphy-mixing-gap-false-alarm-2026-09-24.md`). A port judged on per-iteration numbers could look like
  a failure or a success for the wrong reasons.

## 14. Open questions

- BAli-Phy's per-attempt topology-change rate from the `SPR_stats` dist ≥ 1 bin (the open item in the
  false-alarm finding), and matched RF/s + ESS/s on BB12029 and globins. These size the constant-factor
  target.
- CubeCL versus hand-written WGSL plus an optional CUDA backend (§7.3), to be decided after P2 profiling.
- Should the native binary also expose a stable C ABI or a Python binding (PyO3) for embedding? It's cheap
  once `evolmoves-core` exists, but out of scope until P3.
- **Derived-payload boundary fork (§16, 2026-09-26).** Under the all-Rust engine, does the engine EMIT the
  three UI-derived payloads (consensus MSA/tree + scores + per-column reliabilities; the LiveSnapshot boil +
  tree layout; the classEss ESS/sec guidance), or emit the raw + RETAINED thinned trace and let a THIN TS
  renderer derive the presentational bits (ess-guidance "raise this lever" text, consensus leaf-name
  canonicalisation, tree x-layout for rendering)? The numeric cores (MEA/MCC/ESS) are ts/-core and port
  either way; the fork is only about where the *presentational* glue lives, and it sets how much of `web/src`
  actually ports. Requests 1 and 2 (§16) pre-commit this if adopted blindly — decide it explicitly before P3.

## 15. P2 faithfulness gap ledger + review-gate rule (2026-09-25)

**Rule (Ian, 2026-09-25): a port reproduces the WHOLE API-level behavior of the TS
reference — every guard, cap, config-dependent branch, reject/throw path, and edge case —
not just the parts needed for detailed balance. No increment is "done" until an ADVERSARIAL
arg-level + test-level completeness review has run against it and every finding is either
resolved or explicitly DEFERRED-BY-NAME here. Never rig a test (e.g. `ratio=100`) to hide a
gap; validate with LIVE defaults (`maxInternalSeqLenRatio=2`, etc.). See
[[faithful-port-no-narrowed-scope]] + [[adversarial-review-gates-increments]].**

**Validation fixture matrix (minimum before any move is called validated):** ≥ 4-, 6-, AND
8-taxon trees × {DNA, protein} × the live-default config. The align-move "bit-identical"
claims were made on 4/6-taxon only, which HID the alignSubtree 8-taxon divergence below.

### Ledger of gaps found by the 2026-09-25 adversarial audit (3 agents)

DIVERGENCE = a real input makes Rust ≠ runMCMC (must fix or defer-by-name). Ordered by severity.

- **[D1] alignSubtree "8-taxon divergence" — FALSE ALARM, my diagnostic bug (2026-09-25, RESOLVED).**
  The reported 8-taxon alignSubtree divergence (TS rejects / Rust accepts) was NOT a port bug: my ad-hoc
  diagnostics forgot to set `subtreeExpansionProb` in the runMCMC config, so runMCMC used the default
  (single-branch subtrees → structural reject → 0 accepts) while `engine_move_chain` was passed `0.5` →
  a fabricated mismatch. With `subtreeExpansionProb=0.5` set consistently in BOTH, the 8-taxon
  alignSubtree parity is **bit-identical: accMismatch=0, tsAccepted=25 (non-vacuous), maxFiniteHRΔ≈2e-13,
  final MSA identical.** (The `SamplePaths` Set-order (#5) hypothesis + the TS canonicalization it
  prompted were also a dead end — reverted; not a resume bug either.) The one REAL residual is
  test-robustness, not correctness: **(a)** the align-move parity tests only used 4/6-taxon (add the
  8-taxon fixture to the matrix), and **(b)** the alignSubtree block computes `nAcc` but never asserts
  `nAcc>0` (add the guard, as alignBranch/alignNode already do), so a future regression to vacuity would
  slip through. With EXP=0.5, alignSubtree accepts DNA4 34/200, PROT6 50/200, PROT8 71/200 — genuinely
  non-vacuous. **Lesson: replicate the runMCMC config FAITHFULLY in every diagnostic — a config default
  divergence masqueraded as a port divergence for many iterations.**
- **[D-nonbit] Throw-guards + substitution-scope — RESOLVED / named-deferred 2026-09-25.** The audit's
  robustness findings (TS throws where Rust panics/silently-proceeds).  Analysis: ALL such sites are
  UNREACHABLE on VALID input (the 56-test 4/6/8-taxon matrix exercises real moves + never hits them),
  and most are fail-fast INVARIANTS that TS ALSO throws on (caught by the runner → reject+errorCounts in
  non-strict; rethrown in strict).  Resolution:
  - **Graceful (no wasm abort) on the reachable-ish paths:** `log_sampled_paths_prob` missing-branch-path
    → returns NaN (→ move logHR NaN ⇒ error-reject) instead of `.expect` panic; `prune_graft_forward`
    missing sibling-k → returns an invalid breakdown (move rejects) instead of `.expect` panic.
  - **Substitution-scope (updated §27, 2026-09-28):** a `debug_assert` reversibility check
    (`π_i Q_ij = π_j Q_ji`) in `build_felsenstein_params` + `build_felsenstein_params_mixture` enforces
    the reversible-base-Q contract.  Rate mixtures (+Γ/+I/+I+Γ) — incl. codon A=61 — AND IUPAC/gaps-as-
    missing leaves are now SUPPORTED (see §15 SUBSTITUTION SCOPE).  Still out of scope: `mix.*` per-class-
    different-generator blocky (step 10) and NON-reversible Q (release-gated reject, not ported — TS
    `math.expm` bit-identity is infeasible + no production model triggers it).
  - **NAME-DEFERRED (unreachable fail-fast invariants; TS throws too; Rust panic ≈ TS-strict rethrow):**
    `triad_index` no-state (a fixed YZ-table invariant, never fails for valid triad states — TS's
    `TriadStateToYZ` table can't either); `compose_triad_path` / `compose_smide_state_paths`
    path-consistency panics (TS `ComposeTriadPath`/`ComposeSmideStatePaths` throw on the same). These
    stay LOUD panics (diagnosable like TS's `Error` messages); converting the deep Vec-returning kernels
    to graceful error-signals would risk the working hot path for zero valid-input benefit.  A full
    `errorCounts`/`strictMoves` error-channel (to reproduce the non-strict catch→reject+count vs the
    Rust abort, observable only on malformed/buggy input) is DEFERRED — untestable without constructing
    malformed input; the fail-fast panics are the ≈`strictMoves` behavior.
- **[D-review] Adversarial review-gate outcome (2026-09-25, 3-lens workflow).** One must-fix DIVERGENCE
  + robustness gaps, ALL resolved:
  - **A1 (DIVERGENCE, FIXED):** the indel-slide arm bypassed the post-accept `respects_length_cap` flip
    that the runner applies to EVERY accepted move incl. term-ops (ts/mcmc-runner.ts:4551).  Reachable
    when the initial history violates a cap (e.g. `--max-seq-length` below an existing sequence): TS
    freezes λ/μ/r, Rust evolved them.  Fixed (one line) + regression-guarded by the cap-binding test
    (maxSeqLength=5 < the 8-taxon fixture ⇒ lengthCapRejections=47, both freeze, final [λ,μ,r] Δ=0).
  - **B1/B2/B3 (test non-vacuity, FIXED):** added `nAcc>0` guards to the pruneGraft chain (protein),
    the treeScale+branchSlide slice, and the bl-prior slice's WITH-prior trajectory — so accMismatch=0
    can't pass by both sides rejecting all.
  - **B4 (FIXED):** added the cap-BINDING parity test above (caps were previously only value-matched at
    ratio=2, never exercised binding).  **B5 (FIXED):** added the 4-taxon DNA rung to the pruneGraft
    chain (pgAccepted=6 — non-vacuous).  **B6 (FIXED):** `CapCfg::from_initial` now reproduces the
    runner's config-validation throws (ratio≥1, maxSeqLength≥1, maxBranchLength>0).
  - **B7 / cosmetic (handled):** `strip_path` release `assert!`→`debug_assert!` (no wasm abort on the
    unreachable invariant); a code comment pins the align-move guard-fire rng invariant (forked+discarded
    child ⇒ early-return can't desync).  NAME-DEFERRED: `prune_graft_move` gates its weight only on
    `bd.valid`, not also `!isValidHistory(bd.h_prime)` (ts/mcmc-runner.ts:3171) — unreachable on valid
    binary-tree SPR (the two size guards + compose construction keep coords in range), failure mode is an
    accept-flip not an error; the handle step-vs-batch test doesn't assert an accept occurred (low).
- **[D2] Length caps — FIXED 2026-09-25.** `maxProposedNodeLen` forward guard + post-accept
  `respectsLengthCap` (seqLen `> ratio·maxLeafLen` internal, `> maxSeqLength` any, branch `>
  maxBranchLength`) were absent from every move; now threaded (`CapCfg`, from the initial history)
  through align×3 / pruneGraft / treeScale / branchSlide + the wasm boundary, validated at the live
  default ratio=2 (41 parity tests green). Remaining: a test that FORCES the cap to fire on a
  fixture that actually grows internals (the ratio=1 attempt didn't trigger it).
- **[D3] Likelihood-weighted attachment — SHIPPED 2026-09-25.** The CLI/production default
  `--reattach-attach likelihood` (β default 0.1) for the two ported topology moves that consume
  `cfgAttach` (`core-moves.ts` reattachMtm :249, pruneGraft :198): `likelihoodWeightedAttachmentProposal`
  — carried-CLV ∝exp(β·s_sub) edge SELECTION + a `log q(rev) − log q(fwd)` `logAttach` Hastings.
  Bit-identical to runMCMC on the 4/6/8-taxon × DNA/protein matrix.
  - **`CarriedClvScorer` + `score_edge(l,n)`** (engine.rs) = port of `makeCarriedCLVScorer.scoreEdge`
    (ts/carried-clv.ts). MIXED-space, each piece matched to the TS primitive: getColProb / getXColProb-
    subtree = `column_log_prob_probspace` (TS `ColumnLogProb`=`columnLogProbRescaled`, PROBSPACE); the
    both-present combine = `updown_column_probspace_into` (byte-id per P1) + `pull_up_log_via_prob` (the
    two half-edge messages) + `pull_up_log`∘`column_log_profile_into` (LOG pendant `peel_x`); leaf-x =
    `combinePi` (LOG). `half`/`logP_pendant` = `log_exp_at` (bit-id exp bytes per P0.3). Plus
    `build_carried_hprime` (port of `buildCarriedHPrime`) + `near_far_endpoints`. **Selection:**
    `pick_proportional_log` / `selection_log_q` / `candidate_logit` / `propose_attachment_point_likelihood`
    / `attach_log_hr_likelihood` (ports of `pickProportionalLog` / `selectionLogQ` /
    `likelihoodWeightedAttachmentProposal.sample`+`.logHRContribution`). rng budget j(1)+x(1)+pick(1) = 3,
    identical to uniform on the reachable path (pick returns −1 with NO draw when all logits −∞ ⇒ Z
    non-finite, per TS :740). `logAttach` computed BEFORE the reverse trials (rng-neutral; matches TS
    :3529 before :3531). Threaded via `attach_likelihood: Option<f64>` (None ⇒ uniform ⇒ byte-identical;
    the wasm `attach_beta ≤0 ⇒ None`).
  - **Gates** (`engine-logsub-parity.test.ts`): (1) `engine_carried_clv_score_edge == scoreEdge` over
    every prune × T′ candidate edge — **0.00e+0 protein-6/8; 7.11e-15 DNA-4**. (2) reattachMtm
    {reattachAttach:'likelihood', β=0.1} vs runMCMC — DNA-4 + protein-6/8, **0 selection mismatches, 0
    accept mismatches (incl. finite-XOR), final MSA + branch lengths BIT-IDENTICAL, maxHRΔ ≤ 5.4e-13**.
    (3) pruneGraft {likelihood} same — **0/0, bit-identical MSA/BL, maxHRΔ ≤ 1.14e-13**. The DNA-4 7e-15
    scoreEdge residual does NOT flip `pickProportionalLog` (selection bit-identical on the matrix).
  - **★ `score_edge` is now BYTE-IDENTICAL (0.00e+0) on the whole matrix — the child-order determinism fix
    (2026-09-25) closed the DNA-4 7e-15 residual.** Originally `score_edge` was machine-precision (7.11e-15
    on DNA-4, 0 on protein): T′ roots at a degree-3 node whose 3-way CLV product order differed because TS
    `computeDirectedTopology` (ts/tree.ts) built children in tree-Set-insertion (build-history-dependent)
    order while Rust `directed_topology` sorts canonical-ascending. That TS order was ALSO a latent
    resume/platform-nondeterminism (a checkpoint rebuild in a different Set order could reorder the product
    and — for the likelihood attach score — flip a selection). FIX: `computeDirectedTopology` now sorts its
    adjacency lists ascending (one line), so TS child order is content-derived + matches Rust byte-for-byte.
    Result: `score_edge` parity is now **0.00e+0 on DNA-4 + protein-6/8**, so the D3 selection is
    **structurally** bit-identical (no ULP flip possible), not empirical. (The whole fast suite stays green:
    only 2 `history.test.ts` Newick-string pins shifted — the canonical child order reorders the Newick
    serialization, decision-preserving — and were re-baselined.) The residual ≤5.4e-13 in the CHAIN logHR is
    the pre-existing align/indel-density machine-precision (the SplitAndAlign/Forward, same as every realign
    move), NOT `score_edge`.
  - DEFERRED-BY-NAME (genuine narrowings, UNREACHABLE in the P2 single-class binary-Mode-1 scope): (1) the
    `peel_x` LEAF path sets `vv[obs]=0` (identity observation map) where TS `peelX` fills `invMap.get(obs)`
    (a list) — differs ONLY under IUPAC / mixture / covarion substitution (all excluded by the
    SUBSTITUTION-SCOPE contract below). (2) the **degree>3-j** fallback: TS `makeCarriedCLVScorer` throws →
    `scoreAll` falls back to per-edge `scoreCarriedEdgeSub` (a ~1e-9 path); Rust `CarriedClvScorer::new`
    returns None ⇒ all-−∞ logits ⇒ reject. Unreachable (binary trees ⇒ internal nodes degree exactly 3;
    every ported move preserves binariness). (3) `attach:'nn'` / distance-weighted (`{reach,decay}`) — the
    slideNode policies, not `cfgAttach`. (4) nniOnly — always false for reattachMtm/pruneGraft (SPR, not
    NNI-restricted); `enumerate_attachment_candidates` omits it (= false). See also the ROBUSTNESS entries
    for `attach_log_hr_likelihood` (missing fwd/rev target → −∞ reject where TS throws).
- **[D4] `terms` / `onHistoryProposed` / Extension-I `candidateFilter` — deferred; `candidateScorer` seam
  now rides the shipped D3 path.** The `candidateScorers` additive residual `f_θ` (`withResidual`,
  mcmc-runner.ts:775) reduces to exactly `β·s` for the empty production list ⇒ `candidate_logit` hardcoding
  `β·s` is a faithful reduction; the `AttachScorerCtx` seam is UNPORTED (D3 ships the base likelihood path
  it would ride on). `terms` / `onHistoryProposed` hook (folds a logHR + patches extra on accept — rng- and
  DB-relevant) still dropped from `prune_graft_move`/`reattach_mtm_move`. DEFER-BY-NAME (no production term
  uses either for the ported moves).
- **[D5] `reattachMtm` — SHIPPED 2026-09-25 (D5.1+D5.2+D5.3, uniform corner) + D3 (likelihood attach).**
  `reattachMtm` is the default topology *move* (`--weight-spra-pendant-mtm` default 4). Its ATTACH POLICY
  has two defaults: the runMCMC **config** default (`reattachAttach` unset) is `'uniform'` — the corner
  D5.3 ports + pins; the **CLI/production** default is `'likelihood'` (`options-spec.ts`
  `--reattach-attach default:"likelihood"`). **Both are now ported + bit-validated: the uniform corner
  here (D5.3), and the likelihood attach policy in D3 above (SHIPPED 2026-09-25) — so reattachMtm IS
  bit-identical to a default CLI run** (D3 gate: 0 selection/accept mismatches, final MSA/BL bit-identical,
  maxHRΔ≤5.4e-13). The D5.3 test still pins `reattachAttach:'uniform'` so the uniform-corner gate can't
  silently drift onto the (separately-gated) likelihood path.
  - The ported corner: realign=true, K=4, logNormal-multiplier-pendant (σ=1), **uniform** attach, full
    envelope, Mode-1 — bit-identical to runMCMC at that corner.  D5.1 `standard_normal` (resample-loop,
    distinct from indel `sample_normal`) + `log_normal_multiplier_sample`/`_log_density` (pendant Δ=0
    over 450 cases).  D5.2 `prune_graft_align_forward` (SplitAndAlign realign + the w_z weight: align
    densities + pendant-lift-stripped dest/src sums) — breakdown Δ≤1.78e-15, h′ exact, 139 valid moves ×
    4/6/8-taxon.  D5.3 `reattach_mtm_move` (K=4 MTM select + 3 reverse trials + accept, shared
    `reattach_weight`) vs runMCMC {reattachMtm, attach:'uniform'} — **DNA-4 + protein-6/8**, 0
    selection/accept mismatches, final topology + branch lengths + MSA bit-identical, accepts 16/21/16,
    maxHRΔ≤2.6e-13 (first-run pass).
  - **reattachMtm review-gate resolutions (2026-09-25, 3-lens audit):** **A′** — the relabel above (the
    blocker: no false "default CLI" bit-identity claim).  **B1** — D5.3 pins `maxInternalSeqLenRatio:2`
    (was relying on the runner's `?? 2` default — masking risk).  **B2** — added the DNA-4 rung; the
    `nAcc>0` guard is protein-gated (DNA-4 rejects heavily — it exercises the reject path).  **B3** —
    added `nAcc<N` (reject non-vacuity) so accMismatch=0 pins BOTH decisions.  **B4** — added a
    reattachMtm-specific cap-binding test (maxSeqLength=5 < the 8-taxon seqLen ⇒ the forward guard
    `max_proposed_node_len > proposal_seq_cap` fires inside `prune_graft_align_forward`; accepts 16→0,
    accMismatch=0 — the cap machinery inside the realign path is exercised, not just the
    treeScale/branchSlide/indel arms).  **B5 (NAME-DEFERRED)** — the CLI's `pendantSigma` "0"→1.0
    host-side coercion (`options-spec.ts` `--pendant-sigma` default) lives at the CLI boundary; the Rust
    engine takes σ as a plain arg (σ≤0 would need the coercion) — deferred to the P3 native runner/CLI
    (the WASM path takes the already-coerced σ from TS).  **C** — the `isValidHistory` post-accept-check
    gap (B7 below) also applies to `reattach_weight`/`reattach_mtm_move`/`nni_move_impl` (they gate on
    `bd.valid`, not `!isValidHistory(h_prime)`); unreachable on valid binary-tree SPR/NNI, name-deferred with B7.
  - DEFERRED-BY-NAME (the non-default reattachMtm options): attach='nn' (the SEPARATE NNI policy — now
    SHIPPED, see the NNI entry below); attach='likelihood' is SHIPPED (D3); attach distance-weighted
    (`{reach,decay}` — the slideNode/slideNodeAlign policy, not ported — those moves aren't ported);
    minimalRealignEnvelope/flankErode; opts.dated (Mode-2); opts.batch (BMTR); deferPendant; terms/hook
    (D4); realignOnlyWhenNecessary; non-default pendant='inherited'.
- **[NNI] `nni` + `nniAlign` — SHIPPED 2026-09-25.** The two nearest-neighbour-interchange moves =
  `reattachMTMProposal {K:1, pendant:'inherited', attach:'nn'}` (`core-moves.ts:318-342`). NNI (MT=10,
  non-realigning) + NNIA (MT=11, realigning). Bit-identical to runMCMC on the 4/6/8-taxon × DNA/protein
  matrix (0 selection/accept mismatches, final MSA + branch lengths BIT-IDENTICAL, maxHRΔ≤8.5e-14).
  - `enumerate_nni_moves` (port of `enumerateNNIMoves`): edge-first, canonical — each INTERNAL edge (a,b)
    (both degree≥3) → prune a's smallest non-b neighbour `x`, graft onto b's two non-a neighbours via
    `orient_gibbs_target` ⇒ the 2(n−3) interchanges (NOT a distance-1 filter of the SPR set — `nniOnly` is
    dead). `propose_nni_point` (port of `nnAttachmentProposal.sample`): ONE rng draw (vs uniform SPR's 3);
    empty set ⇒ None, no draw. `nni_move_impl` (MT 10/11) = the `prune_graft_move` structure (K=1,
    inherited pendant, `log_zr = log_w_home`, no reverse trials/orient) with the 1-draw nn attachment; the
    forward is `prune_graft_forward` (nni) / `prune_graft_align_forward` (nniAlign); `logAttach = 0` with
    the 2(n−3) count-invariant reject (TS `nnAttachmentProposal.logHRContribution` THROWS on a count
    mismatch — unreachable on a valid binary NNI). Reuses `reattach_weight` verbatim. selectMove: `w_nnia`
    then `w_nni`, after `w_prune_graft`, before `w_tree_scale`.
  - Gate (`engine-logsub-parity.test.ts` 'P2 (NNI)'): nni + nniAlign vs runMCMC on DNA-4 + protein-6/8.
    DNA-4 (gappedDna's degree-2 root ⇒ 0 both-degree-3 edges ⇒ 0 interchanges) exercises the empty-set
    reject path in rng lockstep (0.00e+0); protein accepts (nni 27/21, nniAlign 11/19).
  - **★ NNIA `realignOnlyWhenNecessary` (F2.10 Part-1) — SHIPPED 2026-09-25 ⇒ NNIA is now
    CLI-default-faithful.** The CLI default is `realignOnlyWhenNecessary=TRUE` (`options-spec.ts`
    `--no-realign-only-when-necessary`, default ON; `core-moves.ts:328` `?? true`): the DB-safe downgrade
    that switches NNIA's forward to the non-realigning `prune_graft_forward` whenever the pendant homology
    is fully cross-topology-persistent. Ported: `all_matches_persistent` (port of `allMatchesPersistent`
    — a pure no-rng boolean over `build_msa`+`get_pair`: every pendant `j↔x` match's x-residue is also
    matched to the near endpoint `e`; vacuously true for an empty pendant) + the `use_realign = realign &&
    !(realign_only_when_necessary && all_matches_persistent(...))` downgrade in `nni_move_impl` (decided
    with NO rng, after `att`, before the wrapper l_lm draw — matching TS :2971; `mt` stays 11). Threaded
    through EngineState / step / engine_move_chain / wasm as a `realign_only_when_necessary: bool` (CLI
    default true). Gate: the NNI 'P2 (NNI)' describe now runs **nniAlign realignOnly=true (CLI default)**
    AND realignOnly=false — both bit-identical to runMCMC (0 selection/accept mismatches, final MSA/BL
    bit-identical, maxHRΔ≤1.7e-13). NON-VACUOUS: the downgrade genuinely fires — realignOnly=true accepts
    (protein-6/8 = 17/21) DIFFER from realignOnly=false (18/24), and BOTH match runMCMC. So NNIA is now
    bit-identical to a DEFAULT `--weight-nnia` run. (`minimalRealignEnvelope` Part-2 stays DEFERRED-BY-NAME
    — the pin-set surgery, not ported. **Precise scope:** faithful to the **CLI** default because
    `options-spec.ts:179` forces `minimalRealignEnvelope=false` (full envelope, what the Rust runs), so a
    real `evolmoves mcmc --weight-nnia` run IS matched. It is NOT faithful to a **bare programmatic**
    `runMCMC({moveWeights:{nniAlign:1}})` that leaves the field UNDEFINED — the nniAlign dispatch
    `ctx.config.minimalRealignEnvelope ?? true` (core-moves.ts:329, TRUE unlike reattachMtm's `?? false`)
    would turn Part-2 on, which the Rust engine has no param for. The gate PINS `minimalRealignEnvelope:false`
    so the tested config matches the ported scope. Also unblocks a future SPRA port — same shared mechanism.)
    Also deferred-by-name (unreachable): the count-mismatch reject-vs-TS-throw (ROBUSTNESS),
    `nni_move_impl`'s `isValidHistory` gate (B7). NNI (non-realigning) has no such flag.
- **[MIXED] Full-move-set interleaving gate + the indel-slide σ ADAPTATION fix — SHIPPED 2026-09-25.** A
  mixed-move chain (all of alignSubtree/alignBranch/alignNode + pruneGraft/nniAlign/nni/reattachMtm +
  treeScale/branchSlide + the 3 indel slides, likelihood attach, realignOnlyWhenNecessary=true) vs runMCMC
  on the 4/6/8×DNA/protein matrix — the FIRST cross-move interleaving gate (every move above was validated
  only in ISOLATION). The selectMove cumulative-order was already bit-identical (mtMismatch=0), but the
  gate CAUGHT a latent bug the isolated tests couldn't: the indel-slide **σ adaptation was unported**. Even
  at burnIn=0 the runner fires ONE `op.adapt` at iter 99 (the `isFirstPostBurnIn` branch,
  mcmc-runner.ts:4746) — `σ = clamp(σ·exp(accepted/proposed−0.44), 1e-3, 5)` per axis. The engine
  hard-coded σ=0.3 ⇒ first divergence at the first indel slide after iter 99, compounding (DNA-4 flipped 2
  accepts). It was invisible to treeScale/branchSlide (their logHR cancels the indel σ since rates don't
  change) and to the isolated indel test (N=80 < 99 ⇒ adaptation never fired). FIX: `EngineState` gains
  `iter`/`indel_sigma[3]`/`indel_window[3]`; `step` is now a wrapper (over `run_move`) doing the
  per-iteration window accumulation + the hundred-boundary adapt (exact port of the gate + `clampSigma` +
  `IndelSlideOperator.adapt`). Gates: the mixed chain is now bit-identical (mtMismatch=accMismatch=0, final
  MSA+BL+**rates** bit-identical, maxHRΔ≤8.2e-14) AND the isolated indel test bumped to **N=130** so it
  exercises the adaptation directly (maxRateΔ=0.00e+0). DEFERRED-BY-NAME: `burnIn>0`'s MULTIPLE
  hundred-boundary adaptations (the engine has no burnIn param — hardcoded 0). LESSON: a per-move
  isolation gate is insufficient — cross-move chains expose adaptation/state-carry bugs.
- **[+I likelihood, increment 1a] rate-MIXTURE Felsenstein — the +I 2-class likelihood SHIPPED
  byte-identical 2026-09-25.** The first lift of the single-Q SUBSTITUTION-SCOPE contract (below): the
  probspace kernel `column_log_prob_probspace` was ALREADY block-diagonal/augmented-alphabet capable, so
  the only gap was `build_felsenstein_params` (single class). Added `build_felsenstein_params_mixture`
  (C-block augmented `C·A` params: `Scaled(s)` blocks build `ReversibleExp` on the scaled generator
  constructed EXACTLY as TS `scaleDenseRateMatrix` — off-diag ×s + `diag=−Σ_{j≠i}`, so byte-identical +
  the P0.3 scale-then-exp discipline holds; the `Invariant` block is the identity log-transition
  special-case, NOT the degenerate zero-matrix eigensolve; `log_pi[c·A+i]=ln(w_c·π_i)`, invariant-FIRST
  ordering) + `log_sub_history_mixture` + `engine_log_sub_invariable(h,q,pi,p_inv)`. Gate: vs TS
  `computeLogSub` on the `tkf92ParamsFromState` +I BlockyRateMatrix over p_inv ∈ {0,0.05,0.2,0.5,0.8},
  **0.00e+0 on 4/6/8-taxon × DNA/protein** (byte-identical, incl. the invScale=1/(1−p_inv) MrBayes
  rescale). A single `Scaled(1.0)` block ≡ `build_felsenstein_params` (single-class path UNTOUCHED,
  byte-identical).
- **[+Γ / +I+G likelihood, increment 2a] discretised-Γ rate-MIXTURE Felsenstein SHIPPED byte-identical
  2026-09-25.** Reuses 1a's `build_felsenstein_params_mixture` with `K` `Scaled(r_k·invScale)` blocks
  (+ optional leading `Invariant(p_inv)` block for +I+G); the ONLY net-new piece is the special functions
  — `rust/src/numerics/gamma.rs` = bit-faithful ports of `ts/substmodels/gamma.ts` (`log_gamma` Lanczos g=7 with
  the z<0.5 reflection, `reg_lower_inc_gamma` NR §6.2 `gammp` [series x<a+1 / Lentz CF x≥a+1], its inverse
  by geometric-bracket + 80-iter bisection, `yang_gamma_rates(K,α)` = equal-area median quantiles of
  Γ(α,1/α) renormalised to mean 1). `engine_log_sub_gamma(h,q,pi,α,K,p_inv)` assembles the blocks
  (weight `(1−p_inv)/K` each; invariant-first). Gate: vs TS `computeLogSub` on the `tkf92ParamsFromState`
  +Γ/+I+G BlockyRateMatrix over (α,K,p_inv) ∈ {[0.1,2,0],[0.5,2,0],[1,4,0],[2.5,4,0],[0.5,4,0.2],
  [1,4,0.5],[2.5,2,0.3]}, **0.00e+0 on 4/6/8-taxon × DNA/protein** (byte-identical — the special-function
  port is bit-faithful under wasm libm, AND the mixture assembly matches TS exactly). The byte-identity
  hinged on `log_pi[c·A+i]=ln(w_c·π_i)` (the PRODUCT then ln, per TS `eqmProbs.map(ln)`) — NOT
  `ln(w_c)+ln(π_i)`, which drifts a ULP on the non-uniform-π DNA-4 fixture (fixed in the shared 1a builder,
  so 1a stayed 0.00e+0).
- **[+I/+Γ MOVES, increment 1b/2b] pInvSlide + alphaSlide SHIPPED — final state bit-identical to
  runMCMC 2026-09-25.** The +I invariant-fraction slide (`pInvSlide`, logit-space symmetric RW, port
  of `invariable.ts PInvSlideOperator`) + the +Γ shape slide (`alphaSlide`, log-space RW, port of
  `gamma.ts GammaAlphaSlideOperator`) are TERM operators in the Rust engine. `engine.rs`: a Copy
  `SubModel { mix: MixtureCfg, moves: Option<SubMoveCfg> }` — the mutable rate-mixture STATE (p_inv/α/K)
  + immutable move config (weights, σ, Beta(a,b)+Exp(rate) prior params, `has_invariable`/`has_gamma`
  presence flags) — threaded through EVERY move fn + `engine_full_target` (which routes logSub via
  `log_sub_history_mix` + folds the +I Beta prior + +Γ Exp(α) prior; `moves=None` ⇒ `sub_prior=0` +
  `log_sub_history` ⇒ DEFAULT byte-identical). `MixtureCfg::blocks()` refactors the 1a/2a assembly (so
  the +Γ/+I byte-identity gate validates the runtime path). `run_move` term-op tail mirrors TS
  `selectMove` EXACTLY (pool order indel κ/rate/r → pInv(12) → alpha(13); first `sel<acc` wins;
  right-edge rounding falls into the last pooled op). Two arms: pInvSlide (one `sample_normal`; Jacobian
  logHR `ln[p'(1−p')/(p(1−p))]`) + alphaSlide (`ln(α'/α)`). wasm `sub_model_json` (`""` ⇒
  `SubModel::none`). Gate ('P2 1b/2b'): an 80-iter treeScale+branchSlide+pInvSlide+alphaSlide chain vs
  the REAL runMCMC (`invariableSitesPrior` + `gammaIidRateMixture`, init seeded via `resumeExtra` ⇒
  both terms' `sampleInitial` SKIPPED, no rng ⇒ streams synced) — **0 selection/accept mismatches, final
  (p_inv, α) AND branch lengths BIT-IDENTICAL (0.00e+0) on 4/6/8-taxon × DNA/protein**; logHR Δ
  2.8e-14–1.1e-13 (the trace diagnostic — the lumped `(new_full−cur_ll)` vs TS's split
  `(newLL−curLL)+(newPrior−curPrior)` grouping, machine-precision, same basis as every other P2 move,
  incl. indel's 5.7e-14; the ledger-relevant STATE is bit-identical). Non-vacuous: p_inv 0.2→0.06,
  α 0.5→1.18, both slides fired. Adversarial-review-gated (no blockers). **DEFERRED-BY-NAME** (the
  review's substantive finding — NOT silently narrowed): (1) **mixture × align/topology co-sampling** —
  the align/topology moves' ACCEPT is mixture-correct (via `engine_full_target(sub)`), but their
  PROPOSAL scoring (`engine_log_history_root_pswm`, carried-CLV `score_edge`) still uses the SINGLE-class
  Q, whereas TS under an active mixture builds the emission profile / scorer from the augmented
  `BlockyRateMatrix` ⇒ a `--sample-gamma`/`--sample-invariable` run with align moves ON (the CLI default)
  would NOT be bit-identical and is UNTESTED — the mixture-aware realign proposal is the named next
  gap; (2) the term-op pool order is HARDCODED indel→invariable→gamma — bit-identity assumes the (native)
  runner declares `terms[]` in that order; (3) the α-prior is Exp only (lognormal DEFERRED); init pinned
  via `resumeExtra` (Beta/α draw-from-prior init is P3). NEXT: the GTR Holmes-Rubin block-Gibbs track
  (freq default, then exch).
- **[GTR foundation] the three net-new numeric pieces of the Holmes-Rubin GTR block-Gibbs move —
  byte-identical vs TS 2026-09-25.** De-risking the move BEFORE wiring it (the +I/+Γ likelihood
  pattern): `rust/src/kernels/block_gibbs.rs` ports `ts/substmodels/{gtr,block-gibbs}.ts` — `build_gtr_q`
  (the GTR generator from exch+freq, `Q_ij=exch·π_j`, meanRate normalise, neg-diagonal — port of
  `ts/tkf.ts buildGtrRateMatrix`), the TWO distinct Marsaglia-Tsang samplers (`sample_gamma_dirichlet`,
  scale=1 CLAMPED, for `sample_dirichlet` [the FREQ move]; `sample_gamma_block`, rate UNCLAMPED, for the
  EXCH move — conflating their rng conventions desyncs the stream), `log_dirichlet_density`/
  `log_gamma_pdf`/`pick_block` (K rng draws)/`uniformization_alpha`/`sub_simplex_block_alpha`/
  `propose_freq_sub_simplex`/`freq_sub_simplex_log_q`. `engine.rs` `engine_holmes_rubin_estep` — the
  History→CSR adapter that packs the E-step inputs EXACTLY as the TS shim (`choose_root_hr` = TS
  `chooseRoot`, the HIGHEST-degree node ties-smallest-id, DISTINCT from `canonical_root`; parentOf +
  branchLen from that orientation; columns from `build_msa` [canonical root, byte-matched to TS
  `BuildMSA`]) then calls the shared `holmes_rubin_estep` (⇒ byte-identical by construction). Gates
  (3 isolated wasm exports): `build_gtr_q` vs `buildGtrRateMatrix` (normalize on/off), `sample_dirichlet`
  vs TS (3 seeds, incl. the α<1 boost path), `engine_holmes_rubin_estep_flat` vs `holmesRubinEStepAuto`
  (Ti/rootOcc/Nij) — **ALL 0.00e+0 on 4/6/8-taxon × DNA/protein**. NEXT: wire the freqBlockGibbs move
  (uniformization sub-simplex Dirichlet, the CLI default) + its K/S adaptation, then exchBlockGibbs.
- **[GTR moves] freqBlockGibbs + exchBlockGibbs SHIPPED — byte-identical to runMCMC 2026-09-25.** The
  GTR Holmes-Rubin block-Gibbs sampler: frequencies (`freqBlockGibbs`, CLI DEFAULT weight 1 —
  uniformization sub-simplex Dirichlet) + exchangeabilities (`exchBlockGibbs`, opt-in weight 0 —
  Gamma-conditional block), both data-informed with the reverse-E-step firewall. `engine.rs` `GtrModel`
  (mutable exch/freq — a GTR chain OWNS the generator: the resident q/pi are DERIVED via `build_gtr_q`,
  rebuilt on an accepted freq/exch move; a freq accept updates q+pi, an exch accept updates q only [the
  GTR Q's eqm = freq, exch-independent] — + the move config + the K/S ADAPTATION state); two `run_move`
  arms (14=exch, 15=freq; pooled after +I/+Γ, exch-before-freq per the gtr term's operator order); the
  GTR Gamma+Dirichlet prior is folded per-move as a DELTA (NOT in `engine_full_target`, so `cur_ll`
  consistently omits its constant). `step()` ports the K/S adaptation (freq S→30%-target every adapt +
  K throughput hill-climb every 4th; exch K→30%-target) firing at iter 99 (the isFirstPostBurnIn
  finalise, like the indel σ). Gates ('P2 (GTR freqBlockGibbs)'/'(GTR exchBlockGibbs)', **N=120 > 99 ⇒
  the adaptation FIRES + is validated**): vs the REAL runMCMC (treeScale+branchSlide+the GTR move,
  gtrBlockGibbsPrior init via `opts.init` ⇒ sampleInitial draws no rng) — **0 selection/accept
  mismatches, final (exch OR freq) + branch lengths BIT-IDENTICAL (0.00e+0) on 4/6/8-taxon ×
  DNA/protein**, logHR Δ≤1.1e-13, non-vacuous. The freq gate uses concentration S=4 (the runner's init
  80 is designed to adapt down + rejects ~100% at short N — vacuous) so the move accepts; the S
  adaptation at iter 99 still fires + is validated by the N=120 bit-identity. **GTR × alignBranch
  co-sampling VALIDATED** ('...co-sampling matches runMCMC', N=120, freq+alignBranch): final MSA +
  frequencies BIT-IDENTICAL — a GTR chain's SINGLE-class Q makes the align emission profile correct, so
  the +I/+Γ mixture-augmented-profile gap does NOT apply to GTR. Adversarial-review-gated (no blockers).
  **DEFERRED-BY-NAME:** (1) GTR combined with the +I/+Γ MIXTURE — the freq/exch E-step uses the
  single-class GTR Q, but under a mixture TS's `tkf92ParamsFromState().sub` is a BlockyRateMatrix; the
  ACCEPT is mixture-aware (`sub_snap` in engine_full_target) but the E-step PROPOSAL is not ⇒ divergence
  (and likely TS-invalid — `holmesRubinEStepAuto` takes a DenseRateMatrix); (2) the term-op pool order is
  HARDCODED indel→pInv→alpha→exch→freq (bit-identity assumes the native runner declares `terms[]` in
  that order — the SAME assumption as +I/+Γ, now extended to GTR); (3) non-default kappaRange; IUPAC.
- **[serde_json float_roundtrip] WHOLE-CLASS wasm-boundary bit-identity fix 2026-09-25.** serde_json's
  DEFAULT f64 parser is a fast path up to 1 ULP off the correctly-rounded value; `features=
  ["float_roundtrip"]` (rust/Cargo.toml) makes it round-trip-exact. LOAD-BEARING — EVERY float crossing
  the wasm boundary as JSON (HistoryData branch lengths, sub_model_json, the GTR exch/freq) must parse
  to the SAME bits TS holds. Latent since the engine's first JSON crossing; "nice" decimals
  (0.2/0.5/0.4) parsed exactly + MASKED it — the GTR exch value 1.9000000000000001 (fast parser gave
  1.9) exposed it (exch move 2.22e-16 → 0.00e+0 on protein). Full fast suite (3029) + 82 cargo + all
  parity green after the change (strictly-more-correct parsing ⇒ no regression). See
  [[serde-json-float-roundtrip]].
- **[mixture × align/topology] ALL SEVEN align + topology moves under +Γ bit-identical to runMCMC —
  COMPLETE (2026-09-25).** The realign moves' PROPOSAL scoring runs over the C·A AUGMENTED alphabet under
  a mixture: `log_history_root_pswm`/`build_smide_emission_tables`/`align_nodes`/`log_align_nodes_prob`/
  `split_and_align`/`log_split_and_align_prob` thread `mix: MixtureCfg` (the move wrappers pass `sub.mix`);
  `align_nodes` uses the block-diagonal `SmideForwardMatrix::new_blocky` + block-packed emission tables
  (`build_smide_emission_tables` mixture arm + `block_log_exp_at`), and `log_align_nodes_prob`'s odds
  decomposition is the BLOCK-CONFINED form of `new_blocky` (reduces exactly to the dense single-class sum at
  `block_size==aug` ⇒ trivial path BYTE-IDENTICAL).  **The one genuine mixture bug:** the MTM/SPR weight
  likelihood `logLHPrime`/`logLHHistory` in `prune_graft_align_forward` (reattachMtm) + `prune_graft_forward`
  (pruneGraft / non-realigning nni / downgraded nniAlign) used single-class `log_sub_history` even under an
  active mixture — TS's `logLHPrime` routes through the blocky (mixture) `computeLogSub`, so the weight (⇒
  logHR) diverged by the +Γ correction (~0.7 nats DNA-4, ~22 nats protein ⇒ accept flips).  FIX: route both
  through `log_sub_history_mix` (threaded `mix` into `prune_graft_forward`; reduces to `log_sub_history` for
  the trivial mix ⇒ single-class gates byte-identical, 134/134 green).  The align moves needed NO engine
  change (they score their target via the already-mixture-aware `engine_full_target`).  **Gate:** a 60-iter
  MIXED chain (treeScale+branchSlide+move) under fixed +Γ (K=4, α=0.5) vs runMCMC over **7 moves**
  (alignBranch, alignNode, alignSubtree, reattachMtm, pruneGraft, nni, nniAlign) × DNA-4/protein-6/8 (21
  tests): 0 selection/accept mismatches, final MSA byte-identical, maxHRΔ ≤ 1.14e-13.
- **[mixture × D3 attach] The LIKELIHOOD-weighted attach (D3, the CLI default `--reattach-attach likelihood`)
  × mixture — SHIPPED bit-identical (2026-09-25).** Under +Γ, TS `tkf92ParamsFromState` folds the mixture
  into `params.sub` (a BlockyRateMatrix), so `makeCarriedCLVScorer(base,j,x,params).scoreEdge` peels
  block-aware over the C·A augmented alphabet — the attach SELECTION heuristic IS mixture-aware (empirically:
  a 0.087-nat attach-logHR divergence on identical DNA-4 histories with the old single-class scorer, before
  any accept flip — so NOT a downstream artifact).  Ported: `CarriedClvScorer` now takes `mix: MixtureCfg`
  — `aug = C·A`, params via `build_felsenstein_params_mixture`, the pendant/half exp matrices are
  BLOCK-DIAGONAL (`mixture_logexp_blockdiag`: block c = `log exp(scaled_c·Q·len)`, off-block −∞ ⇒ the flat
  `pull_up_log[_via_prob]` confine each pull-up within its rate class), and the leaf peel BROADCASTS the
  observed residue to every class block (the blocky invMap `{c·A+obs}`).  Two ULP-sensitive builds (the
  params + the per-class pendant `revs`) are GATED on `mix.is_trivial()` so the single-class path is
  UNTOUCHED (byte-identical; for one block `mixture_logexp_blockdiag` reduces exactly to the former
  `flatten_amat(rev.log_exp_at(len))`).  Threaded `sub.mix` through `propose_attachment_point_likelihood` +
  `attach_log_hr_likelihood` (⇒ reattachMtm/pruneGraft).  Gates: `engine_carried_clv_score_edge_mix` vs TS
  `scoreEdge` under +Γ = **0.00e+0** on 4/6/8-taxon × DNA/protein (12/56/132 edges); the mix-align
  `reattachMtm-L` / `pruneGraft-L` chains (likelihood attach β=0.1, +Γ) vs runMCMC = 0 selection/accept
  mismatches, final MSA byte-identical, maxHRΔ ≤ 8.53e-14.  Single-class 143/143 parity gates green.
- **[mixture × align/topology under +I+Γ] ALL SEVEN moves bit-identical under an INVARIANT class too —
  COMPLETE (2026-09-26); the divergence was TWO TS reference bugs, the engine was CORRECT.** Extending the
  mix-align gate to +I+Γ (an invariant class present) exposed a reattachMtm/pruneGraft/nni logHR divergence
  (~3–5 nats DNA-4/protein-8) that traced to TWO pre-existing bugs in `ts/mcmc-runner.ts`, both the SAME
  class — a single-class substitution FAST-PATH silently running under a mixture (a +I/+Γ mixture is folded
  into a BLOCKY `params.sub` by `tkf92ParamsFromState`, NOT a `factorOverride`) and mis-scoring the
  invariant/identity block; the engine's full `column_log_prob_probspace` peel was correct throughout
  (matches the exact score to ~1e-14).  **Bug 1 (DB-affecting):** the reattach WEIGHT `logLHPrime`
  peeled/up-down fast-paths (`usePeel`/`usePeelBatch`/`useFastLogSub`) — `useFastLogSub` guarded on
  `factorOverrides.size===0` but the mixture is not an override — mis-scored the weight (⇒ wrong accept
  ratio) by up to ~4 nats under +I.  FIX: `subIsSingleClass = params.sub.getConnectedComponents().length===1`
  gates all three ⇒ any mixture falls back to the exact full `computeLogSub`.  **Bug 2 (proposal-only):**
  the D3 likelihood-attach SELECTION scorer `makeCarriedCLVScorer.scoreEdge` (up-down CLV over the contracted
  tree) mis-combines a mixture's invariant block through a DEGENERATE node (degree-2 / empty-seq), diverging
  from the exact `scoreCarriedEdgeSub` by ~4.3 nats — a **decisive 3-way** (protein-8, +I+Γ, degree-2 host):
  `engine == exact` (Δ 2.8e-14, CORRECT), `TS-peel` off by 4.306; under +Γ the SAME degree-2 host gives
  `peel−exact = 0.000` ⇒ it is the invariant class, not the degree-2 topology.  FIX: `scoreAll` (and the BMTR
  `scoreG`) fall back to the exact per-edge score when `params.sub` is multi-class AND the scored history is
  degenerate (`historyIsAttachDegenerate` = any degree-2 node or zero-length seq); single-class / +Γ /
  non-degenerate keep the fast path (peel==exact ⇒ bit-identical, no perf cost on the common run).  Both
  fixes are TS-side (the reference/spec tier); the engine is UNCHANGED.  **Gate:** the mix-align gate now
  loops `{+Γ, +I+Γ}` — 7 moves × 3 fixtures × 2 mixtures = 54 tests, uniform AND likelihood attach, 0
  selection/accept mismatches, final MSA bit-identical, maxHRΔ ≤ 5.68e-14.  **PLUS** a `P2 (sampled +I+Γ ×
  reattachMtm)` gate — the ultimate combination: a chain that SAMPLES the mixture (pInvSlide + alphaSlide
  active) WHILE reattachMtm (likelihood attach) uses the EVOLVING `params.sub` each iteration (both fixes
  track a mixture that CHANGES on every accepted param move); N=100 × 4/6/8-taxon × DNA/protein: final
  (p_inv, α) + branch lengths + MSA all Δ=0.00e+0, maxHRΔ ≤ 8.53e-14, non-vacuous (p_inv 0.2→~0.7, α
  0.5→1.86, 19 reattach accepts each).  Full `engine-logsub-parity` 179/179; goldens + `mcmc.test` +
  resume-invariance + BMTR byte-identical.  Write-up:
  `doc/findings/rust-port-reattachmtm-invariant-class-loghr-2026-09-25.md`.  **Deferred (named):** root-cause
  repair of the carried-CLV up-down peel's degree-2 invariant-block handling (a perf-recovery task — the fix
  disables the peel where it is wrong, it does not repair the peel); degree>3 multifurcation under +I is not
  exercised (`degree-2 ∨ empty-seq` is the characterised trigger).
- **[GTR × mixture] GTR block-Gibbs under a +I/+Γ rate mixture — SHIPPED bit-identical (2026-09-26,
  spec-first); a coherent NEW capability, not a port (the TS reference silently ran an incoherent
  single-class E-step on a blocky matrix).** GTR composed with +Γ/+I folds into a BLOCKY `params.sub`; the
  Holmes-Rubin E-step must POOL the shared-ρ/π sufficient statistics across rate classes — `N_ij=Σ_c
  N^(c)_ij`, `T̃_i=Σ_c s_c·T^(c)_i` (RATE-weighted dwell), `r_x=Σ_c r^(c)_x` — with the invariant class
  (`s=0`) dropping out, and the freq/exch conditionals reading the BASE Q/π (LaTeX `\secref{gtrmixgibbs}`,
  `\eqref{eq:gtrmixpool}`; `s_c` recovered as the equilibrium-flux ratio, identical on both tiers).  **TS**
  (the reference, made coherent): `holmesRubinGtrMixtureEStep` (`holmes-rubin.ts`) + `gtr-blockgibbs.ts`
  `foldedStats` — single-class ⇒ the ordinary `holmesRubinEStepAuto` (byte-identical to the pre-mixture
  path), mixture ⇒ the pooled E-step over the base Q.  **Rust**: `holmes_rubin.rs`
  `holmes_rubin_mixture_estep` (port of TS `holmesRubinMixtureEStep` — per-class prep + `columnEigContribs`
  with the branch-accumulation in `outInto`-insertion order, responsibility weighting `γ_c=exp(logW_c+logZ_c
  −logZmix)`) + `engine.rs` `engine_holmes_rubin_estep_gtrmix` (builds the per-class scaled generators the
  `build_felsenstein_params_mixture` way, recovers `s_c`, pools) + `hr_estep_gated` (gates the 4 GTR-arm
  E-step calls on `sub.mix.is_trivial()`).  DB by the reverse-E-step firewall (the pooling affects mixing,
  not the stationary law — like the single-class GTR + CAT-GTR moves).  **Gates:** pooled-aggregation
  reduction (`substmodels-holmes-rubin-mixture.test.ts`: identical rate-1 classes → single-class; `s_c`
  recovery + rate-weighted-dwell vs a manual `{Q,2Q}` reference); a `P2 (GTR × mixture)` gate — GTR freq+exch
  chain under `{+Γ, +I+Γ}` × 4/6/8-taxon × DNA/protein vs runMCMC = 0 selection/accept mismatches, final
  exch/freq + branch lengths bit-identical, maxHRΔ ≤ 7.82e-14 (N=120 ⇒ the K/S adaptation fires).  Full
  `engine-logsub-parity` 185/185; 84 GTR/holmes + `mcmc.test` + 82 cargo byte-identical.  **Deferred
  (named):** GTR × mixture combined with the C-mixture profile sampler (a distinct model); mixture-aware GTR
  under Mode-2 dated trees (→ task #29).
- **[realign −∞ divergence] RETRACTED (2026-09-25) — was two test-config omissions, NOT an engine bug.**
  The earlier "pre-existing single-class realign −∞ divergence" (finite engine logHR vs TS −∞ on evolved
  histories) was a REPRO ARTIFACT: the repro/gate omitted (1) `bandWidth: Infinity` — a required
  `MCMCConfig` field; omitted ⇒ `undefined`, and `logAlignNodesProb`'s envelope-membership guard fires when
  `K !== Infinity` ⇒ TS scores the out-of-envelope reverse path −∞ where the engine (hardcoded FullEnvelope,
  matching the PRODUCTION `bandWidth: Infinity` default) stays finite (⇒ the alignNode "divergence"); and
  (2) `subtreeExpansionProb` — also required; omitted ⇒ `rng() < undefined` = false ⇒ TS never grows the
  subtree ⇒ every alignSubtree structurally rejects (`nLeaves=1`) while the engine (0.5) grows (⇒ the
  alignSubtree "divergence").  With both pinned (as the passing MIXED gate always did), the single-class
  align/topology moves are bit-identical.  The `SampleSubtree` port itself was always bit-identical
  (30-seed parity gate).  Full write-up:
  `doc/findings/rust-port-realign-loghr-inf-divergence-2026-09-25.md`.

CONFIG-GATED (real, non-default; Rust silently full-envelopes / ignores rather than reproducing or
rejecting — each must be reproduced or made a loud reject): `bandWidth` banding + the
`logAlignNodesProb` envelope-membership guard; `proposeEnvCoords`/local-envelope proposal;
indel σ-adaptation for `burnIn>0` ONLY (the `burnIn=0` finalise at iter 99 IS ported — see [MIXED]);
non-default `kappaRange`; `classWeights` + `adaptMoveWeights` +
the axis-A move-selection ratio; general term operators (only the 3 indel slides are ported);
`checkAllTermsValidHistory`; `targetConfig`/factor overrides; Mode-2/dated; tempering/replica.

ROBUSTNESS (Rust drops a TS "abort loudly" throw → silent reject/bail/panic; fires only on
malformed/measure-zero input, but a faithful port reproduces the throw): `align_subtree_record_splits`
silently bails where TS throws (malformed peel: null Parent, |sibs|≥2); `AlignSubtree` non-peripheral-
root entry guard; `isValidHistory` post-accept checks; NaN-logHR/logAccept central throw (Rust silently
rejects); `BranchSliding` null → TS throw vs Rust silent reject; `compose_triad_path` /
`compose_smide_state_paths` consistency throws; `triad_traceback` panic vs TS NaN; `triad_restore_null_state`
/ `log_gap_prob` / `delete_branch` guard throws; `smide_traceback` `-Inf` vs TS `NoTracebackPathError`
(counted in `errorCounts` / rethrown under `strictMoves`). **D3 additions:** `attach_log_hr_likelihood`
returns `−∞` (⇒ reject) when the forward or reverse target is absent from its candidate set, where TS
`logHRContribution` THROWS (mcmc-runner.ts:3840/:3848); the reverse `orient_gibbs_target === None` also
rejects where TS's non-orientable-reverse path throws. Both UNREACHABLE on a valid binary SPR (the
selected `(l,n)` is in the forward set by construction; the merged `(i,k)` is always an orientable
candidate around `(m,x)` in `h′`), but they are loud-error→silent-reject divergences. **NNI addition:**
`nni_move_impl` returns `−∞` (reject) on a fwd≠rev NNI-count mismatch where TS
`nnAttachmentProposal.logHRContribution` THROWS (mcmc-runner.ts:506) — UNREACHABLE (NNI preserves node
degrees ⇒ the 2(n−3) count is invariant on a valid binary tree).

SUBSTITUTION SCOPE (updated §27, 2026-09-28). SUPPORTED bit-identically: single dense REVERSIBLE class
(JC/GTR/protein/GY94/ECM); rate MIXTURES +Γ/+I/+I+Γ at ANY alphabet INCLUDING codon (A=61, the former
"codon-blocky" — just the blocky path at a larger block_size; gate `§27 (codon-blocky)` in
engine-logsub-parity proves 0.00e+0); and IUPAC / gaps-as-missing LEAF observations (§27 IUPAC port —
the CSR observation table `ObsTable`/`light_up` threaded into `FelsensteinParams` + the direct-broadcast
sites incl. the carried-CLV `peel_x` and the single-node PSWM). The CSR (`obsExpansionTableCSR`) is
threaded across the wasm boundary on BOTH the `engine_log_sub*` probes AND the PRODUCTION move path
(`engine_move_chain`/`engine_handle_new` → `EngineState.obs_table`), so a real IUPAC MCMC chain peels
every move's leaf CLVs correctly (empty CSR ⇒ canonical broadcast ⇒ byte-identical). Gates
(engine-logsub-parity, all 0.00e+0 / bit-identical): `§27 (IUPAC single-class)` N/R/Y + wildcard;
`§27 (IUPAC × mixture)` C·A block-broadcast under +Γ/+I+G/+I; `§27 (IUPAC chain)` reattachMtm(likelihood)
+ alignBranch on IUPAC DNA vs runMCMC (0 sel/acc mismatches, final MSA bit-identical). Genuinely OUT of scope (explicit rejects,
NOT silent-wrong): (1) a BlockyRateMatrix whose C blocks are DIFFERENT generators (`mix.*` C-mixture /
CAT-GTR, per-class π_c) — future step 10; (2) NON-reversible Q — bit-identity to TS `math.expm`
(mathjs LU-inverse partial-pivoting) is infeasible AND no production model triggers it, so it is a
release GATE, not a port (§27c, SHIPPED): `ReversibleExp::new` (matexp.rs) computes the
pre-symmetrisation asymmetry `max|S_ij − S_ji|` and `assert!`s (RELEASE-active, not `debug_assert`)
it is `≤ 1e-6·(max|S|+1)`, so a genuinely non-reversible Q PANICS loudly instead of being silently
force-symmetrised into a wrong `exp(Q·t)`.  A reversible Q (detailed balance) is symmetric to ~1e-14
relative, so the gate is INERT for every supported generator (JC/GTR/protein/GY94/ECM/MutSel + their
+Γ/+I/+I+Γ rate-scaled block copies).  Non-reversible generators (mascot / Lemey trait CTMC) route to
the TS fallback BEFORE the engine peel (engine.rs), so they never reach here in a correct run — the
assert is the backstop for that invariant.  Cargo gates: `matexp::tests::reversible_q_accepted_and_stochastic`
(inert + stochastic rows) + `matexp::tests::non_reversible_q_rejected` (`#[should_panic]`).

MODE-2 SCOPE (task #29, FOUNDATION SHIPPED 2026-09-28). The dated time-tree parameterisation now runs in
the engine: `EngineState.mode2: Option<Mode2State>` holds node AGES + per-edge clock RATES + the explicit
root; `history.branch_length` is DERIVED (`derive_branch_lengths_into`: `B_n = ρ_n·(t_parent − t_n)`, parent
from the `tree.root` slot NOT `canonical_root`) and RE-derived on every dated move.  The engine ports the
DEFAULT tree prior (constant-Ne coalescent — `coalescent_intervals` event-ordered `S`, `coalescent_log_density`
`−(N−1)lnNe − S/Ne`, `ne_hyper_log_prior`; + the conjugate Erlang `neGibbs`), the STRICT clock lognormal(M,σ)
(`lognormal_log_density` + `common_clock_rate`), and the core dated MOVES as TERM-OPS (after every builtin,
selectMove-pooled by weight): `neGibbs`(18) / `nodeHeightSlide`(19) / `timesScaling`(20) / `rootHeightSlide`(21)
/ `upDown`(22, STRICT κ↓=1 ⇒ `s^(N−2)` + the `time_order_valid` `−∞` guard).  Bundled into ONE `mode2_json`
wasm arg on `engine_move_chain`/`engine_handle_new` (empty ⇒ Mode-1, byte-identical; future increments EXTEND
the JSON).  Gates in engine-logsub-parity — both `§29 (Mode-2 foundation)` (a 3-leaf combined
coalescent×strict-clock dated chain, nodeHeightSlide+timesScaling+upDown+neGibbs, betaPower:1) AND
`§29 (Mode-2 × fixture matrix)` (the SAME chain over the 4/6/8-taxon × DNA/protein CASES fixtures with
ultrametric node ages) vs the REAL `runMCMC` = 0 selection/accept mismatches, **maxHRΔ 0.00e+0, final node
ages + clock rates + Ne + derived branch lengths ALL bit-identical**.  ★ The fixture matrix CAUGHT a real
bug the 3-leaf gate missed: `non_root_internal_nodes` (the rng-INDEXED nodeHeightSlide candidate list)
iterated `get_tree_nodes` in FxHashSet (hash) order, not the ascending order TS `nonRootInternalNodes` uses
(via sorted `GetTreeNodes`) — so `candidates[floor(rng·len)]` picked a DIFFERENT node on any tree with > 2
candidates (protein-6/8; DNA-4's [2,5] coincidentally matched).  Fixed by sorting the candidate list
ascending (the canonical-enumeration discipline [[canonical-enumeration-ledger-reproducibility]]).
**UCLN relaxed clock SHIPPED (2026-09-28, next increment after the foundation):** the per-branch
uncorrelated-lognormal clock — `mode2.ucln` switches the clock prior to Σ per-branch `lognormal(ρ_n,M,σ)`
(ascending BranchKey, 0-seeded to match TS `uclnClockTerm`), the up-down to κ↓=nRates (not the strict κ↓=1),
and adds `clockRateSlide`(23, multiplicative per-branch, logHR=δ) + `clockRateSwap`(24, exchangeable swap,
logHR=0) as term-ops.  Gate `§29 (Mode-2 × UCLN)` (coalescent×UCLN chain, all 7 dated term-ops incl.
rootHeightSlide, over 4/6/8-taxon × DNA/protein) vs runMCMC = 0 selection/accept mismatches, **maxHRΔ 0.00e+0,
final ages+rates+Ne+branch-lengths bit-identical**, rates genuinely diverged (distinctRates 4/6/8, non-vacuous).
★ Caught + fixed a ~1e-14 residual (canary): `mode2_log_prior` accumulated the clock lognormals INTO the
coalescent-seeded running sum, but TS `sumPrior` computes each term (coalescent, clock) independently then
adds — restructured to `coal + clock` (0-seeded clock) ⇒ exact 0.
DEFERRED (per the spec, named): the other 10 tree priors (Yule/BD/FBD±SA/BDSKY/BDSIR/PhyDyn/EpiInf/growth×2/
BDMM/MASCO, each with its RK4 ODEs) — needs the generalized pluggable tree-prior seam (the foundation
hardcodes the coalescent); the Mode-2 topology moves `timeValidSlide`/`-MTM`; tip-dating + node-age
calibration + monophyly; Mode-2 under `--replica`.

Faithful with no findings: the numeric kernels (sample_paths/log_sampled_paths_prob,
sample_midpoint, triad, smide/align/gap traceback, log_sub/log_indel/root_pswm, BuildMSA + history
surgery, the attachment machinery incl. the 0/1/2/3-draw reject budget), treeScale, branchSlide,
the indel slides, and the move-selection order for the ported subset.

PERF (the P2 thesis, measured 2026-09-25, CPU-isolated, median of 5 @ N=500, the full mixed move set):
the Rust engine chain (`engine_move_chain`, whole chain = ONE WASM crossing) is **6.5× faster on
protein-6** (TS `runMCMC` 9.84 → Rust 1.51 ms/it) and **4.1× on protein-8** (12.92 → 3.13 ms/it) than
the TS reference — validating "move the ENGINE into Rust, not just the kernels" (cross the boundary
once per chain, not per move + per kernel). Repeatable via `ts/experiments/engine-vs-ts-bench.ts`. This
speedup is ALREADY without the deferred carried-CLV per-column memo (§ perf-deferred), so that memo is a
further optimisation on an already-winning path, not urgent; profile before investing (the biggest
per-move cost is still the Felsenstein peel, per §2).

- **[D-ulp] Exact-0 logHR remainder — the align-forward probspace mismatch + a per-fixture ULP (open).**
  After the summation-order canonicalization + the prior-grouping restructure drove the param-move gates to
  exactly `0.00e+0`, two residual classes remain (they PASS every gate at `< 1e-9` but log a nonzero
  `maxHRΔ`):
  (1a) **★ `align_nodes` probspace conversion — SHIPPED 2026-09-26 (task #33; Ian's probspace-vs-log
  hypothesis was right); NOT the eigensolve.** The eigensolve/`exp(Q·t)` is bit-identical
  (`log_history_root_pswm` + `log_sub_history` = `0.00e+0`). The non-zero components were the align-density
  SMIDE forward reads. **SINGLE-CLASS COMPONENT gate** (`engine_align_nodes == TS AlignNodes`, per branch ×
  both orientations): the OLD log-space `new_blocky` gave `maxFwdΔ` (marginal) 3.55–7.11e-15 and `revΔ`
  (`log_align_nodes_prob`) 1.78e-15 vs TS's PROBSPACE forward (`smide_probspace_forward_full_wasm`, the
  production default). **FIX:** `align_nodes` + `log_align_nodes_prob` build `build_probspace_forward_matrix`
  and read its `get_log_f`/`get_log_forward`; `smide_traceback` is now parameterized by a `get_log_f` closure
  so it walks the probspace cells — the SAME traceback algorithm (NO new Hirschberg-convention traceback
  needed; my earlier worry was unfounded — the traceback is cell-source-agnostic). Added a shared
  `ProbspaceForwardMatrix::{get_log_f,get_log_forward}` (lifted from the WASM wrapper, which now DELEGATES —
  one source of truth). **Result:** component gate `pathMismatch=0, maxProbΔ=0.00e+0, maxFwdΔ=0.00e+0,
  revΔ=0.00e+0` (bit-identical to TS, DNA-4/protein-6/8). The `selfΔ(rev==sampler)=1.78e-15` is NOT an engine
  inconsistency — it's **TS's OWN** rev-vs-sampler difference (odds-emission decomposition vs traceback
  accumulation), now faithfully reproduced (`engine_selfΔ = |tsRev − tsLogProb|`, since the engine matches TS
  on both); the OLD log-space engine's `selfΔ=0` was a self-consistency TS lacks, at the cost of a 1e-15
  offset from TS — strictly *less* faithful. Gates: `engine-logsub-parity` 185/185; probspace-WASM-traceback
  + `mcmc.test` 126/126 (the WASM `get_log_f` delegation is byte-identical ⇒ TS production align unchanged).
  My interim "REFUTED" was reading the +Γ *chain* gate not the *component* gate.
  (1b) **★ The align/topology/treeScale/branchSlide CHAIN floor — ROOT CAUSE FOUND + FIXED 2026-09-26
  (Ian-approved).** It was NOT the align proposal machinery: it was the TS runner's `evalLL =
  makeTargetLogLikelihood` accumulating indel gap/marginal + substitution column terms into ONE INTERLEAVED
  running sum, whose association differed from `computeLogSub + computeLogIndel` (the engine's
  `engine_likelihood` form) by ~1e-14 on evolved histories. Systematic decomposition (after two wrong
  guesses — align-logHR reassociation [no effect] and an exp(logAlpha) mismatch [refuted: treeScale-only
  final BL bit-identical, maxULP=0]): the floor hit treeScale AND branchSlide (not only align moves) on
  realigned histories, with all summands (`engine_log_sub/indel`, `align_nodes`, `SamplePaths`, the
  Jacobian) bit-identical — decided by `makeTargetLogLikelihood(h) − (computeLogSub(h)+computeLogIndel(h)) =
  2.842e-14`. **FIX** (`ts/mcmc.ts makeTargetLogLikelihood`): split into separate `logSub`/`logIndel`/
  `logTrait` sums, canonicalize the base indel gap/marginal loops to SORTED order (matching `computeLogIndel`),
  return `logSub + logIndel + logTrait` ⇒ at T=1 EXACTLY `computeLogSub + computeLogIndel` (Δ=0), so the
  engine is bit-identical to the runner; hot-rung per-transition tempering preserved. Decision-preserving
  golden re-baseline (branch-length-migration 0 moveType/0 accept mismatch, 6/30 logHR_bits shifted;
  attachment-proposal 0/0, 4/40). PLUS alignBranch/alignNode/alignSubtree `log_hr` re-associated in
  `engine.rs` to TS's AlignSubtree grouping `log_proposal_ratio + (((log_rev − log_fwd) + new_ll) − cur_ll)`
  (the residual after the LL fix was the SAME association mismatch, NOT the SplitAndAlign midpoint density —
  my first guess). **Result:** single-class chains (treeScale/branchSlide/alignBranch/gtr-align protein) →
  `0.00e+0`; ALL +Γ AND +I+Γ align/topology PROTEIN chains (alignBranch/alignNode/alignSubtree/reattachMtm/
  pruneGraft/nni) → `0.00e+0` (were 2.8–8.5e-14). Gates: `engine-logsub-parity` 185/185 + full fast suite
  green. **Residual (task #36 class, all <1e-9):** only the **DNA-4 small-tree logSub/logIndel ULP** (2), a
  per-fixture logSumExp boundary present single-class (gtr-align DNA 4.26e-14) AND under mixtures; the
  engine-mixed chain floor (5.7–8.2e-14) is now dominated by it. Does NOT mask the align machinery.
  (2) **DNA-4 small-tree, mixture-logSub (~1.4–2.8e-14):**
  the mixture `logSumExp` reduction hits a ULP boundary on that one fixture — possibly an association-order
  match, possibly irreducible. Diagnosis: `doc/findings/rust-port-loghr-exact-zero-diagnosis-2026-09-26.md`.

## 16. Desktop-native forward-compat + the engine as public streaming API (revised 2026-09-26)

`doc/plans/desktop-native-engine-requirements.md` (on `main`, **revised 2026-09-26 for the all-Rust
engine**) is a downstream consumer stating requests for THIS plan to accept/defer/reject. **The revision
changes the premise.** The first version assumed a desktop SIDECAR crossing the FFI boundary ONCE per run
with the `RunManifest`/`evolmoves launch` contract as the IPC ("no new protocol"). Ian's clarification —
*the entire engine moves to Rust, ALL MCMC orchestration included; only the web UI stays TypeScript; native
GPU on the backend* — supersedes that for the streaming case: **`web/src/sampler-protocol.ts` stops being a
browser detail and becomes the engine's fine-grained public STREAMING API.** (The `RunManifest` still
starts a run; what is new is the per-sample/per-epoch message stream.)

Assessed via a comprehension workflow (2026-09-26) + an adversarial verify. Facts that shaped the verdicts:
`sampler-protocol.ts` is an **8-variant hand-maintained** `FromWorker` union (no codegen); the Rust boundary
today emits only a **raw per-move trace + final state** (`MoveChainOut`/`MoveTraceRecord{move_type:u8,
log_hr,accepted}`) with NO derived payloads; and the **RUNNER is 0 % Rust** — `engine_move_chain` is a flat
`for step()`, while all of `runMCMC` orchestration is TS (see the scope note below). Verdicts (all
ACCEPTED — the argument is PHASING + scope, not merit):

1. **Generate the protocol types from Rust (NEW top item).** ACCEPT the direction; DEFER the deliverable.
   `sampler-protocol.ts` is hand-maintained (its own header claims "one source of truth" for the two TS
   sides — the all-Rust decision adds a THIRD copy in Rust that WILL drift, surfacing as a silently blank
   panel, not a compile error). When the Rust message types exist (Phase 4), define them ONCE as serde
   structs and generate the TS via **`ts-rs` behind a `bindings` cargo feature** (host-side codegen, never
   in the wasm cdylib ⇒ wasm-compat is a non-issue; `#[derive(TS)]` rides the SAME types serde serializes so
   the `.ts` matches the wire bytes and honours tag/rename/skip; `float_roundtrip` is orthogonal — codegen
   is types-only, so preserving the f64 wire format is a human-discipline rule, not something the tool
   touches). Closes the [[wasm-api-handwritten-interface]] drift gap. **Not a Phase-1 action:** the
   derived-payload structs don't exist in Rust yet, and the enabling refactor (collapse
   `engine_move_chain`'s **34 positional args** into one serde config struct) is a P3 boundary redesign —
   flag it for Ian at P3, do NOT start it under Phase-1 discipline.
2. **Emit the full `FromWorker` set, streaming.** ACCEPT, split by phase. The RAW stream
   (setup/progress/sample/done/diag/error) needs NEW per-SAMPLE field emission — `EngineHandle.step()` emits
   only `[move_type,log_hr,accepted]` + a COMBINED `current_log_target`; the `sample` payload needs
   logL+logPrior split + a params map, `setup` needs seriesNames/seedInfo/initialLogL (so "the raw material
   is there" was per-MOVE, not per-SAMPLE — real work). Thread the SEAM (a per-recorded-sample hook + a
   serde-tagged `SamplerEvent` enum + OPTIONAL per-move-ns timing + OPTIONAL thinned-history retention
   accumulators) into the P3 native run loop FROM THE START (retrofitting is the expensive-if-late risk).
   The THREE DERIVED payloads are Phase-4 (scope note). ⚠ retention + per-move timing directly fight the P2
   one-crossing thesis (`MoveChainOut` emits only final state; `MoveTraceRecord` has no timing) ⇒ gate them
   behind a feature/flag, never always-on.
3. **Capabilities query incl. GPU adapter.** ACCEPT. Phase-1 CHEAP action: a central `nativeSupported`
   registry populated as each plugin ports, so the query cannot drift. The native readout
   (`evolmoves-native capabilities --json`) + GPU-adapter/optional-cap enumeration (f64, push constants,
   timestamps, subgroups, buffer limits; "runs with no GPU present") land at P3 once §7.3 native wgpu lands.
   Native and WASM run DIFFERENT GPU capability sets — the query lets the app report which tier produced a run.
4. **Exec mode in output AND checkpoint.** ACCEPT; decide the SEMANTICS now, do the FORMAT work at P3.
   `ExecMode` = a **semantic mode** (`audit | throughput | gpu-f32`), NOT an engine identity — reconciled
   with the existing `RunSummary.tier` (`wasm-f64` bit-exact / `gpu-f32` statistical) into ONE semantics
   across output + checkpoint. §6 ties audit-tier eligibility to mode. (Engine-identity would violate
   request 5 + break cross-engine resume. Note: format work itself is a P3 concern, not Phase-1.)
5. **Keep `MCMCSnapshot` engine-agnostic.** ACCEPT. Serialize node PAIRS, never the internal Rust
   `BranchKey` packing (`u64 (min<<32)|max` ≠ TS `min·2²⁶+max`); Rust↔TS round-trip parity test with the
   first ported slot. SCOPE cross-engine resume to slots that actually serialize — Mode-2 `tree.*` slots,
   `--adapt-weights`, `--time-tree`, `--auto`, `--replica` resume are refused even within TS today (F4.6),
   so do not over-promise cross-engine resume for them.

### Phase-1-safe forward-compat actions (unchanged — DO NOT drop)

Independent of the streaming-API revision, these remain the concrete Phase-1 actions:
- **Native transcendental determinism — ✓ SHIPPED (2026-09-26).** `libm = "0.2"` + `src/detm.rs` (the
  `DetMath` trait: `.dexp()`/`.dln()`/… → `libm::*`) + `clippy.toml` `disallowed-methods` banning bare
  `f64::{exp,ln,cos,sin,powf,…}` (the Rust twin of the TS `detmath-seam-guard`). ALL ~390 scalar
  transcendentals in the engine core + `fsa/` warm-start routed through `detm` (the nalgebra MATRIX `.exp()`
  in `submat.rs`/`fsa/derivatives.rs` + the `RateMatrix::exp(time)` trait method are different def-paths —
  correctly left alone; `sqrt`/`powi`/`floor`/… are IEEE-correctly-rounded, not routed). BIT-NEUTRAL on
  wasm — on wasm32 std already lowers to this exact `libm` crate, so `detm::exp = libm::exp` is the SAME
  fdlibm: full fast suite + mcmc.test + both trajectory goldens + all move-parity gates UNCHANGED (0.00e+0),
  no golden re-baseline; 86 cargo tests green. This is what makes the future NATIVE binary bit-identical to
  wasm/TS (§17 decision 1, resolved: pin fdlibm on both sides) — platform libm would otherwise diverge in
  the last ULP and the accept test would flip within ~10 iters. (The desktop doc asks for **no change to §6
  determinism**; this IS the §6 hazard, now closed on the engine + warm-start path.)
- **FxHashMap iteration-order canonicalization** (§6, [[rust-port-child-order-byte-identity]]) — keep
  canonicalizing rng-indexed / numeric-reduction sites as they surface (logIndel + bl-prior done);
  load-bearing the moment native rayon threads land.
- **Central `nativeSupported` registry** (request 3) — register each plugin as it ports.

### Phase-4 scope expansion: the runner + three derived payloads are ENGINE work

The revision's real cost is that the streaming API pulls into the engine three payloads the TS worker
assembles today. **Correcting the naive reading:** the heavy code is ts/ CORE (already "the engine" per
§1.2) — so these are Phase-1-STYLE faithful ports (bit-identical, parity-gated), NOT out-of-scope web work
(§1's "web app not in scope" still holds; only thin assembly is in `web/src`). What IS genuinely new/large:
- **The RUNNER (0 % Rust today) — the iceberg under "port evolbrew.org".** `engine_move_chain` is a flat
  `for step()`; the whole of `runMCMC` orchestration is TS-only — burn-in, thinning + sampled-history/scalar
  recording, ESS/R-hat + target-ESS/auto stopping, adaptive move-WEIGHT (`--adapt-weights`; only per-op σ is
  ported), replica MC³, checkpoint/resume, epoch snapshots, onSample hooks. The engine has NO `burnIn` param
  (adaptation is hardcoded to the iter-99 finalise). This is the P3 deliverable.
- **ResultsMsg consensus** (Phase 4): the MEA lattice DP (`ts/consensus.ts` — beam pruning, degradation
  escalation, candidate caps, backbone fallback: a faithful control-flow port + a parity golden vs
  `decodeMEA`) + MCC (`ts/tree-consensus.ts`, easy) + Newick writers. Needs FULL thinned-trace retention +
  node NAMES across the boundary (`HistoryData` carries none). Zero Rust today.
- **LiveSnapshot boil** (Phase 4): ladderize + tree-x + parent-row are trivial (`rust/src/tree.rs` has the
  primitives); the K-draw boil needs a NEW downward stochastic ancestral-residue traceback + a categorical
  `drawCatLog` + the **`ts/rng.ts` LCG ported** (the boil seeds the LCG, not MT19937) + BuildMSA
  column-order parity + the `localeCompare` ladderize determinism trap. Inside CLV pass already ported.
- **classEss — a P3 seam, NOT a new subsystem.** Its ESS estimators already live in portable
  `ts/diagnostics.ts` (trivial to port; History/MSA structs exist in Rust). Its only real cost is engine-loop
  plumbing — the **SHARED** thinned-history retention accumulator (one accumulator also feeds consensus + the
  live-snapshot cadence) + an optional per-move-ns timing accumulator.

So the plumbing is ONE shared thinned-history accumulator + one optional timing accumulator threaded into the
P3 runner; node-names + a second (LCG) RNG on the boundary; and the consensus/boil numeric ports at Phase 4.
The Phase-4 governing line is amended to name these; the derived-payload BOUNDARY fork is logged in §14.
Assessment + adversarial verify: the 2026-09-26 comprehension workflow.

## 17. CLI-in-Rust cost/benefit: what must port vs what stays TS (2026-09-26)

Refined intent (Ian, 2026-09-26): **the entire `evolmoves` CLI becomes a single native Rust binary** —
a user builds/runs it without node. UI analytics may stay TS (a JS engine is present at UI time and they
are not compute-hot), BUT analytics that are standalone CLI outputs (MEA consensus, reliabilities, MCC)
belong in Rust. Assessed via a comprehension workflow + adversarial verify over the CLI surface.

**The governing constraint:** a single binary cannot shell out to node, so it must contain EVERYTHING on
the run path + EVERY on-disk CLI output. Only UI-exclusive, non-hot readouts that are NEVER a CLI output
may stay TS.

**★ Headline correction (the verify's decisive catch).** "Everything compute-hot is already in Rust, so
the rest is just orchestration + readouts" is TRUE ONLY for the DEFAULT Mode-1 TKF92 + GTR/+I/+Γ
composition. For a FAITHFUL CLI ([[faithful-port-no-narrowed-scope]]) it is FALSE: the Rust engine is
**Mode-1-only** and lacks ~25 KLOC of RUN-PATH numerics the CLI's flags compose — the entire **Mode-2
time-tree** subsystem (node times, clocks, dated moves, 11 tree priors + phylodynamics RK4 ODEs),
**phylogeography** (mascot / trait-CTMC), and **~all substitution-axis + cluster plugins** (only GTR/+I/+Γ
+ mixdom + dynfield are ported; missing codon/GY/branch-{ω,site}/mutsel/raser/cat/partition/rate4site/
cmixture/mixfrag/electric-monk), plus MoveTypes BMTR/sliceBranch/slideNode/timeValidSlide(-MTM) and the
summed-out-MSA / ancestral-target / indel-ordering owned-auxiliary targets. **So "CLI in Rust" ≈ finishing
Phase 1's whole-surface scope + a native runner + I/O + the arg layer — not a thin orchestration wrapper.**

### Must port to Rust (CLI binary can't shell out)
- **Already done (the compute-hot core):** Felsenstein + TKF92 indel + all Mode-1 moves (`engine_move_chain`),
  MT19937 RNG. `seededRNG === mersenneTwisterRNG`, so warm-start/init already ride the ported MT stream
  (only the display boil uses the separate `ts/rng.ts` LCG).
- **The RUNNER (HARD++, the linchpin, 0 % today):** `runMCMC` orchestration — burn-in, thinning,
  thinned-history retention + per-move ns timing (the seams consensus/diagnostics/classEss depend on),
  adaptive move-WEIGHT, the iteration loop; + checkpoint/resume + epoch snapshots (exact MT position,
  per-op `serializeState`, `manifestHash`); + replica MC³ (serial-rung first). **It cannot run
  bit-identically until the ~25 KLOC of Mode-2 + plugin run-path TERMS + moves above are ported** — treat
  those as a distinct run-path work-item feeding the runner, NOT the "report tail."
- **The LIVE arg/config layer (missed by the first pass):** a clap parser reproducing `options-spec`
  coercion/defaults/negation-booleans + `validateComposition` + the factor/plugin/tree-prior registries
  (~1.7 KLOC) — it determines the exact config and thus bit-identity. Plus `manifestDigest`
  (`ts/ledger/transition` canonical-JSON hash) byte-reproduced for resume-refusal parity.
- **I/O (moderate, port EARLY — nothing runs without it):** Newick/FASTA/Stockholm(+`#=GS`/`#=GF`)/NEXUS
  read+write, decimal-year dates. Carries ancestral sequences inside history records for free.
- **Warm-start (`init`, lighter than it looks):** viterbi-sl + BioNJ + derivatives already in `fsa/`;
  remaining = the annealing/distance-τ/Fitch orchestration (deterministic-seeded, MT).
- **ESS/R-hat estimators (`ts/diagnostics.ts`, ~1 KLOC, run-CONTROL not DB-path):** gate `--auto`/
  `--target-ess` stop + `convergenceReport` + `--diagnostics-json` + the calibrate-weights objective.
  Port ONCE in Rust; the web later consumes via WASM. (+ RF/ESJD calculators for `--diagnostics-json`.)
- **Standalone-analytics CLI outputs:** MCC tree + clade support + Newick/NEXUS (`consensus-tree`,
  moderate — `tree.rs` has the primitives); **MEA consensus + per-column reliabilities**
  (`consensus-alignment`, HARD — beam-limited lattice DP + degradation escalation + backbone fallback over
  the full retained trace + node NAMES); the plugin trace-reports (the report renderers are the cheap tail;
  their underlying model TERMS+moves are the run-path prerequisite counted under the runner).
- **Chain-driving subcommands (thin once the runner lands):** calibrate-weights, marginal-likelihood
  (Xie-2011 stepping-stone, shares tempering with replica), posterior-predictive (needs the forward TKF92
  simulator `ts/simulator.ts`, ~482 lines, NOT yet in Rust). **model-finder has NO runner dependency**
  (no MCMC) — port it independently/early (needs the coordinate-golden ML fitter + the model menu).
- **CLI-only glue (any time / last):** `score-msa` (trivial), BEAST `import` (~1.2 KLOC XML→manifest, the
  most de-scopable "must" — pure glue off every numeric/DB path).

### Legitimately stays TS (UI-exclusive, non-hot, NEVER a CLI output)
- **ess-guidance TEXT** (`buildClassEssRates`/`deriveEssGuidance`) — the "a class is starving → raise
  `--class-weight-*`" string.
- **LiveSnapshot presentational layout** — tree x-coords / ladderize (`localeCompare`) / parent-row /
  the UI-side leaf-name canonicalisation. (The name-HANDLING that MEA/MCC need for their CLI files DOES go
  to Rust with those ports.)
- **LiveSnapshot ancestral BOIL** (K-draw display animation, off the DB path — uses the LCG). Its numeric
  cores (inside CLV) are already Rust; porting the draw pays off only once the WEB runs the Rust-WASM
  engine (Phase 4).
- **classEss NUMERIC assembly** — corrected to Phase-4 (same tier as the boil): there is NO CLI consumer
  today, so producing it in Rust only pays off once the web runs the Rust engine. (The earlier
  "should-port-now" was inconsistent with keeping the boil in TS.)
- **trace-dashboard HTML** — dual-source: source the numeric `TraceDashboardData` from Rust, but embed the
  TS `renderTraceDashboardHTML` shell as a build asset (`include_str!`) rather than duplicating a Rust
  template that would drift.

### Two decisions to make explicit before committing
1. **Native bit-identity (libm) — ✓ RESOLVED + SHIPPED (2026-09-26, Ian: "proceed").** Pin the pure-Rust
   `libm` crate on BOTH targets via the `src/detm.rs` seam (§16) — DONE: the engine core + `fsa/`
   transcendentals route through `detm` (fdlibm on native AND wasm), so the native binary will be
   bit-identical to wasm/TS, not merely machine-precision-close. Bit-neutral to wasm today (goldens +
   parity unchanged, 0.00e+0). The clippy `disallowed-methods` lint prevents regressions.
2. **Derived-payload boundary** — see the §14 fork (engine-emits-derived vs raw+retained-trace + thin TS
   renderer). For the CLI the numeric outputs MUST be Rust regardless; the fork only governs the WEB.

### Sequencing (given the single-binary goal, after Phase-1's whole-surface completion)
(1) I/O + arg-layer + manifest — nothing runs without them. (2) The full run-path TERMS+moves (Mode-2 +
all plugins) — the big Phase-1 remainder. (3) The RUNNER bit-identical (retention + timing + adaptive
weights), folding in checkpoint/resume + epoch. (4) ESS estimators + `--auto`/ASDSF + replica (serial
first). (5) Warm-start orchestration (+ the shared BioNJ guide). (6) Consensus: MCC first, then MEA +
reliabilities. (7) Chain-driving subcommands (calibrate-weights, marginal-likelihood, posterior-predictive
+ the forward simulator); model-finder independently/early. (8) Plugin trace-reports (long tail, after
retention). (9) Peripheral glue last: score-msa, BEAST import, the dashboard HTML template.

## 18. Run-path port: architecture + robust sequence (2026-09-26, workflow + adversarial verify)

The unported run-path surface (~25 KLOC: the substitution plugins, Mode-2 dated time-tree + 11 tree
priors + phylodynamics, phylogeography, the extra moves) is what "complete the CLI in Rust" (§17) needs.
Sequenced for ROBUSTNESS (Ian: correctness + a robust order are the only priorities), via a comprehension
workflow + an adversarial verify.

### ★ IMMEDIATE Phase-1 prerequisite — 5 confirmed asymptotic regressions to fix FIRST (2026-09-26 audit)
A complexity-class audit (code-structure, not wall-clock — the protein-6/8 bench HID these: they're
dominated at small N/L and bite at scale) + adversarial verify found **5 genuine O(N)/O(L)→quadratic
regressions**, all the same root cause (a Vec linear-scan / nested loop / dropped cache where TS uses a
Map/array-index / cached adjacency / content-keyed cache), all on the CORE likelihood + hot-move path that
every future plugin inherits. All are BIT-NEUTRAL (identical results, different data structure) ⇒ Phase-1
fixes per the governing "asymptotic regression = Phase-1 fix" principle; gated by the parity suite staying
byte-identical. Fix BEFORE the port sequence below.
1. **`felsenstein_probspace.rs:prune_column_probspace_into` membership** (line ~165 `column_nodes.contains(&node)`
   linear scan, per postorder node + per child) → **O(N²)/column**; TS uses `msaColumn.has` (Map O(1)). ROOT
   CAUSE — cascades into `column_log_prob_probspace`, `column_log_profile_probspace_into`, the `updown` inside
   pass, `felsenstein_msa_log_likelihood_probspace`, the wasm batch drivers, and `log_sub_history_mix` — the
   whole substitution-likelihood path. (The LOG-space `felsenstein.rs` sibling already uses a HashSet — the
   probspace port dropped it "to stay allocation-free".) FIX: a reusable per-node bool-marker buffer in the
   scratch (keeps allocation-freeness) or an FxHashSet. Dominates when N>A² (DNA >~9 taxa).
2. **`engine.rs:CarriedClvScorer::score_edge`** — lost cross-candidate amortization → **O(N²·C·A²)**; TS
   caches the up-down sweep per column-content across all N candidates (O(N·C·A²)). The DEFAULT CLI
   likelihood-attach path. FIX: add the content-keyed result caches (upDown/colProb/xMsg/clvX) to the scorer
   struct. (This subsumes the old "PERF-DEFERRED carried-CLV memo" — it is an ASYMPTOTIC regression, so
   Phase-1, not Phase-2.)
3. **`engine.rs:delete_branch`** — O(N²) tree partition (BFS re-scans ALL edges per popped node); TS
   `Descendants` reads cached adjacency (O(N)). Pervasive primitive (every align/topology move, merge_branches
   ×2, prune_graft, align_subtree, scorer). FIX: build adjacency once, BFS O(N).
4. **`engine.rs:compose_pairwise`** — O(L²) nested scan; TS `compose` uses an `xToY` array index (O(L)).
   Align/topology hot path (merge_branches, prune_graft). FIX: a y-index map / two-pointer.
5. **`engine.rs:log_sampled_paths_prob`** (line ~1523) — `paths.iter().find` linear scan inside the
   per-branch loop → O(|subtree|²); TS `statePaths.get` Map O(1). Lower severity (masked when L>√N) but a real
   class change on the alignSubtree reverse density. FIX: a HashMap path lookup.
Excluded as NON-regressions (shared both-tier inefficiencies, or constant-factor ⇒ Phase-2): the both-tier
O(N³) `enumerate_attachment_candidates`/`reachableFromExcludingEdge`, the both-tier O(N²) `computeLogIndel`/
`degree`, and `reattach_mtm_move` recomputing `log_lh_history` per trial (constant in K — TS memoizes; Phase-2).

### Architecture — STAGED three abstractions, each at its first consumer (NOT big-bang, NOT pure-bespoke)
The Rust engine today has NO general term/operator trait — every param term is a bespoke `run_move` arm +
a field on `EngineState`; `engine_likelihood` hardwires the substitution factor. Resolution:
1. **Likelihood-FACTOR seam** (`engine_likelihood` dispatches a `SubstitutionFactor` — and, for MixFrag/
   electric-monk, an INDEL-factor — instead of the hardwired `log_sub_history_mix`). The ~12 substitution
   plugins REPLACE logSub, so a param-op trait doesn't cover them. Build ONCE with the first consumer
   (GY94), reuse ~12×.
2. **Term-op + prior-sum abstraction** (a `TermOp` trait returning proposed STATE — mirroring TS
   `Operator.propose → {proposed, logHR}`, NOT a narrow model-delta, so the Mode-2 structural-move accept
   arm reuses it — collected into a registration-ordered `Vec`, replacing the manual `term_axes` cascade +
   the 4 duplicated param arms; and a `Vec<PriorTerm>` summed in registration order). This makes the two
   bit-identity-critical invariants — selectMove-order (incl. tail-rounding into the last op) + prior-sum
   float-association — STRUCTURAL. **But it is HYGIENE (Phase-2 theme), not coverage:** the parity gate,
   not the trait, guarantees bit-identity. So DEMOTED from "first" to a **fast-follow**, extracted once
   2–3 param-style terms (GY94 κ + a MutSel/RASER scalar) make the duplication + the required trait shape
   concrete. Do NOT build speculatively at zero consumers.
3. **`onHistoryProposed` hook** (threaded through the already-ported align/topology kernels;
   realignDecoupledFactors + reconcile-density folded into move H-R). Only ~5 consumers (CAT-moving,
   branch-site-ω-moving, ancestral-target, indel-ordering). Build with the FIRST moving-align consumer.
   (Fixed-align CAT-Poisson does NOT need it — only CAT-MOVING does.)
Refuse the big-bang full-`LogTargetTerm` port: attachmentPolicy / collectionOperators / logProbDecomposed
each have too few consumers to justify speculative generality. The per-arm runMCMC parity gate
(`engine-logsub-parity.test.ts` pattern) stays the validation spine; each NEW plugin needs a fresh
Rust==TS parity gate (the existing `_stat_db_*` are TS-correctness gates, not Rust-parity).

### ★ FIRST CHUNK — GY94-M0 (Goldman-Yang codon) + the SubstitutionFactor seam + codon tables — SHIPPED (2026-09-28, commit 40963eb0)
`rust/src/models/codon.rs` (61 codons KGH07 + genetic code + single-nt connectivity + `build_gy94_rate_matrix`,
reversible/unit-rate, 3 cargo tests) + `engine.rs` `Gy94Model` (q derived from ω/κ rebuilt on accept, pi
fixed) + ω/κ multiplicative log-slides as TERM ops (σ round-tripped via detm ⇒ matches TS
`ScalarLogSlideOperator`). Gates (`engine-logsub-parity`): gy94-matrix / gy94-basic (N=120>iter-99) /
gy94-fastpath (reattach-L+alignBranch+ω) — **all 0.00e+0**, final ω/BL/MSA bit-identical. ω/κ σ-adapt is a
no-op at burnIn=0 (guarded, matches engine); burnIn>0 deferred. **Two real bugs found + fixed en route:**
(1) `carried-clv.ts logExpMatrixBlocks` bare `log(v)`→NaN for tiny-negative reversible-eigensolve exp
off-diagonals (61-codon Q at t~1e-4) ⇒ spurious NoTracebackPath in the reattach edge-peel; now
`log(max(v,0))` (bit-identical to old for positive v ⇒ +Γ unchanged; NOT rerouted through `logExpBlocks` —
its in-Rust `ln` flips +Γ decisions). (2) the align/reattach PROPOSAL emission must be scored at
`params.sub` — BASE for a factor-override (GY94 ω not folded), CURRENT for a folded model (GTR/+Γ via
`tkf92ParamsFromState`); engine now uses `prop_q = gy94.is_some()?scorer_q(base):q(current)` for the
proposal while the TARGET uses current `q`. The ω-gap cancels in `log_h2−log_h1` to a ~1e-14 last-ULP.
**Phase-2 (Ian-approved, deferred):** unify on sampled-params proposals via an optional `override.proposalSub`
hook (see `doc/findings/align-proposal-emission-matrix-override-vs-folded-2026-09-28.md`).

Original plan (kept for the sequence): `ts/substmodels/goldman-yang.ts` (+ `codon.ts`): port the codon alphabet (61 sense codons KGH07 order +
standard genetic code + single-nt-neighbour/synonymy tables), `buildGY94RateMatrix`
(`Q_ij = π_j·(ts?κ:1)·(syn?1:ω)`, unit-rate-normalised), the `SubstitutionFactor` seam behind
`engine_likelihood`, and the ω/κ multiplicative log-slides (shape-identical to the existing indel-κ arm ⇒
one more bespoke arm, no term-op refactor needed). Gate: a NEW `engine-logsub-parity` codon case,
bit-identical vs `runMCMC {omegaSlide,kappaSlide}+treeScale+branchSlide`. Why first: advances real Phase-1
coverage AND builds the unavoidable ~12×-reused factor abstraction, with ~zero plumbing risk.

### Robust sequence (dependency-first; each chunk bit-identical-gated + asymptotic-checked)
1. **GY94-M0 + factor seam + codon tables** (above). 2. Partitions linked-rate (Dirichlet-RW simplex slide
+ per-category branch-length-scaled Felsenstein). 3. Codon-site-ω / FUBAR — the **mixture-over-grid
template** (per-column latent Vec over BuildMSA cols, per-(col,cell) LL cache, finite-mixture Gibbs
reassign + conjugate Dirichlet weights). 4. MutSel global (Halpern-Bruno fixation Q + additive-coordinate
RW slide). 5. RASER global-ν (compound rate×residue dense tensor + leaf-broadcast `observedSym=sym%A`;
also co-samples align/topology). 6. Branch-omega (per-BRANCH dispatch seam + branch→clade map; needs NEW
`mrca`/`subtree_branches` in tree.rs). 7. **The four compositions** (assembly of ported halves):
RASER-per-site = compound∩grid; MutSel-sites = MutSel∩grid (cache-invalidates on profile moves);
branch-site-ω fixed-align (per-branch∩4-class-grid, the 2b→Q(1) routing landmine); partitions
unlinked-GTR. 8. **Ancestral column sampling** (`drawAncestralSeqs`/`sampleAncestralColumn` +
`logAncestralSequencesProb` residue-marginal density) — its own step (gates ancestral-target + the
trait-ctmc readout). 9. `onHistoryProposed` hook, proved on **indel-ordering** (Mode-1, all its kernels
already bit-identical). 10. CAT-Poisson (fixed-align; CRP/Ewens + Neal Alg-8 growable-class reassign + α
slice) + CAT-GTR shared-ρ; defer data-informed/moving/topology by name. 11. Extra Mode-1 move arms:
slideNode/slideNodeAlign → BMTR (N=1 bit-REDUCES to reattachMtm{K:1,likelihood} → batched → deferred-
pendant) → sliceBranch (variable-rng slice + peel-vs-full ~1e-13 care). 12. ancestral-target /
summed-out-MSA (owned-auxiliary; reuses the hook + ancestral sampling). 13. Orthogonal remainders:
trait-ctmc (Lemey, Mode-agnostic, discrete-trait Felsenstein + BSSVS), MixFrag (indel-factor seam:
3F+2 pair-HMM + per-gap 2D forward), electric-monk (indel-factor→0 + zero realign-move weights), Rate4Site
(readout — only if the native CLI needs it). 14. **Mode-2 CORE** (the crux): `EngineState` time-state
(nodeTimes/clockRates/root as an EXPLICIT oldest-node, NOT canonical-max) + `deriveBranchLengths` +
calibration-mandate + a Mode-2 runMCMC parity harness; every ported move must tolerate the derived-bl
path. 15. Coalescent interval backbone + constant Kingman (contemporaneous + serial) + strict/UCLN clocks
+ the 6 time/rate moves (nodeHeightSlide/timesScaling/rootHeightSlide/upDown [κ↓=1 strict vs 2N−2 UCLN
Jacobian]/clockRateSlide/clockRateSwap). 16. Closed-form diversification: yule → crBD → base FBD (the
(d,ε,s) reparam + closed forms as shared machinery). 17. Shared RK4 solver (validated on bdsir) → phydyn →
epiinf → BDSKY (continuity-matched E-recursion) → growth-coalescent (present-anchored landmine). 18. Node
calibration + monophyly (candidateFilter attach-policy seam; reuses `mrca`/`subtree_branches`;
Heled-Drummond coalescent-marginal DP). 19. Phylogeo heavies: mascot (non-reversible K×K matexp WIRED into
the term path — engine.rs:282 currently routes non-reversible Q to TS fallback; K=1→Kingman load-bearing)
→ bdmm (FORWARD-migration-WITHOUT-transpose + `+Σm_ij·g_j` sign landmines) → seir-phydyn (mascot∘phydyn).
20. **LAST** (very-hard, highest coupling): dated topology moves (timeValidSlide/-MTM/dated-reattachMTM
thread age/rate/root re-keying through the whole reattachMTM machinery) + FBD sampled-ancestor RJMCMC
toggle (degree-2 observed-internal-node likelihood the engine has never handled) + BMTR-dated.
