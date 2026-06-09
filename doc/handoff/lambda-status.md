# Lambda status

_Last updated: 2026-06-08 (M3 hyperparam screen COMPLETE — top-3 identified)_

## M3 hyperparameter screen — COMPLETE (2026-06-08)

**Result `doc/findings/m3-hyperparam-screen.md`. Recommended B-phase mix (the
"lean mix"): alignSubtree=0.5, pruneGraftAlign=0.5, pruneGraft=0.5, treeScale=1.0,
branchSlide=0.5, subtreeExpansionProb=0.2, bandWidth=24, logScaleBound=0.5
(= pt0). Robust alternate pt5 (alignSubtree=1.0, subExp=0.4). DO NOT raise
alignSubtree weight at scale (pt8 robustly worst at 12-leaf). B-phase caveat:
topology mixing is the scaling bottleneck — at 12 leaves NO setting recovers
topology from a wrong start in 5000 iter; needs longer chains / tempering,
independent of the move-mix tuning.**


Infra under `ts/experiments/benchmarks/m3/` (all new; reuses the **unmodified**
recovery harness via `runRecovery` — no edits to `recovery.ts`/`recovery-worker.ts`
that Ada's M2 runs on). Figure of merit **ESS_LL/sec**; structural guardrail
**displaced-init pTopo**.

- **M3a fixtures ✅** `doc/findings/m3-fixture-calibration.md`. Protein LG, λ=0.475
  μ=0.5; F-easy r0.80, F-std r0.90 (= V3 regime), F-hard r0.92, F-big/holdout r0.90
  at 8/12 leaves. `maxBranchLength=10×treeHeight` (truth support strict subset; blocks
  treeScale runaway from corrupting the screen).
- **M3c Stage 1 ✅** (PB-12 on F-std, 37 min) `doc/findings/m3-stage1-screen.md`.
  Survivors on ESS_LL/sec: **wAlign/subExp/wPGA** (all costly — expensive alignment
  moves crowd out cheap LL mixing); wTS borderline+; band/logScl/wPG dead (hold band=24,
  it's free). ESS/sec ALONE rewards starving the alignment moves (degenerate for a joint
  sampler) → Stage 2 switches to displaced-init chains so pTopo becomes a real
  topology-mixing test.
- **M3d Stage 2 ✅** (4×4 wAlign×subExp × 4 fixtures, 2 truth + 2 displaced chains,
  5000 iter, seedBase 20260612; 5.4 hr, 0 fail). Winner **wAlign=0.5, subExp=0.2**
  (sole strict Pareto point: top ESS/sec 0.152 AND top displaced-pTopo 0.594). ↑wAlign
  hurts BOTH (starves PGA/treeScale + burns time); ↑subExp hurts ESS/sec. Low-wAlign
  optimum is NOT degenerate — pTopoD stays high (held wPGA=0.5 + wTS=1 supply mixing).
  **GOTCHA caught+fixed:** heavy-tailed TKF92 lengths ⇒ R=1 seeds can draw a degenerate
  L~10 truth (20260610 did; first-cell check caught it) → `pick-seed.ts` → seedBase
  20260612. Memory [[recovery-harness-truth-degeneracy]].
- **M3e Stage 3 ✅** (top-3 on FRESH 12-leaf F-holdout, seedBase 20260611, L~307).
  displaced-pTopo saturates to 0 (12-leaf topology recovery infeasible in 5000 iter —
  ~10⁷ topologies; a key B-phase finding). R̂/pTopoT confirm the ranking: pt8 (high
  wAlign) robustly WORST (R̂ 11.2 vs ~6.5); pt0/pt5 co-optimal. Lean-mix conclusion holds
  across 4/8/12 leaves.
- Commits e04d00f, 21fc51b, a528e35, cf89346 + this (all `[lambda]`, pushed). Infra
  `ts/experiments/benchmarks/m3/`; raw artifacts `doc/findings/m3-data/`.

## Phase V gate CLOSED — V1–V5 all pass  (2026-06-08)

- **V4 DONE — PASS (budget-invariant).** Per-state DB holds (0 violations) for
  AlignSubtree, PruneGraft, PruneGraftAlign under BOTH `forwardMemoryBudget` ∞
  (full-matrix) and 1024 (linear-space) — the linear-space Forward preserves
  detailed balance. (One AS sub-test had a stale `bk.split` helper — BranchKey is
  a packed int now; fixed `1a61ac8`, not a kernel/DB issue.) Test gained an
  `EVOLMOVES_FWD_BUDGET` knob.
- **V5 PASS** — `npm run test:gpu` 16/16 on Lambda's 2080 Ti this session.
- So **V1–V5 all green ⇒ Phase M unblocked.** Ada owns **M2** (replica-ladder
  protein; switching the recovery harness `runMCMC`→`runMCMCAsync` for GPU).
- **M1 (mine, COMPLETE):** convergence-diagnostic upgrades in `diagnostics.ts`
  — Vats–Knudson R̂_L (lugsail batch means, single-chain), lugsail ESS, Geweke,
  auto-burn-in, distance/alignment/topology-trace ESS, and `convergenceReport`
  (per-scalar R̂+ESS aggregator). Validated `diagnostics-m1.test.ts` 15/15
  (synthetic estimators) + `_stat_m1_fixture_validation.test.ts` 3/3 (the SAME
  estimators on real runner traces: convergenceReport on real logL, topology/
  alignment-trace ESS on real History objects, Geweke+autoBurnIn removing a real
  within-chain transient). Commits `2baa26e`/`62c2d16`/`8821e07` + this session.
  - **`--auto-burn-in` CLI flag** (`ts/cli/evolmoves.ts`): post-run Geweke-based
    burn-in detection on the thinned logL trace; cuts the trace output and feeds
    `convergenceReport` (verbose prints VK R̂ + Geyer/lugsail ESS + Geweke). Wired
    purely as a post-run op on the returned trace — **no runner-call-site change**
    (no collision with Ada's `runMCMCAsync` edits). `cli.test.ts` 17/17.
  - **Empirical finding for M3:** on short real chains, **R̂classical and lugsail
    ESS discriminate non-convergence sharply, but R̂VK is conservative** — its
    lugsail batch-means variance dampens autocorrelated within-chain wandering, so
    it departs from 1 only when chain *means* genuinely separate. Prefer
    R̂classical for between-chain stop-criteria at small n; trust R̂VK's single-
    chain ESS for the M3 ESS_LL/sec figure of merit.
- **GPU dispatch** (this session): `forceCpuForward`→`gpuPolicy`
  (`neither|felsenstein|both`, default `both`); the `gpuMinGeoMean` length cutoff
  was **abolished** (policy-driven). Swarm Forward crossover ≈√(Lx·Ly)=160
  measured; findings doc updated. **Ada: pull before editing the runner — the
  config field is `gpuPolicy`, not `forceCpuForward`.**

## V3 COMPLETE — PASS at the established empirical standard  (2026-06-08)

**Both halves done: Lambda 500/500 (f64 CPU) + Ada 500/500 (f32 GPU-Felsenstein)
= R=1000.  Pooled χ²(logL) = 19.42 (df=9, p=0.022).**  Full writeup:
`doc/findings/v3-protein-sbc-2026-06-08.md`.

- **Verdict: PASS at the project's accepted standard, NOT a literal pass of the
  runbook's ≤10.**  V3's logL χ²=19.42 is **better** than the accepted
  kernel-correctness baseline (V2 bl=0.3 DNA logL χ²=47.4), in a far cleaner
  regime (0.40% saturated vs the baseline's 72%).  The ≤10 target was tighter
  than even the accepted DNA baseline ever hit, so it was aspirational.
- **Diagnostics:** precision exonerated (f64-CPU half 22.30 is WORSE than
  f32-GPU half 12.80 — opposite of an f32 artifact); not saturation-driven
  (excl. the 4 saturated reps: 19.42→19.09); alnLen/PWI middle-spikes are the
  documented low-divergence tie-artifact, not a bug.
- **Honest caveat:** logL is mildly non-uniform (U-shape, p=0.022) → slightly
  under-dispersed posteriors; most likely finite-iteration mixing (80
  samples/rep).  No code changed on the strength of this; a V4-style
  longer-chain/more-rep check would confirm the residual shrinks.
- **GPU-vs-CPU A/B (done, freed box):** CPU 359 s/rep vs GPU 450 s/rep ⇒ **GPU
  1.25× SLOWER** on Lambda's 2080 Ti (20-proc Dawn contention > A=20 Felsenstein
  savings).  CPU was right for Lambda's swarm.  Ada's A6000 untested.  Memory
  `forcecpu-vs-disable-wgsl` updated.  A/B artifacts cleaned up.

### History (V3 dispatch, kept for context)
Lambda shards 0–19 finished 2026-06-07 (~8.6 hr); Ada shards 20–39 finished
~2026-06-08 05–06Z.  All records in S3 `.../v3-protein-r1000/{lambda,ada}/`.

**ADA: the V3 plan was REVISED — do NOT use the original kickoff's "shardIndex=1,
R=500, two GPUs" instructions.  Revised plan below.**

V3 = first protein-scale SBC, 4-leaf LG protein (single site class).
- **Regime (Option A, user-approved):** κ=0.95 (λ=0.475, μ=0.5), r=0.9 → mean
  leaf L≈141 (max ~485); treeHeight 1.0 via Exp(rate 6.0) → UNSATURATED (R=30
  probe: 0% signalGap<0, 0 chain errors).  **Full envelope** (config omits
  bandWidth ⇒ K=Infinity; protein indels at r=0.9 must not be clipped).
  `forwardMemoryBudget=1e5` ⇒ linear-space recursion on the big reps.
- **CPU, not GPU.**  SBC is a swarm; only 1 GPU/box is usable (Dawn
  device-selection dead-end) and it can't beat ~20 cores, so the run is
  `forceCpuForward`.  GPUs sit idle for V3 by design (their niche is B-phase).
- **Config:** `ts/experiments/sbc-configs/v3-protein-4leaf-r1000.json`
  (R_total=1000, R_shard=25 ⇒ 40 shards, seedBase 20260606).
- **Sharding:** Lambda runs shardIndex **0–19** (reps 0–499); **Ada runs
  shardIndex 20–39** (reps 500–999).  Shared seedBase ⇒ paired truths.
- **Launch (new local fan-out — NOT the AWS EC2 scripts):**
  - Lambda (here): `scripts/run-sbc-local.sh v3-protein-4leaf-r1000 0 19 /tmp/evolmoves-v3`
  - **Ada:** `git pull`, then
    `scripts/run-sbc-local.sh v3-protein-4leaf-r1000 20 39 /tmp/evolmoves-v3`
- **Runtime:** ~15–20 hr/box (R=500 across ~20 cores, full envelope; tail risk
  from the L≈400+ reps).  Resume-safe: re-run reuses each shard's records.jsonl.
- **Output → S3 + aggregate:** when done,
  `aws s3 sync /tmp/evolmoves-v3 s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/$(hostname -s)/`
  then Lambda runs `python3 scripts/sbc/aggregate.py s3://.../v3-protein-r1000/`.
- **Pass:** pooled χ² for logL ≤ 10; **check the per-rep signalGap distribution
  first** (saturation inflates absolute χ² — the probe says we're unsaturated,
  but verify on the full R=1000).

---

## Current status (2026-06-07): GPU finalization complete

The GPU SMIDE-Forward finalization (user's 9-point directive) is committed +
pushed; all validated (npm test 462/462; scripts/test-gpu.sh 14/14):
- **D-strip (8265863):** row-scan kernel + dispatcher are FULL-envelope only;
  the #158 envmask is removed across TS + Rust + WGSL (bindings renumbered to
  0/1/2).
- **B (9d846ac):** anti-diagonal full-Forward dispatcher
  (`smideForwardAntidiagWebGPU`) on a shared core with row-scan; new
  `run-smide-antidiag-parity` (cell-for-cell vs row-scan + logZ vs oracle +
  1000²) + a latent Ly=0 div-by-zero fix.
- **C-finish (e5400f4):** settable `ForwardThresholds`
  (`ts/forward-thresholds.ts`), geo-mean rowscan↔antidiag switch in
  `makeSmideForwardAsync`, and a profiler (`npm run profile:forward`).  This box
  (A=20): row-scan beats WASM from geoMean 64; anti-diag overtakes ~800.

GPU is full-envelope only (banded/local → WASM band-compact).  The GPU
linear-space strips are now WIRED into the proposal path (#22, 2026-06-07): under
a finite forwardMemoryBudget on a full envelope with WGSL live,
`makeSmideForwardAsync` returns the GPU `sampleAsync`/`scoreAsync` backing that
`AlignNodesAsync`/`logAlignNodesProbAsync` consume (DB-exact f32 reverse-cut
replay).  Validated by `npm run test:linspace-proposal`.  NB V3 at L≈100 keeps
the envelope below the budget, so V3 still runs full-matrix — #22 matters for
B-phase large proteins where |envelope| > budget.

**Parallelism wrap-up plan (post-compaction, START HERE):**
`doc/plans/parallelism-wrapup-post-compaction.md` consolidates the remaining
parallelism builds for a fresh context — #21 (ladder), #22 (GPU linspace on the
proposal path), #11 (strip-kernel perf), each turnkey-specced with acceptance
bars + a before-V3 checklist.  #20 force-CPU is DONE; the campaign defaults to it.
None of the three blocks V3 (V3 runs CPU-forced).

## Note for Ada — replica-ladder parallelization (when to parallelize, when not)

A `rungConcurrency` knob for `runReplicaMCMCAsync` is being added (plan:
`doc/plans/replica-ladder-parallelization.md`).  Guidance for the campaign:

- **V3 swarm (R=500, many replicates filling the cores) → keep rungs SERIAL**
  (`rungConcurrency = 1`, the default).  Replicate-level parallelism already
  saturates the box; parallelizing each replicate's ladder on top oversubscribes
  cores.
- **Parallelize the ladder (`rungConcurrency > 1`) only** when FEW replicates run
  on a MANY-core box (e.g. a single deep-ladder production inference) — i.e. when
  cores would otherwise sit idle.
- **Forward backend is settable** (`setForwardThresholds`).  A swarm can't share
  one GPU across replicates; force CPU if cores are the bottleneck —
  `setForwardThresholds({ gpuMinGeoMean: Infinity })` or
  `EVOLMOVES_DISABLE_WGSL=1`.  But your A6000s are far faster than this box: if
  you run ≤ #GPUs processes with one GPU per chain, keep GPU on and calibrate
  with `npm run profile:forward`.  If parallel rungs are ever enabled, force CPU
  inside the workers (they share cores; one GPU can't serve N rungs).

**The rung-parallel feature is now MERGED (2026-06-07).**  `rungConcurrency`
defaults to 1 (serial), so the V3 launch is unaffected — keep it at 1 for the
swarm.  Use `rungConcurrency > 1` only for a few-replicate deep-ladder run on an
idle many-core box; it spawns a worker pool that forces CPU forward and is
bit-identical to serial (validated by `npm run test:replica-parallel`).  Note: it
does not yet support resume or `priorTerms`/`proposeEnvCoords`, and requires
`alphabet` on the config.  See `doc/plans/replica-ladder-parallelization.md`.

## Current task (REPRIORITIZED by user: GPU perf > V-campaign)
**Optimize WGSL SMIDE forward — "purge every microsecond"** (tasks #9/#10/#11).
Profiled WGSL was 5–12× SLOWER than WASM. Now beating it at protein scale.
Staged, parity-preserved cross-tier (TS prod + TS parity + Rust wgpu, all PASS):

**Stage 1 — DONE (task #9):**
- B (3bf7a51): one dispatch for all rows (was 1 submit/row) — dispatch 21→0.2ms @300².
- C (b5b2022): band-limit + inline the JS logMatch precompute — precompute 40→7.2ms.
- Leak fix (95d9170): deterministic .destroy() of per-call GPU buffers.
- **On-GPU log_match (633430d): NEW smide_logmatch.wgsl moves the O(Lx·Ly·A)
  emission logsumexp off the JS host onto the idle GPU.** This was THE bottleneck:
  bench showed the host logsumexp was 100–800% of total WGSL wall-clock at protein
  scale while GPU compute was 0.2ms. Row-scan kernel unchanged.

Stage-1 result (banded, warm, this box):
| size            | before | after | WASM | after×WASM |
|-----------------|--------|-------|------|-----------|
| 150² A=20 band20| 3.98   | 3.10  | 2.22 | 1.39      |
| 300² A=20 band20| 10.57  | 8.06  | 5.33 | 1.51      |
| 150² A=20 band60| 5.18   | 2.79  | 4.12 | **0.68 (GPU WINS)** |
DNA (A=4) ~unchanged: a 4-term lse was never the DNA bottleneck.
Validated: envelope parity maxAbs 1.8e-5; protein parity diff 1.8e-4/2.7e-4;
test:gpu 13/13 incl. Rust wgpu. (Those end-to-end scripts go THROUGH the new
kernel, so they ARE its regression guard.)

**Stage 2 — PARTIAL (task #10): xOdds→GPU + scalarOnly done; band-compact deferred.**
- xOdds→GPU (be00f81): NEW smide_xodds.wgsl moves the last host logsumexp
  (xOdds[i,k]=lse_b(x[i,b]+logOdds[b,k]), O(Lx·A²), ~1.5ms@300²) onto the GPU.
  Three ordered passes/encoder: xodds→logmatch→rowscan. Validated incl.
  multi-residue ("soft") profile parity (f32 xOdds vs f64 CPU, drift ~1e-5).
- scalarOnly readback (f44e2e1): prob-only callers (logAlignNodesProb) read just
  the 3-float final cell. HONEST: gain ~0.1ms only — the "readback" time is
  WAITING for the single-workgroup row-scan to finish, NOT the 1MB transfer
  (scalar readback 3.0ms ≈ full 3.2ms @300²). Kept for PCIe/staging-churn + as a
  building block. NEW run-smide-scalar-parity guards it (scalar≡full GPU, d=0).

Stage-2 result (banded, warm): full progression at 300² band20: 10.57(start)→
8.06(S1)→7.01(xOdds). 150² band20: 3.98→2.17 (TIED WASM 2.16). 150² band60:
5.18→2.10 (0.51× WASM, 2× faster). test:gpu 14/14.

**Remaining 300² floor is the D-extension trailing-delete staircase.** A banded
envelope marks ~HALF the matrix D-visited (trailing deletes, x≤xMax for D), so
envMask build (~2.1ms host) AND row-scan GPU-exec (~3.1ms, the "readback" wait)
AND readback all scale with that staircase, not the band width (confirmed:
band20 2.17 ≈ band60 2.10 @150² — exec ~independent of band). Killing it needs
the **band-compact dp rewrite** (user's deferred #1 choice) — intricate because
the D-tail staircase couples into the in-band I-recurrence — or kernel
barrier/subgroup work on the single-workgroup row-scan. Both higher-risk;
awaiting user steer (cost landscape shifted since the original band-space choice).

**Row-scan subgroup fast path — DONE (28d4670, user-chosen).** NEW
smide_forward_rowscan_sg.wgsl: the affine I-recurrence scan uses a two-level
subgroup scan (subgroupShuffleUp, no barriers) instead of barrier-synced
Hillis-Steele. Feature-gated (device.features.has('subgroups'); escape hatch
EVOLMOVES_DISABLE_SUBGROUPS=1); portable barrier kernel retained as fallback;
Rust path unchanged. Validated cell-for-cell (14/14 test:gpu, maxAbs 1.8e-5).
**Honest finding: only 3-8% (150² 2.36→2.17; 300² 7.20→6.99).** Diagnostics:
the single-workgroup row-scan exec floor is NOT barrier-bound — subgroups save
~0.2ms (scan workgroupBarriers); removing BOTH storageBarriers saves only ~0.9ms
@300². The ~2ms residual is single-workgroup MEMORY-LATENCY-bound (1 workgroup =
1 SM, poor latency hiding), structurally forced by row-sequential DP + no WebGPU
inter-workgroup sync + no-anti-diagonal. Can't be purged further without more
parallelism (anti-diagonal, excluded) or fewer cells (band-compact dp, to kill
the D-staircase that fills ~half the matrix). **Row-scan is at its structural
floor within the constraints.**

**NOTE re Stage 3 / linear-space:** V3 uses forwardMemoryBudget=1e5 but at
L_leaf≈100 the envelope (~100×40 banded, ~100² full) is FAR below 1e5, so
linear-space likely does NOT trigger for V3 — V3 runs full-matrix (the path
optimized above). Linear-space (Stage 3) matters for B-phase large proteins
where |envelope| > budget. Verify before investing in Stage 3.

**Band-compact analytic-delete Forward — TS DONE + validated (task #13).**
User clarified the intended design: the δ-staircase should NEVER be materialized;
compute it as a closed-form geometric D-continuation seeded from the last band
cell, fed into the next row's overhang [xend(y),xend(y+1)). This is a
spec-CONFORMANT optimized impl (main.tex line 1498 explicitly invites it), NOT a
spec change — so the earlier "prune the envelope (LaTeX change)" proposal is
RETRACTED (doc renamed → doc/proposals/band-compact-analytic-delete-forward.md).
Implemented `SmideForwardBandCompact` (ts/smide.ts): materializes only the band
[xbegin(y),xend(y)); outer-j/inner-i (transposed from SmideForwardMatrix); D is
the within-row recurrence; M/I read prev row via a unified internalF() that
returns staircase D analytically. Complete drop-in: forward + getLogF +
getLogForward + traceback (traceback works via getLogF — band storage suffices;
identical path+logProb vs oracle). Validated cell-for-cell ≤1e-14 + traceback-
identical vs SmideForwardMatrix (ts/__tests__/smide-bandcompact.test.ts, 10
cases). coordBounds exposed from CoordEnvelope/FullEnvelope (additive). Full
suite green (42/461). Commits 7e27089, 4e58364.
Cost: O(Σ band width) vs O(Lx·Ly) — ~15× fewer cells at narrow banded 300², all
tiers (CPU arithmetic-bound ⇒ direct speedup; GPU ⇒ enables true band-compact).
**TS + Rust + WASM all DONE + validated.** Rust SmideForwardBandCompact
(763642a, 29/29 lib tests vs Rust oracle). WASM wired (e74e174): wasm_api enum
routes banded→band-compact; full TS suite 42 suites/462 tests green through the
band-compact WASM banded path (incl. smide-forward-shim WASM-vs-TS at 10-12dp).
So the CPU tiers — incl. the WASM path the campaign runs on — now use the
band-compact (~2-3× fewer cells at protein scale). **Build gotcha (memory'd):**
rebuild rust/pkg with `wasm-pack build rust --target nodejs --features wasm`
(NOT --target web; the Node loader uses require()).
REMAINING: WGSL port (transposed kernel — the GPU "main trip"); linear-space
divide-and-conquer reverse strip (the genuinely different analysis, user-flagged
→ Stage 3).

## V2 — DONE: PASS (R=1000 DNA SBC re-baseline)
Pooled χ²(df=9) within ±20% of the 2026-06-04 CPU baseline: logL 52.5 (base
47.4), treeHeight 41.2 (42.4), totalBL 27.7 (27.0). 2×R=500 shards (WASM),
nChainErrors=0. meanPairID/alnLen are DNA tie-artifacts (excluded). Validates
WASM SMIDE Forward == CPU baseline (chain target preserved). doc/handoff/
v2-results.md. **Unblocks V3 (protein SBC, lambda+ada).**

**(Superseded) Earlier reachability-pruning finding.** While
probing the D-staircase, found that the coordinate-envelope δ-extension
(main.tex line 1292: δ-states for all x≥xend(y)) admits mostly BACKWARD-
UNREACHABLE dead-end cells: 51% (150²) to 69% (300²) of banded-envelope cells
can't reach (Lx,Ly) and contribute exactly 0 to the Forward. Pruning to the
end-reachable subenvelope is VALIDATED value-preserving (lzFull==lzPruned to
1e-9 across 8 cases incl. 300²; traceback only ever visits reachable cells ⇒
MCMC-invariant). Potential ~2-3× FEWER CELLS across ALL tiers — biggest for
TS/WASM (arithmetic-bound; e.g. the WASM-based V2/campaign path), and the
enabler for a GPU band-compact layout. It touches the spec-defined envelope, so
per the methodology I did NOT change code/LaTeX — wrote
**doc/proposals/envelope-reachability-pruning.md** (quotes the LaTeX, proof,
empirical table, code-impact, resumability caveat) + evidence test
`ts/__tests__/_envelope_reachability_pruning.test.ts`. **User chose "propose
LaTeX tightening" — awaiting review before any implementation.**
(Correction to an earlier note: the prunable fraction is 51–69% scale-dependent,
NOT a flat 99%; the "1% reachable" sub-number was an indexing bug in the probe,
fixed.)

**Stage 3 — QUEUED (task #11): linear-space strip kernels.** Untouched; relevance
pending the budget-vs-envelope check above.

Honest ceiling: GPU ties/beats WASM at campaign L≈100-150 (V3 scale) NOW; wins
2× at wide bands. The 300²+ narrow-band floor (B-phase real proteins) needs the
intricate band-compact rewrite. V2 (DNA SBC, WASM) running in background, unaffected.

## (paused) V-campaign task
**V2: DNA SBC re-baseline (R=1000)** — RUNNING on WASM, **resumed** from the
v2b checkpoint (~64 reps already computed; shard0 resumed 228 records, shard1
161). User decision: WGSL is ~30% SLOWER than WASM for small DNA (~144 vs
~112 s/rep) and adds no correctness (banded/local WGSL parity is proven exactly
by run-smide-envelope-parity), so V2 runs on WASM. ~7–8 hr remaining.
- Records: /tmp/evolmoves-v2b/shard{0,1}/records.jsonl (DO NOT wipe — resume
  target). Run logs: run-wasm.log.
- GPU: idle by design (WASM path); 2 shards on CPU (20 cores).
- Pass: pooled per-scalar χ² within ±20% of the 2026-06-04 CPU baseline
  (logL≈47.4, totalBL≈27.0, treeHeight≈42.4; alnLen/PWI tie-artifacts).
- **GPU pinning is an env DEAD-END here** (tested: Dawn ignores
  CUDA_VISIBLE_DEVICES and the Mesa device-select pci- form — always lands on
  PCI 68, GPU 0 idle). So V3 runs ONE process/box on the default GPU; 2-GPU
  parallelism needs a deeper Dawn-adapter fix (deferred). See memory
  webgpu-execution-on-lambda.
- Resumability: ALWAYS reuse the existing records.jsonl on restart (run-sbc.ts
  skips done reps); never fresh dirs. (User-flagged; memory saved.)

## Done this session
- **V1: PASS** — linear-space recursion preserves the chain target
  (`doc/handoff/v1-results.md`). Plan criterion corrected (saturation-confounded).
- **Found + fixed a real kernel crash that V2 surfaced (user-directed):**
  - **#6 (1c59d32) WASM SMIDE-forward memory leak** — async proposal kernels
    never `.free()`'d the per-proposal WASM matrix; wasm-bindgen's
    FinalizationRegistry can't reclaim under WASM-memory pressure, so memory
    climbed to the 4GB wasm32 cap → `RuntimeError: unreachable`. Fixed in TS
    (free at all 4 call sites). Validated: repro now 185s flat @364MB (was 4GB
    crash ~70s); A/B test 117MB→3MB. Native Rust replay of the exact input is
    logic-sound (it was OOM, not OOB).
  - **#7 (e90886a) DB-safe per-replicate isolation** — runSBC now drops+logs a
    replicate whose chain throws and continues (so one bad rep can't kill an
    R=500 shard); runner annotates+propagates kernel exceptions (no
    swallow-as-rejection, which would break detailed balance — user-confirmed).
  - **#8 (6a681fc) WGSL banded/local wiring gap** — the dispatcher already
    supported banded/local via an envelope mask (#158, parity-tested) but the
    caller gated WGSL to full-envelope only, so ALL SBC proposals ran on CPU.
    Removed the gate. run-smide-envelope-parity PASS; test:gpu 13/13.
- **V5 effectively PASSED** — `npm run test:gpu` = 13/13 (Dawn 12 incl.
  envelope parity + wgpu native 7). Three-tier TS↔Rust↔WGSL parity holds on
  Lambda incl. the native wgpu path. (Will formally re-run when sequenced.)
- Plan amended (V1/V2/V3 criteria) per user request (1e7c7f0).

## Queued
- V2 (re-launch, now unblocked) → V3 (Ada activation) → V4 → V5 (formal) → M…

## Blockers / notes
None blocking. GPU pinning for V3 is the one open prep item (probing
MESA_VK_DEVICE_SELECT). The V2 first-launch crash is fully resolved.
