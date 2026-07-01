# Parallelism wrap-up — post-compaction plan (START HERE)

Single entry point for finishing the parallelism work before the V3 campaign
resumes (Lambda + Ada).  Everything below is specced to be executed from a
**fresh context**: read this, then the linked design docs, then build.

## What is already DONE (committed + pushed, this session)

GPU SMIDE Forward finalization (user's 9-point directive), all validated
(`npm test` 462/462; `scripts/test-gpu.sh` 14/14):

| Item | Commit |
|---|---|
| C-core: GPU=full-only routing; banded/local→WASM | `aa1bd9e` |
| D-strip: rowscan kernel+dispatcher full-only; #158 envmask removed (TS+Rust+WGSL, bindings 0/1/2) | `8265863` |
| B: `smideForwardAntidiagWebGPU` on a shared core (`smideForwardWebGPUCore` + `SmideDPPass`) + `run-smide-antidiag-parity` + Ly=0 fix | `9d846ac` |
| C-finish: settable `ForwardThresholds` + geo-mean rowscan↔antidiag switch + `profileForwardThresholds` (`npm run profile:forward`) | `e5400f4` |
| Plugin-state `onHistoryProposed` seam + stub + test + roadmap synthesis | `ed95636` (+ other agent's `e4d417d`) |
| #20 force-CPU flag through async stack; SBC campaign defaults to it | `b819ca1` |
| #21 worker-loading de-risk + force-CPU marked done (plan) | `eb88ed9` |
| GPU loose-end cleanup: findings finalization section; drop antidiag prototype | `edadc81` |

Design references (read before building):
- `doc/archive/replica-ladder-parallelization.md` — #21 design, caveats, the
  de-risked worker-loading pattern.
- `doc/findings/gpu-smide-forward-benchmarks-2026-06-07.tex` §Finalization —
  the shipped GPU state + profiler numbers.
- `doc/plans/competitive-platform-roadmap.md` §F5.5 — the plugin-state /
  `onHistoryProposed` architecture (relevant to what the ladder transports).

Three items remain.  None blocks V3 (V3 runs CPU-forced via #20), but the user
wants all parallelism tied up first.

---

## #21 — parallelize the replica ladder across rungs

**Goal.** Optional parallel execution of the N rungs between swap attempts in
`runReplicaMCMCAsync`, caller-selectable via `rungConcurrency` (default 1 =
today's serial path, untouched).  For FEW-replicates-on-a-MANY-core-box only;
the campaign stays serial (replicate-level parallelism already fills cores).

**Design:** `doc/archive/replica-ladder-parallelization.md` (full).  Key points
already settled:
- JS is single-threaded ⇒ real parallelism needs `worker_threads`.
- Worker loading is DE-RISKED: spawn a `.mjs` bootstrap that
  `import { register } from 'tsx/esm/api'; register(); await import('./worker.ts')`,
  then `new Worker(bootUrl, { workerData })`.  Verified: project TS loads in the
  worker and `seededRNG(seed)` is **bit-identical** across the thread boundary.

### Build steps (turnkey)

1. **Config + serial seam (safe, no behaviour change).**
   - Add `rungConcurrency?: number` to `ReplicaMCMCAsyncConfig`
     (`ts/replica-mcmc-async.ts`); default 1.
   - Extract the per-block rung loop (currently `for c: await runMCMCAsync(...)`,
     `replica-mcmc-async.ts:267-295`) into a helper that takes the N
     `(chainState_c, subConfig_c)` and returns the N block results **in index
     order**.  At `rungConcurrency===1` it runs them serially (identical to
     today).  Commit + smoke; confirm zero diff.

2. **Worker pool (model b — REQUIRED for bit-identical; see subtlety below).**
   - `ts/replica-worker.ts`: a worker that, on construction (`workerData` =
     initial state + ladder params), holds its own `ChainState` and, per message
     `{cmd:'block', label, totalIterDone, block}`, runs one inter-swap block via
     `runMCMCAsync` with the **positional** seed `f(label, totalIterDone)` and
     temperature `(Tsub[label], Tind[label])`, mutating its in-worker state and
     replying `{blockResult, untempered:{logIndel,logSub}}`.  It also handles
     `{cmd:'setLabel', label}` (the swap result) and `{cmd:'done'}`.
   - `ts/replica-worker-boot.mjs`: the tsx-register bootstrap (de-risked above).
   - In `runReplicaMCMCAsync`: when `rungConcurrency>1`, spawn min(N,
     rungConcurrency) persistent workers (or N workers; one per rung is simplest),
     send each the initial state + its starting label. Per block: tell each
     worker to run its block (await all — a BARRIER), collect results in **label
     order**, append traces[label] in label order, run swaps on the MAIN thread
     using the reported `untempered` components + `swapRng`, and on an accepted
     swap send `setLabel` to the two affected workers (exchange the
     temperature/seed-key/reporting label — NOT the state).  Snapshot/resume on
     the main thread exactly as today.

3. **Determinism + perf validation (as a tsx SCRIPT, not jest).**
   - `ts/webgpu/scripts/run-replica-parallel-determinism.ts` (add to
     `scripts/test-gpu.sh`): run `runReplicaMCMCAsync` with `rungConcurrency=1`
     and with `rungConcurrency=N` for the same seed/ladder; assert the cold-chain
     trace matches (see acceptance bar below).  Jest + worker_threads + TS is a
     separate headache; the tsx-script path (like the other parity scripts)
     sidesteps it.
   - Perf sanity: a few-replicate deep-ladder run, serial vs parallel wall-clock.

### CORRECTNESS SUBTLETIES (do not skip)

- **Why model (b), not (a).** A cigartree round-trip (`historyToCigarTree` →
  `cigarTreeToHistory`) **permutes node IDs when topology changes** (PG/PGA) —
  see `run-mcmc-async-smoke.ts:188`. So model (a) (re-dispatch the History to a
  worker each block via the cigartree codec) is NOT bit-identical for the
  topology-changing moves the ladder uses. Model (b) keeps each rung's state
  **in its worker** (only labels cross the wire on a swap), so node IDs evolve
  exactly as in serial.
- **Initial-state transport.** Each worker is seeded once with the initial
  `ChainState`. If that transport round-trips through cigartree it may permute
  node IDs relative to the serial run's `initialHistory`. Either (i) make the
  determinism test compare against a serial run that uses the **same**
  round-tripped initial state, or (ii) transport the initial state without
  node-ID permutation. Decide + document.
- **Acceptance bar.** Aim for **bit-identical** cold-chain trace (positional
  seeds `f(label,totalIterDone)` + index/label-order reduce + main-thread swaps
  make this achievable with model (b)). If node-ID labeling makes bit-identity
  fragile, fall back to **distributional** equivalence: two-sample χ² on the
  cold-chain logL (and a topology/alignment summary) between serial and
  parallel, like the GPU-linspace parity test. State which bar you hit.
- **`ChainState` not `History`.** The ladder must carry `{history, extra}`
  (`ts/priors.ts`); `extra` is empty today but the worker protocol should pass
  the whole `ChainState` so a future stateful term (relaxed clock) doesn't need
  re-plumbing. Model (b) handles this for free (state stays in-worker).
- **Force-CPU in workers.** A parallel ladder shares cores; each worker must
  `forceCpuForward` (the GPU can't serve N rungs). Pass it into each worker's
  `runMCMCAsync` config (the #20 flag already exists; just thread it).
- **Errors/teardown.** A worker throw must propagate as the runner's loud error
  (not a silent swap rejection — that breaks detailed balance). `terminate()`
  all workers in a `finally`.

**Effort:** M. The worker protocol + determinism script is the bulk.

---

## #22 — wire the GPU linear-space Forward into the MCMC proposal path

**Status: DONE 2026-06-07.**  Shipped as designed below.  `SmideForwardLike` got
optional async `sampleAsync(rng)` / `scoreAsync(path)`; `GpuLinSpaceBackedForward`
(ts/wasm/smide-wasm.ts) implements them over `smideForwardTracebackLinearSpaceWebGPU`
/ `smideLinearSpaceScoreWebGPU`.  `makeSmideForwardAsync`'s two linear-space
branches now route through `makeLinSpaceForwardAsync`, which picks the GPU backing
when WGSL is live + a host is available + the envelope is full (strips are
full-only), else the sync CPU `LinearSpaceBackedForward`.  `AlignNodesAsync`
prefers `sampleAsync`; `logAlignNodesProbAsync` prefers `scoreAsync` (the f32
reverse-cut replay — NOT the f64 `logTransProb+logOddsEmit−getLogF(E)` formula,
which would break DB on the GPU path).  Validated: `run-linspace-proposal-parity`
(routing switch + kernel-level DB-pairing `sample.logProb===score(path)` +
end-to-end AS chain), test-gpu.sh 16/16, full jest suite green.  Follow-up: GPU
buffer teardown in smide-linspace.ts (see checklist note).  The original design
notes are retained below for reference.

**Status (original):** the kernels + dispatcher + DB-grade parity already EXIST
(`smide_forward_strip.wgsl`, `smide_reverse_strip.wgsl`,
`ts/webgpu/dispatchers/smide-linspace.ts`, `run-smide-linspace-parity`). Only
the *wiring* is missing.

**Problem.** `SmideForwardLike.traceback(rng)` is **synchronous** and the
proposal kernels call it synchronously (`mcmc.ts:875` sync, `:909` async-but-
sync-traceback). GPU linear-space sampling is inherently **async** (it awaits GPU
strip read-backs). So the finite-`forwardMemoryBudget` path currently uses the
**sync CPU/TS** recursion (`LinearSpaceBackedForward` in `ts/wasm/smide-wasm.ts`),
never the GPU strips.

**Design.** Add an async sample/score path the async proposal kernels can use:
- The two functions to call already exist in `smide-linspace.ts`:
  `smideForwardTracebackLinearSpaceWebGPU(host,…,budget)` (sample, returns
  `{path, logProb}`) and `smideLinearSpaceScoreWebGPU(host,…,path,budget)`
  (reverse-move density). They share the recursion in `ts/smide.ts`
  (`linSpaceSampleOrScore`) so `score(sampled)===sampled logProb` bit-for-bit
  (the DB-exact property).
- Decide the call shape. Cleanest: an **async** `SmideForwardLike`-like object
  whose `traceback` is async, used only on the async path, OR pass the proposal
  kernels an explicit `{sample, score}` pair when GPU-linspace is selected.
  The async proposal kernels (`AlignNodesAsync`, `SplitAndAlignAsync`,
  `logAlignNodesProbAsync`, …) must `await` it. Audit every call site that reads
  `forwardMatrix.traceback` / `getLogF(Lx,Ly,E)` on the async path.
- Routing: in `makeSmideForwardAsync`, the auto-memory-threshold branch
  (`cellCount > gpuQuadraticCellLimit`, full envelope, WGSL live) is where GPU
  linspace would slot in — but it currently returns the sync
  `LinearSpaceBackedForward`. Either return an async-backed object there, or have
  the proposal kernel select the GPU sample/score pair directly.
- **Reverse-move density.** logAlignNodesProb-style reverse scoring must use
  `smideLinearSpaceScoreWebGPU` (the reverse-cut replay), NOT a re-run of the
  forward normalizer, to stay DB-exact. This is the correctness crux.

**Acceptance.** (i) An SBC or per-state-DB run on the GPU-linspace path matches
the full-matrix path's posterior (the proposal must be the same law). (ii)
`run-smide-linspace-parity` already proves `score===sample` and Σexp(score)=1;
extend a smoke to drive the wired proposal kernel end-to-end.
**Effort:** M–L (correctness-critical hot-path change; needs care + DB checks).

---

## #11 — optimize the linear-space strip kernels

**Status:** `smide_forward_strip.wgsl` / `smide_reverse_strip.wgsl` work and are
parity-tested (`run-smide-strip-parity`, `run-smide-linspace-parity`); this is
perf tuning, not a correctness gap.

**What.** Each strip is currently a **single-workgroup** sweep (the cut-row of a
forward/reverse DP over a subrectangle), chunked across columns with the
I-recurrence carry (the #161 technique). The single-workgroup design wastes SMs
the same way the full-DP row-scan does at large L — which is exactly why the
anti-diagonal kernel exists for the full DP.

**Approach (candidates, profile first).**
- Reuse the subgroup scan (`smide_forward_rowscan_sg.wgsl`) inside the strip's
  per-row column sweep (the strip already does a Hillis–Steele scan).
- Or batch independent strips: the linear-space recursion evaluates many
  subrectangle strips; where independent, dispatch them together.
- Or apply the anti-diagonal wavefront within a strip subrectangle for large
  sub-Ls.
- Measure with a strip-specific bench (mirror `bench-smide.ts`); only land wins
  that beat the current strip at realistic sub-rectangle sizes.

**Acceptance.** `run-smide-strip-parity` + `run-smide-linspace-parity` stay green
(bit-exact strips are required for DB — see #22); strip median time improves at
the profiled sizes. **Effort:** S–M. Lowest priority of the three (perf only).

---

## Before-V3 checklist

- [x] GPU finalization (full-only, anti-diag, thresholds, profiler) — done.
- [x] Force-CPU for the swarm (#20) — done; campaign defaults to it.
- [x] GPU findings doc + prototype cleanup — done (`edadc81`).
- [x] Plugin-state seam reconciled with the other agent (`e4d417d`).
- [x] **#21 ladder parallelism — DONE 2026-06-07.**  `rungConcurrency` knob +
      persistent worker pool (model b) + `tkf-params-codec` + determinism script
      (bit-identical to serial, 2 seeds/ladders incl. PG/NNI-heavy).  Campaign
      stays serial (`rungConcurrency=1`); the feature is for few-replicate
      deep-ladder production.  See `replica-ladder-parallelization.md` §"What
      shipped".
- [x] **#22 GPU linspace on the proposal path — DONE 2026-06-07.**  Optional
      async `sampleAsync`/`scoreAsync` on `SmideForwardLike`; `GpuLinSpaceBackedForward`
      routed from `makeSmideForwardAsync`'s linspace branches (full env + WGSL +
      finite/auto budget); `AlignNodesAsync` samples, `logAlignNodesProbAsync`
      scores via the f32 reverse-cut replay (DB-exact, `Q_used==Q_actual`).
      Validated by `npm run test:linspace-proposal` (routing + kernel DB-pairing +
      end-to-end AS chain) + test-gpu.sh 16/16.
- [ ] #11 strip-kernel perf (this doc; optional before V3).

**Follow-up surfaced by #22 (not blocking):** the GPU linear-space dispatcher
(`smide-linspace.ts`) allocates fresh GPU buffers per strip evaluation and relies
on GC to reclaim them (no explicit `.destroy()`), like the WASM matrix before #6.
Negligible for the smoke / short runs, but a sustained B-phase production run on
the GPU linspace path should add explicit buffer teardown (fold into #11).

V3 itself only needs the CPU path (forced), which is validated. These three are
"finish the parallelism chapter" items; do #21 and #22 before relying on either
in a production (non-swarm) run.
