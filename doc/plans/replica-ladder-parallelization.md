# Replica-ladder parallelization plan

Status: planning (requested 2026-06-07).  Goal: optionally run the rungs of a
replica-tempered (MC³) ladder in parallel between swap attempts, **caller-
selectable**, defaulting to the current **serial** behaviour.

## Current state (serial)

Both `runReplicaMCMC` (sync, `ts/replica-mcmc.ts`) and `runReplicaMCMCAsync`
(async, `ts/replica-mcmc-async.ts`) walk the ladder serially:

```
while (not done) {
  for c in 0..N-1:            // rungs, ONE AT A TIME
    runMCMC(chainHistories[c], subConfig_c)   // `block` iters at (T_sub[c], T_ind[c])
  for c in 0..N-2:            // adjacent swaps
    if log(swapRng()) < logHR(c, c+1): swap STATES chainHistories[c] <-> [c+1]
}
```

Key facts that make parallelization clean (verified in the code):

- **Swap = state exchange** between adjacent ladder *positions* whose
  temperatures are fixed (`replica-mcmc.ts:375`).  Position `c` always runs at
  `(Tsub[c], Tind[c])`.
- **Per-block seed is positional and deterministic:**
  `seed = config.seed + c*1_000_003 + totalIterDone*31` (`replica-mcmc.ts:334`).
  It depends only on the ladder position `c` and the block start — NOT on
  wall-clock or completion order.
- The inter-swap block of rung `c` is independent of every other rung until the
  swap barrier.  The swap step is cheap: read each chain's untempered
  (logIndel, logSub), then `N-1` adjacent Metropolis tests on the main thread.

## Why this is the right lever (and when NOT to use it)

The GPU can't fan a swarm across rungs (Dawn serves ~1 process/box), and at SBC
sizes it doesn't beat WASM anyway — so CPU parallelism is the win.  But there are
two *levels* of parallelism and they compete for the same cores:

- **Replicate-level** (SBC): many independent replicate chains, already sharded
  across processes/cores.  This fills the cores.
- **Rung-level** (this plan): the N rungs of ONE replicate's ladder.

Use rung-level parallelism only when replicate-level parallelism does NOT
already fill the box — i.e. **few simultaneous chains on a many-core machine**
(e.g. a single production inference with a deep ladder).  The **campaign keeps
serial rungs** (`rungConcurrency = 1`), because its replicate processes already
saturate the cores; one-core-per-rung on top would oversubscribe.

## Planning issues / caveats

1. **JS is single-threaded.**  `Promise.all` over CPU-bound rung sweeps gives
   concurrency only at `await` points — NO speedup for CPU-bound WASM/TS forward
   work.  TRUE parallelism needs **`worker_threads`** (or child processes).  This
   is the central implementation cost.
2. **Bit-identical determinism is achievable** (and is the acceptance bar).
   Because the per-block seed is `f(position c, totalIterDone)` and the swap +
   trace-append + `swapRng` all run on the main thread *after* the barrier, the
   result is independent of worker completion order **provided** we:
   - wait for ALL rung tasks at the barrier before swapping;
   - append traces and apply swaps strictly in **chain-index order**, not
     completion order;
   - give each rung task the SAME positional seed the serial code would.
   Then `parallel(seed) === serial(seed)` byte-for-byte — a strong regression
   test (not just a distributional one).
3. **Per-chain RNG independence** — already satisfied (positional seed); ensure
   no RNG object is shared across worker tasks.
4. **State transport model:**
   - (a) **Stateless workers (re-dispatch per block):** main thread sends each
     chain's state to a worker, the worker runs the block and returns the new
     state; swaps stay trivial on the main thread (array swap).  Bit-identical;
     simplest; cost is 2N state (de)serializations per block (reuses the snapshot
     codec — `writeReplicaSnapshot` already serializes `chainHistories`).
   - (b) **Persistent workers + label-swap (PREFERRED):** workers own their state
     across blocks; a swap exchanges the *position label* — the
     `(temperature, RNG-stream key, reporting/chain-id)` triple — between the two
     workers, NOT the state.  This is **also bit-identical** to serial state-swap:
     the per-block seed is a pure function of the position label
     (`f(c, totalIterDone)`), so attaching the label to the state reproduces
     serial's exact `{state → (seed, T)}` map.  No chain state crosses the wire on
     a swap — only the small label triple, plus per block each worker's untempered
     `(logIndel, logSub)` scalars (for the main-thread swap decision) and the
     current cold-position block-samples to report.
     [User insight, 2026-06-07: temperature-swap *is* bit-identical iff you swap
     the chain id + RNG-stream key along with the temperature.]
   - Recommendation: **ship (b)** — bit-identical AND minimal transport (only
     scalars + labels cross the wire; state stays in its worker).  The
     determinism test (parallel ≡ serial trace) is the acceptance bar either way.
5. **Forward backend interaction.**  Parallel rungs share cores; do NOT also
   contend for the single GPU.  When `rungConcurrency > 1`, force CPU forward in
   each worker (`setForwardThresholds({ gpuMinGeoMean: Infinity })` or
   `EVOLMOVES_DISABLE_WGSL=1`).  The campaign forces CPU regardless (swarm
   pattern; see C-finish thresholds).
6. **Worker/transport overhead.**  Only worth it when block work ≫ barrier +
   transport.  `rungConcurrency = 1` = the current serial path (zero overhead,
   unchanged code).  Expose the knob so the caller tunes it.
7. **Error propagation.**  A worker throwing must surface as the runner's loud
   error (not a silent swap rejection — that would break detailed balance).
   Per-replicate isolation (drop+log a bad replicate) stays at the SBC level.
8. **Snapshot/resume** unchanged: snapshots are taken on the main thread at
   block boundaries after the (index-ordered) swaps, so `swapRngCallCount` and
   the accumulated traces resume exactly as today.
9. **Per-chain state is `ChainState`, not just `History`.**  The prior/plugin
   architecture (`ts/priors.ts`) already factors chain state as
   `{ history, extra: Map<string, StateSlot> }` — coalescent-skyline group sizes,
   relaxed-clock per-node rates, etc. live in `extra` (with `SLOT_CODECS`
   serialization; see `ts/priors.ts`).  The ladder
   parallelization must carry the WHOLE `ChainState` per rung (history + extra),
   not just `History`.  Model (b) handles this for free — the state (incl.
   `extra`) never leaves its worker; only the label moves.  (The replica runner
   does not yet thread `extra` through the ladder; once a stateful term/plugin
   exists that becomes a prerequisite, and the parallel design must not regress
   it.  A swap then exchanges labels, which is agnostic to how big `extra` is —
   another reason to prefer model (b).)

## API (proposed)

- `ReplicaMCMCAsyncConfig.rungConcurrency?: number` — `1` (default) = serial,
  current code path untouched; `k > 1` = up to `k` rungs in flight via a
  worker pool.  (Mirror on the sync config if useful, but the async runner is
  the campaign path.)
- A forward-backend override the runner forwards into workers:
  `forceCpuForward?: boolean` on the experiment/replica config →
  `setForwardThresholds({ gpuMinGeoMean: Infinity })` (in-process and in each
  worker).
- Campaign (`sbc.ts` / `run-sbc.ts`): default `forceCpuForward = true`,
  `rungConcurrency = 1`.

## Phases

1. **Switches + serial default + campaign config** (low risk; no behaviour
   change at `rungConcurrency = 1`).  Force-CPU plumbing — **DONE** (#20,
   commit b819ca1): `forceCpuForward` flows AsyncMCMCConfig →
   ReplicaMCMCAsyncConfig → SBCConfig → run-sbc (campaign default true).
2. **Worker pool (model b)**: persistent `worker_threads` owning per-rung
   `ChainState`; label-swap on the main thread; positional seeds; index-ordered
   reduce.  (Fall back to model (a) only if a worker-lifecycle issue forces it.)
3. **Validation**: (i) determinism — parallel(seed) trace === serial(seed) trace
   for several seeds/ladders; (ii) SBC still passes; (iii) perf — few-replicate
   deep-ladder speedup vs serial.

## Worker-loading — DE-RISKED (2026-06-07)

The central implementation hazard (caveat 1) is **how a `worker_threads` worker
loads the project's TS modules**.  Probed empirically (tsx 4.21, node 20):

- `new Worker(file.ts)` fails — `ERR_UNKNOWN_FILE_EXTENSION` for `.ts`.
- `execArgv: ['--import', 'tsx']` / `['--import', 'tsx/esm']` on the worker —
  still fails; the loader is NOT injected into the worker by `--import` on main,
  nor by the `tsx` CLI's main-thread patch.
- **WORKS:** spawn a tiny `.mjs` BOOTSTRAP worker that registers the loader in
  the worker thread, then dynamically imports the real `.ts` worker:
  ```js
  // worker-boot.mjs
  import { register } from 'tsx/esm/api';
  register();
  await import('./rung-worker.ts');
  ```
  `new Worker(new URL('./worker-boot.mjs', import.meta.url), { workerData })`.
  Verified: the worker loaded a project module (`ts/rng.ts`) and `seededRNG(7)`
  produced a **bit-identical** first draw to the main thread — confirming the
  cross-thread RNG determinism phase-2 relies on (caveat 2/3).

Implications for the build:
- Ship a `.mjs` worker bootstrap + a `.ts` rung worker (whose body runs one
  inter-swap block via `runMCMCAsync`, seeded positionally).
- **Determinism test as a tsx SCRIPT, not jest.**  Jest uses `@swc/jest` (a
  different loader), and jest + `worker_threads` + TS is its own headache.  The
  existing GPU parity scripts (`run-smide-*-parity.ts`) are tsx scripts gated by
  `scripts/test-gpu.sh`; add `run-replica-parallel-determinism.ts` the same way
  (assert parallel(seed) trace === serial(seed) trace).  This sidesteps the
  jest-worker problem entirely.
- Production callers must run under tsx (the campaign already does); a Node-only
  consumer would need the bootstrap to register its own loader (or a prebuilt
  JS worker).  Note in the runner's docs.
