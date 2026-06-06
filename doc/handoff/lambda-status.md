# Lambda status

_Last updated: 2026-06-06T20:40Z_

## Current task
**V2: DNA SBC re-baseline through WGSL** — about to RE-LAUNCH after a kernel
crash + two robustness/wiring gaps were found and fixed (see Done). The first
V2 launch crashed; root-caused to a WASM memory leak (now fixed). Next:
re-launch R=1000 (2×R=500 shards) under node-gpu; WGSL now actually engages on
banded proposals.
- GPU 0: 0 %, idle / 11 GB
- GPU 1: 0 %, idle / 11 GB
- Open prep item: per-process GPU pinning across the 2 GPUs (Vulkan, not CUDA;
  Mesa device-select layer present). Not critical for V2 (DNA L≈49 only crosses
  the 64-cell WGSL threshold on the heavy-tail reps) but needed for V3.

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
