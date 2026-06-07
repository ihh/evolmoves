# Lambda status

_Last updated: 2026-06-06T18:30Z_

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

**Stage 2 — IN PROGRESS (task #10): band-space dp.** Post-Stage-1 profiling
(300² banded, warm): precompute+bufs=4.2, dispatch=0.2, **readback=3.1** ms.
GPU compute is negligible now; the remaining cost is the O(Lx·Ly) full-matrix
readback + dp-init upload + envMask build. Kill via: scalar-only readback for
prob-only call sites (3 floats not 1MB — biggest, lowest-risk), band-descriptor
gating (no full envMask buffer), GPU-side dp-init, band-compact dp for traceback.
This is the user's original "band-space rewrite" choice — the data now confirms
it's correctly the NEXT step (Stage 1 had to come first; band-space wouldn't have
touched the host logsumexp).

**Stage 3 — QUEUED (task #11): linear-space strip kernels** (user wants these
optimized too; currently untouched).

Honest ceiling: GPU already beats WASM at protein with wide bands; Stage 2 should
push narrow-band protein under WASM too. At campaign DNA L≈100/A=4 the fixed GPU
overhead floor (~2ms readback+bufs) likely keeps WASM ahead even after Stage 2.
V2 (DNA SBC, WASM) still running in background, unaffected.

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
