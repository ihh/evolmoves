# Lambda status

_Last updated: 2026-06-06T22:12:22Z_

## Current task (REPRIORITIZED by user: GPU perf > V-campaign)
**Optimize WGSL SMIDE forward — "purge every microsecond"** (task #9).
Profiled WGSL was 5–12× SLOWER than WASM. Fixed, parity-preserved cross-tier
(TS prod + TS parity + Rust wgpu, all PASS):
- B (commit 3bf7a51): one dispatch for all rows (was 1 submit/row) — dispatch
  21ms→0.2ms @300².
- C (commit b5b2022): band-limit + inline the JS logMatch precompute —
  precompute 40ms→7.2ms @300².
- Net: WGSL 64.6→10.8ms @ protein 300² (6× faster); now ~2× WASM.
Remaining (the path below ~2× WASM needs a band-space rewrite): O(Lx·Ly)
envMask build (~2ms), dp-init upload (~1ms), readback (~3ms) — all eliminated
by a band-compact dp layout (couples to traceback). Also: WGSL per-call GPU
buffers aren't destroyed (leak, like the WASM one — must fix before any long
GPU run). And the linear-space strip kernels are not yet optimized.
Honest ceiling: GPU can plausibly beat WASM at protein L≳300 after band-space;
at campaign L≈100 the fixed GPU overhead floor (~2ms) likely keeps WASM ahead.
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
