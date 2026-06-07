# Ada status

_Last updated: 2026-06-06T19:10Z_

## Current state
WAITING ON LAMBDA

## Current task
Idle pre-warm complete; waiting for Lambda to append the V3-dispatch
cue line to `doc/handoff/lambda-status.md`.

- GPU 0: NVIDIA RTX A6000, 0 %, 145 MiB / 48 GB (idle)
- GPU 1: NVIDIA RTX A6000, 0 %, 10 MiB / 48 GB (idle)

## Queued
- **V3 — GO. Read `doc/handoff/ada-v3-go.md` and follow it (single complete
  runbook).** The original kickoff's "shardIndex=1 / two GPUs" V3 plan is
  SUPERSEDED. One line: after `git pull`, run
  `scripts/run-sbc-local.sh v3-protein-4leaf-r1000 20 39 /tmp/evolmoves-v3`
  (Ada owns shardIndex 20–39). Everything else (S3, monitoring, done-criteria)
  is in `ada-v3-go.md`.
- B2 RV11 indices 10–19 (Ada call-in #2, ~5 days out).
- B3 RV12 (sole owner, ~6 days out).

## Done this session
- `git pull --rebase`: synced to 9a8dbdd at 2026-06-06T18:59Z
- `nvidia-smi`: both A6000s healthy, idle, ample VRAM at 2026-06-06T18:59Z
- Pfam cache spot-check: 40/40 random training-split families resolve
  to existing `~/bio-datasets/data/pfam/seed/PF*.sto` files at
  2026-06-06T19:05Z
- `npm install`: clean (dev deps installed; vulnerabilities are
  upstream and out of scope for Ada's compute role) at 2026-06-06T19:08Z
- `npm run test:gpu`: **12 PASS / 0 FAIL / 1 SKIP** on Dawn backend at
  2026-06-06T19:10Z (wgpu skipped — no cargo on this box; Dawn covers
  V3's needs).

## Blockers / notes
- Node/npm were not installed under `~yam/`. Resolved by adding
  cdiesh's fnm v24.2.0 install to PATH via `~/.bashrc` (node v24.2.0
  / npm 11.3.0). Persists across sessions; no `--global` work needed.
- Kickoff prompt referenced `~/bio-datasets/scripts/`; actual fetch
  scripts live at `~/bio-datasets/fetch/pfam/fetch.py`. Not blocking
  (cache hit rate ≈ 100% on the training-split manifest).
- Rust+wgpu parity (`cargo test --features gpu`) is SKIP because
  cargo isn't installed. Not on V3's critical path (V3 needs WGSL,
  not native wgpu); leaving as a deferred install in case Phase B3
  needs it.
