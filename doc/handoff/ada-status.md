# Ada status

_Last updated: 2026-06-06T19:00Z_

## Current state
PRE-WARMING

## Current task
Sanity check + Pfam data availability while Lambda runs V1/V2 and dispatches V3.
- Started: 2026-06-06T19:00Z
- ETA: ~2026-06-06T19:15Z for test:gpu; then WAITING ON LAMBDA for V3 dispatch
- GPU 0: NVIDIA RTX A6000, 0 %, 145 MiB / 48 GB (idle)
- GPU 1: NVIDIA RTX A6000, 0 %, 10 MiB / 48 GB (idle)
- Pfam data: already cached at `~/bio-datasets/data/pfam/seed/` (27483
  `PF*.sto` files). Split manifest v1.json present (21667 train families,
  first five: PF00001, PF00002, PF00003, PF00007, PF00010). Pre-fetch
  step is effectively a no-op; sample-verify a few training families
  after test:gpu finishes.

## Queued
- V3 shard 1 (R=500, shardIndex=1, seedBase=20260606) — claim when
  Lambda appends "V3 dispatch starting; Ada may claim its shard" to
  `doc/handoff/lambda-status.md`.
- B2 RV11 indices 10–19 (Ada call-in #2, ~5 days out).
- B3 RV12 (sole owner, ~6 days out).

## Done this session
- `git pull --rebase`: synced to 9a8dbdd at 2026-06-06T18:59Z
- `nvidia-smi`: both A6000s healthy, idle, ample VRAM at 2026-06-06T18:59Z

## Blockers / notes
- Kickoff prompt referenced `~/bio-datasets/scripts/`; actual fetch
  scripts live at `~/bio-datasets/fetch/pfam/fetch.py`. Not blocking
  (data already cached).
