# Ada status

_Last updated: 2026-06-07T21:08Z_

## Current state
RUNNING

## Current task
**V3** — Ada half (shardIndex 20–39, global reps 500–999) of the
4-leaf protein SBC (R=1000 across Lambda + Ada). Per
`doc/handoff/ada-v3-go.md` (supersedes the original kickoff's
"shardIndex=1, R=500, two GPUs" plan). 20 parallel CPU processes
(`scripts/run-sbc-local.sh v3-protein-4leaf-r1000 20 39
/tmp/evolmoves-v3`); GPUs intentionally idle (`forceCpuForward:
true`).
- Started: 2026-06-07T21:04Z
- ETA: 2026-06-08T12:00Z–17:00Z (runbook says 15–20 hr)
- Progress @21:08Z: 19 truths across shards (initial reps streaming
  in); shard-020 first rep `truthLogL=-1028.55 signalGap=257.53` →
  unsaturated, matches probe.
- Cores: 20 of 24 in use; load avg climbing as expected.
- GPU 0: 701 MiB / 48 GB (Dawn device probe at startup; no compute —
  config sets `forceCpuForward`, runbook says GPU idle is expected,
  do NOT enable).
- GPU 1: 10 MiB / 48 GB (idle).
- S3 sync loop running: PID 3449388, pushes
  `/tmp/evolmoves-v3 → s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/ada/`
  every 900 s, log at `/tmp/evolmoves-v3/s3sync.log`.
- Launcher PID 3448139 (detached via nohup; survives this Claude
  session). Launcher log: `/tmp/evolmoves-v3/launcher.log`.

### Resume-safe note for any future session
If the swarm dies, re-run the exact same command:
`scripts/run-sbc-local.sh v3-protein-4leaf-r1000 20 39 /tmp/evolmoves-v3`.
It skips completed reps. **Never wipe `/tmp/evolmoves-v3`.**

## Queued
- B2 RV11 indices 10–19 (Ada call-in #2, ~5 days out).
- B3 RV12 (sole owner, ~6 days out).

## Done this session
- `git pull --rebase`: synced; npm install clean at 2026-06-07T21:01Z
- `nvidia-smi`: both A6000s healthy at 2026-06-07T21:04Z
- `AWS_PROFILE=tkf-gpu aws sts get-caller-identity`: account
  `618647024028` ✓ at 2026-06-07T21:04Z
- `npm run test:gpu`: **12 PASS / 0 FAIL / 1 SKIP** on Dawn at
  2026-06-06T19:10Z (Pfam pre-warm + earlier kickoff phase)
- Pfam cache spot-check: 40/40 sampled training families on disk at
  2026-06-06T19:05Z
- V3 swarm launched (shards 20–39 detached) at 2026-06-07T21:04Z
- S3 sync loop launched at 2026-06-07T21:05Z

## Blockers / notes
- Node/npm provided via cdiesh's fnm v24.2.0 (added to `~/.bashrc`
  earlier). Non-interactive Bash invocations must `export PATH=…`
  explicitly because Claude's Bash tool doesn't source `.bashrc`.
- Vulkan permission warnings in `shard-NNN/run.log` at startup
  (`Unable to open device /dev/dri/renderD128: Permission denied`)
  are from a Dawn ICD probe and are harmless: `forceCpuForward:
  true` keeps the forward kernel on CPU; expected on this box.
