# Ada status

_Last updated: 2026-06-08T16:23Z_

## Current state
RUNNING

## Current task
**M2** — replica-ladder Phase E protein follow-ups
(post-webgpu plan §M2). **Reassigned from Lambda to Ada 2026-06-08
by user** ("In the plan it is assigned to lambda, but I'm
reassigning it to you. I'll tell lambda."). Four configs back-to-back
on the recovery harness (CPU; harness uses sync `runMCMC` —
GPU/forceCpuForward don't apply here):

- **E.1 — 4-leaf protein, no replica.** Baseline.
- **E.2 — same + sub-only ladder T_sub=[1, 1.5, 2.25, 3.4]**,
  T_indel=[1,1,1,1], swapInterval=50.
- **E.3 — same + model-wide ladder T=[1, 1.5, 2]** +
  maxInternalSeqLenRatio=2.
- **E.4 — same as E.1 + forwardMemoryBudget=2000** (literal plan
  value 1e5 documented as a no-op on banded harness; 2000 actually
  exercises linear-space on every alignment proposal — see config
  description for rationale).

All four use V3-calibrated protein regime (λ=0.475, μ=0.5, r=0.9,
LG matrix, treeHeight=1.0, nLeaves=4) → mean leaf L ≈ 141. Kernel
mix AS:PGA:PG:TS:BS = 1:1:1:0.5:0.5; R=4 truths × numChains=4 (2
truth-init + 2 displaced-init); numIterations=5000, burnIn=1000,
thin=50; bandWidth=20; seedBase=20260608.

- Started: 2026-06-08T16:18Z
- ETA: ~2026-06-08T22:00Z–2026-06-09T01:00Z (estimate ~6–8 hr for
  the 4-config sequence; ladder configs E.2/E.3 dominate at 4×/3×
  chain-walls of E.1).
- Progress @16:23Z: E.1 running, replicate 0 of 4 (4 chain workers
  spawned).
- Runner PID 3570240 (`scripts/run-m2-sequential.sh`); per-config
  logs at `/tmp/evolmoves-m2/<config-name>/run.log`.
- Output (per config): per-replicate JSON + console table to
  `/tmp/evolmoves-m2/<config>/result.json` + `run.log`.
- GPUs: idle (recovery harness uses sync `runMCMC`; no GPU dispatch
  path on this harness).
- AWS: NOT used (M2 is local on-box; budgeted $0).

### Diagnostics planned for the M2 write-up
- pTopo (truth-init and displaced; from `RecoveryReplicateResult`)
- R̂_LL (Gelman-Rubin on logL across chains within replicate)
- Swap acceptance per adjacent rung pair (E.2/E.3 only)
- ESS_LL_per_second (from per-chain runtime + ESS)
- Per-move wall-clock from `wallClockByMoveType` (the cost side of
  ESS-per-second)

### Pass criterion (informative, not gating)
E.2 or E.3 strictly beats E.1 on pTopo OR R̂_LL ⇒ replica machinery
pays off at protein L~141. If neither does ⇒ same conclusion as
DNA: replica is overhead-only at this scale. E.4 should match E.1
within MC noise (linear-space doesn't degrade mixing).

### Resume-safe note
The recovery harness writes per-chain snapshots; re-running
`scripts/run-m2-sequential.sh /tmp/evolmoves-m2` resumes incomplete
chains. **Never wipe `/tmp/evolmoves-m2`.**

## Queued
- M2 aggregation + write-up (Ada, after run finishes)
- B2 RV11 indices 10–19 (~5 days out)
- B3 RV12 (~6 days out)

## Done this session
- V3 Ada half complete (R=500, logL χ²=12.36, 0 chain errors;
  pooled with Lambda's half: χ²=19.42 — V3 PASSED at empirical
  standard; see Lambda's writeup at
  `doc/findings/v3-protein-sbc-2026-06-08.md`) at 2026-06-08T11:58Z
- M2 infra: added `forwardMemoryBudget?` to RecoveryConfig +
  recovery-worker.ts pass-through at 2026-06-08T16:15Z
- M2 launched at 2026-06-08T16:18Z

## Blockers / notes
- Pre-existing tsc errors in `ts/webgpu/` (import.meta module
  config, unexported `LogProfile`) — unrelated to M2; harness uses
  tsx (loose) and runs fine. Flagging for Lambda's awareness if they
  haven't already noticed.
- Deviation from plan literal text: M2.E.4 sets
  `forwardMemoryBudget=2000` (not 1e5). Rationale embedded in the
  E.4 config description: banded envelope at L=141 has only ~5640
  cells, so 1e5 would never trigger linear-space. 2000 forces it on
  every alignment proposal, honoring the plan's intent.
