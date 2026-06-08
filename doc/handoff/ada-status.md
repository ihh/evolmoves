# Ada status

_Last updated: 2026-06-08T16:38Z_

## Current state
RUNNING

## Current task
**M2** — replica-ladder Phase E protein follow-ups
(post-webgpu plan §M2). **Reassigned from Lambda to Ada 2026-06-08
by user.** Four configs back-to-back through the recovery harness,
now wired to the **async** runners (`runMCMCAsync` /
`runReplicaMCMCAsync`) so GPU dispatch is live.

- **E.1 — 4-leaf protein, no replica.** Baseline.
- **E.2 — same + sub-only ladder T_sub=[1, 1.5, 2.25, 3.4]**,
  T_indel=[1,1,1,1], swapInterval=50.
- **E.3 — same + model-wide ladder T=[1, 1.5, 2]** +
  maxInternalSeqLenRatio=2.
- **E.4 — same as E.1 + forwardMemoryBudget=2000** (forces
  linear-space on every alignment proposal at banded L=141; literal
  plan value 1e5 would be a no-op at this scale — see config).

All four use V3-calibrated protein regime (λ=0.475, μ=0.5, r=0.9,
LG matrix, treeHeight=1.0, nLeaves=4) → mean leaf L ≈ 141. Kernel
mix AS:PGA:PG:TS:BS = 1:1:1:0.5:0.5; R=4 truths × numChains=4 (2
truth-init + 2 displaced-init); numIterations=5000, burnIn=1000,
thin=50; bandWidth=20; seedBase=20260608; **gpuPolicy=`felsenstein`**
per Lambda's swarm-crossover note (4 chain workers per replicate
compete for one A6000; the Forward loses on a contended GPU at
protein L~141, Felsenstein/triad-gap GPU is the free win).

- Started (async path): 2026-06-08T16:35Z (the earlier 16:18Z
  sync-path launch was killed when user pointed out it should have
  been async/GPU).
- ETA: **~2026-06-08T18:00Z** (rep 1 of E.1 finished in 118.8s on
  the smoke; ~1.5 hr for the whole sequence at this rate).
- Progress @16:38Z: E.1 running, replicate 0 of 4 (4 chain workers
  spawned, 16 total node procs in the tree).
- Runner PID 3574146 (`scripts/run-m2-sequential.sh`); per-config
  logs at `/tmp/evolmoves-m2/<config-name>/run.log`.
- GPU 0/1: at baseline. The `'felsenstein'` policy *allows* GPU
  dispatch but the Felsenstein/triad-gap kernels are below their
  own size thresholds at banded L=141 A=20 (~3K cells), so they
  stay on CPU in practice. Forward-on-CPU is by design (the policy
  pins it there to avoid contention).

### Async conversion notes (commit b09f219)
Three field-name renames between `MCMCConfig` (sync) and
`AsyncMCMCConfig` were silent failures: `numIterations` → `numIter`,
`subtreeExpansionProb` → `asExpansionProb`, `progressLabel` folded
into `onProgress` callback. With wrong names, `numIter` defaulted to
undefined → 0 → empty sampledHistories → NaN diagnostics. Verified
post-fix on E.1 rep 1: 5000 iter, 118.8 s, pTopo=0.263, rHat_LL=7.01.

### Resume-safe note
Per-chain snapshots under `/tmp/recovery-ckpt-<config-name>/`.
Re-running `scripts/run-m2-sequential.sh /tmp/evolmoves-m2` resumes
in-flight chains. **Never wipe `/tmp/evolmoves-m2`.**

## Queued
- M2 aggregation + write-up (Ada, after run finishes ~18:00Z)
- B2 RV11 indices 10–19 (~5 days out)
- B3 RV12 (~6 days out)

## Done this session
- V3 Ada half complete; pooled R=1000 χ²(logL)=19.42, V3 PASSED at
  empirical standard (Lambda's writeup
  `doc/findings/v3-protein-sbc-2026-06-08.md`) at 2026-06-08T11:58Z
- M2 infra (commit b09f219):
  - recovery harness converted to async (`runMCMCAsync` /
    `runReplicaMCMCAsync`) — was on sync path (CPU-only) before
  - `forwardMemoryBudget` + `gpuPolicy` added to `RecoveryConfig`
  - field renames fixed (`numIterations`→`numIter`,
    `subtreeExpansionProb`→`asExpansionProb`)
- M2 launched (async path) at 2026-06-08T16:35Z
- Rebased on Lambda's 2baa26e (V4 budget + M1 diagnostics) — no
  overlap with M2 files; Lambda confirmed in handoff note

## Blockers / notes
- Deviation from plan literal text: M2.E.4 sets
  `forwardMemoryBudget=2000` (not 1e5). Rationale in the E.4 config
  description: banded envelope at L=141 has ~3K cells; 1e5 would
  never trigger linear-space. 2000 fires it on every alignment
  proposal, honoring the plan's intent.
- Earlier sync-path M2 launch (commit 5621b9d) was killed at
  16:33Z and superseded by the async path. No corruption — sync
  runs left no outputs in `/tmp/evolmoves-m2/` (fresh dir for the
  relaunch).
