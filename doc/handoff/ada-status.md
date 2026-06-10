# Ada status

_Last updated: 2026-06-09T05:38Z_

## Current state
IDLE — awaiting user signal. M2-F terminated mid-flight per user
request ("Done a lot of refactoring on main. Big changes incoming.
Don't pull yet, just wait for my signal").

## Last completed: M2-F partial (terminated at user request)

### Compute terminated cleanly
- Runner PID 3620989 + all children SIGTERM'd + SIGKILL'd at
  2026-06-09T05:37Z.
- 0 recovery-worker procs remaining.
- RAM: 22 GiB used (post-cleanup; was 13 GiB pre-kill, +9 GiB is
  the python workload below).
- GPU 0: NOT mine — PID 3781935 (a different user's python process)
  is holding 37 GiB / 100% util on GPU 0. None of my code is
  touching the GPU.
- GPU 1: 10 MiB / 0% (idle).

### Data preserved on disk (DO NOT WIPE)
- F.1a results: `/tmp/evolmoves-m2f/m2-f1a-6leaf-protein-no-ladder/`
  — **completed PASS**, pTopo aggregate 0.424 ± 0.087, wall 8966 s.
- F.1b partial: `/tmp/evolmoves-m2f/m2-f1b-6leaf-protein-sub-only-ladder/`
  — 3/8 reps done, 32 per-chain checkpoints under
  `/tmp/recovery-ckpt-m2-f1b-6leaf-protein-sub-only-ladder/`.
  Resume-safe: re-running `scripts/run-m2f-sequential.sh
  /tmp/evolmoves-m2f` after your refactor lands picks up at the
  ckpt and skips F.1a (which has its `done` sentinel).
- F.2a / F.2b: not started.

## Repo state on Ada
- Local HEAD: `9d87fcc` (last commit was the F-configs + runner
  launch).
- **Have NOT pulled** since your signal. Will not pull until you
  give the go.

## Queued for after the refactor signal
- (TBD) Re-launch M2-F if still relevant after the refactor:
  - F.1b resume → F.2a → F.2b
  - F.3 / F.4 conditional on F.2 result
- Or whatever new direction the refactor calls for.

## Done this session
- M2 four-way comparison completed; writeup landed at
  `doc/findings/m2-protein-replica-2026-06-08.md` (commit c59a3f4).
- M2-F infra + 8 configs + runner landed (commits 5812c26, 9d87fcc).
- M2-F partially executed (F.1a done, F.1b 3/8 reps) then
  terminated at user request.
- M2.E.2 kernel + prior fixes landed earlier (e08d96c, a875c86).

## Blockers / notes
None blocking. Waiting on user signal.
