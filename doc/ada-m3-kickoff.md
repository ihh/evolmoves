# Ada kickoff — M3 parallel Stage-1 hyperparameter screen (F-hard + F-big)

_Written by Lambda, 2026-06-10. Hand this to Ada's agent after `git pull origin main`._

## Why everything changed (read first)
M2 is stopped and **all prior M3/M2 numbers are invalid** — this session found and fixed a
pile of bugs that silently corrupted the recovery/SBC harnesses:
- **Recovery harness was 0-sampling**: `recovery-worker.ts` built its MCMC config with stale
  keys `numIter`/`asExpansionProb` (fields are `numIterations`/`subtreeExpansionProb`) → chains
  ran 0 iterations → every metric NaN. Also `logL` (now async) was called sync. (commit afcdc26)
- **SBC was doubly broken** the same way (async-logL scalar skipped by the finite-guard +
  0-sample chains). (commits 20c79ef, db3de6d)
- Kernel fixes earlier this session: forward-density underflow (`safeLogSub` + guards),
  `displaceHistory` no-op (zero displacement since the async rollup), odds-emission PSWM.
- New move repertoire: **alignBranch** (Holmes-Bruno, a verified 100%-at-full-envelope Gibbs)
  and **alignNode** (Redelings-Suchard, ~43% MH) are now default-on and are screened factors.

So we are redoing the M3 hyperparameter screen from scratch on the FIXED harness.

## The screen
`design.ts` now has **9 PB factors**: `wAlign wBranch wNode wPGA wPG wTS subExp band logScl`
(branchSlide is the fixed pivot; PB-12 leaves 2 phantom columns for the noise floor).
Figure of merit = **ESS_LL / sec** (penalises slow moves by cost). Lambda has already done
**F-std** and **F-easy** and is now running **F-hard** — so you only need **F-big** (the
8-leaf fixture, the slowest, which is why it's yours).

## Your job: Stage-1 on F-big (8-leaf)
1. `git pull origin main` then `npm install` if needed.
2. **Clear stale broken-harness checkpoints** (critical — they hold 0-sample garbage):
   `rm -rf /tmp/evolmoves-m3 /tmp/recovery-ckpt-m3-*`
3. Run CPU-only (clean ESS/sec timing — keep the box dedicated):
   ```
   DISABLE_WGSL=1 npx tsx ts/experiments/benchmarks/m3/run-screen.ts stage1 /tmp/evolmoves-m3/stage1-F-big F-big > /tmp/m3-ada-Fbig.log 2>&1
   ```
   12 PB points × ~10 min (F-big is 8-leaf, the slowest). Resumable: results.json skips done points.
   **Do NOT run other CPU-heavy work during these** — the figure of merit is ESS/SEC, so
   contention corrupts the ranking. Keep the box dedicated.
4. After each finishes, land the outputs in the repo for aggregation:
   ```
   mkdir -p doc/findings/m3-data/stage1-redo/F-big
   cp /tmp/evolmoves-m3/stage1-F-big/{summary.md,effects.json,results.json} doc/findings/m3-data/stage1-redo/F-big/
   git add doc/findings/m3-data/stage1-redo/
   git pull --rebase origin main    # Lambda is also pushing; files don't overlap so rebase is trivial
   git commit -m "M3 redo Stage-1 effects: F-big (Ada) [ada]"
   git push origin main
   ```
5. Paste the F-big `summary.md`'s **"Survivors"** line + the marginal-effects table back, so we
   pick survivors that are robust across F-easy/std/hard/big before Stage 2.

   Heads-up from the F-std/F-easy results: the effects are strongly **regime-dependent** —
   `wBranch` (alignBranch) is the #1 lever at F-std (SNR 4.25) but inert at F-easy (0.02),
   while `subExp` is robust-negative (smaller subtrees mix better) in both. F-big is the
   large-tree (8-leaf) regime; we especially want to see whether `wBranch` and the
   topology/SPR weights behave differently with more taxa.

## Gotchas
- Never `tail`/`head` the long runs — redirect to a `.log` and Read/grep it.
- Keep `DISABLE_WGSL=1`: the screen is CPU-by-design and a Dawn box's GPU was ~1.25× slower
  anyway and would muddy the timing denominator.
- If the harness errors with `displaceHistory`/`logL`/`numIter`, you didn't pull — re-pull main.
- Commit messages end with `[ada]`.
