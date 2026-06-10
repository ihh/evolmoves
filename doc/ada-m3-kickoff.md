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
Figure of merit = **ESS_LL / sec** (penalises slow moves by cost). Lambda is doing **F-std**
and **F-easy**; you take the two slower fixtures **F-hard** and **F-big**. (Lambda will work
the band-width / local-envelope / unbanded-Gibbs-move axes, not the remaining fixtures —
no duplication.)

> **⚠️ STALE-WASM ALERT (2026-06-10).** The compiled WASM (`rust/pkg`) is **gitignored**
> and was built BEFORE the odds-emission/log-odds fix. The alignment-move Forward runs on
> it, so any screen run on the stale WASM has **contaminated** ESS/sec. **If you already
> started F-hard/F-big: stop them, do step 2 below, then re-run from scratch** (clear the
> checkpoints too — they hold stale-WASM samples).

## Your job: Stage-1 on F-hard + F-big
1. `git pull origin main` then `npm install` if needed.
2. **Rebuild the WASM crate** (REQUIRED — gitignored, was stale): `npm run build:wasm`.
   Confirm it's clean: `npx jest _diag_wasm_getlogf_parity` (WASM≡TS log-emission parity).
3. **Clear stale checkpoints** (broken-harness 0-sample AND stale-WASM garbage):
   `rm -rf /tmp/evolmoves-m3 /tmp/recovery-ckpt-m3-*`
4. Run CPU-only (clean ESS/sec timing), one at a time so each owns the box:
   ```
   DISABLE_WGSL=1 npx tsx ts/experiments/benchmarks/m3/run-screen.ts stage1 /tmp/evolmoves-m3/stage1-F-hard F-hard > /tmp/m3-ada-Fhard.log 2>&1
   DISABLE_WGSL=1 npx tsx ts/experiments/benchmarks/m3/run-screen.ts stage1 /tmp/evolmoves-m3/stage1-F-big  F-big  > /tmp/m3-ada-Fbig.log  2>&1
   ```
   Each = 12 PB points × ~5–10 min (F-big is 8-leaf, slower). Resumable: results.json skips done points.
   **Do NOT run other CPU-heavy work during these** — the figure of merit is ESS/SEC, so
   contention corrupts the ranking. Keep the box dedicated.
5. After each finishes, land the outputs in the repo for aggregation:
   ```
   mkdir -p doc/findings/m3-data/stage1-redo/F-hard doc/findings/m3-data/stage1-redo/F-big
   cp /tmp/evolmoves-m3/stage1-F-hard/{summary.md,effects.json,results.json} doc/findings/m3-data/stage1-redo/F-hard/
   cp /tmp/evolmoves-m3/stage1-F-big/{summary.md,effects.json,results.json}   doc/findings/m3-data/stage1-redo/F-big/
   git add doc/findings/m3-data/stage1-redo/
   git pull --rebase origin main    # Lambda is also pushing; files don't overlap so rebase is trivial
   git commit -m "M3 redo Stage-1 effects: F-hard + F-big (Ada) [ada]"
   git push origin main
   ```
6. Paste each `summary.md`'s **"Survivors"** line + the marginal-effects table back, so we
   pick survivors that are robust across F-easy/std/hard/big before Stage 2.

   Heads-up from the F-std/F-easy results: the effects are strongly **regime-dependent** —
   `wBranch` (alignBranch) is the #1 lever at F-std (SNR 4.25) but inert at F-easy (0.02),
   while `subExp` is robust-negative (smaller subtrees mix better) in both. F-hard is the
   high-divergence regime (expect `wBranch` to matter even more); F-big is the large-tree
   (8-leaf) regime (does the topology/SPR balance shift with more taxa?).

## Gotchas
- Never `tail`/`head` the long runs — redirect to a `.log` and Read/grep it.
- Keep `DISABLE_WGSL=1`: the screen is CPU-by-design and a Dawn box's GPU was ~1.25× slower
  anyway and would muddy the timing denominator.
- If the harness errors with `displaceHistory`/`logL`/`numIter`, you didn't pull — re-pull main.
- Commit messages end with `[ada]`.
