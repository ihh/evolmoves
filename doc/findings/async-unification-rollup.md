# Sync→async unification rollup — state + precise remaining steps

_2026-06-09 · Lambda · branch `refactor/async-unification` (off green `main`)._
_User directive: eliminate all sync duplicates of async methods, drop the `Async`
suffix, everything async, migrate all tests. Decisions: TreeScaling/BranchSliding
→ mcmc.ts; likelihood async routed by `gpuPolicy` (no `useAsyncLikelihood`);
result shape = Option B (async runner gets a compat `.trace`, a true superset)._

## DONE (committed/staged on the branch)

- **mcmc.ts**: 11 sync twins deleted via `/tmp/del_fns.py` (a brace-matcher that
  handles object return types) — AlignNodes, logAlignNodesProb, SplitAndAlign,
  logSplitAndAlignProb(Decomposed), makeTKFLogLikelihood, AlignSubtree,
  AlignSubtreeRewindSplits, PruneGraftAlign, rewindIterStd, rewindIterDeg. Async
  twins renamed to base. `useAsyncLikelihood` eliminated (the unified async
  `makeTKFLogLikelihood` routes CPU/GPU via gpuPolicy). `PruneGraft` made async
  (+await). `TargetLogLikelihood` is now `(h)=>Promise<Real>`. `TreeScaling` +
  `BranchSliding` appended (canonical selections). tsc-clean, braces balanced.
- **mcmc-runner-async.ts**: `useAsyncLikelihood` fully stripped (field, doc,
  params, args, the PruneGraft swap, the evalLL branch). All twin names →base
  (runMCMC, resumeMCMC, MCMCConfig, MCMCResult, MoveType, tryAlignSubtree, etc.).
  `MCMCSnapshot` defined locally. Config fields renamed to the SYNC names the 55
  callers use: `numIter`→`numIterations`, `asExpansionProb`→`subtreeExpansionProb`.

## REMAINING (precise)

1. **Unified config = superset.** Add to `mcmc-runner-async.ts` MCMCConfig (sync
   fields the callers use, currently missing): `onIterStart?`, `referenceHistory?`
   (History), `strictMoves?` (accept+ignore — async always throws), and map
   `skipSampledHistoriesStorage?` to `!recordSampled`. Reconcile `onProposal`
   to the sync signature `(h_pre, h_proposed, iter, moveType, accepted,
   breakdown?, rngCallCountBefore?)`. Wire `onIterStart` into the loop.
2. **Result `.trace` (Option B).** Add an `MCMCTrace` interface + `trace` field to
   `MCMCResult`, populated at end of `runMCMC`. Field map (suite uses all of
   these; `.trace.treeDistance/alignmentDistance` are NOT used by the suite, only
   experiments — add them from `referenceHistory` for completeness, cheap):
   - `logLikelihood` ← `logLikelihoodThinned`
   - `acceptanceRates` ← `new Map(Object.entries(acceptanceCounts))`
   - `sampledHistories`, `burnInRecords`, `perIterMoveType`, `perIterAccepted`,
     `lengthCapRejections` ← existing fields
   - `totalSeqLength`/`maxSeqLength` ← compute per `sampledHistories[i]`
     (sum / max of `seqLen` values)
   - `wallClockMs` ← track `Date.now()-start` per thinned record
   - `errorCounts` ← `Map` of 0 per move type (async re-throws, never tallies)
   - `wallClockByMoveType` ← `Map` of zero `MoveWallStats` per move type
   - `treeDistance`/`alignmentDistance` ← from `referenceHistory` at thinning
     (RF + alignmentDistance); `[]`/0 when no reference.
3. **Delete sync `ts/mcmc-runner.ts`.** Move the still-imported types
   `MCMCMoveWeights`, `MCMCTrace`, `MoveWallStats` into the unified runner and
   export them (importers: mcmc-runner.test.ts, _stat_ergodicity, replica). Then
   `git mv ts/mcmc-runner-async.ts ts/mcmc-runner.ts`.
4. **Replica** (`replica-mcmc.ts` sync vs `replica-mcmc-async.ts`): same pattern —
   delete sync, rename async→base, fix imports/names. Update `replica-worker.ts`
   (`runMCMCAsync`, `AsyncMCMCConfig/Result`) + `replica-worker-pool.ts`.
5. **Global sed** across `ts/` (tests + experiments): `runMCMCAsync`→`runMCMC`,
   `resumeMCMCAsync`→`resumeMCMC`, `AsyncMCMCConfig`→`MCMCConfig`,
   `AsyncMCMCResult`→`MCMCResult`, `MoveTypeAsync`→`MoveType`; import paths
   `./mcmc-runner-async`→`./mcmc-runner`, `./replica-mcmc-async`→`./replica-mcmc`;
   `TreeScaling`/`BranchSliding` import source `./mcmc-runner`→`./mcmc`.
6. **Tests (~46 runMCMC callers).** Add `await` to `runMCMC`/`resumeMCMC` calls
   and make the enclosing `it(...)`/helpers `async`. The ~10 `.trace.`-using
   tests then work unchanged via the compat trace (step 2). Config works via the
   sync field names (step 1).
7. **Runner-helper canonicalization** (deferred from commit ce79b10): sort the
   rng-consuming node/branch selections in `tryAlignBranch` / `tryAlignNode` /
   `tryPruneGraftMove` (mirror SampleSubtree) so those moves bit-replay too.
8. **Suite green** → squash-friendly commits → merge.

The deleter `/tmp/del_fns.py` and config-diff files are ephemeral; the deleter
logic (brace-match skipping object return-types `): {…} {body}`) is the reusable
piece if more sync functions need removing.

## UPDATE — fast suite 571/578; the crux is `AlignSubtree`'s dropped breakdown

The async `AlignSubtree` was a SIMPLIFIED reimplementation, not a clean twin:
- Sync returned `[History, Real, AlignSubtreeBreakdown]` (20+ fields); async
  returned `[History, Real]` — the breakdown was DROPPED.
- The async also computes a DIFFERENT logHR: it SUBTRACTS `logProbSampledPathsFwd`
  (the LaTeX-correct factor); the sync left it out (the "suspected omission" the
  breakdown comment documents). So the async is the MORE CORRECT kernel — keep it.

Stat tests rely on the breakdown CRITICALLY (so do NOT rewrite to logHR):
`_stat_kernel_q_density{,_bimodal}` (logProbSampledPathsFwd / rewindLogHR /
logSampledPathsProbRev_usingPostRebuild / logTargetHistory{,Prime}),
`_stat_alignsubtree_hr_consistency` (logSampledPathsProbRev_usingPsi),
`_alignnodes_context_replay` (iterRecords / subtreeBranches / orderedLeaves),
`_rng_replay` (computeLogHRFromBreakdown).

**Restoration (moderate, sampler-core — do carefully):** the async rewind ALREADY
computes every per-iter `log_h1/log_h2/mid/align` (StdRewindIter/DegRewindIter);
it just doesn't collect them. So:
1. `AlignSubtreeRewindSplits` (async): also aggregate `iterRecords` + the six
   `sumLog_h_*` sums and RETURN them (extend the tuple; sync ref:
   `git show main:ts/mcmc.ts` ~AlignSubtreeRewindSplits return).
2. `AlignSubtree` (async): destructure them; compute
   `usingPsi = logSampledPathsProb(subtreeToRealign, rootNode, history_prime,
   sampledPaths, params)` (sampledPaths is in scope) and
   `usingPostRebuild = logSampledPathsProb(... postRebuildPaths ...)`; split the
   target into logTargetHistory{,Prime}; assemble subtreeBranchesArr /
   initialSampledPathsArr / nStdIters/nDegIters; build the breakdown; return
   `[history_prime, logHastingsRatio, breakdown]`. KEEP the async logHR (with the
   fwd subtraction — it's correct). `AlignSubtreeBreakdown` type still lives in
   mcmc.ts. Sync assembly ref: `git show main:ts/mcmc.ts` lines ~1620-1735.
3. Thread `breakdown` out through `tryAlignSubtree` → `MoveOutcome` → the runner's
   `onProposal(..., breakdown, rngCallCountBefore)` call (currently passes
   undefined) so `_rng_replay`/`_alignnodes_context_replay` capture it.

Other fast-suite stragglers (independent of the breakdown): CLI `--trace` writes
only a header (`result.sampledHistories` empty in the CLI path — investigate the
CLI config); replica `coldTrace.logLikelihood.length` 40 vs 20 (cold-chain
per-iter accumulation appears doubled — check the block accumulation).

Then: `npm run test:stat` validation pass (the 32 `_stat_/_ultrastat_` files are
migrated mechanically but UNVERIFIED; expect a few more await/breakdown fixes).

## DONE — breakdown restored + suite green (2026-06-09, commits 20acee7, 922d334)

**Breakdown restoration (the crux) — complete.**  The async `AlignSubtree` /
`AlignSubtreeRewindSplits` now collect `iterRecords` + the six `sumLog_h_*` sums +
the env-gated `_capturedInputs`, assemble the full `AlignSubtreeBreakdown`, and
return the 3-tuple `[history_prime, logHR, breakdown]` (ported verbatim from the
sync version that lived only in `main` git history — retrieved read-only via
`git show main:ts/mcmc.ts`, NOT reverted into the tree; the tree always had just
the one base-named async copy).  Threaded through `MoveOutcome.breakdown` →
runner `onProposal(..., outcome.breakdown, ...)`.  NOTE: while porting I found and
FIXED a latent sign flip in the async env-coords correction (`+= proposal −
proposalPrime`, opposite the LaTeX-faithful sync); with global envelopes (the test
regime) that branch is dead, so no currently-passing test changed — but the async
kernel's logHR is now byte-identical to the validated sync logHR.

**Validated:** `_stat_alignsubtree_hr_consistency` PASSES with `kernel == latex`
on every trial and `logP(post|h') ≤ 0` for 0/100 violators — i.e. the restored
breakdown's logHR is the LaTeX-correct value end-to-end.

**Fast suite GREEN: 583/583, 59/59 suites.**  The 5 remaining stragglers were:
- `integration.test.ts` — nested sync `runChain` helper had `await` (await-migration
  only touched `it`/`test` callbacks, not nested named helpers).
- 3× `cli.test.ts` — CLI config still used the OLD field names `numIter` /
  `asExpansionProb`; the unified runner reads `numIterations` / `subtreeExpansionProb`,
  so it ran 0 iterations → empty trace.  Fixed in `ts/cli/evolmoves.ts`.
- `replica-mcmc.test.ts` — `coldTrace.logLikelihood` projected the per-iter
  `logLikelihoods` (len = numIterations) instead of `logLikelihoodThinned`
  (len = numIterations/thinning).

**Stat-test migration — all 35 `_stat_/_ultrastat_` files now transform clean.**
Found the load-time `await`-in-sync-fn stragglers in seconds by running each file
through `@swc/core.transformSync` (NOT a 30-min serial jest run; the heuristic
grep has an object-return-type blind spot — `{` inside `Promise<{…}>` fools brace
matching).  10 files fixed: 2 q_density (helper fns `sampleProposalsFrom` /
`materializeKeyMatch` → async), + 8 more — `function` helpers (`runCase`,
`runChain`, `runChainDB`) → async+Promise; un-async'd `it`/`test.each` callbacks;
and the `_ultrastat_per_state_db` `runIsolatedChain` harness (now awaits both
`proposeFn` AND `logPi` — the latter is the async likelihood, previously stored a
Promise).  Also dropped a spurious `await makeTKFLogLikelihood(params)` (it's a
SYNC factory).  `_stat_m1_fixture_validation` needed a structural fix: its
describe-body `converged`/`disagree` ensembles moved into a `beforeAll` (a describe
body cannot await).

**Remaining:** run `npm run test:stat` (+ `test:ultrastat`) to confirm the
migrated files PASS at runtime, then merge `refactor/async-unification` → `main`.
Then: AnchorWalkLM/MN investigation; then NNI/NNIA topology mixing.
