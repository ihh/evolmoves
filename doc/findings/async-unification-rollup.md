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
