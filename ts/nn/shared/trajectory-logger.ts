/**
 * EvolBrew 0D — neural-proposal trajectory logger.
 *
 * `makeTrajectoryLogger(path)` returns an `onProposal` callback (the widened
 * `MCMCConfig.onProposal` shape) plus a `close()`.  For each reattach move that carried a
 * {@link import('../../../mcmc-runner').ReattachTrace} (only under `config.logTrajectory`, and
 * only for the likelihood-weighted policy), it appends ONE versioned JSONL row recording
 * the forward attachment selection: the candidate branches, their selection logits, and
 * the chosen index — enough for the offline replay ({@link import('../../experiments/nn-attach/replay')}) to
 * re-derive `selectionLogQ` and reconstruct the `∇log π_θ` inputs for the reward join.
 *
 * The logger is a pure SINK: it reads only what the kernel already computed (no rng, no
 * re-scoring), so enabling it never perturbs the chain.  Non-reattach moves and traceless
 * proposals write nothing.
 *
 * Usage — wired from the CLI's `--nn-log-trajectories <file.jsonl>` flag
 * (`ts/cli/evolmoves.ts`), which sets `logTrajectory: true` + this `onProposal` on the
 * single-chain runMCMC config and calls `close()` at run teardown.  Programmatic use:
 *   const { onProposal, close } = makeTrajectoryLogger('traj.jsonl');
 *   await runMCMC(h0, { ...cfg, logTrajectory: true, reattachAttach: 'likelihood', onProposal });
 *   close();
 */
import * as fs from 'fs';
import { History } from '../../history';
import { ReattachTrace, MoveType } from '../../mcmc-runner';
import { FEATURE_SCHEMA_VERSION, extractCandidateFeatures } from '../attach/features';

/** The on-disk row format.  `v` pins the ROW schema; `featureSchema` pins the FEATURE
 *  schema the offline reward join must match.  A v2 row is SELF-SUFFICIENT for offline
 *  training: it carries the per-candidate feature matrix (computed by the SAME
 *  `nn-features.extractCandidateFeatures` a deployed scorer would use), so the reward join
 *  needs only the row + the sample sequence, never a history replay. */
export interface TrajectoryRow {
    /** Row schema version (this file's format).  v2 added the `features` matrix. */
    v: 2;
    /** The frozen feature-schema version the featurizer/replay must agree on. */
    featureSchema: number;
    /** MCMC iteration index. */
    iter: number;
    /** Move type (always a reattach-family move when a trace is present). */
    moveType: string;
    /** Whether the proposal was accepted. */
    accepted: boolean;
    /** The move's full M-H log-acceptance ratio (may be undefined on a structural reject). */
    logHR: number | null;
    /** The pruned-from internal node. */
    j: number;
    /** The pruned subtree root. */
    x: number;
    /** Forward candidate target branches (canonical BranchKeys), enumeration order. */
    candBranches: number[];
    /** Per-candidate feature vector (K candidates × `FEATURE_DIM_V1` scalars; index-aligned
     *  with `candBranches`) — the frozen canonical inputs a learned residual `f_θ` consumes.
     *  Row `i` = `[sSubst, candidateBranchLen, pendantBranchLen, mergedBranchLen,
     *  xSubtreeLeafCount, graphDistJToL]` (see `FEATURE_NAMES_V1`). */
    features: number[][];
    /** Per-candidate forward selection logit (index-aligned with `candBranches`). */
    logWs: number[];
    /** Index (into `candBranches`) of the selected candidate. */
    chosenIdx: number;
}

export interface TrajectoryLogger {
    /** Attach as `MCMCConfig.onProposal`.  The trailing `reattachTrace` arg is the widened
     *  one; earlier args are ignored except iter/moveType/accepted/logHR. */
    onProposal: (
        h_pre: History, h_proposed: History | undefined,
        iter: number, moveType: MoveType, accepted: boolean,
        breakdown?: unknown, rngCallCountBefore?: number,
        logHR?: number, reattachTrace?: ReattachTrace,
    ) => void;
    /** Flush + close the underlying stream.  Resolves when the stream has FINISHED flushing to
     *  disk — `await` it before reading the file back (a fixed sleep is racy under load).  The CLI's
     *  un-awaited call is fine (the process drain flushes the buffered writes before exit). */
    close: () => Promise<void>;
    /** Number of rows written so far (for tests / diagnostics). */
    count: () => number;
}

/** Build a JSONL trajectory logger writing to `path` (truncates any existing file). */
export function makeTrajectoryLogger(path: string): TrajectoryLogger {
    const stream = fs.createWriteStream(path, { flags: 'w' });
    let written = 0;
    return {
        onProposal: (hPre, _hProp, iter, moveType, accepted, _breakdown, _rngBefore, logHR, reattachTrace) => {
            if (reattachTrace === undefined) return;  // non-reattach / traceless ⇒ nothing to log
            // Featurise each candidate against the PRE-move history `hPre` (the history the
            // forward selection scored against) with the frozen canonical featurizer — the
            // exact inputs a deployed `f_θ` residual would consume, so training == deployment.
            const t = reattachTrace;
            const features: number[][] = t.candBranches.map((_bk, i) => Array.from(
                extractCandidateFeatures({
                    history: hPre, j: t.j, x: t.x, l: t.candL[i], n: t.candN[i], sSubst: t.sSubst[i], setSSubst: t.sSubst,
                }),
            ));
            const row: TrajectoryRow = {
                v: 2,
                featureSchema: FEATURE_SCHEMA_VERSION,
                iter,
                moveType,
                accepted,
                logHR: logHR === undefined ? null : logHR,
                j: t.j,
                x: t.x,
                candBranches: t.candBranches.slice(),
                features,
                logWs: t.logWs.slice(),
                chosenIdx: t.chosenIdx,
            };
            stream.write(JSON.stringify(row) + '\n');
            written++;
        },
        // Resolve once the stream has finished flushing to disk (`stream.end(cb)` fires `cb` on
        // 'finish'), so a caller can deterministically read the file back without a racy sleep.
        close: () => new Promise<void>((resolve) => stream.end(resolve)),
        count: () => written,
    };
}
