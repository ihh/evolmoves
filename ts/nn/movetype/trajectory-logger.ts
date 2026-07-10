/**
 * Axis-A move-type trajectory logger (`doc/plans/nn-movetype-policy.md`, M-A1) — the offline training-data
 * sink for the class-head policy.  `makeMoveTypeLogger(path)` returns a `MCMCConfig.onMoveTypeSelection`
 * callback that, each iteration, appends ONE versioned JSONL row recording the canonical state features
 * ({@link import('./features').extractMoveTypeStateFeatures}), the chosen move CLASS, the class distribution
 * `log p(class|x)` the selection sampled from (fixed-weight marginal or policy), and whether the move was
 * accepted.  The per-sample REWARD (windowed-MSD mixing, `nn/shared/reward.ts`) is joined OFFLINE by iter —
 * the sink writes no reward, exactly like the axis-C candidate logger.
 *
 * Pure sink: off (callback unset) ⇒ zero cost, bit-identical chain.
 */
import * as fs from 'fs';
import type { MoveClass } from '../../moves/move-descriptor';
import type { History } from '../../history';
import { MOVETYPE_FEATURE_SCHEMA_VERSION } from './features';

/** What the runner passes to {@link import('../../mcmc-runner').MCMCConfig.onMoveTypeSelection}. */
export interface MoveTypeSelectionInfo {
    iter: number;
    moveType: string;
    accepted: boolean;
    /** The canonical state feature vector at the PRE-move history (what a deployed class residual consumes). */
    features: Float32Array;
    /** The CLASS of the chosen move (`undefined` for an unclassified move). */
    chosenClass: MoveClass | undefined;
    /** `log p(class | x)` over the active classes at the pre-move state (fixed-weight marginal, or the policy
     *  distribution when a `moveTypePolicy` is set) — the selection log-prob baseline REINFORCE needs. */
    classLogProbs: Map<string, number>;
    /** The PRE-move history (a reference).  Optional — used by the composite (Mamba) trainer, which re-assembles
     *  the state's PSWM-rows tensor to backprop the weight gradient.  The scalar JSONL logger ignores it. */
    history?: History;
}

/** One JSONL move-type trajectory row. */
export interface MoveTypeRow {
    v: 1;
    /** The frozen feature-schema version the featurizer/replay must agree on. */
    featureSchema: number;
    iter: number;
    moveType: string;
    accepted: boolean;
    chosenClass: string | null;
    /** The state feature vector (index-aligned with `MOVETYPE_FEATURE_NAMES_V1`). */
    features: number[];
    /** `log p(class|x)` per active class. */
    classLogProbs: Record<string, number>;
}

export interface MoveTypeLogger {
    /** Attach as `MCMCConfig.onMoveTypeSelection`. */
    onMoveTypeSelection: (info: MoveTypeSelectionInfo) => void;
    /** Flush + close the stream.  `await` before reading the file back. */
    close: () => Promise<void>;
    /** Rows written so far (tests / diagnostics). */
    count: () => number;
}

/** Build a JSONL move-type trajectory logger writing to `path` (truncates any existing file). */
export function makeMoveTypeLogger(path: string): MoveTypeLogger {
    const stream = fs.createWriteStream(path, { flags: 'w' });
    let written = 0;
    return {
        onMoveTypeSelection: (info) => {
            const row: MoveTypeRow = {
                v: 1,
                featureSchema: MOVETYPE_FEATURE_SCHEMA_VERSION,
                iter: info.iter,
                moveType: info.moveType,
                accepted: info.accepted,
                chosenClass: info.chosenClass ?? null,
                features: Array.from(info.features),
                classLogProbs: Object.fromEntries(info.classLogProbs),
            };
            stream.write(JSON.stringify(row) + '\n');
            written++;
        },
        close: () => new Promise<void>((resolve) => stream.end(() => resolve())),
        count: () => written,
    };
}

/** Offline reward join: attach a per-row reward, `rewardAtIter(row.iter)` (e.g. the windowed-MSD reward of the
 *  thinned sample covering that iter, `computeWindowedMSD(samples).reward`).  Pure — no I/O, no runner. */
export function attachMoveTypeRewards(
    rows: MoveTypeRow[], rewardAtIter: (iter: number) => number,
): (MoveTypeRow & { reward: number })[] {
    return rows.map(r => ({ ...r, reward: rewardAtIter(r.iter) }));
}
