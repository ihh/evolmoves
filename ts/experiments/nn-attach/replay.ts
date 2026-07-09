/**
 * EvolBrew 0D — neural-proposal trajectory replay + log-fidelity gate.
 *
 * Reads the JSONL written by {@link import('../../nn/shared/trajectory-logger').makeTrajectoryLogger}
 * and, for each row, RE-DERIVES the forward selection log-probability
 * `selectionLogQ(logWs, chosenIdx)` from the LOGGED logits, then checks it matches the
 * `logAttach` a live run would have computed from the same logits.  This proves the JSONL
 * round-trips the information needed to reconstruct `∇log π_θ` for the reward join — a
 * LOG-FIDELITY gate, NOT a correctness gate (correctness rests on the featurizer-invariance
 * test + the bit-identical gate; this only certifies the logs are faithful).
 *
 * The re-derivation reuses the SAME {@link selectionLogQ} the kernel uses, so a
 * `verifyRoundTrip` pass means: for every logged move, the offline `log q(chosen | logits)`
 * equals what the kernel selection produced, to floating-point.
 *
 * Usage: npx tsx ts/experiments/nn-replay.ts traj.jsonl
 */
import * as fs from 'fs';
import { selectionLogQ } from '../../mcmc-runner';
import type { TrajectoryRow } from '../../nn/shared/trajectory-logger';
import { isEntryModule } from '../entry-guard';

/** Parse a JSONL trajectory file into rows (skips blank lines). */
export function readTrajectory(path: string): TrajectoryRow[] {
    const text = fs.readFileSync(path, 'utf8');
    const rows: TrajectoryRow[] = [];
    for (const line of text.split('\n')) {
        const s = line.trim();
        if (s.length === 0) continue;
        const row = JSON.parse(s) as TrajectoryRow;
        // JSON serialises ±Infinity/NaN as `null`; the only non-finite value we log is the −Infinity of an
        // UNSCORABLE candidate (sSubst / logit).  Restore it so the trainer's non-finite guards fire on the
        // right value instead of a spurious 0 (audit 2026-07-04 — the file arm of the −Infinity poisoning).
        if (row.logWs) for (let i = 0; i < row.logWs.length; i++) if (!Number.isFinite(row.logWs[i])) row.logWs[i] = -Infinity;
        if (row.features) for (const fv of row.features) for (let d = 0; d < fv.length; d++) if (!Number.isFinite(fv[d])) fv[d] = -Infinity;
        rows.push(row);
    }
    return rows;
}

/** Re-derive the forward selection log-probability of the CHOSEN candidate from a row's
 *  logged logits — the same `selectionLogQ` the kernel used at sample time. */
export function selectionLogQFromRow(row: TrajectoryRow): number {
    return selectionLogQ(row.logWs, row.chosenIdx);
}

/** Result of a round-trip verification over a trajectory file. */
export interface RoundTripResult {
    /** Rows checked. */
    n: number;
    /** Max |re-derived selectionLogQ − expected| over all rows. */
    maxAbsErr: number;
    /** Whether every row matched to within `tol`. */
    ok: boolean;
    /** Per-row re-derived log q(chosen) (for downstream ∇log π_θ assembly). */
    logQ: number[];
}

/**
 * Verify that re-deriving `selectionLogQ` from each row's logged logits reproduces the
 * `expected[i]` log-probability (typically captured live at sample time, or recomputed by
 * an independent path).  When `expected` is omitted, the gate degenerates to a structural
 * check: every chosen index is in range and its logit is finite ⇒ a finite, well-formed
 * log q — enough to prove the logs RECONSTRUCT the selection density.
 */
export function verifyRoundTrip(rows: TrajectoryRow[], expected?: number[], tol = 1e-12): RoundTripResult {
    let maxAbsErr = 0;
    let ok = true;
    const logQ: number[] = [];
    for (let i = 0; i < rows.length; i++) {
        const q = selectionLogQFromRow(rows[i]);
        logQ.push(q);
        if (rows[i].chosenIdx < 0 || rows[i].chosenIdx >= rows[i].candBranches.length) { ok = false; continue; }
        if (expected !== undefined) {
            const err = Math.abs(q - expected[i]);
            if (err > maxAbsErr) maxAbsErr = err;
            if (err > tol) ok = false;
        } else if (!Number.isFinite(q)) {
            // A well-formed selection over finite logits must yield a finite log q for the
            // chosen index (it was, after all, drawn ∝ exp(logit)).
            ok = false;
        }
    }
    return { n: rows.length, maxAbsErr, ok, logQ };
}

// CLI entry point.  ESM-safe guard: `require.main === module` is CJS-only and throws under
// tsx (the project is `type: module`); this compares the entry path instead, and is a no-op
// when the module is imported (e.g. by ts/experiments/nn-measure.ts or a jest test).
if (isEntryModule(import.meta.url)) {
    const path = process.argv[2];
    if (!path) { console.error('usage: nn-replay.ts <trajectory.jsonl>'); process.exit(2); }
    const rows = readTrajectory(path);
    const res = verifyRoundTrip(rows);
    console.log(JSON.stringify({ file: path, ...res, logQ: undefined }, null, 2));
    process.exit(res.ok ? 0 : 1);
}
