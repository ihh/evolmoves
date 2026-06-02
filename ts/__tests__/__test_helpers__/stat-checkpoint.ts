/**
 * Shared helper for long-running stat-test files that want automatic
 * checkpointing.  Returns an `MCMCConfig` fragment to spread into the
 * test's runMCMC config:
 *
 *     const result = runMCMC(h0, {
 *         seed, numIterations, params, …,
 *         ...statCheckpointConfig('_stat_db_mixed_labeled_long', dnaAlphabet),
 *     });
 *
 * Snapshot path: `/tmp/stat-ckpt-<testName>.ckpt.json`.
 * Error snapshot path: `/tmp/stat-ckpt-<testName>.err.json`.
 * Snapshot interval defaults to `numIterations/10` and is set by the
 * caller via `numIterations`; if you call the helper before knowing
 * `numIterations`, leave `snapshotInterval` blank and runMCMC will only
 * write the error snapshot.
 */
import * as os from 'os';
import * as path from 'path';
import { Alphabet } from '../../sequence';

export function statCheckpointConfig(testName: string, alphabet: Alphabet, numIterations?: number) {
    const dir = os.tmpdir();
    const safe = testName.replace(/[^A-Za-z0-9_-]/g, '_');
    return {
        snapshotPath: path.join(dir, `stat-ckpt-${safe}.ckpt.json`),
        snapshotInterval: numIterations !== undefined
            ? Math.max(1, Math.floor(numIterations / 10))
            : 0,
        errorSnapshotPath: path.join(dir, `stat-ckpt-${safe}.err.json`),
        alphabet: [...alphabet],
    };
}
