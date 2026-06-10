/**
 * Shared helper for long-running stat-test files that want automatic
 * checkpointing.  Returns an `MCMCConfig` fragment to spread into the
 * test's runMCMC config:
 *
 *     const result = await runMCMC(h0, {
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
import * as fs from 'fs';
import { Alphabet } from '../../sequence';
import { History } from '../../history';
import { MCMCConfig, MCMCResult, runMCMC, resumeMCMC } from '../../mcmc-runner';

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

/**
 * Run-or-resume helper for long stat tests.  Checks for a periodic checkpoint
 * at `config.snapshotPath`; if present and the recorded numIterations matches,
 * resumes from it via `resumeMCMC` instead of starting fresh from `h0`.
 *
 * Always use this in long stat tests instead of bare `runMCMC` — kills and
 * restarts (manual or accidental) then survive transparently without losing
 * progress.
 */
export async function runOrResumeMCMC(h0: History, config: MCMCConfig): Promise<MCMCResult> {
    const snap = config.snapshotPath;
    if (snap && fs.existsSync(snap)) {
        const raw = JSON.parse(fs.readFileSync(snap, 'utf-8'));
        const snapIter: number = typeof raw.iter === 'number' ? raw.iter : -1;
        const want = config.numIterations;
        // Only resume if the checkpoint is meaningful (mid-run) and matches
        // the target iteration count.  A finished checkpoint (iter+1 >= want)
        // would start a no-op resume; better to surface that to the caller.
        if (snapIter >= 0 && snapIter + 1 < want) {
            process.stderr.write(
                `[${snap ? path.basename(snap).replace(/^stat-ckpt-(.+)\.ckpt\.json$/, '$1') : 'stat-test'}] resuming from checkpoint ${snap} at iter ${snapIter + 1}/${want}\n`);
            return await resumeMCMC(snap, config);
        }
        process.stderr.write(
            `[${snap ? path.basename(snap).replace(/^stat-ckpt-(.+)\.ckpt\.json$/, '$1') : 'stat-test'}] ignoring stale checkpoint at ${snap} (iter=${snapIter}, want numIter=${want})\n`);
    }
    return await runMCMC(h0, config);
}
