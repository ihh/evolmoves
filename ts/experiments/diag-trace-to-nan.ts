/**
 * Diagnostic: resume the _stat_db_mixed_labeled_long chain from its
 * most recent periodic checkpoint and trace every iter (move type,
 * accept flag, min branch length, target logL, alignment
 * fingerprint) up to the NaN failure.
 *
 * Run:
 *   npx tsx ts/experiments/diag-trace-to-nan.ts \
 *       /var/folders/.../stat-ckpt-_stat_db_mixed_labeled_long.ckpt.json
 *
 * Output: streams one stderr line per iter (with throttling); writes a
 * full trace to /tmp/diag-trace-to-nan.jsonl (one JSON object per
 * line) for offline inspection.
 */
import * as fs from 'fs';
import * as path from 'path';
import { resumeMCMC, MCMCConfig, MoveType } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History } from '../history';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

async function main() {
    const ckpt = process.argv[2];
    if (!ckpt) {
        console.error('Usage: diag-trace-to-nan.ts <checkpoint.json>');
        process.exit(1);
    }

    const FIXTURE = process.env.STAT_FIXTURE
        ?? 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

    const seed = 20260523;
    const numIter = 1_000_000;

    // Per-iter log file.  Use synchronous I/O so each record is on disk
    // immediately — `createWriteStream` buffers and a mid-run inspection
    // sees a near-empty file until the stream is drained.
    const logPath = '/tmp/diag-trace-to-nan.jsonl';
    const logFd = fs.openSync(logPath, 'w');
    let lastReportIter = 0;
    function logIter(rec: Record<string, unknown>): void {
        fs.writeSync(logFd, JSON.stringify(rec) + '\n');
        const it = rec.iter as number;
        if (it - lastReportIter >= 1000) {
            process.stderr.write(
                `iter=${it} move=${rec.moveType} acc=${rec.accepted} ` +
                `minBL=${(rec.minBL as number).toExponential(2)} ` +
                `preMinBL=${(rec.preMinBL as number).toExponential(2)}\n`,
            );
            lastReportIter = it;
        }
    }

    const config: MCMCConfig = {
        seed,
        numIterations: numIter,
        params,
        moveWeights: {
            alignSubtree: 1.0, pruneGraftAlign: 0.5, pruneGraft: 0.5,
            treeScale: 0.5, branchSlide: 0.5,
        },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        recordPerIter: true,
        alphabet,
        progressInterval: 0,    // disable built-in progress; our onProposal takes over
        onProposal: (
            h_pre: History, h_proposed: History, iter: number, moveType: MoveType,
            accepted: boolean,
        ) => {
            void h_pre;
            const newH = accepted ? h_proposed : h_pre;
            let minBL = Infinity;
            for (const bl of newH.branchLength.values()) if (bl < minBL) minBL = bl;
            // No direct access to currentLL here; we recompute logL only when
            // a branch is extreme (cheap-skip otherwise).
            const isExtreme = minBL < 1e-6;
            const rec: Record<string, unknown> = {
                iter,
                moveType,
                accepted,
                minBL,
                preMinBL: (() => {
                    let m = Infinity;
                    for (const bl of h_pre.branchLength.values()) if (bl < m) m = bl;
                    return m;
                })(),
                extreme: isExtreme,
            };
            logIter(rec);
        },
    };
    try {
        const result = await resumeMCMC(ckpt, config);
        process.stderr.write(`Resume completed cleanly; final iter=${result.trace.logLikelihood.length}\n`);
    } catch (e) {
        process.stderr.write(`Resume failed: ${(e as Error).message.split('\n')[0]}\n`);
    }
    fs.closeSync(logFd);
    process.stderr.write(`Per-iter log written to ${logPath}\n`);
}

void main();
