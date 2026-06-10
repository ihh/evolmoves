/**
 * Diagnostic: run the _stat_db_mixed_labeled_long chain from iter 0
 * and identify the iteration at which the chain first enters the
 * singular branch-length regime (minBL < 1e-7), the move that drove
 * the entry, and the chain trajectory across each order-of-magnitude
 * threshold below that.
 *
 * Output: writes a JSONL log with three classes of record to
 * /tmp/diag-first-singular.jsonl (synchronously, no buffering):
 *   - "threshold-cross"   first time minBL crosses each of {1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13}
 *   - "big-drop"          any iter where minBL drops by ≥ 10× in one step
 *   - "recover"           any iter where minBL grows by ≥ 10× in one step
 * Run:
 *   npx tsx ts/experiments/diag-find-first-singular.ts [maxIter]
 */
import * as fs from 'fs';
import * as path from 'path';
import { runMCMC, MCMCConfig, MoveType } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';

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

function minBranch(h: History): number {
    let m = Infinity;
    for (const bl of h.branchLength.values()) if (bl < m) m = bl;
    return m;
}

async function main() {
    const maxIter = parseInt(process.argv[2] ?? '100000', 10);

    const FIXTURE = process.env.STAT_FIXTURE
        ?? 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;

    const logPath = '/tmp/diag-first-singular.jsonl';
    const logFd = fs.openSync(logPath, 'w');
    function logRec(rec: Record<string, unknown>): void {
        fs.writeSync(logFd, JSON.stringify(rec) + '\n');
    }

    const thresholds = [1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13];
    const crossedThreshold = new Set<number>();
    let lastMinBL = minBranch(h0);

    const config: MCMCConfig = {
        seed: 20260523,
        numIterations: maxIter,
        params,
        moveWeights: {
            alignSubtree: 1.0, pruneGraftAlign: 0.5, pruneGraft: 0.5,
            treeScale: 0.5, branchSlide: 0.5,
        },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: maxIter, // we don't care about samples, only events
        burnIn: 0,
        logScaleBound: 0.5,
        progressInterval: 10000,
        progressLabel: 'diag-first-singular',
        skipSampledHistoriesStorage: true,
        // Use onSample (fires every iter, including treeScale / branchSlide)
        // instead of onProposal (which doesn't fire for those moves because
        // their result skips the `proposed` field).
        onSample: (
            h: History, iter: number, moveType: MoveType, accepted: boolean,
        ) => {
            const newMin = minBranch(h);
            // Threshold crossings (descending only — the interesting direction).
            for (const t of thresholds) {
                if (!crossedThreshold.has(t) && newMin < t) {
                    crossedThreshold.add(t);
                    logRec({
                        kind: 'threshold-cross', threshold: t,
                        iter, moveType, accepted,
                        minBL: newMin, preMinBL: lastMinBL,
                    });
                }
            }
            // ≥ 10× change in either direction.
            if (Number.isFinite(lastMinBL) && Number.isFinite(newMin)) {
                if (newMin > 0 && lastMinBL > 0) {
                    const ratio = newMin / lastMinBL;
                    if (ratio < 0.1) {
                        logRec({
                            kind: 'big-drop', iter, moveType, accepted,
                            minBL: newMin, preMinBL: lastMinBL, ratio,
                        });
                    } else if (ratio > 10) {
                        logRec({
                            kind: 'recover', iter, moveType, accepted,
                            minBL: newMin, preMinBL: lastMinBL, ratio,
                        });
                    }
                }
            }
            lastMinBL = newMin;
        },
    };
    try {
        await runMCMC(h0, config);
        process.stderr.write(`Ran ${maxIter} iter cleanly.\n`);
    } catch (e) {
        process.stderr.write(`Failed at iter (unknown): ${(e as Error).message.split('\n')[0]}\n`);
    }
    fs.closeSync(logFd);
    process.stderr.write(`Log written to ${logPath}\n`);
}

await main();
