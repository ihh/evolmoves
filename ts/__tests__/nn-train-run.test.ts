/**
 * NN-kernel P2 — the offline training HARNESS (`ts/experiments/nn-train-run.ts`) reads SAVED files.
 *
 * Gates the file-round-trip glue the in-process integration test can't: the multi-record `--samples`
 * Stockholm parse, the sample-iteration reconstruction, and `trainFromFiles` end-to-end (chain → write
 * traj.jsonl + samples.stk → read back → reward-join → train). Offline / correctness-neutral.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { runMCMC } from '../mcmc-runner';
import { parseTreeAndMSA, historyToStockholm, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { makeTrajectoryLogger } from '../nn/shared/trajectory-logger';
import { readHistoryTrace, reconstructSampleIters, trainFromFiles } from '../experiments/nn-attach/train-run';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeTestHistory(): History {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'ACG'], ['b', 'AC-'], ['c', '-AC'], ['d', 'GAC'],
            ['e', '***'], ['f', '***'], ['g', '***'],
        ]),
        dnaAlphabet,
    ).history;
}

describe('nn-train-run — offline training from saved files', () => {
    test('reconstructSampleIters is the RAW loop-iter burnIn + k·thinning + (thinning−1) (2026-07-04 fix)', () => {
        expect(reconstructSampleIters(4, 10, 0)).toEqual([9, 19, 29, 39]);
        expect(reconstructSampleIters(3, 5, 100)).toEqual([104, 109, 114]);
        expect(reconstructSampleIters(0, 10, 0)).toEqual([]);
    });

    test('readHistoryTrace round-trips a multi-record Stockholm trace back to histories', () => {
        const h = makeTestHistory();
        const trace = historyToStockholm(h, dnaAlphabet) + historyToStockholm(h, dnaAlphabet);   // 2 records
        const histories = readHistoryTrace(trace, dnaAlphabet);
        expect(histories.length).toBe(2);
        for (const hh of histories) {
            // The tree survived the round-trip (same leaf count, same branch count).
            expect(hh.tree.size).toBe(h.tree.size);
            expect(hh.branchLength.size).toBe(h.branchLength.size);
        }
    });

    test('trainFromFiles: chain → traj.jsonl + samples.stk → read back → train a finite residual', async () => {
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-train-run-'));
        const jsonlPath = path.join(dir, 'traj.jsonl');
        const samplesPath = path.join(dir, 'samples.stk');
        const logger = makeTrajectoryLogger(jsonlPath);
        const recs: string[] = [];
        const thinning = 1, burnIn = 0;

        await runMCMC(makeTestHistory(), {
            seed: 777, numIterations: 140, params: dnaTKFParams(),
            reattachAttach: 'likelihood', reattachAttachBeta: 1, logTrajectory: true,
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 3, pruneGraft: 3, reattachMtm: 3 } as any,
            subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning, burnIn, logScaleBound: 0.1,
            skipSampledHistoriesStorage: true,
            onProposal: logger.onProposal as any,
            // Serialise each sampled state immediately (multi-record Stockholm, // per record).
            onSample: (h: History) => { recs.push(historyToStockholm(h, dnaAlphabet)); },
        } as any);
        await logger.close();   // deterministic flush before reading the file back
        fs.writeFileSync(samplesPath, recs.join(''));

        const res = trainFromFiles(jsonlPath, samplesPath, dnaAlphabet, { thinning, burnIn, lr: 0.05, epochs: 120 });
        expect(res.numSamples).toBe(140);                     // one record per iteration (onSample every iter)
        expect(res.numMoves).toBeGreaterThan(0);              // regraft moves were logged
        expect(res.weights.length).toBe(8);
        for (const wd of res.weights) expect(Number.isFinite(wd)).toBe(true);
        expect(Number.isFinite(res.rewardMean)).toBe(true);
        expect(res.featureSchema).toBe(3);
        // The written weights.json shape (what the deploy side loads).
        const outPath = path.join(dir, 'weights.json');
        fs.writeFileSync(outPath, JSON.stringify({ featureSchema: res.featureSchema, weights: res.weights }));
        const loaded = JSON.parse(fs.readFileSync(outPath, 'utf-8'));
        expect(loaded.weights.length).toBe(8);
        expect(loaded.featureSchema).toBe(3);

        fs.rmSync(dir, { recursive: true, force: true });
    }, 30000);   // a real chain + windowed-MSD + training is slow under full-suite worker contention
});
