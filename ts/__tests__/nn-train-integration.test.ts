/**
 * NN-kernel P2 — the offline training loop, end-to-end on a REAL chain (log → reward-join → train).
 *
 * This is the integration gate that the shipped pieces actually COMPOSE: a real likelihood-policy
 * chain is run with trajectory logging on; its v2 rows are read back through the real logger + reader;
 * a backward-windowed-MSD reward is assembled over the sampled state sequence and joined onto the moves;
 * and REINFORCE fits the linear residual. It is OFFLINE + correctness-neutral (nothing here touches
 * acceptance). The gate is the PLUMBING (interfaces line up, finite outputs, gradient ascends), NOT a
 * learning OUTCOME — with only one action's reward observed per move (no counterfactual sibling rewards)
 * a reward-improvement claim isn't computable from the logs; the surrogate objective it ascends is.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { runMCMC } from '../mcmc-runner';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { makeTrajectoryLogger } from '../nn/shared/trajectory-logger';
import { readTrajectory } from '../experiments/nn-attach/replay';
import { computeWindowedMSD } from '../nn/shared/reward';
import { examplesFromRows, perMoveRewards, trainReinforce } from '../nn/attach/train';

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

describe('nn-train — end-to-end training loop on a real chain (log → reward-join → train)', () => {
    test('a logged likelihood-policy chain trains a finite linear residual; the objective ascends', async () => {
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-train-int-'));
        const jsonlPath = path.join(dir, 'traj.jsonl');
        const logger = makeTrajectoryLogger(jsonlPath);
        const samples: History[] = [];
        const sampleIters: number[] = [];

        await runMCMC(makeTestHistory(), {
            seed: 314159,
            numIterations: 160,
            params: dnaTKFParams(),
            reattachAttach: 'likelihood',
            reattachAttachBeta: 1,
            logTrajectory: true,
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 3, pruneGraft: 3, reattachMtm: 3 } as any,
            subtreeExpansionProb: 0.5,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.1,
            skipSampledHistoriesStorage: true,
            onProposal: logger.onProposal as any,
            onSample: (h: History, iter: number) => { samples.push(h); sampleIters.push(iter); },
        } as any);

        await logger.close();   // deterministic flush before reading the file back

        // --- Read the logged rows + assemble the reward join. ---
        const rows = readTrajectory(jsonlPath);
        expect(rows.length).toBeGreaterThan(0);               // regraft moves fired + were logged
        expect(samples.length).toBe(160);                     // onSample fires every iteration

        const { reward } = computeWindowedMSD(samples, { window: 8 });
        expect(reward.length).toBe(samples.length);
        const rowRewards = perMoveRewards(rows.map((r) => r.iter), reward, sampleIters);
        expect(rowRewards.length).toBe(rows.length);
        for (const rw of rowRewards) expect(Number.isFinite(rw)).toBe(true);

        // --- The rows are self-sufficient training examples (features line up with candidates). ---
        const examples = examplesFromRows(rows, rowRewards);
        expect(examples.length).toBe(rows.length);
        for (const ex of examples) {
            const K = ex.features.length;
            expect(ex.baseLogits.length).toBe(K);
            for (const fv of ex.features) expect(fv.length).toBe(8);
            expect(ex.chosenIdx).toBeGreaterThanOrEqual(0);
            expect(ex.chosenIdx).toBeLessThan(K);
        }

        // --- Train: the fitted residual is finite, 6-dim; the surrogate objective ascends. ---
        const { w, objectiveTrace } = trainReinforce(examples, { lr: 0.05, epochs: 150 });
        expect(w.length).toBe(8);
        for (const wd of w) expect(Number.isFinite(wd)).toBe(true);
        expect(objectiveTrace.length).toBe(150);
        for (const o of objectiveTrace) expect(Number.isFinite(o)).toBe(true);
        // Full-batch gradient ASCENT on the fixed surrogate ⇒ net non-decreasing over training.
        expect(objectiveTrace[objectiveTrace.length - 1]).toBeGreaterThanOrEqual(objectiveTrace[0] - 1e-9);

        // --- Zero epochs ⇒ the base policy exactly (weights untouched). ---
        const { w: w0 } = trainReinforce(examples, { epochs: 0 });
        for (const wd of w0) expect(wd).toBe(0);

        fs.rmSync(dir, { recursive: true, force: true });
    }, 30000);   // a real chain + windowed-MSD + training is slow under full-suite worker contention
});
