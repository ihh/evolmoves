/**
 * F3 increment 2 — Mode-2 chain-start validation in the runner
 * (\secref{timetree}, \secref{calibration}).
 *
 * Two layers:
 *  - `validateCalibrationMandate` directly: the four rate–time calibration
 *    sources (tip dates / node-age prior / overall-rate prior / informative
 *    tree prior), and the rejection when none is present.
 *  - `runMCMC` wiring: a Mode-2 config resolves its mode, enforces the
 *    calibration mandate, then hits the temporary "not yet runnable" guard
 *    (the node-time/clock moves land in increment 3); Mode 1 is unaffected.
 */
import { makeBranchKey, BranchKey, Node, Tree, GetTreeNodes, degree } from '../tree';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import {
    validateCalibrationMandate, nodeTimesStateSlot, clockRatesStateSlot,
    rootStateSlot, branchLengthsStateSlot,
} from '../tree-state';
import { constantCoalescentTerm } from '../timetree/coalescent';
import { strictClockTerm } from '../timetree/clocks';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

// 3-leaf timed fixture for the direct validator tests.
const tree3: Tree = new Set<BranchKey>([
    makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4),
]);
const contempTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
function clockRatesAllOne(t: Tree): Map<BranchKey, number> {
    const m = new Map<BranchKey, number>();
    for (const bk of t) m.set(bk, 1.0);
    return m;
}
function mode2Extra(nodeTimes: Map<Node, number>, root: Node, t: Tree): Map<string, StateSlot> {
    return new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRatesAllOne(t))],
        ['tree.root', rootStateSlot(root)],
    ]);
}

describe('validateCalibrationMandate (\\secref{calibration})', () => {
    it('passes with a constant-Ne coalescent (informative tree prior, source 4)', () => {
        expect(() => validateCalibrationMandate([constantCoalescentTerm()], mode2Extra(contempTimes, 4, tree3), tree3)).not.toThrow();
    });

    it('passes with a strict clock (overall-rate prior, source 3)', () => {
        expect(() => validateCalibrationMandate([strictClockTerm()], mode2Extra(contempTimes, 4, tree3), tree3)).not.toThrow();
    });

    it('passes with tip dates (a nonzero leaf age, source 1) even with no calibration term', () => {
        const tipDated = new Map(contempTimes);
        tipDated.set(2, 0.3); // leaf 2 sampled 0.3 after the others
        expect(() => validateCalibrationMandate([], mode2Extra(tipDated, 4, tree3), tree3)).not.toThrow();
    });

    it('throws when no calibration source is present (contemporaneous tips, no term)', () => {
        expect(() => validateCalibrationMandate([], mode2Extra(contempTimes, 4, tree3), tree3)).toThrow(/calibration source/);
    });

    it('a term with providesTimeCalibration !== true does not satisfy the mandate', () => {
        expect(() => validateCalibrationMandate(
            [{ providesTimeCalibration: false }, {}], mode2Extra(contempTimes, 4, tree3), tree3,
        )).toThrow(/calibration source/);
    });
});

describe('runMCMC Mode-2 gate (F3 increment 2)', () => {
    const alphabet: Alphabet = ['0', '1'];
    const newick = '((A:0.1,B:0.1)P:0.1,C:0.1)R;';
    const h0 = parseTreeAndMSA(
        newick,
        new Map([['A', '01'], ['B', '01'], ['C', '01'], ['P', '**'], ['R', '**']] as any),
        alphabet,
    ).history;
    const params = dnaParams(0.08, 0.11, 0.37, alphabet);

    // Build Mode-2 slots referencing the PARSED tree's real node ids.
    function mode2SlotsForH0(opts: { withNe?: boolean } = {}): Map<string, StateSlot> {
        const nodes = [...GetTreeNodes(h0.tree)].sort((a, b) => a - b);
        const root = Math.max(...nodes);
        const nodeTimes = new Map<Node, number>();
        let age = 0.5;
        for (const n of nodes) {
            if (degree(n, h0.tree) <= 1) nodeTimes.set(n, 0); // contemporaneous leaf
            else { nodeTimes.set(n, age); age += 0.5; }
        }
        const m = mode2Extra(nodeTimes, root, h0.tree);
        if (opts.withNe) m.set('coalescent.Ne', { kind: 'RealArray', value: [1.0] });
        return m;
    }

    const baseCfg = {
        seed: 20260617, params, bandWidth: Infinity, thinning: 1, burnIn: 0,
        skipSampledHistoriesStorage: true,
        moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
    };

    it('calibrated Mode-2 config passes validation, then hits the not-yet-runnable guard', async () => {
        await expect(runMCMC(h0, {
            ...baseCfg, numIterations: 4, resumeExtra: mode2SlotsForH0({ withNe: true }),
            priorTerms: [constantCoalescentTerm()],
        } as any)).rejects.toThrow(/not yet runnable/);
    });

    it('uncalibrated Mode-2 config is rejected by the calibration mandate', async () => {
        await expect(runMCMC(h0, {
            ...baseCfg, numIterations: 4, resumeExtra: mode2SlotsForH0(), priorTerms: [],
        } as any)).rejects.toThrow(/calibration source/);
    });

    it('mixed Mode-1 + Mode-2 slots are rejected as a mode conflict', async () => {
        const mixed = mode2SlotsForH0({ withNe: true });
        mixed.set('tree.branchLengths', branchLengthsStateSlot(h0.branchLength));
        await expect(runMCMC(h0, {
            ...baseCfg, numIterations: 4, resumeExtra: mixed, priorTerms: [constantCoalescentTerm()],
        } as any)).rejects.toThrow(/mode conflict/);
    });

    it('Mode-1 chain runs unaffected by the gate', async () => {
        const res = await runMCMC(h0, { ...baseCfg, numIterations: 5 } as any);
        expect(res).toBeDefined();
        expect(res.acceptanceCounts).toBeDefined();
    });
});
