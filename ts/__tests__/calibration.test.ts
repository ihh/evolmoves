/**
 * F3.3 node-age (MRCA) calibration density (`\secref{nodecalibration}`, `\eqref{eq:nodeagecalibration}`).
 * The offset+family density per family, the offset floor, and the term reading `t_MRCA(S)` +
 * binding `S` monophyletic.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { calibrationLogDensity, nodeAgeCalibrationTerm } from '../timetree/calibration';

const LOG_2PI = Math.log(2 * Math.PI);

describe('calibrationLogDensity (offset + family, \\eqref{eq:nodeagecalibration})', () => {
    it('lognormal on (age − offset)', () => {
        const M = 0.2, S = 0.5, o = 0.3, age = 1.3, y = age - o;
        const expected = -0.5 * LOG_2PI - Math.log(y) - Math.log(S) - 0.5 * ((Math.log(y) - M) / S) ** 2;
        expect(calibrationLogDensity(age, o, { kind: 'lognormal', logMean: M, logSd: S })).toBeCloseTo(expected, 12);
    });
    it('exponential on (age − offset)', () => {
        const mu = 2.0, o = 0.5, age = 1.5;
        expect(calibrationLogDensity(age, o, { kind: 'exponential', mean: mu })).toBeCloseTo(-Math.log(mu) - (age - o) / mu, 12);
    });
    it('gamma on (age − offset)', () => {
        const shape = 3, rate = 2, o = 0.1, age = 0.9, y = age - o;
        const expected = shape * Math.log(rate) - Math.log(2 /*Γ(3)=2!*/) + (shape - 1) * Math.log(y) - rate * y;
        expect(calibrationLogDensity(age, o, { kind: 'gamma', shape, rate })).toBeCloseTo(expected, 9);
    });
    it('uniform on [offset, offset+width]', () => {
        const w = 2.0, o = 1.0;
        expect(calibrationLogDensity(2.0, o, { kind: 'uniform', width: w })).toBeCloseTo(-Math.log(w), 12);
        expect(calibrationLogDensity(0.5, o, { kind: 'uniform', width: w })).toBe(-Infinity); // below offset
        expect(calibrationLogDensity(3.5, o, { kind: 'uniform', width: w })).toBe(-Infinity); // above offset+width
    });
    it('normal scores the age directly (offset absorbed)', () => {
        const mean = 1.0, sd = 0.4, age = 0.7;
        const expected = -0.5 * LOG_2PI - Math.log(sd) - 0.5 * ((age - mean) / sd) ** 2;
        expect(calibrationLogDensity(age, 999 /*ignored*/, { kind: 'normal', mean, sd })).toBeCloseTo(expected, 12);
    });
    it('hard floor: −∞ below the offset (non-normal families)', () => {
        expect(calibrationLogDensity(0.2, 0.5, { kind: 'lognormal', logMean: 0, logSd: 1 })).toBe(-Infinity);
        expect(calibrationLogDensity(0.2, 0.5, { kind: 'exponential', mean: 1 })).toBe(-Infinity);
        expect(calibrationLogDensity(0.2, 0.5, { kind: 'gamma', shape: 2, rate: 1 })).toBe(-Infinity);
    });
});

// 3-leaf timed tree: leaves 0,1,2 (A,B,C) at 0; node 3=MRCA(A,B) at 0.5; root 4 at 1.0.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4),
]);
const root: Node = 4;
const nodeTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);

function historyWithNames(): History {
    const nameToNode = new Map<string, number>([['A', 0], ['B', 1], ['C', 2]]);
    const nodeToName = new Map<number, string>([[0, 'A'], [1, 'B'], [2, 'C']]);
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName, nameToNode }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
    ]);
    return { history: historyWithNames(), extra };
}

describe('nodeAgeCalibrationTerm (F3.3)', () => {
    it('scores the calibration density at t_MRCA(S) (age 0.5)', () => {
        const term = nodeAgeCalibrationTerm({ taxa: ['A', 'B'], family: { kind: 'exponential', mean: 1 } });
        expect(term.logProb(mode2State())).toBeCloseTo(-Math.log(1) - 0.5, 12);   // Exp(1) at y=0.5
        expect(term.providesTimeCalibration).toBe(true);
        expect(term.attachmentPolicy?.candidateFilter).toBeDefined();
    });
    it('offset floor: −∞ when the MRCA age is below the offset', () => {
        const term = nodeAgeCalibrationTerm({ taxa: ['A', 'B'], offset: 0.8, family: { kind: 'exponential', mean: 1 } });
        expect(term.logProb(mode2State())).toBe(-Infinity);   // age 0.5 < offset 0.8
    });
    it('binds S monophyletic: −∞ when the calibrated set is not a clade', () => {
        // {A,C} = {0,2}: MRCA is the root (subtends B too) ⇒ not a clade ⇒ ill-defined age.
        const term = nodeAgeCalibrationTerm({ taxa: ['A', 'C'], family: { kind: 'exponential', mean: 1 } });
        expect(term.logProb(mode2State())).toBe(-Infinity);
    });
    it('requires ≥2 taxa and a non-negative offset', () => {
        expect(() => nodeAgeCalibrationTerm({ taxa: ['A'], family: { kind: 'exponential', mean: 1 } })).toThrow(/≥2 taxa/);
        expect(() => nodeAgeCalibrationTerm({ taxa: ['A', 'B'], offset: -1, family: { kind: 'exponential', mean: 1 } })).toThrow(/offset/);
    });
    it('throws without Mode-2 node times', () => {
        const term = nodeAgeCalibrationTerm({ taxa: ['A', 'B'], family: { kind: 'exponential', mean: 1 } });
        const noTimes: ChainState = { history: historyWithNames(), extra: new Map() };
        expect(() => term.logProb(noTimes)).toThrow(/Mode 2/);
    });
});
