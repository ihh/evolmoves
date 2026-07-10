/**
 * F3.5 sampled tip-date uncertainty — unit tests for the leaf-age prior + bounded slide move
 * (`ts/timetree/tip-dates.ts`).  Covers: the prior log-densities + support, the family scale,
 * the SYMMETRIC-proposal `logHR = 0`, the time-order (tip < parent) self-reject, the term
 * `logProb` (incl. −∞ outside support), the OPT-IN no-op (empty specs ⇒ inert), and the
 * non-leaf validation throw.  The DB gate is `_stat_db_tip_date.test.ts`.
 */
import { makeBranchKey, BranchKey, Node, Tree, degree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, nodeTimesFromState } from '../tree-state';
import {
    leafAgeLogDensity, leafAgeFamilyScale, tipDateSlideOp, tipDatePriorTerm,
    validateTipDateSpecs, TipDateSpec, LeafAgePriorFamily,
} from '../timetree/tip-dates';

// 3-leaf tree ((A,B)P, C)R.  A,B at 0; C (the uncertain tip) at age tC; internals P, R.
const A = 0, B = 1, C = 2, P = 3, R = 4;
const tree: Tree = new Set<BranchKey>([makeBranchKey(A, P), makeBranchKey(B, P), makeBranchKey(P, R), makeBranchKey(C, R)]);

function stateOf(tC: number, tP = 0.6, tR = 1.2): ChainState {
    const nodeTimes = new Map<Node, number>([[A, 0], [B, 0], [C, tC], [P, tP], [R, tR]]);
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(R)],
    ]);
    const history: History = {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
    return { history, extra };
}

/** A deterministic RNG feeding a fixed queue (then cycling) — lets us drive the move to a
 *  specific proposed age. */
function queueRng(vals: number[]): () => number {
    let i = 0;
    return () => vals[(i++) % vals.length];
}

describe('tip-date uncertainty: leaf-age prior', () => {
    it('uniform log-density: −log(hi−lo) inside, −∞ outside', () => {
        const fam: LeafAgePriorFamily = { kind: 'uniform', lo: 0.2, hi: 1.0 };
        expect(leafAgeLogDensity(fam, 0.5)).toBeCloseTo(-Math.log(0.8), 12);
        expect(leafAgeLogDensity(fam, 0.2)).toBeCloseTo(-Math.log(0.8), 12); // closed endpoints
        expect(leafAgeLogDensity(fam, 0.1)).toBe(-Infinity);
        expect(leafAgeLogDensity(fam, 1.1)).toBe(-Infinity);
        expect(leafAgeLogDensity(fam, NaN)).toBe(-Infinity);
    });
    it('normal log-density matches the Gaussian pdf', () => {
        const fam: LeafAgePriorFamily = { kind: 'normal', mean: 0.5, sd: 0.25 };
        const z = (0.7 - 0.5) / 0.25;
        const expected = -0.5 * Math.log(2 * Math.PI) - Math.log(0.25) - 0.5 * z * z;
        expect(leafAgeLogDensity(fam, 0.7)).toBeCloseTo(expected, 12);
    });
    it('family scale: uniform half-width, normal 2σ', () => {
        expect(leafAgeFamilyScale({ kind: 'uniform', lo: 0.2, hi: 1.0 })).toBeCloseTo(0.4, 12);
        expect(leafAgeFamilyScale({ kind: 'normal', mean: 0, sd: 0.3 })).toBeCloseTo(0.6, 12);
    });
});

describe('tip-date uncertainty: bounded slide move', () => {
    const specs: TipDateSpec[] = [{ node: C, name: 'C', family: { kind: 'uniform', lo: 0.0, hi: 10.0 } }]; // scale = 5

    it('a valid (in-order) proposal is symmetric: logHR = 0 and the age moves', () => {
        const op = tipDateSlideOp(specs, { windowScale: 1 });
        // rng #1 → spec index 0; rng #2 = 0.5 → step (0.5*2−1)*W = 0 ⇒ tNew ≈ tC (well below parent tR).
        const st = stateOf(0.5);
        const { proposed, logHR } = op.propose(st, queueRng([0.0, 0.5]));
        expect(logHR).toBe(0);
        const nt = nodeTimesFromState(proposed.extra)!;
        expect(nt.get(C)).toBeCloseTo(0.5, 12); // step 0
        // A fresh branch-length map is derived (pendant C–R length = 1.0 * (tR − tC)).
        expect(proposed.history.branchLength.get(makeBranchKey(C, R))).toBeCloseTo(1.2 - 0.5, 12);
    });

    it('an out-of-order proposal (tip ≥ parent) self-rejects cleanly (−∞, state unchanged)', () => {
        const op = tipDateSlideOp(specs, { windowScale: 1 }); // W = 5
        // rng #2 = 1.0 → step ≈ +W = +5 ⇒ tNew ≈ 0.5 + 5 = 5.5 > parent tR = 1.2 ⇒ reject.
        const st = stateOf(0.5);
        const { proposed, logHR } = op.propose(st, queueRng([0.0, 1.0]));
        expect(logHR).toBe(-Infinity);
        expect(proposed).toBe(st); // identical object — no mutation
    });

    it('empty specs ⇒ inert no-op (logHR 0, state unchanged)', () => {
        const op = tipDateSlideOp([], {});
        const st = stateOf(0.5);
        const { proposed, logHR } = op.propose(st, queueRng([0.3, 0.7]));
        expect(logHR).toBe(0);
        expect(proposed).toBe(st);
    });
});

describe('tip-date uncertainty: prior term', () => {
    it('logProb sums the per-tip leaf-age priors; −∞ when any age leaves support', () => {
        const specs: TipDateSpec[] = [{ node: C, name: 'C', family: { kind: 'uniform', lo: 0.2, hi: 1.0 } }];
        const term = tipDatePriorTerm({ specs });
        expect(term.logProb(stateOf(0.5))).toBeCloseTo(-Math.log(0.8), 12);
        expect(term.logProb(stateOf(0.05))).toBe(-Infinity); // below support
    });
    it('empty specs ⇒ logProb 0 (opt-in inert)', () => {
        const term = tipDatePriorTerm({ specs: [] });
        expect(term.logProb(stateOf(0.5))).toBe(0);
        expect(term.operators.length).toBe(1);
    });
    it('providesTimeCalibration is set (an informative leaf-age prior anchors time)', () => {
        expect(tipDatePriorTerm({ specs: [] }).providesTimeCalibration).toBe(true);
    });
});

describe('tip-date uncertainty: validation', () => {
    it('validateTipDateSpecs throws when a declared node is not a leaf', () => {
        expect(degree(P, tree)).toBeGreaterThan(1); // P is internal
        const bad: TipDateSpec[] = [{ node: P, name: 'P', family: { kind: 'uniform', lo: 0, hi: 1 } }];
        expect(() => validateTipDateSpecs(bad, tree)).toThrow(/not a leaf/);
        const ok: TipDateSpec[] = [{ node: C, name: 'C', family: { kind: 'uniform', lo: 0, hi: 1 } }];
        expect(() => validateTipDateSpecs(ok, tree)).not.toThrow();
    });
});
