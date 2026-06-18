/**
 * F3 increment 4 — Mode-2 rate-axis moves + UCLN density
 * (\secref{clockratemoves}, \secref{timescalingmoves}, \secref{ucln}).
 *
 * Operator-level unit checks: up-down (B invariant, Jacobian s^(−(N−1))),
 * clock-rate slide (one rate scaled, Jacobian e^δ), clock-rate swap (multiset
 * preserved, no Jacobian), and the UCLN per-branch lognormal sum.  The rigorous
 * stationary DB check (coalescent × UCLN recovery) is the
 * `_stat_timetree_clock_prior` test.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import {
    nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot,
    deriveBranchLengths, nodeTimesFromState, clockRatesFromState,
} from '../tree-state';
import { upDownOp, clockRateSlideOp, clockRateSwapOp } from '../timetree/moves';
import { uclnClockTerm, lognormalLogDensity } from '../timetree/clocks';
import { seededRNG } from '../rng';

const mk = makeBranchKey;
// 3-leaf timed tree with DISTINCT per-branch rates (genuine UCLN fixture).
const tree: Tree = new Set<BranchKey>([mk(0, 3), mk(1, 3), mk(3, 4), mk(2, 4)]);
const root: Node = 4;
const baseTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
const baseRates = new Map<BranchKey, number>([[mk(0, 3), 2.0], [mk(1, 3), 3.0], [mk(3, 4), 1.5], [mk(2, 4), 0.5]]);

function emptyHistory(t: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree: t, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(times = baseTimes, rates = baseRates): ChainState {
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
    ]);
    return { history: { ...emptyHistory(tree), branchLength: deriveBranchLengths(extra, tree) }, extra };
}

describe('up-down operator (\\secref{timescalingmoves})', () => {
    it('scales internal ages by s, rates by 1/s; B invariant; logHR=(N-1)*(-delta)', () => {
        const op = upDownOp({ logScaleBound: 0.6 });
        const rng = seededRNG(20260617);
        const N = 3;
        for (let i = 0; i < 2000; i++) {
            const start = mode2State();
            const { proposed, logHR } = op.propose(start, rng);
            const nt = nodeTimesFromState(proposed.extra)!;
            const cr = clockRatesFromState(proposed.extra)!;
            expect(nt.get(0)).toBe(0); // leaves fixed
            const s = nt.get(4)! / 1.0;
            expect(nt.get(3)! / 0.5).toBeCloseTo(s, 12);      // ages up by s
            expect(cr.get(mk(0, 3))!).toBeCloseTo(2.0 / s, 12); // rates down by 1/s
            expect(cr.get(mk(2, 4))!).toBeCloseTo(0.5 / s, 12);
            // B_n = rate*dur invariant
            for (const bk of tree) {
                expect(proposed.history.branchLength.get(bk)!).toBeCloseTo(start.history.branchLength.get(bk)!, 12);
            }
            expect(logHR).toBeCloseTo(-(N - 1) * Math.log(s), 12); // s^(kUp-kDown)=s^(2-4)=s^-2
        }
    });
});

describe('clock-rate slide (\\secref{clockratemoves})', () => {
    it('scales exactly one branch rate by e^delta; logHR=delta; only that B changes', () => {
        const op = clockRateSlideOp({ logScaleBound: 0.5 });
        const rng = seededRNG(99);
        for (let i = 0; i < 3000; i++) {
            const start = mode2State();
            const { proposed, logHR } = op.propose(start, rng);
            const cr = clockRatesFromState(proposed.extra)!;
            // exactly one rate changed, by factor e^logHR
            let changed = 0;
            for (const bk of tree) {
                const ratio = cr.get(bk)! / baseRates.get(bk)!;
                if (Math.abs(Math.log(ratio)) > 1e-12) {
                    changed += 1;
                    expect(Math.log(ratio)).toBeCloseTo(logHR, 12);
                }
            }
            expect(changed).toBe(1);
            expect(Math.abs(logHR)).toBeLessThanOrEqual(0.5 + 1e-12);
        }
    });
});

describe('clock-rate swap (\\secref{clockratemoves})', () => {
    it('swaps two branch rates; logHR=0; multiset preserved', () => {
        const op = clockRateSwapOp();
        const rng = seededRNG(7);
        const multiset = [...baseRates.values()].slice().sort((a, b) => a - b);
        for (let i = 0; i < 2000; i++) {
            const { proposed, logHR } = op.propose(mode2State(), rng);
            expect(logHR).toBe(0);
            const cr = clockRatesFromState(proposed.extra)!;
            const got = [...cr.values()].sort((a, b) => a - b);
            expect(got).toEqual(multiset); // same rate multiset, relocated
            // derived B consistent with the (relocated) rates
            for (const bk of tree) {
                const p = bk === mk(0, 3) || bk === mk(1, 3) ? 3 : 4;
                const child = [...[0, 1, 2, 3]].find(c => mk(c, p) === bk)!;
                const dur = baseTimes.get(p)! - baseTimes.get(child)!;
                expect(proposed.history.branchLength.get(bk)!).toBeCloseTo(cr.get(bk)! * dur, 12);
            }
        }
    });
});

describe('UCLN clock density (\\secref{ucln})', () => {
    it('sums lognormalLogDensity over every per-branch rate', () => {
        const term = uclnClockTerm({ logMean: 0.1, logSd: 0.7 });
        const expected = [...baseRates.values()].reduce((a, r) => a + lognormalLogDensity(r, 0.1, 0.7), 0);
        expect(term.logProb(mode2State())).toBeCloseTo(expected, 12);
    });
    it('requires Mode 2 (throws without tree.clockRates) and validates hyperparameters', () => {
        const term = uclnClockTerm();
        const noRates: ChainState = { history: emptyHistory(tree), extra: new Map() };
        expect(() => term.logProb(noRates)).toThrow(/Mode 2/);
        expect(() => uclnClockTerm({ logSd: 0 })).toThrow(/logSd/);
        expect(() => uclnClockTerm({ logMean: NaN })).toThrow(/logMean/);
    });
});
