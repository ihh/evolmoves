/**
 * F3 STRICT clock (\secref{strictclock}) — up-down Jacobian, the all-rates-equal
 * invariant, and a finite ultrametric-collapse init.
 *
 * A strict clock shares ONE rate scalar ρ across all branches, so `B_n = ρ·dur_n`.
 * The Mode-2 up-down operator is the SOLE mover of ρ (the per-branch clock-rate
 * slide/swap are dropped under strict — they would desynchronise the rates), and
 * its Jacobian must use κ↓ = 1 (the single ρ), NOT the UCLN's κ↓ = 2N−2 free
 * per-branch rates — the κ↓=1 instance of \eqref{eq:scalejacobian}, giving the bare
 * exponent `s^(κ↑−1)`.  Using κ↓ = 2N−2 here biases the shared-rate marginal (the
 * stationary DB gate is `_stat_strict_clock_prior`; this file pins the operator
 * algebra + the invariant + the init).
 *
 * The density + the `commonClockRate` all-equal guard are tested in
 * `timetree-terms.test.ts`; here we pin the MOVE side.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import {
    nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot,
    deriveBranchLengths, clockRatesFromState, nodeTimesFromState,
} from '../tree-state';
import { nodeHeightSlideOp, timesScalingOp, upDownOp } from '../timetree/moves';
import { seededRNG } from '../rng';

const mk = makeBranchKey;
// 3-leaf timed tree (N=3: internal nodes 3, 4).  Under a strict clock EVERY branch
// carries the SAME rate ρ.
const tree: Tree = new Set<BranchKey>([mk(0, 3), mk(1, 3), mk(3, 4), mk(2, 4)]);
const root: Node = 4;
const baseTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
const RHO = 2.0;
const equalRates = (): Map<BranchKey, number> =>
    new Map<BranchKey, number>([...tree].map((bk) => [bk, RHO]));

function emptyHistory(t: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree: t, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(times = baseTimes, rates = equalRates()): ChainState {
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
    ]);
    return { history: { ...emptyHistory(tree), branchLength: deriveBranchLengths(extra, tree) }, extra };
}

/** All rate entries are exactly (bit-identical) equal? */
function ratesAllEqual(rates: Map<BranchKey, number>): boolean {
    let common: number | undefined;
    for (const r of rates.values()) {
        if (common === undefined) common = r;
        else if (r !== common) return false;
    }
    return true;
}

describe('strict-clock up-down operator (\\secref{strictclock}, \\secref{timescalingmoves})', () => {
    const N = 3;

    it('uses κ↓=1: logHR=(N-2)δ, keeps rates EQUAL, B invariant', () => {
        const op = upDownOp({ logScaleBound: 0.6, strict: true });
        const rng = seededRNG(20260703);
        for (let i = 0; i < 3000; i++) {
            const start = mode2State();
            const { proposed, logHR } = op.propose(start, rng);
            const cr = clockRatesFromState(proposed.extra)!;
            // s recovered from the (up-scaled) root age (root=4 was at age 1.0).
            const s = nodeTimesFromState(proposed.extra)!.get(4)! / 1.0;
            // Every rate divided by the SAME s ⇒ still all equal (the strict invariant).
            expect(ratesAllEqual(cr)).toBe(true);
            for (const bk of tree) expect(cr.get(bk)!).toBeCloseTo(RHO / s, 12);
            // B_n = rate·dur invariant.
            for (const bk of tree) {
                expect(proposed.history.branchLength.get(bk)!).toBeCloseTo(start.history.branchLength.get(bk)!, 12);
            }
            // κ↑=N−1=2 ages up, κ↓=1 shared rate down ⇒ exponent N−2=1.
            expect(logHR).toBeCloseTo((N - 2) * Math.log(s), 12);
        }
    });

    it('strict exponent DIFFERS from the UCLN exponent on the same equal-rate state', () => {
        // Same RNG stream ⇒ same δ; the ONLY difference is κ↓ (1 vs 2N−2).
        const strictOp = upDownOp({ logScaleBound: 0.6, strict: true });
        const uclnOp = upDownOp({ logScaleBound: 0.6, strict: false });
        for (let i = 0; i < 500; i++) {
            const s1 = seededRNG(1000 + i), s2 = seededRNG(1000 + i);
            const strictHR = strictOp.propose(mode2State(), s1).logHR;
            const uclnHR = uclnOp.propose(mode2State(), s2).logHR;
            // strict = (N-2)δ, ucln = (N-1 - (2N-2))δ = -(N-1)δ ⇒ ratio of exponents:
            // strict/ucln = (N-2)/-(N-1) = -1/2 for N=3.  Assert the numeric identity.
            const delta = strictHR / (N - 2);           // recover δ from the strict move
            expect(uclnHR).toBeCloseTo(-(N - 1) * delta, 12);
            if (Math.abs(delta) > 1e-6) expect(strictHR).not.toBeCloseTo(uclnHR, 6);
        }
    });
});

describe('strict-clock invariant across a mixed-move run', () => {
    it('rates stay bit-identically EQUAL through node-height slide + times-scaling + strict up-down', () => {
        // The strict-clock move bundle: only time-axis moves (which never touch rates)
        // and the strict up-down (which scales all rates by the SAME 1/s).  No move may
        // desynchronise the shared rate.  Chain the operators on the accepted proposal.
        const ops = [
            nodeHeightSlideOp(),
            timesScalingOp({ logScaleBound: 0.6 }),
            upDownOp({ logScaleBound: 0.6, strict: true }),
        ];
        const rng = seededRNG(424242);
        let state = mode2State();
        let steps = 0;
        for (let i = 0; i < 20000; i++) {
            const op = ops[Math.floor(rng() * ops.length)];
            const { proposed } = op.propose(state, rng);
            const cr = clockRatesFromState(proposed.extra)!;
            expect(ratesAllEqual(cr)).toBe(true); // invariant holds at EVERY proposal
            // Accept unconditionally (we only test the structural invariant, not DB here);
            // keep the state finite so subsequent proposals are well-posed.
            const finite = [...cr.values()].every((r) => r > 0 && Number.isFinite(r))
                && [...proposed.history.branchLength.values()].every((b) => b > 0 && Number.isFinite(b));
            if (finite) { state = { history: proposed.history, extra: proposed.extra }; steps += 1; }
        }
        expect(steps).toBeGreaterThan(1000);
        expect(ratesAllEqual(clockRatesFromState(state.extra)!)).toBe(true);
    });
});

describe('strict-clock ultrametric-collapse init (\\secref{strictclock})', () => {
    it('collapsing to one rate + re-deriving lengths gives finite positive branch lengths', () => {
        // Mimic the CLI: a strict clock collapses the per-branch warm-start fit to the
        // shared rate exp(M) and RE-DERIVES branch lengths from node-times × ρ.  The
        // re-derived lengths must all be finite and positive (else the initial logL is
        // −∞/NaN and every move's ratio is poisoned at iter 0).
        for (const M of [-1.0, 0, 0.5, 2.0]) {
            const shared = Math.exp(M);
            const extra = new Map<string, StateSlot>([
                ['tree.nodeTimes', nodeTimesStateSlot(baseTimes)],
                ['tree.clockRates', clockRatesStateSlot(new Map([...tree].map((bk) => [bk, shared])))],
                ['tree.root', rootStateSlot(root)],
            ]);
            const bl = deriveBranchLengths(extra, tree);
            expect(bl.size).toBe(tree.size);
            for (const b of bl.values()) {
                expect(Number.isFinite(b)).toBe(true);
                expect(b).toBeGreaterThan(0);
            }
        }
    });
});
