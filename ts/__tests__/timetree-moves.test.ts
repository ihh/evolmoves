/**
 * F3 increment 3 — Mode-2 time-axis moves (\secref{timetreemoves}).
 *
 * Operator-level unit tests for node-height slide (\secref{nodeheightslide}) and
 * times-only tree scaling (\secref{timescalingmoves}): window correctness, the
 * symmetric/Jacobian logHR, and the re-derived branch lengths.  Plus a short
 * end-to-end smoke that a prior-only Mode-2 chain runs through runMCMC (proving
 * the increment-3 runner plumbing: derive at start, gate the Mode-1 mirror).
 * The rigorous stationary DB check is the `_stat_timetree_node_age_prior` test.
 */
import { makeBranchKey, BranchKey, Node, Tree, GetTreeNodes, degree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { ChainState, StateSlot } from '../priors';
import {
    nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot,
    deriveBranchLengths, nodeTimesFromState,
} from '../tree-state';
import { nodeHeightSlideOp, timesScalingOp, timeTreeMovesTerm } from '../timetree/moves';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { seededRNG } from '../rng';
import { electricMonkIndelTarget } from '../substmodels/electric-monk';

const mk = makeBranchKey;
// 3-leaf timed tree: leaves 0,1,2 @ age 0; node 3 = parent(0,1) @ 0.5; root 4 @ 1.0.
const tree: Tree = new Set<BranchKey>([mk(0, 3), mk(1, 3), mk(3, 4), mk(2, 4)]);
const root: Node = 4;
const baseTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
const rates = new Map<BranchKey, number>([[mk(0, 3), 1], [mk(1, 3), 1], [mk(3, 4), 1], [mk(2, 4), 1]]);

function emptyHistory(t: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree: t, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(times: Map<Node, number>): ChainState {
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
    ]);
    return { history: { ...emptyHistory(tree), branchLength: deriveBranchLengths(extra, tree) }, extra };
}

describe('node-height slide (\\secref{nodeheightslide})', () => {
    it('slides the non-root internal node within (max child age, parent age); logHR=0', () => {
        const op = nodeHeightSlideOp();
        const rng = seededRNG(20260617);
        for (let i = 0; i < 2000; i++) {
            const { proposed, logHR } = op.propose(mode2State(baseTimes), rng);
            expect(logHR).toBe(0); // symmetric proposal, no Jacobian
            const nt = nodeTimesFromState(proposed.extra)!;
            const t3 = nt.get(3)!;
            expect(t3).toBeGreaterThan(0);   // > max child age (leaves @ 0)
            expect(t3).toBeLessThan(1.0);    // < parent (root) age
            expect(nt.get(4)).toBe(1.0);     // root unchanged
            expect(nt.get(0)).toBe(0); expect(nt.get(1)).toBe(0); expect(nt.get(2)).toBe(0); // leaves fixed
            // derived branch lengths consistent with B = rate*(t_parent - t_child), rate=1
            expect(proposed.history.branchLength.get(mk(0, 3))!).toBeCloseTo(t3, 12);
            expect(proposed.history.branchLength.get(mk(3, 4))!).toBeCloseTo(1.0 - t3, 12);
            expect(proposed.history.branchLength.get(mk(2, 4))!).toBeCloseTo(1.0, 12); // unaffected
        }
    });

    it('is an identity no-op on a tree with no non-root internal node (2-leaf)', () => {
        const tree2: Tree = new Set<BranchKey>([mk(0, 1)]);
        const extra = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(new Map([[0, 0], [1, 0.7]]))],
            ['tree.clockRates', clockRatesStateSlot(new Map([[mk(0, 1), 1]]))],
            ['tree.root', rootStateSlot(1)],
        ]);
        const state: ChainState = { history: { ...emptyHistory(tree2), branchLength: deriveBranchLengths(extra, tree2) }, extra };
        const { proposed, logHR } = nodeHeightSlideOp().propose(state, seededRNG(1));
        expect(logHR).toBe(0);
        expect(proposed).toBe(state); // unchanged
    });
});

describe('times-only tree scaling (\\secref{timescalingmoves})', () => {
    it('scales all internal ages by a common s, leaves fixed; logHR=(N-1)*delta; B->s*B', () => {
        const op = timesScalingOp({ logScaleBound: 0.5 });
        const rng = seededRNG(20260617);
        const nInternal = 2; // nodes 3 and 4 => N-1 = 2
        for (let i = 0; i < 2000; i++) {
            const { proposed, logHR } = op.propose(mode2State(baseTimes), rng);
            const nt = nodeTimesFromState(proposed.extra)!;
            expect(nt.get(0)).toBe(0); expect(nt.get(1)).toBe(0); expect(nt.get(2)).toBe(0); // leaves fixed
            const s3 = nt.get(3)! / 0.5;
            const s4 = nt.get(4)! / 1.0;
            expect(s3).toBeCloseTo(s4, 12); // single shared scale
            const s = s4;
            expect(logHR).toBeCloseTo(nInternal * Math.log(s), 12); // s^(N-1) Jacobian
            // every branch length scales by s
            expect(proposed.history.branchLength.get(mk(2, 4))!).toBeCloseTo(s * 1.0, 12);
            expect(proposed.history.branchLength.get(mk(0, 3))!).toBeCloseTo(s * 0.5, 12);
            expect(proposed.history.branchLength.get(mk(3, 4))!).toBeCloseTo(s * 0.5, 12);
        }
    });

    it('respects the log-scale bound D (s in [e^-D, e^D])', () => {
        const D = 0.3;
        const op = timesScalingOp({ logScaleBound: D });
        const rng = seededRNG(7);
        for (let i = 0; i < 3000; i++) {
            const { proposed } = op.propose(mode2State(baseTimes), rng);
            const s = nodeTimesFromState(proposed.extra)!.get(4)! / 1.0;
            expect(Math.log(s)).toBeGreaterThanOrEqual(-D - 1e-12);
            expect(Math.log(s)).toBeLessThanOrEqual(D + 1e-12);
        }
    });

    it('rejects a non-positive logScaleBound', () => {
        expect(() => timesScalingOp({ logScaleBound: 0 })).toThrow(/logScaleBound/);
    });
});

describe('Mode-2 prior-only chain runs end-to-end (increment-3 runner plumbing)', () => {
    const alphabet: Alphabet = ['0', '1'];
    function dnaParams(): TKF92Params {
        const mapping = createDummyAlphabetMapping(alphabet);
        const Q = new DenseRateMatrix(mapping);
        Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
        return { sub: Q, indel: { lambda: 0.08, mu: 0.11, r: 0.37 } };
    }
    const h0 = parseTreeAndMSA(
        '((A:0.1,B:0.1)P:0.1,C:0.1)R;',
        new Map([['A', '01'], ['B', '01'], ['C', '01'], ['P', '**'], ['R', '**']] as any),
        alphabet,
    ).history;

    function mode2Slots(): Map<string, StateSlot> {
        const nodes = [...GetTreeNodes(h0.tree)].sort((a, b) => a - b);
        const r = Math.max(...nodes);
        const nt = new Map<Node, number>();
        let age = 0.4;
        for (const n of nodes) {
            if (degree(n, h0.tree) <= 1) nt.set(n, 0);
            else { nt.set(n, age); age += 0.4; }
        }
        const cr = new Map<BranchKey, number>();
        for (const bk of h0.tree) cr.set(bk, 1.0);
        return new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(nt)],
            ['tree.clockRates', clockRatesStateSlot(cr)],
            ['tree.root', rootStateSlot(r)],
        ]);
    }

    it('completes; all moves are time-tree term-ops; priors stay finite', async () => {
        const N = 400;
        const res = await runMCMC(h0, {
            seed: 20260617, numIterations: N, params: dnaParams(),
            betaPower: 0, // prior-only — with electricMonkIndelTarget() below.  ⛔ β=0 removes the
            // SUBSTITUTION half ONLY (β is the sub temperature since 2026-12-16); TKF92 still scores
            // the empty→empty alignment per branch, at a BRANCH-LENGTH-dependent cost.
            bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            resumeExtra: mode2Slots(),
            priorTerms: [electricMonkIndelTarget(), constantCoalescentTermFixedNe(1.0), timeTreeMovesTerm()],
        } as any);
        expect(res.acceptanceCounts.termOperator.proposed).toBe(N);
        // The async runner re-throws any move-kernel exception, so reaching here
        // already proves no move faulted.  Additionally: a prior-only chain must
        // keep every recorded logPrior finite (time order preserved throughout).
        for (const lp of res.logPriors) expect(Number.isFinite(lp)).toBe(true);
    });
});
