/**
 * DistanceWeightedAttachmentProposal + SlideNode / SlideNodeAlign (#92,
 * \secref{slidenode}).  Fast-suite unit coverage for the NEW pieces — the
 * distance-weighted forward sampler and its reverse density — so a future
 * refactor cannot silently break them.  The definitive detailed-balance
 * validation is the (slow) `_stat_db_slidenode` exact-DB chain.
 *
 * SlideNode / SlideNodeAlign ARE PruneGraft / PruneGraftAlign under this
 * proposal (the attachment seam factored in #91); the uniform-proposal path is
 * pinned bit-for-bit by `attachment-proposal-bit-identical.test.ts`.  Here we
 * check:
 *   1. the forward sampler draws a target ∝ decay^(dist−1) (hand-derived probs);
 *   2. reach truncates the candidate set (no far target ever drawn);
 *   3. the reverse-density term is identically 0 when (reach=∞, decay=1) — i.e.
 *      it reduces to the symmetric uniform proposal — and antisymmetric under
 *      forward↔reverse for any config (both necessary for detailed balance);
 *   4. the moves run and return valid histories.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, isValidHistory, parseTreeAndMSA } from '../history';
import { Node, Tree, BranchKey, makeBranchKey, parseBranch } from '../tree';
import { PruneGraft } from '../mcmc';
import { distanceWeightedAttachmentProposal, slideNodeMove, slicedSlideNodeMove, slicedSlideNodeAlignMove } from '../mcmc-runner';
import { mersenneTwisterRNG } from '../rng';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(dna);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/** Balanced 4-leaf fixture, gapless equal-length columns so PruneGraft's
 *  alignment-free precondition (|a_jl| = |a_jx|) holds → real moves. */
function balancedFixture(): History {
    return parseTreeAndMSA(
        '((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4)R;',
        new Map([
            ['A', 'ACG'], ['B', 'ACT'], ['C', 'AGG'], ['D', 'TCG'],
            ['P', '***'], ['Q', '***'], ['R', '***'],
        ]),
        dna,
    ).history;
}

/** Plain BFS edge-distance from `source` to every node — the test's independent
 *  reference for the proposal's internal `bfsNodeDepths`. */
function nodeDepths(tree: Tree, source: Node): Map<Node, number> {
    const depth = new Map<Node, number>([[source, 0]]);
    const queue: Node[] = [source];
    for (let h = 0; h < queue.length; h++) {
        const u = queue[h];
        for (const bk of tree) {
            const [a, b] = parseBranch(bk);
            const v = a === u ? b : (b === u ? a : null);
            if (v !== null && !depth.has(v)) { depth.set(v, depth.get(u)! + 1); queue.push(v); }
        }
    }
    return depth;
}

describe('DistanceWeightedAttachmentProposal — forward sampler', () => {
    it('draws targets ∝ decay^(dist−1) (hand-derived probabilities)', () => {
        const h = balancedFixture();
        const P = h.nodeName.nameToNode.get('P')!;
        const A = h.nodeName.nameToNode.get('A')!;
        const Q = h.nodeName.nameToNode.get('Q')!;
        const R = h.nodeName.nameToNode.get('R')!;
        const C = h.nodeName.nameToNode.get('C')!;
        const D = h.nodeName.nameToNode.get('D')!;
        // For (j=P, x=A): reduced-tree candidates and their distances from P are
        //   (Q,R) @ 1,  (C,Q) @ 2,  (D,Q) @ 2.
        // decay=0.5 ⇒ weights {1, 0.5, 0.5}, Z=2 ⇒ probs {0.5, 0.25, 0.25}.
        const proposal = distanceWeightedAttachmentProposal({ reach: Infinity, decay: 0.5 });
        const rng = mersenneTwisterRNG(20260616);
        const tally = new Map<BranchKey, number>();
        let nPA = 0;
        for (let t = 0; t < 120000; t++) {
            const a = proposal.sample(rng, h, false);
            if (a === null) continue;
            if (a.j === P && a.x === A) {
                tally.set(a.targetBranch, (tally.get(a.targetBranch) ?? 0) + 1);
                nPA++;
            }
        }
        expect(nPA).toBeGreaterThan(5000);
        const fQR = (tally.get(makeBranchKey(Q, R)) ?? 0) / nPA;
        const fCQ = (tally.get(makeBranchKey(C, Q)) ?? 0) / nPA;
        const fDQ = (tally.get(makeBranchKey(D, Q)) ?? 0) / nPA;
        expect(fQR).toBeCloseTo(0.5, 1);
        expect(fCQ).toBeCloseTo(0.25, 1);
        expect(fDQ).toBeCloseTo(0.25, 1);
        // The two equidistant far targets are drawn equally often.
        expect(Math.abs(fCQ - fDQ)).toBeLessThan(0.03);
    });

    it('reach truncates the candidate set (no target beyond reach is ever drawn)', () => {
        const h = balancedFixture();
        const proposal = distanceWeightedAttachmentProposal({ reach: 1, decay: 1 });
        const rng = mersenneTwisterRNG(7);
        let drawn = 0;
        for (let t = 0; t < 40000; t++) {
            const a = proposal.sample(rng, h, false);
            if (a === null) continue;
            drawn++;
            const dist = nodeDepths(h.tree, a.j).get(a.l)!;
            expect(dist).toBe(1);  // reach=1 ⇒ only distance-1 targets
        }
        expect(drawn).toBeGreaterThan(1000);
    });
});

describe('DistanceWeightedAttachmentProposal — reverse density', () => {
    // Reconstruct a genuine post-move history h' by running the PruneGraft kernel
    // on a sampled attachment, then probe logHRContribution(h, h', A).
    async function aRealMove(
        h: History, cfg: { reach: number; decay: number }, seed: number,
    ): Promise<{ A: { j: Node; x: Node; i: Node; k: Node; l: Node; n: Node; targetBranch: BranchKey }; hPrime: History } | null> {
        const proposal = distanceWeightedAttachmentProposal(cfg);
        const rng = mersenneTwisterRNG(seed);
        const params = dnaParams(0.02, 0.022, 0.5);
        for (let t = 0; t < 200; t++) {
            const a = proposal.sample(rng, h, false);
            if (a === null) continue;
            const l_ln = h.branchLength.get(a.targetBranch)!;
            const l_lm = rng() * l_ln;
            const l_jx = h.branchLength.get(makeBranchKey(a.j, a.x))!;
            const { h_prime } = await PruneGraft(rng, a.i, a.j, a.x, a.l, a.n, h, l_lm, l_jx, params);
            if (h_prime !== h && isValidHistory(h_prime)) return { A: a, hPrime: h_prime };
        }
        return null;
    }

    it('(reach=∞, decay=1) reduces to the symmetric uniform proposal: contribution ≡ 0', async () => {
        const h = balancedFixture();
        const cfg = { reach: Infinity, decay: 1 };
        const proposal = distanceWeightedAttachmentProposal(cfg);
        let checked = 0;
        for (let s = 1; s <= 30; s++) {
            const mv = await aRealMove(h, cfg, 1000 + s);
            if (mv === null) continue;
            const contrib = proposal.logHRContribution(h, mv.hPrime, mv.A as any, false);
            expect(Math.abs(contrib)).toBeLessThan(1e-9);
            checked++;
        }
        expect(checked).toBeGreaterThan(10);
    });

    it('is antisymmetric under forward↔reverse, and non-zero for decay<1', async () => {
        const h = balancedFixture();
        const cfg = { reach: Infinity, decay: 0.5 };
        const proposal = distanceWeightedAttachmentProposal(cfg);
        let sawNonZero = false, checked = 0;
        for (let s = 1; s <= 30; s++) {
            const mv = await aRealMove(h, cfg, 2000 + s);
            if (mv === null) continue;
            // logHRContribution depends only on attachment.{j,x} and the two trees,
            // so the reverse move re-uses the same {j,x} (m re-uses j's index) with
            // the trees swapped.
            const fwd = proposal.logHRContribution(h, mv.hPrime, mv.A as any, false);
            const rev = proposal.logHRContribution(mv.hPrime, h, mv.A as any, false);
            expect(fwd + rev).toBeCloseTo(0, 9);
            expect(Number.isFinite(fwd)).toBe(true);
            if (Math.abs(fwd) > 1e-6) sawNonZero = true;
            checked++;
        }
        expect(checked).toBeGreaterThan(10);
        expect(sawNonZero).toBe(true);  // the correction is materially active
    });
});

describe('slideNodeMove — smoke', () => {
    const params = dnaParams(0.02, 0.022, 0.5);
    const flatPrior = () => 0;

    it('SlideNode (fixed-MSA) runs and yields a valid history', async () => {
        let h = balancedFixture();
        const rng = mersenneTwisterRNG(123);
        let moved = 0;
        for (let t = 0; t < 200; t++) {
            const o = await slideNodeMove(rng, h, params, Infinity, false, flatPrior, { reach: Infinity, decay: 0.5 });
            expect(isValidHistory(o.h_prime)).toBe(true);
            if (o.accepted) { moved++; h = o.h_prime; }
        }
        expect(moved).toBeGreaterThan(0);
    });

    it('SlideNodeAlign (realign) runs and yields a valid history', async () => {
        let h = balancedFixture();
        const rng = mersenneTwisterRNG(456);
        let moved = 0;
        for (let t = 0; t < 120; t++) {
            const o = await slideNodeMove(rng, h, params, Infinity, true, flatPrior, { reach: 2, decay: 0.7 });
            expect(isValidHistory(o.h_prime)).toBe(true);
            if (o.accepted) { moved++; h = o.h_prime; }
        }
        expect(moved).toBeGreaterThan(0);
    });

    it('SlicedSlideNode (fixed-MSA Gibbs) runs, stays valid, and changes topology', () => {
        let h = balancedFixture();
        const rng = mersenneTwisterRNG(789);
        const topos = new Set<string>();
        for (let t = 0; t < 40; t++) {
            const o = slicedSlideNodeMove(rng, h, params, flatPrior, 0.5, 10, 64);
            expect(o.accepted).toBe(true);                 // Gibbs: always resamples
            expect(isValidHistory(o.h_prime)).toBe(true);
            h = o.h_prime;
            topos.add([...h.tree].sort().join(';'));
        }
        expect(topos.size).toBeGreaterThan(1);             // the slide actually moves x
    });

    it('SlicedSlideNodeAlign (reach-d realign MTM) runs and yields valid histories', async () => {
        let h = balancedFixture();
        const rng = mersenneTwisterRNG(202);
        let moved = 0;
        for (let t = 0; t < 60; t++) {
            const o = await slicedSlideNodeAlignMove(rng, h, params, Infinity, flatPrior, /*reach*/ 2);
            expect(isValidHistory(o.h_prime)).toBe(true);
            if (o.accepted) { moved++; h = o.h_prime; }
        }
        expect(moved).toBeGreaterThan(0);                  // local realign slide accepts
    });
});
