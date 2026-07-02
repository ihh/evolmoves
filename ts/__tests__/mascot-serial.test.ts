/**
 * F3.6(b) serially-sampled MASCO (`\secref{masco}`): the backward walk now consumes the merged
 * sampling+coalescence timeline (a dated leaf enters as a one-hot p at its sampling age).
 *
 * KEY validation — the K=1 reduction on a DATED fixture: with one deme, every p is [1], the
 * no-coalescence penalty over an interval with j lineages is C(j,2)·w/Ne and each coalescence
 * contributes −log Ne, so `mascotLogDensity` must equal the SERIAL coalescent density
 * `coalescentLogDensityFromS(S, N, Ne)` with S over the same merged timeline.  (If the walk failed
 * to add a dated tip as a sampling event, the interval k-counts — and S — would differ.)
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { mascotLogDensity } from '../phylogeo/mascot';
import { coalescentIntervals, coalescentLogDensityFromS } from '../timetree/coalescent';

// 3-leaf tree ((A,B)P, C)R; C dated (age d), A,B at 0.
const A = 0, B = 1, C = 2, P = 3, R = 4;
const tree: Tree = new Set<BranchKey>([makeBranchKey(A, P), makeBranchKey(B, P), makeBranchKey(P, R), makeBranchKey(C, R)]);
const NT = (dC: number, tP: number, tR: number) => new Map<Node, number>([[A, 0], [B, 0], [C, dC], [P, tP], [R, tR]]);

describe('serial MASCO — K=1 reduction to the serial coalescent (dated tips)', () => {
    const oneDeme = new Map<Node, number>([[A, 0], [B, 0], [C, 0]]);   // all in deme 0
    it('mascotLogDensity(K=1) == serial coalescent density on a dated tree', () => {
        for (const [dC, tP, tR] of [[0.5, 0.6, 1.0], [0.3, 0.5, 1.0], [0.9, 0.6, 1.2], [0.0, 0.5, 1.0]]) {
            const nt = NT(dC, tP, tR);
            const Ne = 1.3;
            const { N, S } = coalescentIntervals(tree, nt);
            const serial = coalescentLogDensityFromS(S, N, Ne);
            const masco = mascotLogDensity(tree, nt, oneDeme, [Ne], [], 8);   // K=1, no migration
            expect(masco).toBeCloseTo(serial, 9);   // K=1 penalty is p-constant ⇒ exact for any nSub
        }
    });
    it('contemporaneous (dC=0) still reduces to Kingman (regression)', () => {
        const nt = NT(0, 0.5, 1.0);
        const { N, S } = coalescentIntervals(tree, nt);
        expect(mascotLogDensity(tree, nt, oneDeme, [2.0], [], 8)).toBeCloseTo(coalescentLogDensityFromS(S, N, 2.0), 9);
    });
});

describe('serial MASCO — 2-deme dated fixture (finite, deme-sensitive)', () => {
    it('a dated 2-deme tree has finite density; a same-deme vs cross-deme split differs', () => {
        const nt = NT(0.5, 0.6, 1.0);
        const Ne = [1.0, 1.0], mig = [0.2, 0.2];   // K=2, symmetric migration
        // A,B in deme 0; C dated in deme 1.
        const demes01 = new Map<Node, number>([[A, 0], [B, 0], [C, 1]]);
        // All three in deme 0 (⇒ K=1-like within the K=2 machinery, migration still acts).
        const demes00 = new Map<Node, number>([[A, 0], [B, 0], [C, 0]]);
        const d01 = mascotLogDensity(tree, nt, demes01, Ne, mig, 16);
        const d00 = mascotLogDensity(tree, nt, demes00, Ne, mig, 16);
        expect(Number.isFinite(d01)).toBe(true);
        expect(Number.isFinite(d00)).toBe(true);
        expect(d01).not.toBeCloseTo(d00, 3);   // deme labels of the dated tip change the density
    });
});
