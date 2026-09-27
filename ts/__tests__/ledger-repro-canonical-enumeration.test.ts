/**
 * Ledger-reproducibility guard: order-affecting enumerations must be CANONICAL.
 *
 * For the shared ledger the kernel must be a pure function of (manifest, checkpoint).
 * A build-history-dependent Map/Set enumeration order that reaches a reproducible
 * output is therefore a correctness bug — two nodes (or a straight run vs a resume, or
 * two platforms) that reach the SAME logical state but built its Maps/Sets in different
 * insertion orders would otherwise
 *   (a) serialize byte-different (hence block-hash-different) checkpoints, or
 *   (b) sum f64 densities in a different association ⇒ a different logProb/logHR ⇒ a
 *       different accept decision / trajectory.
 *
 * This guard reproduces the exact three patterns the 2026-09-26 canonicalization batch
 * fixed and asserts bit-identity under a PERMUTED insertion order.  It is intentionally
 * a pure-primitive test (no runMCMC) so a regression points straight at the offending
 * enumeration.  See [[canonical-enumeration-ledger-reproducibility]] /
 * [[checkpoint-resume-safety-class]].
 *
 * If you add a new order-affecting enumeration (a Map/Set whose iteration feeds a
 * reproducible output — an f64 sum, an rng-indexed selection, or a serialization), it
 * MUST iterate a content-derived (sorted) order, and it belongs here.
 */
import { serializeExtra, StateSlot, ChainState } from '../priors';
import { makeBranchKey, Tree, Node, BranchKey } from '../tree';
import { uclnClockTerm } from '../timetree/clocks';
import { yuleTreeStats } from '../timetree/yule';
import { History } from '../history';
import { Real } from '../mathutil';

describe('ledger reproducibility: order-affecting enumerations are canonical', () => {
    it('serializeExtra is byte-identical under permuted slot-name AND Map insertion order', () => {
        // RealMap keyed by BranchKey (numeric) + StringMap keyed by arbitrary strings — the two
        // slot-value codecs.  The StringMap non-numeric keys are the ones that would emit in
        // insertion order without the canonical sort.
        const bks = [makeBranchKey(3, 7), makeBranchKey(1, 4), makeBranchKey(2, 9)];
        const rvals = [0.5, 1.5, 2.5];
        const rmA = new Map<BranchKey, Real>(); bks.forEach((k, i) => rmA.set(k, rvals[i]));
        const rmB = new Map<BranchKey, Real>(); [2, 0, 1].forEach((i) => rmB.set(bks[i], rvals[i]));
        const smA = new Map<string, string>([['zeta', '1'], ['alpha', '0'], ['mu', '2']]);
        const smB = new Map<string, string>([['mu', '2'], ['zeta', '1'], ['alpha', '0']]);

        // Permute the SLOT insertion order too (serializeExtra must sort slot names).
        const extraA = new Map<string, StateSlot>([
            ['tree.clockRates', { kind: 'RealMap', value: rmA }],
            ['x.classes', { kind: 'StringMap', value: smA }],
        ]);
        const extraB = new Map<string, StateSlot>([
            ['x.classes', { kind: 'StringMap', value: smB }],
            ['tree.clockRates', { kind: 'RealMap', value: rmB }],
        ]);

        expect(JSON.stringify(serializeExtra(extraA))).toBe(JSON.stringify(serializeExtra(extraB)));
    });

    it('uclnClockTerm.logProb is bit-identical (Object.is) under permuted clockRates insertion order', () => {
        // Distinct rate values so the per-branch lognormal sum is a sum of DISTINCT terms whose
        // f64 association is order-dependent — the sum must be reproducible regardless of insertion.
        const bks = [makeBranchKey(2, 9), makeBranchKey(1, 4), makeBranchKey(3, 7), makeBranchKey(0, 5)];
        const rates = [0.731, 1.279, 0.418, 2.006];
        const ratesA = new Map<BranchKey, Real>(); bks.forEach((k, i) => ratesA.set(k, rates[i]));
        const ratesB = new Map<BranchKey, Real>(); [3, 1, 0, 2].forEach((i) => ratesB.set(bks[i], rates[i]));

        const term = uclnClockTerm({ logMean: 0.1, logSd: 0.7 });
        const mk = (r: Map<BranchKey, Real>): ChainState => ({
            history: {} as unknown as History, // uclnClock.logProb reads only tree.clockRates
            extra: new Map<string, StateSlot>([['tree.clockRates', { kind: 'RealMap', value: r }]]),
        });
        const lpA = term.logProb(mk(ratesA));
        const lpB = term.logProb(mk(ratesB));
        expect(Number.isFinite(lpA)).toBe(true);
        expect(Object.is(lpA, lpB)).toBe(true);
    });

    it('yuleTreeStats treeLen is bit-identical (Object.is) under permuted tree-Set insertion order', () => {
        const branches: BranchKey[] = [
            makeBranchKey(0, 4), makeBranchKey(1, 4), makeBranchKey(2, 5),
            makeBranchKey(3, 5), makeBranchKey(4, 5),
        ];
        const nodeTimes = new Map<Node, Real>([
            [0, 0], [1, 0], [2, 0], [3, 0], [4, 1.317], [5, 2.089],
        ]);
        const treeA: Tree = new Set(branches);
        const treeB: Tree = new Set([branches[4], branches[1], branches[3], branches[0], branches[2]]);
        const sA = yuleTreeStats(treeA, nodeTimes);
        const sB = yuleTreeStats(treeB, nodeTimes);
        expect(sA.treeLen).toBeGreaterThan(0);
        expect(Object.is(sA.treeLen, sB.treeLen)).toBe(true);
        expect(sA.N).toBe(sB.N);
    });
});
