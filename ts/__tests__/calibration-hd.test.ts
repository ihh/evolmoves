/**
 * F3.3 Heled-Drummond calibrated-tree-prior correction (`\secref{nodecalibration}`, opt-in;
 * corrected density `\secref{calibratedtreeprior}` in `doc/tex/phylodynamics.tex`).
 *
 * The correction conditions the tree prior on the calibrated node age by SUBTRACTING the tree
 * prior's own marginal on that age, so the calibration density is the ONLY prior on the calibrated
 * node — removing the double count of the naive multiplicative composition (Heled & Drummond 2012).
 *
 * This file cross-checks the exact coalescent ROOT-age marginal (the "double-counted marginal")
 * against an independent hand-derivation, and pins the two invariants the correction rests on:
 *   (a) corrected − naive = −log P_tree,marg(t_root)  (the double-counted marginal, exactly); and
 *   (b) the default (no correction) path is BIT-IDENTICAL to the v1 naive density.
 * The prior-only RECOVERY of the calibration density is in `_stat_calibration_recovery`.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { calibrationLogDensity, nodeAgeCalibrationTerm } from '../timetree/calibration';
import {
    coalescentRootAgeMarginalLogDensity, coalescentRootAgeMarginalProvider,
    coalescentInternalAgeMarginalLogDensity, coalescentInternalAgeMarginalProvider,
    coalescentMonophyleticCladeAgeMarginalLogDensity, coalescentMonophyleticCladeAgeMarginalProvider,
} from '../timetree/coalescent';
import { mersenneTwisterRNG } from '../rng';

// 3-leaf timed tree: leaves 0,1,2 (A,B,C) at 0; node 3=MRCA(A,B) at 0.5; root 4 at 1.0.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4),
]);
const root: Node = 4;
function stateWithRootAge(rootAge: number): ChainState {
    const nodeTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, Math.min(0.5, rootAge / 2)], [4, rootAge]]);
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const nameToNode = new Map<string, number>([['A', 0], ['B', 1], ['C', 2]]);
    const nodeToName = new Map<number, string>([[0, 'A'], [1, 'B'], [2, 'C']]);
    const history: History = {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName, nameToNode }, seqs: new Map(), seqLen: new Map(),
    };
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
    ]);
    return { history, extra };
}

describe('coalescentRootAgeMarginalLogDensity (the double-counted marginal)', () => {
    it('N=2 reduces to Exp(1/Ne)', () => {
        const Ne = 1.3;
        for (const t of [0.1, 0.7, 2.0, 5.0]) {
            const expected = Math.log(1 / Ne) - t / Ne;  // Exp(mean Ne)
            expect(coalescentRootAgeMarginalLogDensity(2, Ne, t)).toBeCloseTo(expected, 12);
        }
    });

    it('N=3 matches the independent two-rate hypoexponential (3/(2Ne))(e^{-t/Ne}-e^{-3t/Ne})', () => {
        const Ne = 0.8;
        for (const t of [0.05, 0.3, 1.0, 2.5, 6.0]) {
            const f = (3 / (2 * Ne)) * (Math.exp(-t / Ne) - Math.exp(-3 * t / Ne));
            expect(coalescentRootAgeMarginalLogDensity(3, Ne, t)).toBeCloseTo(Math.log(f), 10);
        }
    });

    it('N=4 matches the independent partial-fraction sum of Exp(C(k,2)/Ne), k=2..4', () => {
        const Ne = 1.1;
        const lam = [1, 3, 6].map((c) => c / Ne);   // C(2,2)=1, C(3,2)=3, C(4,2)=6
        const f = (t: number): number => {
            let s = 0;
            for (let k = 0; k < lam.length; k++) {
                let Ck = 1;
                for (let j = 0; j < lam.length; j++) if (j !== k) Ck *= lam[j] / (lam[j] - lam[k]);
                s += Ck * lam[k] * Math.exp(-lam[k] * t);
            }
            return s;
        };
        for (const t of [0.1, 0.5, 1.5, 4.0]) {
            expect(coalescentRootAgeMarginalLogDensity(4, Ne, t)).toBeCloseTo(Math.log(f(t)), 9);
        }
    });

    it('integrates to 1 (a proper density) for N=2,3,4,6', () => {
        for (const N of [2, 3, 4, 6]) {
            const Ne = 0.9;
            let integral = 0;
            const dt = 0.002, tMax = 60;   // fine grid, long tail
            for (let t = dt / 2; t < tMax; t += dt) {
                const lp = coalescentRootAgeMarginalLogDensity(N, Ne, t);
                if (Number.isFinite(lp)) integral += Math.exp(lp) * dt;
            }
            expect(integral).toBeCloseTo(1.0, 2);   // |.-1| < 0.005
        }
    });
});

describe('coalescentInternalAgeMarginalLogDensity (non-root clade, sampling-consistency)', () => {
    it('reduces to the root marginal exactly when cladeSize = N (shared implementation)', () => {
        const Ne = 0.8;
        for (const N of [2, 3, 4, 6]) {
            for (const t of [0.1, 0.7, 2.0]) {
                expect(Object.is(
                    coalescentInternalAgeMarginalLogDensity(N, Ne, t),
                    coalescentRootAgeMarginalLogDensity(N, Ne, t),
                )).toBe(true);
            }
        }
    });

    it('cladeSize=2 is Exp(1/Ne); cladeSize=3 is the two-rate hypoexponential', () => {
        const Ne = 1.3;
        for (const t of [0.1, 0.7, 2.0, 5.0]) {
            expect(coalescentInternalAgeMarginalLogDensity(2, Ne, t)).toBeCloseTo(Math.log(1 / Ne) - t / Ne, 12);
        }
        const Ne3 = 0.8;
        for (const t of [0.05, 0.3, 1.0, 2.5]) {
            const f = (3 / (2 * Ne3)) * (Math.exp(-t / Ne3) - Math.exp(-3 * t / Ne3));
            expect(coalescentInternalAgeMarginalLogDensity(3, Ne3, t)).toBeCloseTo(Math.log(f), 10);
        }
    });

    it('integrates to 1 (a proper density) for cladeSize 2,3,4,5', () => {
        for (const m of [2, 3, 4, 5]) {
            const Ne = 0.9;
            let integral = 0;
            const dt = 0.002, tMax = 60;
            for (let t = dt / 2; t < tMax; t += dt) {
                const lp = coalescentInternalAgeMarginalLogDensity(m, Ne, t);
                if (Number.isFinite(lp)) integral += Math.exp(lp) * dt;
            }
            expect(integral).toBeCloseTo(1.0, 2);   // |.-1| < 0.005
        }
    });

    it('rejects cladeSize<2', () => {
        expect(() => coalescentInternalAgeMarginalLogDensity(1, 1.0, 0.5)).toThrow(/cladeSize/);
    });
});

describe('coalescentMonophyleticCladeAgeMarginalLogDensity (EXACT monophyly-conditioned)', () => {
    // n=2,m=2: the clade IS the whole 2-taxon tree ⇒ Exp(1/Ne) (root).
    it('n=2,m=2 reduces to Exp(1/Ne)', () => {
        const Ne = 1.3;
        for (const t of [0.1, 0.7, 2.0, 5.0]) {
            expect(coalescentMonophyleticCladeAgeMarginalLogDensity(2, 2, Ne, t)).toBeCloseTo(Math.log(1 / Ne) - t / Ne, 12);
        }
    });

    // n=3,m=2: the required pin — conditioning on {A,B} monophyletic inflates the pair rate
    // from C(2,2)/Ne=1/Ne to C(3,2)/Ne=3/Ne ⇒ Exp(3/Ne), NOT the unconditioned Exp(1/Ne).
    it('n=3,m=2 is Exp(3/Ne) — the monophyly-conditioned pair-age law', () => {
        const Ne = 0.8;
        for (const t of [0.05, 0.3, 1.0, 2.5, 6.0]) {
            expect(coalescentMonophyleticCladeAgeMarginalLogDensity(3, 2, Ne, t)).toBeCloseTo(Math.log(3 / Ne) - 3 * t / Ne, 12);
        }
        // And it genuinely DIFFERS from the sampling-consistency sub-genealogy marginal (Exp(1/Ne)).
        expect(coalescentMonophyleticCladeAgeMarginalLogDensity(3, 2, Ne, 1.0))
            .not.toBeCloseTo(coalescentInternalAgeMarginalLogDensity(2, Ne, 1.0), 3);
    });

    // n=4,m=2: hand-derived mixture (3/(2Ne))e^{-3t/Ne} + (3/Ne)e^{-6t/Ne} (a genuine 2-exp mixture).
    it('n=4,m=2 matches the hand-derived two-exponential mixture', () => {
        const Ne = 1.1;
        for (const t of [0.1, 0.5, 1.5, 4.0]) {
            const f = (3 / (2 * Ne)) * Math.exp(-3 * t / Ne) + (3 / Ne) * Math.exp(-6 * t / Ne);
            expect(coalescentMonophyleticCladeAgeMarginalLogDensity(4, 2, Ne, t)).toBeCloseTo(Math.log(f), 11);
        }
    });

    // n=4,m=3: hand-derived hypoexponential with rates (3/Ne, 6/Ne): (6/Ne)(e^{-3t/Ne}-e^{-6t/Ne}).
    it('n=4,m=3 matches the hand-derived hypoexponential(3/Ne,6/Ne)', () => {
        const Ne = 0.7;
        for (const t of [0.1, 0.5, 1.5, 3.0]) {
            const f = (6 / Ne) * (Math.exp(-3 * t / Ne) - Math.exp(-6 * t / Ne));
            expect(coalescentMonophyleticCladeAgeMarginalLogDensity(4, 3, Ne, t)).toBeCloseTo(Math.log(f), 11);
        }
    });

    it('m=n reduces to the whole-tree root marginal (monophyly automatic)', () => {
        const Ne = 0.9;
        for (const n of [2, 3, 4, 5, 6]) {
            for (const t of [0.1, 0.6, 1.8, 4.0]) {
                expect(coalescentMonophyleticCladeAgeMarginalLogDensity(n, n, Ne, t))
                    .toBeCloseTo(coalescentRootAgeMarginalLogDensity(n, Ne, t), 9);
            }
        }
    });

    it('integrates to 1 (a proper density) for several (n,m)', () => {
        const cases: [number, number][] = [[3, 2], [4, 2], [5, 2], [4, 3], [5, 3], [6, 4], [7, 3]];
        for (const [n, m] of cases) {
            const Ne = 0.9;
            let integral = 0;
            const dt = 0.002, tMax = 60;
            for (let t = dt / 2; t < tMax; t += dt) {
                const lp = coalescentMonophyleticCladeAgeMarginalLogDensity(n, m, Ne, t);
                if (Number.isFinite(lp)) integral += Math.exp(lp) * dt;
            }
            expect(integral).toBeCloseTo(1.0, 2);   // |.-1| < 0.005
        }
    });

    it('rejects m<2 or n<m', () => {
        expect(() => coalescentMonophyleticCladeAgeMarginalLogDensity(4, 1, 1.0, 0.5)).toThrow(/2≤m≤n/);
        expect(() => coalescentMonophyleticCladeAgeMarginalLogDensity(3, 4, 1.0, 0.5)).toThrow(/2≤m≤n/);
    });

    // INDEPENDENT cross-check: a direct Monte-Carlo simulation of the (a,b) Kingman process,
    // keeping only monophyletic runs, reproduces the analytic conditioned mean + a tail probability.
    it('MC-simulated conditioned clade-MRCA age matches the analytic density (mean + tail)', () => {
        const rng = mersenneTwisterRNG(20260710);
        const cases: [number, number][] = [[4, 2], [5, 3], [6, 2]];
        const Ne = 1.0;
        for (const [n, m] of cases) {
            // --- independent MC of the coalescent (a,b) process, conditioned on monophyly ---
            const ages: number[] = [];
            const target = 60000;
            let tries = 0;
            const maxTries = 60_000_000;
            while (ages.length < target && tries < maxTries) {
                tries++;
                let a = m, b = n - m, t = 0, ok = false;
                for (;;) {
                    const k = a + b;
                    const rIn = (a * (a - 1)) / 2, rOut = (b * (b - 1)) / 2, rCross = a * b;
                    const total = rIn + rOut + rCross;   // = C(k,2)
                    let u = rng(); while (u <= 0) u = rng();
                    t += -Math.log(u) / (total / Ne);    // Exp(total/Ne) sojourn (type-independent)
                    const pick = rng() * total;
                    if (pick < rIn) { a -= 1; if (a === 1) { ok = true; break; } }
                    else if (pick < rIn + rOut) { b -= 1; }
                    else { break; }   // in-out ⇒ monophyly broken
                }
                if (ok) ages.push(t);
            }
            expect(ages.length).toBe(target);
            const mcMean = ages.reduce((s, x) => s + x, 0) / ages.length;
            // --- analytic mean + tail from MY density (numeric integration, independent code path) ---
            const dt = 0.001, tMax = 80;
            let mass = 0, mean = 0, tailAbove = 0;
            const cut = 1.0;
            for (let x = dt / 2; x < tMax; x += dt) {
                const lp = coalescentMonophyleticCladeAgeMarginalLogDensity(n, m, Ne, x);
                if (!Number.isFinite(lp)) continue;
                const d = Math.exp(lp) * dt;
                mass += d; mean += x * d; if (x > cut) tailAbove += d;
            }
            expect(mass).toBeCloseTo(1.0, 2);
            const mcTail = ages.filter((x) => x > cut).length / ages.length;
            expect(mcMean).toBeCloseTo(mean, 1);          // means agree to ~0.05
            expect(mcTail).toBeCloseTo(tailAbove, 1);     // P(age>1) agrees to ~0.05
        }
    });
});

describe('nodeAgeCalibrationTerm — Heled-Drummond correction on an INTERNAL clade (opt-in)', () => {
    // Calibrate MRCA(A,B) = node 3 (an internal, non-root node) of the 3-leaf fixture.
    const family = { kind: 'lognormal' as const, logMean: -0.7, logSd: 0.5 };
    const Ne = 0.8;
    const node3Age = (rootAge: number): number => Math.min(0.5, rootAge / 2);

    it('corrected − naive = −log P_tree,marg(t_MRCA) using the internal (sub-genealogy) marginal', () => {
        const naive = nodeAgeCalibrationTerm({ taxa: ['A', 'B'], family });
        const corrected = nodeAgeCalibrationTerm({
            taxa: ['A', 'B'], family,
            treePriorMarginalLogDensity: coalescentInternalAgeMarginalProvider(2, Ne),   // clade size 2
        });
        for (const rootAge of [0.4, 1.0, 2.2]) {
            const st = stateWithRootAge(rootAge);
            const age = node3Age(rootAge);
            const marg = coalescentInternalAgeMarginalLogDensity(2, Ne, age);
            expect(corrected.logProb(st) - naive.logProb(st)).toBeCloseTo(-marg, 12);
        }
    });

    it('DEFAULT (no correction) on the internal clade is bit-identical to the naive density', () => {
        const naive = nodeAgeCalibrationTerm({ taxa: ['A', 'B'], family });
        for (const rootAge of [0.4, 1.0, 2.2]) {
            const st = stateWithRootAge(rootAge);
            expect(Object.is(naive.logProb(st), calibrationLogDensity(node3Age(rootAge), 0, family))).toBe(true);
        }
    });

    it('corrected − naive = −log P (EXACT monophyly-conditioned) using the n=3,m=2 clade marginal', () => {
        const naive = nodeAgeCalibrationTerm({ taxa: ['A', 'B'], family });
        const corrected = nodeAgeCalibrationTerm({
            taxa: ['A', 'B'], family,
            treePriorMarginalLogDensity: coalescentMonophyleticCladeAgeMarginalProvider(3, 2, Ne),   // n=3, clade size 2
        });
        for (const rootAge of [0.4, 1.0, 2.2]) {
            const st = stateWithRootAge(rootAge);
            const age = node3Age(rootAge);
            const marg = coalescentMonophyleticCladeAgeMarginalLogDensity(3, 2, Ne, age);
            expect(corrected.logProb(st) - naive.logProb(st)).toBeCloseTo(-marg, 12);
            // Sanity: the conditioned marginal (Exp(3/Ne)) genuinely differs from the sub-genealogy (Exp(1/Ne)).
            expect(marg).toBeCloseTo(Math.log(3 / Ne) - 3 * age / Ne, 12);
        }
    });

    it('provider reads Ne from the sampled coalescent.Ne slot for an internal clade', () => {
        const corrected = nodeAgeCalibrationTerm({
            taxa: ['A', 'B'], family,
            treePriorMarginalLogDensity: coalescentInternalAgeMarginalProvider(2),   // no fixed Ne
        });
        const rootAge = 1.0;
        const st = stateWithRootAge(rootAge);
        st.extra.set('coalescent.Ne', { kind: 'RealArray', value: [Ne] });
        const age = node3Age(rootAge);
        const naive = calibrationLogDensity(age, 0, family);
        expect(corrected.logProb(st)).toBeCloseTo(naive - coalescentInternalAgeMarginalLogDensity(2, Ne, age), 12);
    });
});

describe('nodeAgeCalibrationTerm — Heled-Drummond correction (opt-in)', () => {
    const family = { kind: 'lognormal' as const, logMean: 0.0, logSd: 0.5 };
    const Ne = 0.8;

    it('DEFAULT (no correction) is bit-identical to the v1 naive calibration density', () => {
        const naive = nodeAgeCalibrationTerm({ taxa: ['A', 'B', 'C'], family });
        for (const age of [0.4, 1.0, 2.2]) {
            const st = stateWithRootAge(age);
            // Object.is-level identity to calibrationLogDensity (the v1 form): no correction applied.
            expect(Object.is(naive.logProb(st), calibrationLogDensity(age, 0, family))).toBe(true);
        }
    });

    it('corrected − naive = −log P_tree,marg(t_root)  (the double-counted marginal, exactly)', () => {
        const naive = nodeAgeCalibrationTerm({ taxa: ['A', 'B', 'C'], family });
        const corrected = nodeAgeCalibrationTerm({
            taxa: ['A', 'B', 'C'], family,
            treePriorMarginalLogDensity: coalescentRootAgeMarginalProvider(3, Ne),
        });
        for (const age of [0.4, 1.0, 2.2]) {
            const st = stateWithRootAge(age);
            const marg = coalescentRootAgeMarginalLogDensity(3, Ne, age);
            expect(corrected.logProb(st) - naive.logProb(st)).toBeCloseTo(-marg, 12);
        }
    });

    it('provider reads Ne from the sampled coalescent.Ne slot when no fixed Ne is given', () => {
        const corrected = nodeAgeCalibrationTerm({
            taxa: ['A', 'B', 'C'], family,
            treePriorMarginalLogDensity: coalescentRootAgeMarginalProvider(3),   // no fixed Ne
        });
        const age = 1.0;
        const st = stateWithRootAge(age);
        st.extra.set('coalescent.Ne', { kind: 'RealArray', value: [Ne] });
        const naive = calibrationLogDensity(age, 0, family);
        expect(corrected.logProb(st)).toBeCloseTo(naive - coalescentRootAgeMarginalLogDensity(3, Ne, age), 12);
    });

    it('out-of-support age (below offset) stays −∞ under the correction (no +∞ from subtracting a marginal)', () => {
        const corrected = nodeAgeCalibrationTerm({
            taxa: ['A', 'B', 'C'], offset: 5.0, family: { kind: 'exponential', mean: 1 },
            treePriorMarginalLogDensity: coalescentRootAgeMarginalProvider(3, Ne),
        });
        expect(corrected.logProb(stateWithRootAge(1.0))).toBe(-Infinity);   // age 1.0 < offset 5.0
    });
});
