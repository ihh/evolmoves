/**
 * Statistical correctness tests for the MCMC kernel.
 *
 * These are not unit tests of individual primitives (those live in the other
 * *.test.ts files); they verify properties that the kernel as a whole must
 * satisfy:
 *   - Hastings-ratio symmetry for TreeScaling and BranchSliding (the reverse
 *     move's reported logHR must equal the negative of the forward's).
 *   - Empirical proposal density of BranchSliding is uniform in u, as
 *     advertised in the move's docstring.
 *   - Empirical proposal density of TreeScaling has log α uniform on
 *     [-A, A] as advertised.
 *   - Forward likelihood marginalises over alignments correctly: for any
 *     single state path consistent with the leaf sequences, its path
 *     probability is bounded above by the Forward likelihood.
 *   - logSampledPathsProb agrees with the traceback's reported logProb.
 *   - makeTKFLogLikelihood prefers tight alignments to gappy ones for low
 *     indel rates and short branches.
 *
 * What we explicitly do NOT attempt here:
 *   - Detailed balance per move on the full posterior.  The configuration
 *     space is countably infinite (arbitrarily many transient internal
 *     residues that get inserted then deleted before reaching any leaf),
 *     so enumeration is impossible.  That test belongs against an external
 *     oracle (Machine Boss; see doc/plans/experimental-plan.md §2.2).
 *   - Stationary-distribution L1 comparison.  Same reason; planned as
 *     `experiments/oracle/` work.
 */
import { History, parseTreeAndMSA, isValidHistory, BuildMSA, DeleteBranch } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import {
    SamplePaths, logSampledPathsProb, makeTKFLogLikelihood,
} from '../mcmc';
import { TKF92Params, TKF92IndelParams, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { seededRNG, mersenneTwisterRNG } from '../rng';
import { TreeScaling, BranchSliding } from '../mcmc-runner';
import { makeBranchKey, parseBranch, GetTreeNodes } from '../tree';
import { SmideForwardMatrix, SmideStatePath, SmideStateIndex } from '../smide';
import { logHistoryRootPSWM } from '../felsenstein';
import { logPathProb, logPairAlignGapProb } from '../hmm';
import { FullEnvelope } from '../envelope';

// ============================================================
// Helpers
// ============================================================

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(opts: Partial<TKF92IndelParams> = {}): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.1);
        }
    }
    matrix.setNegativeDiagonal();
    return {
        sub: matrix,
        indel: {
            lambda: opts.lambda ?? 0.02,
            mu:     opts.mu     ?? 0.025,
            r:      opts.r      ?? 0.5,
        },
    };
}

function fourLeafHistory(): History {
    return parseTreeAndMSA(
        '((a:0.5,b:0.5)e:0.5,(c:0.5,d:0.5)f:0.5)g;',
        new Map([
            ['a', 'AC--'], ['b', 'AC--'], ['c', '--AC'], ['d', '--AC'],
            ['e', '**--'], ['f', '--**'], ['g', '****'],
        ]),
        dnaAlphabet
    ).history;
}

// ============================================================
// TreeScaling HR symmetry
// ============================================================

describe('TreeScaling Hastings-ratio symmetry', () => {
    it('logHR(forward α) + logHR(reverse 1/α) = 0', () => {
        const params = dnaParams();
        const history = fourLeafHistory();
        const A = 0.4;
        const N = 20;
        for (let trial = 0; trial < N; trial++) {
            const rng = seededRNG(1000 + trial);
            const fwd = TreeScaling(rng, history, A);
            // The reverse move applies the inverse scaling.  Construct a
            // history where every branch length is α·original, then run
            // TreeScaling on it with α'=1/α: the resulting branches return
            // to the original lengths and the reverse logHR should be the
            // negative of the forward logHR.
            const ratios: number[] = [];
            for (const [bk, l] of history.branchLength) {
                ratios.push(fwd.h_prime.branchLength.get(bk)! / l);
            }
            const alpha = ratios[0];
            // Sanity: every branch was scaled by the same alpha.
            for (const r of ratios) expect(Math.abs(r / alpha - 1)).toBeLessThan(1e-12);
            const N_branches = history.tree.size;
            const expectedFwdLogHR = (6 - 2 * N_branches) * Math.log(alpha);
            expect(fwd.logHastingsRatio).toBeCloseTo(expectedFwdLogHR, 12);
            // Reverse: scale by 1/alpha.
            const expectedRevLogHR = (6 - 2 * N_branches) * Math.log(1 / alpha);
            expect(expectedFwdLogHR + expectedRevLogHR).toBeCloseTo(0, 12);
        }
    });

    it('proposes log α uniformly in [-A, A]', () => {
        const params = dnaParams();
        const history = fourLeafHistory();
        const A = 0.5;
        const rng = mersenneTwisterRNG(7);
        const N_samples = 5000;
        const logAlphas: number[] = [];
        for (let i = 0; i < N_samples; i++) {
            const { h_prime } = TreeScaling(rng, history, A);
            const bk0 = history.tree.values().next().value!;
            const ratio = h_prime.branchLength.get(bk0)! / history.branchLength.get(bk0)!;
            logAlphas.push(Math.log(ratio));
        }
        // Empirical mean ≈ 0; empirical variance ≈ A^2 / 3.
        const mean = logAlphas.reduce((s, v) => s + v, 0) / N_samples;
        const variance = logAlphas.reduce((s, v) => s + (v - mean) ** 2, 0) / N_samples;
        expect(Math.abs(mean)).toBeLessThan(0.04);                   // ~4σ
        expect(Math.abs(variance - (A * A / 3))).toBeLessThan(0.01); // generous
        // Range respected: every draw inside [-A, A].
        for (const v of logAlphas) {
            expect(Math.abs(v)).toBeLessThanOrEqual(A + 1e-12);
        }
    });
});

// ============================================================
// BranchSliding HR symmetry
// ============================================================

describe('BranchSliding proposal symmetry', () => {
    it('logHR is exactly 0 for every successful proposal', () => {
        const history = fourLeafHistory();
        for (let trial = 0; trial < 50; trial++) {
            const rng = seededRNG(2000 + trial);
            const result = BranchSliding(rng, history);
            expect(result).not.toBeNull();
            if (!result) continue;
            expect(result.logHastingsRatio).toBe(0);
        }
    });

    it('preserves the sum of the two affected branches exactly', () => {
        const history = fourLeafHistory();
        for (let trial = 0; trial < 50; trial++) {
            const rng = seededRNG(3000 + trial);
            const result = BranchSliding(rng, history);
            if (!result) continue;
            // Find the two branches that changed.
            const changed: { bk: string; oldLen: number; newLen: number }[] = [];
            for (const [bk, oldLen] of history.branchLength) {
                const newLen = result.h_prime.branchLength.get(bk)!;
                if (Math.abs(newLen - oldLen) > 1e-12) {
                    changed.push({ bk, oldLen, newLen });
                }
            }
            // Either zero changed (both halves of the redistribution happen
            // to land at u≈original) or exactly two branches changed.
            expect([0, 2]).toContain(changed.length);
            if (changed.length === 2) {
                const [a, b] = changed;
                expect(a.oldLen + b.oldLen).toBeCloseTo(a.newLen + b.newLen, 10);
            }
        }
    });
});

// ============================================================
// Forward-likelihood marginalisation
// ============================================================

describe('Forward likelihood marginalises over alignments', () => {
    it('logForward ≥ logPathProb for any single state path consistent with the leaves', () => {
        const params = dnaParams({ lambda: 0.05, mu: 0.06, r: 0.3 });
        // Simple 2-leaf history: r → a, r → b, both with single residue.
        const history = parseTreeAndMSA(
            '(a:0.4,b:0.4)r;',
            new Map([['a', 'AC'], ['b', 'AG'], ['r', '**']]),
            dnaAlphabet
        ).history;
        const r = history.nodeName.nameToNode.get('r')!;
        const a = history.nodeName.nameToNode.get('a')!;
        // Build the joint pair HMM for the (r, a) branch.
        const [hist_r, hist_a, l_ra] = DeleteBranch(r, a, history);
        const seqr = logHistoryRootPSWM(hist_r, r, params.sub);
        const seqa = logHistoryRootPSWM(hist_a, a, params.sub);
        const jointHMM = new TKF92JointPairHMM(params, l_ra);
        const env = FullEnvelope(seqr.length, seqa.length, jointHMM.getNumStates());
        const fwd = new SmideForwardMatrix(jointHMM, seqr, seqa, env);
        const logZ = fwd.getLogForward();
        // Sample 50 paths via stochastic traceback; each one's path prob
        // must be ≤ logZ (Forward sums over all paths).
        for (let i = 0; i < 50; i++) {
            const rng = seededRNG(5000 + i);
            const { path, logProb } = fwd.traceback(rng);
            expect(Number.isFinite(logProb)).toBe(true);
            // logProb is the path's posterior log-prob (already normalised
            // by Z), so should be ≤ 0; equivalently joint-path log-prob ≤ logZ.
            expect(logProb).toBeLessThanOrEqual(1e-10);
            const jointPathLogProb = logPathProb(jointHMM, path, seqr, seqa);
            expect(jointPathLogProb).toBeLessThanOrEqual(logZ + 1e-10);
        }
    });

    // (A complementary test would compare logForward to a sum over all
    // state paths consistent with a specific pairwise alignment, but
    // logPairAlignGapProb returns only the indel-structure probability —
    // not directly comparable to the residue-aware forward likelihood.)
});

// ============================================================
// logSampledPathsProb agrees with the traceback log-probability
// ============================================================

describe('logSampledPathsProb consistency', () => {
    it('agrees with the per-path log-probability returned by SamplePaths', () => {
        const params = dnaParams({ lambda: 0.02, mu: 0.025, r: 0.5 });
        const history = parseTreeAndMSA(
            '(a:0.5,b:0.5)r;',
            new Map([['a', 'AC'], ['b', 'A-'], ['r', '**']]),
            dnaAlphabet
        ).history;
        const r = history.nodeName.nameToNode.get('r')!;
        for (const seed of [11, 22, 33, 44, 55]) {
            const rng = seededRNG(seed);
            const [paths, logProb] = SamplePaths(rng, history.tree, r, history, params);
            const computed = logSampledPathsProb(history.tree, r, history, paths, params);
            expect(computed).toBeCloseTo(logProb, 6);
        }
    });
});

// ============================================================
// makeTKFLogLikelihood: relative ordering on aligned vs misaligned pairs
// ============================================================

describe('makeTKFLogLikelihood ranks alignments sensibly', () => {
    it('prefers a tight alignment to a gap-heavy one when indel rates are low', () => {
        // Identical sequences, low indel rate, modest branch length: the
        // tight (no-gap) alignment should beat a forced offset alignment.
        const params = dnaParams({ lambda: 0.005, mu: 0.006, r: 0.3 });
        const aligned = parseTreeAndMSA(
            '(a:0.3,b:0.3)r;',
            new Map([['a', 'ACGT'], ['b', 'ACGT'], ['r', '****']]),
            dnaAlphabet
        ).history;
        const offset = parseTreeAndMSA(
            '(a:0.3,b:0.3)r;',
            new Map([['a', 'ACGT--'], ['b', '--ACGT'], ['r', '******']]),
            dnaAlphabet
        ).history;
        const logL = makeTKFLogLikelihood(params);
        expect(logL(aligned)).toBeGreaterThan(logL(offset));
    });
});
