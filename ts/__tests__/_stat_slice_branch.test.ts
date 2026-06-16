/**
 * SliceBranch correctness (`sliceBranchMove`, #93, \secref{slicesample}).
 *
 * `sliceBranchMove` resamples one branch length from its full conditional via
 * univariate slice sampling on `t = log ℓ_b` (Gibbs).  On a 2-leaf tree with the
 * other branch + alignment held fixed, every call is an (independent) draw from
 * the SAME 1D conditional, so the empirical branch-length marginal must match a
 * direct numerical integration of that conditional.  This validates the whole
 * move: the Jacobian-folded scorer `g̃(t)=logL(eᵗ)+logπ+t` AND that `sliceSample`
 * samples it correctly (the engine itself is covered by `_stat_slice_engine`).
 *
 * Exp(1) prior on each branch length; the target is the TKF92 likelihood.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { makeBranchKey } from '../tree';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { sliceBranchMove } from '../mcmc-runner';
import { mersenneTwisterRNG } from '../rng';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(dna);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('sliceBranchMove — branch-length conditional invariance', () => {
    it('matches the numerically-integrated 1D conditional of the sampled branch', () => {
        // 2-leaf tree A—R—B; resample ℓ_{RA}, holding ℓ_{RB} + the alignment fixed.
        const params = dnaParams(0.03, 0.033, 0.4);
        const h0: History = parseTreeAndMSA(
            '(A:0.6,B:0.6)R;',
            new Map([['A', 'ACGTACGT'], ['B', 'AGGTACGA'], ['R', '********']]),
            dna,
        ).history;
        const A = h0.nodeName.nameToNode.get('A')!;
        const R = h0.nodeName.nameToNode.get('R')!;
        const target = makeBranchKey(R, A);

        // Exp(1) prior on every branch length: log π(H) = −Σ_b ℓ_b.
        const expPrior = (h: History): number => {
            let s = 0;
            for (const v of h.branchLength.values()) s += v;
            return -s;
        };

        // Numerical reference: p(ℓ) ∝ exp(logL(H|ℓ_RA=ℓ) + log π), grid-integrated.
        const components = makeTKFLogLikelihoodComponents(params);
        const ellRB = h0.branchLength.get(makeBranchKey(R, h0.nodeName.nameToNode.get('B')!))!;
        const gOf = (ell: number): number => {
            const newBL = new Map(h0.branchLength);
            newBL.set(target, ell);
            const hT: History = { ...h0, branchLength: newBL };
            const { logIndel, logSub } = components(hT);
            return logIndel + logSub - (ell + ellRB);   // + log Exp(1) prior
        };
        const grid: number[] = [];
        const lo = 1e-3, hi = 12, steps = 4000;
        for (let i = 0; i < steps; i++) grid.push(lo + (hi - lo) * (i + 0.5) / steps);
        const gVals = grid.map(gOf);
        const gMax = Math.max(...gVals);
        let wSum = 0, ellSum = 0, ell2Sum = 0;
        for (let i = 0; i < grid.length; i++) {
            const p = Math.exp(gVals[i] - gMax);
            wSum += p; ellSum += p * grid[i]; ell2Sum += p * grid[i] * grid[i];
        }
        const meanRef = ellSum / wSum;
        const varRef = ell2Sum / wSum - meanRef * meanRef;

        // Slice chain: each move redraws ℓ_RA from its conditional.
        const rng = mersenneTwisterRNG(20260616);
        let h = h0;
        let n = 0, sum = 0, sumSq = 0;
        const iters = 40000, burn = 2000;
        for (let i = 0; i < iters; i++) {
            const out = sliceBranchMove(rng, h, params, expPrior, /*w*/ 1, /*m*/ 10, undefined, target);
            expect(out.accepted).toBe(true);
            h = out.h_prime;
            const ell = h.branchLength.get(target)!;
            expect(ell).toBeGreaterThan(0);
            if (i >= burn) { n++; sum += ell; sumSq += ell * ell; }
        }
        const meanEmp = sum / n;
        const varEmp = sumSq / n - meanEmp * meanEmp;

        // eslint-disable-next-line no-console
        console.log(`[sliceBranch] meanRef=${meanRef.toFixed(4)} meanEmp=${meanEmp.toFixed(4)} | varRef=${varRef.toFixed(4)} varEmp=${varEmp.toFixed(4)}`);
        expect(Math.abs(meanEmp - meanRef) / meanRef).toBeLessThan(0.04);
        expect(Math.abs(varEmp - varRef) / varRef).toBeLessThan(0.10);
    });
});
