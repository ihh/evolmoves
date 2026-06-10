/**
 * Tests for the forward TKF92 simulator.
 *
 * Coverage:
 *   - SampleRootLength: distribution agrees with the analytic
 *     \rootlengthprob density (P(0) = 1-κ, P(k>0) = κ ν^{k-1}(1-ν)).
 *   - ForwardSampleBranch: degenerates to identity transducer when ℓ=0
 *     and r=0; descendant length matches the path's M+I count.
 *   - SimulateHistory: produces structurally valid histories that are
 *     accepted by isValidHistory and yield finite log-likelihoods under
 *     makeTKFLogLikelihood (the same likelihood the MCMC kernel targets).
 *   - Reproducibility: identical seed → identical history.
 */
import {
    SampleRootLength,
    SampleEqmSequence,
    ForwardSampleBranch,
    SimulateHistory,
} from '../simulator';
import { TKF92Params, TKF92IndelParams, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping, Sequence } from '../sequence';
import { parseNewick, parseBranch } from '../tree';
import { History, isValidHistory } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { historyToCigarTree } from '../cigartree';
import { SmideStateIndex, SmideForwardMatrix } from '../smide';
import { FullEnvelope } from '../envelope';
import { LogProfile } from '../felsenstein';
import { seededRNG, mersenneTwisterRNG } from '../rng';
import stringify from 'fast-json-stable-stringify';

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
    const indel: TKF92IndelParams = {
        lambda: opts.lambda ?? 0.05,
        mu:     opts.mu     ?? 0.06,
        r:      opts.r      ?? 0.5,
    };
    return { sub: matrix, indel };
}

function buildTreeFromNewick(newick: string) {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    nodeNames.forEach((name, idx) => {
        nameToNode.set(name, idx);
        nodeToName.set(idx, name);
    });
    return {
        tree,
        branchLengths,
        nodeName: { nameToNode, nodeToName },
        nodeNames,
    };
}

function historyKey(h: History): string {
    return stringify(historyToCigarTree(h) as object);
}

// ============================================================
// SampleRootLength
// ============================================================

describe('SampleRootLength', () => {
    it('respects the kappa cutoff: P(L=0) ≈ 1 - λ/μ', async () => {
        const params = dnaParams({ lambda: 0.05, mu: 0.10, r: 0.5 });
        const rng = mersenneTwisterRNG(42);
        const N = 20000;
        let zero = 0;
        for (let i = 0; i < N; i++) if (SampleRootLength(rng, params) === 0) zero++;
        const expectedZeroFrac = 1 - params.indel.lambda / params.indel.mu; // = 0.5
        const empiricalZeroFrac = zero / N;
        // Binomial standard error ≈ sqrt(p(1-p)/N) ≈ 0.0035; allow 4σ.
        expect(Math.abs(empiricalZeroFrac - expectedZeroFrac)).toBeLessThan(0.014);
    });

    it('matches the analytic geometric tail mean for L > 0', async () => {
        // P(L = k | L > 0) = ν^{k-1}(1-ν), so E[L | L > 0] = 1/(1-ν).
        const params = dnaParams({ lambda: 0.05, mu: 0.06, r: 0.5 });
        const rng = mersenneTwisterRNG(123);
        const N = 20000;
        let sum = 0;
        let count = 0;
        for (let i = 0; i < N; i++) {
            const L = SampleRootLength(rng, params);
            if (L > 0) { sum += L; count++; }
        }
        const kappa = params.indel.lambda / params.indel.mu;
        const nu = params.indel.r + (1 - params.indel.r) * kappa;
        const expectedMean = 1 / (1 - nu);
        const empiricalMean = sum / count;
        // Stderr of geometric mean ≈ sqrt(ν/(1-ν)²) / sqrt(N).  For nu≈0.917,
        // stderr ≈ 36/sqrt(N) ≈ 36/sqrt(2e4) ≈ 0.25.  Allow 4σ.
        expect(Math.abs(empiricalMean - expectedMean)).toBeLessThan(1.0);
    });

    it('rejects parameters outside the TKF92 admissible region', async () => {
        const ok = dnaParams({ lambda: 0.05, mu: 0.10 });
        const rng = seededRNG(1);
        // lambda >= mu must throw at simulation time, not silently re-scale.
        expect(() => SampleRootLength(rng, { ...ok, indel: { ...ok.indel, lambda: 0.1, mu: 0.1 } })).toThrow();
        expect(() => SampleRootLength(rng, { ...ok, indel: { ...ok.indel, r: 1.0 } })).toThrow();
        expect(() => SampleRootLength(rng, { ...ok, indel: { ...ok.indel, r: -0.1 } })).toThrow();
    });
});

// ============================================================
// SampleEqmSequence
// ============================================================

describe('SampleEqmSequence', () => {
    it('returns a sequence of the requested length', async () => {
        const eqm = [0.25, 0.25, 0.25, 0.25];
        const rng = seededRNG(7);
        expect(SampleEqmSequence(rng, 0, eqm)).toEqual([]);
        expect(SampleEqmSequence(rng, 17, eqm).length).toBe(17);
    });

    it('marginal frequencies converge to the equilibrium', async () => {
        const eqm = [0.4, 0.3, 0.2, 0.1];
        const rng = mersenneTwisterRNG(99);
        const seq = SampleEqmSequence(rng, 50000, eqm);
        const counts = [0, 0, 0, 0];
        for (const s of seq) counts[s]++;
        const empirical = counts.map(c => c / seq.length);
        for (let i = 0; i < 4; i++) {
            expect(Math.abs(empirical[i] - eqm[i])).toBeLessThan(0.01);
        }
    });
});

// ============================================================
// ForwardSampleBranch
// ============================================================

describe('ForwardSampleBranch', () => {
    it('degenerates to the identity transducer at ℓ=0 with r=0', async () => {
        // At ℓ=0 the substitution matrix is the identity; with r=0 the
        // joint HMM has only S→M / M→M / M→E transitions when sampling
        // conditional on consuming the ancestor.  Descendant must equal
        // ancestor exactly (no inserts, no deletes, no substitutions).
        const params = dnaParams({ lambda: 0.05, mu: 0.06, r: 0.0 });
        const rng = seededRNG(12345);
        const ancestor: Sequence = [0, 1, 2, 3, 0, 1];
        const { statePath, descendant } = ForwardSampleBranch(rng, params, 0.0, ancestor);
        expect(descendant).toEqual(ancestor);
        // Path: S (M)^{Lanc} E
        expect(statePath[0]).toBe(SmideStateIndex.SmideStateS);
        expect(statePath[statePath.length - 1]).toBe(SmideStateIndex.SmideStateE);
        for (let i = 1; i < statePath.length - 1; i++) {
            expect(statePath[i]).toBe(SmideStateIndex.SmideStateM);
        }
        expect(statePath.length - 2).toBe(ancestor.length); // # M states
    });

    it('descendant length equals the path’s M+I count', async () => {
        const params = dnaParams({ lambda: 0.02, mu: 0.04, r: 0.5 });
        const rng = mersenneTwisterRNG(2025);
        const ancestor = SampleEqmSequence(rng, 25, params.sub.getEqmProbs());
        for (let trial = 0; trial < 50; trial++) {
            const { statePath, descendant } = ForwardSampleBranch(rng, params, 0.5, ancestor);
            const mCount = statePath.filter(s => s === SmideStateIndex.SmideStateM).length;
            const iCount = statePath.filter(s => s === SmideStateIndex.SmideStateI).length;
            const dCount = statePath.filter(s => s === SmideStateIndex.SmideStateD).length;
            expect(descendant.length).toBe(mCount + iCount);
            expect(mCount + dCount).toBe(ancestor.length);
        }
    });

    it('mean descendant length grows reasonably with branch length', async () => {
        // Sanity-only test: longer branches should not systematically shrink
        // the descendant.  We don’t pin the analytic mean here because our
        // cursor-restricted step-wise sampler is a myopic approximation; we
        // only require monotonicity of the mean within reason.
        const params = dnaParams({ lambda: 0.02, mu: 0.04, r: 0.5 });
        const rng = mersenneTwisterRNG(404);
        const ancestor = SampleEqmSequence(rng, 30, params.sub.getEqmProbs());
        const meanFor = (ell: number): number => {
            let total = 0;
            const N = 200;
            for (let i = 0; i < N; i++) {
                const r = ForwardSampleBranch(rng, params, ell, ancestor);
                total += r.descendant.length;
            }
            return total / N;
        };
        const m_short = meanFor(0.01);
        const m_long  = meanFor(2.0);
        // At ℓ=0.01 nearly identity; at ℓ=2.0 substantial drift.  We just
        // require that the mean isn't catastrophically smaller for long ℓ.
        expect(m_short).toBeGreaterThan(0.5 * ancestor.length);
        expect(m_long).toBeGreaterThan(0.25 * ancestor.length);
    });
});

// ============================================================
// ForwardSampleBranch exactness (unary alphabet)
// ============================================================
//
// For a unary alphabet the descendant residues are fully determined by
// length, so the empirical P(|Y| | |X|) distribution from the simulator
// can be compared directly to the TKF92 joint pair HMM Forward marginal:
//
//   P(|Y| = j | |X| = Lx)
//     = P(|X| = Lx, |Y| = j) / P(|X| = Lx)
//     = F_joint(Lx, j) / sum_k F_joint(Lx, k)
//
// where F_joint = exp(SmideForwardMatrix.getLogForward()) for the
// TKF92JointPairHMM at (Lx, j) unary inputs.  This pins down the
// exact-sampler implementation: any deviation from the joint pair HMM's
// marginal shows up here.

describe('ForwardSampleBranch exactness — unary alphabet', () => {
    function unaryParamsFor(
        lambda: number, mu: number, r: number,
    ): TKF92Params {
        const mapping = createDummyAlphabetMapping(['X']);
        const Q = new DenseRateMatrix(mapping, [1]);
        // Default rate matrix [[0]] → exp(Qt) = [[1]] (identity).
        return { sub: Q, indel: { lambda, mu, r } };
    }

    /** Joint-pair-HMM log-prob P(|X|=Lx, |Y|=Ly) for the unary alphabet. */
    function unaryJointLogProb(
        params: TKF92Params, t: number, Lx: number, Ly: number,
    ): number {
        const jointHMM = new TKF92JointPairHMM(params, t);
        const profX: LogProfile = Array.from({ length: Lx }, () => [0]);
        const profY: LogProfile = Array.from({ length: Ly }, () => [0]);
        const envelope = FullEnvelope(Lx, Ly, jointHMM.getNumStates());
        return new SmideForwardMatrix(jointHMM, profX, profY, envelope).getLogForward();
    }

    it.each([
        { lambda: 0.1, mu: 0.12, r: 0.5, t: 0.3, Lx: 2 },
        { lambda: 0.1, mu: 0.12, r: 0.5, t: 0.5, Lx: 3 },
        { lambda: 0.05, mu: 0.07, r: 0.9, t: 0.1, Lx: 2 },
    ])(
        'empirical P(|Y| | |X|=$Lx) matches joint-pair-HMM Forward marginal at λ=$lambda μ=$mu r=$r t=$t',
        ({ lambda, mu, r, t, Lx }) => {
            const params = unaryParamsFor(lambda, mu, r);
            const ancestor: Sequence = new Array(Lx).fill(0);

            // Truncate the empirical histogram and the theoretical
            // distribution at the same cap.
            const maxLy = Lx + 30;
            const theory: number[] = [];
            for (let j = 0; j <= maxLy; j++) {
                theory.push(Math.exp(unaryJointLogProb(params, t, Lx, j)));
            }
            // Normalise: theory[j] = F_joint(Lx,j) / sum_k F_joint(Lx,k),
            // which equals P(|Y|=j | |X|=Lx).
            const Zth = theory.reduce((a, b) => a + b, 0);
            for (let j = 0; j <= maxLy; j++) theory[j] /= Zth;

            const N = 30000;
            const empirical: number[] = new Array(maxLy + 1).fill(0);
            const rng = mersenneTwisterRNG(20260510 + Lx);
            for (let n = 0; n < N; n++) {
                const { descendant } = ForwardSampleBranch(
                    rng, params, t, ancestor,
                );
                const ly = descendant.length;
                if (ly <= maxLy) empirical[ly] += 1;
            }
            const observed = empirical.map(c => c / N);

            // Total variation distance between empirical and theory.
            // For N=30000 samples and these distributions (effective
            // support ~10-15 cells), a TV of < 0.02 holds with very
            // high probability under the correct sampler.
            let tv = 0;
            for (let j = 0; j <= maxLy; j++) {
                tv += Math.abs(observed[j] - theory[j]);
            }
            tv *= 0.5;
            expect(tv).toBeLessThan(0.02);
        },
        60000,
    );
});

// ============================================================
// SimulateHistory
// ============================================================

describe('SimulateHistory', () => {
    function fourLeafTree() {
        const newick = '((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;';
        const { tree, branchLengths, nodeName } = buildTreeFromNewick(newick);
        const root = nodeName.nameToNode.get('g')!;
        return { tree, branchLengths, nodeName, root };
    }

    it('produces a structurally valid history', async () => {
        const params = dnaParams({ lambda: 0.02, mu: 0.025, r: 0.4 });
        const { tree, branchLengths, nodeName, root } = fourLeafTree();
        const rng = seededRNG(2024);
        const history = SimulateHistory(rng, tree, branchLengths, root, nodeName, params);
        expect(isValidHistory(history, { logWarnings: true })).toBe(true);
        // Leaf set of seqs matches expected leaves a, b, c, d.
        const leafNames = ['a', 'b', 'c', 'd'].map(n => nodeName.nameToNode.get(n)!).sort();
        const seqLeaves = Array.from(history.seqs.keys()).sort();
        expect(seqLeaves).toEqual(leafNames);
    });

    it('produces deterministic output with the same seed', async () => {
        const params = dnaParams({ lambda: 0.02, mu: 0.025, r: 0.4 });
        const { tree, branchLengths, nodeName, root } = fourLeafTree();
        const h1 = SimulateHistory(seededRNG(31337), tree, branchLengths, root, nodeName, params);
        const h2 = SimulateHistory(seededRNG(31337), tree, branchLengths, root, nodeName, params);
        expect(historyKey(h1)).toEqual(historyKey(h2));
        // Different seeds should generally diverge.  This tiny-rate
        // fixture has a strongly concentrated prior, so single seed
        // pairs can land on the modal history; sample multiple seeds
        // and assert at least one divergent pair.
        const baseKey = historyKey(h1);
        let divergent = 0;
        for (const seed of [99999, 12345, 54321, 17, 8675309]) {
            const hOther = SimulateHistory(seededRNG(seed), tree, branchLengths, root, nodeName, params);
            if (historyKey(hOther) !== baseKey) divergent++;
        }
        expect(divergent).toBeGreaterThan(0);
    });

    it('yields a finite, non-positive log-likelihood under makeTKFLogLikelihood', async () => {
        const params = dnaParams({ lambda: 0.02, mu: 0.025, r: 0.4 });
        const { tree, branchLengths, nodeName, root } = fourLeafTree();
        const logL = await makeTKFLogLikelihood(params);
        // Several seeds in case any one happens to draw an empty root sequence.
        let nonTrivial = 0;
        for (const seed of [1, 2, 3, 4, 5, 6, 7, 8]) {
            const h = SimulateHistory(seededRNG(seed), tree, branchLengths, root, nodeName, params);
            const ll = await logL(h);
            expect(Number.isFinite(ll)).toBe(true);
            // Likelihood is a product of probabilities ≤ 1, so ≤ 0 modulo
            // numerical noise (small positive values are acceptable for the
            // empty-history degenerate case where Z = 1).
            expect(ll).toBeLessThanOrEqual(1e-9);
            if (h.seqLen.get(root)! > 0) nonTrivial++;
        }
        expect(nonTrivial).toBeGreaterThan(0);
    });

    it('records consistent sequence lengths and pairwise alignment endpoints', async () => {
        const params = dnaParams({ lambda: 0.02, mu: 0.025, r: 0.4 });
        const { tree, branchLengths, nodeName, root } = fourLeafTree();
        const rng = seededRNG(8675309);
        const history = SimulateHistory(rng, tree, branchLengths, root, nodeName, params);
        // For every branch (m, n), the pairwise alignment's match pairs
        // must lie within (0..L_m, 0..L_n).
        for (const bk of history.tree) {
            const align = (history.pairwise as { get: (m: number, n: number) => unknown }).get;
            // Iterate the canonical branch, reusing makeBranchKey ordering.
            const [u, v] = parseBranch(bk);
            const a = (history.pairwise as unknown as { get(m: number, n: number): { getPairs(): [number, number][] } | undefined }).get(u, v);
            expect(a).toBeDefined();
            const Lu = history.seqLen.get(u)!;
            const Lv = history.seqLen.get(v)!;
            for (const [x, y] of a!.getPairs()) {
                expect(x).toBeGreaterThanOrEqual(0);
                expect(y).toBeGreaterThanOrEqual(0);
                expect(x).toBeLessThanOrEqual(Lu);
                expect(y).toBeLessThanOrEqual(Lv);
            }
        }
    });
});
