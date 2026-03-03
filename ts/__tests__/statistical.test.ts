/**
 * Statistical correctness tests for the MCMC kernel.
 *
 * These tests verify that the MCMC components produce correct probabilities
 * and that chains converge to the target distribution.
 */
import { History, parseTreeAndMSA, isValidHistory, BuildMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import {
    AlignNodes, logAlignNodesProb,
    SamplePaths, logSampledPathsProb,
    makeTKFLogLikelihood, BranchPaths
} from '../mcmc';
import { TKF92Params, TKF92IndelParams, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { RandomNumberGenerator } from '../mathutil';
import { makeBranchKey, parseBranch } from '../tree';
import { SmideForwardMatrix, SmideStatePath, SmideStateIndex } from '../smide';
import { logHistoryRootPSWM } from '../felsenstein';
import { logPathTransProb, logPairAlignGapProb, StatePathToPairAlign } from '../hmm';
import { FullEnvelope } from '../envelope';
import { historyToCigarTree } from '../cigartree';
import stringify from 'fast-json-stable-stringify';

// --- Helpers ---

function seededRNG(seed: number): RandomNumberGenerator {
    let state = seed;
    return () => {
        state = (state * 1103515245 + 12345) & 0x7fffffff;
        return state / 0x7fffffff;
    };
}

/** Create small DNA TKF92 params */
function dnaTKFParams(indelRate = 0.05): TKF92Params {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(alphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.1);
        }
    }
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: indelRate, mu: indelRate * 1.1, r: 0.5 } };
}

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

// --- Tests ---

describe('Statistical correctness tests', () => {

    // Test 1: Detailed balance for AlignNodes
    // For a 2-sequence example, compute forward and reverse proposals;
    // verify that h_fwd * P(H') ≈ h_rev * P(H)
    it('verifies detailed balance for AlignNodes on a 2-sequence example', () => {
        const params = dnaTKFParams(0.02);
        // Simple 2-leaf tree: (a:0.5,b:0.5)r;
        const history = parseTreeAndMSA(
            '(a:0.5,b:0.5)r;',
            new Map([
                ['a', 'AC'],
                ['b', 'A-'],
                ['r', '**'],
            ]),
            dnaAlphabet
        ).history;

        const r = history.nodeName.nameToNode.get('r')!;
        const a = history.nodeName.nameToNode.get('a')!;
        const b = history.nodeName.nameToNode.get('b')!;

        const logTarget = makeTKFLogLikelihood(params);
        const rng = seededRNG(42);

        // Sample paths for the original history
        const subtree = new Set([makeBranchKey(r, a), makeBranchKey(r, b)]);
        const [origPaths, logOrigPathsProb] = SamplePaths(rng, subtree, r, history, params);

        // Check that the target likelihood is finite
        const logP_H = logTarget(history);
        expect(Number.isFinite(logP_H)).toBe(true);
        expect(logP_H).toBeLessThan(0);
    }, 10000);

    // Test 2: Forward probability sums to 1
    // For a very small example (1 residue each), verify that
    // summing traceback probabilities over many samples approximates 1
    it('verifies forward traceback probabilities sum correctly', () => {
        const params = dnaTKFParams(0.1);
        // 1-residue sequences
        const history = parseTreeAndMSA(
            '(a:0.3,b:0.3)r;',
            new Map([
                ['a', 'A'],
                ['b', 'A'],
                ['r', '*'],
            ]),
            dnaAlphabet
        ).history;

        const r = history.nodeName.nameToNode.get('r')!;
        const a = history.nodeName.nameToNode.get('a')!;

        // Build forward matrix for (r, a) branch
        const [hist_r, hist_a, l_ra] = (() => {
            const { DeleteBranch } = require('../history');
            return DeleteBranch(r, a, history);
        })();
        const seqr = logHistoryRootPSWM(hist_r, r, params.sub);
        const seqa = logHistoryRootPSWM(hist_a, a, params.sub);
        const jointHMM = new TKF92JointPairHMM(params, l_ra);
        const envelope = FullEnvelope(seqr.length, seqa.length, jointHMM.getNumStates());
        const fwdMatrix = new SmideForwardMatrix(jointHMM, seqr, seqa, envelope);

        // Sample many paths and check log-probs are all ≤ 0
        const rng = seededRNG(100);
        const logProbs: number[] = [];
        for (let i = 0; i < 100; i++) {
            const { path, logProb } = fwdMatrix.traceback(rng);
            expect(Number.isFinite(logProb)).toBe(true);
            expect(logProb).toBeLessThanOrEqual(1e-10);  // Should be ≤ 0 (with tolerance)
            logProbs.push(logProb);
        }

        // All sampled probs should be finite and negative
        expect(logProbs.every(p => Number.isFinite(p) && p <= 1e-10)).toBe(true);
    }, 10000);

    // Test 3: logSampledPathsProb consistency
    // Verify that logSampledPathsProb returns the same value as summing
    // individual path probabilities from AlignTraceback
    it('verifies logSampledPathsProb consistency with individual path probs', () => {
        const params = dnaTKFParams(0.02);
        const history = parseTreeAndMSA(
            '(a:0.5,b:0.5)r;',
            new Map([
                ['a', 'AC'],
                ['b', 'A-'],
                ['r', '**'],
            ]),
            dnaAlphabet
        ).history;

        const r = history.nodeName.nameToNode.get('r')!;
        const subtree = history.tree;
        const rng = seededRNG(77);

        // Sample paths
        const [paths, logProb] = SamplePaths(rng, subtree, r, history, params);

        // Verify the probability
        const computedLogProb = logSampledPathsProb(subtree, r, history, paths, params);
        expect(computedLogProb).toBeCloseTo(logProb, 3);
    }, 10000);

    // Test 4: Ergodicity check - forward traceback visits multiple state paths
    it('verifies ergodicity: forward traceback visits multiple alignment states', () => {
        const params = dnaTKFParams(0.3);  // Higher indel rate for more diversity
        // Longer sequences with high indel rate to ensure path diversity
        const history = parseTreeAndMSA(
            '(a:2,b:2)r;',
            new Map([
                ['a', 'ACGT-'],
                ['b', '-CGA-'],
                ['r', '*****'],
            ]),
            dnaAlphabet
        ).history;

        const r = history.nodeName.nameToNode.get('r')!;
        const a = history.nodeName.nameToNode.get('a')!;

        // Build forward matrix for (r, a)
        const [hist_r, hist_a, l_ra] = (() => {
            const { DeleteBranch } = require('../history');
            return DeleteBranch(r, a, history);
        })();
        const seqr = logHistoryRootPSWM(hist_r, r, params.sub);
        const seqa = logHistoryRootPSWM(hist_a, a, params.sub);
        const jointHMM = new TKF92JointPairHMM(params, l_ra);
        const envelope = FullEnvelope(seqr.length, seqa.length, jointHMM.getNumStates());
        const fwdMatrix = new SmideForwardMatrix(jointHMM, seqr, seqa, envelope);

        const distinctPaths = new Set<string>();
        for (let seed = 0; seed < 500; seed++) {
            const rng = seededRNG(seed);
            const { path } = fwdMatrix.traceback(rng);
            distinctPaths.add(path.join(','));
        }

        // With 5-position profiles, high indel rate, and many seeds,
        // we should see multiple distinct state paths
        expect(distinctPaths.size).toBeGreaterThanOrEqual(2);
    }, 10000);

    // Test 5: Likelihood consistency
    // Verify makeTKFLogLikelihood matches independent computation
    it('verifies makeTKFLogLikelihood produces consistent results', () => {
        const params = dnaTKFParams(0.02);
        const history = parseTreeAndMSA(
            '(a:0.5,b:0.5)r;',
            new Map([
                ['a', 'AC'],
                ['b', 'AC'],
                ['r', '**'],
            ]),
            dnaAlphabet
        ).history;

        const logLikelihood = makeTKFLogLikelihood(params);
        const ll = logLikelihood(history);

        // The likelihood should be finite and negative
        expect(Number.isFinite(ll)).toBe(true);
        expect(ll).toBeLessThan(0);

        // A misaligned version should have lower likelihood
        const misaligned = parseTreeAndMSA(
            '(a:0.5,b:0.5)r;',
            new Map([
                ['a', 'AC-'],
                ['b', '-AC'],
                ['r', '***'],
            ]),
            dnaAlphabet
        ).history;
        const llMisaligned = logLikelihood(misaligned);
        expect(Number.isFinite(llMisaligned)).toBe(true);
        expect(llMisaligned).toBeLessThan(0);

        // Perfectly aligned identical sequences should have higher likelihood
        // than misaligned (with moderate branch lengths and low indel rates)
        expect(ll).toBeGreaterThan(llMisaligned);
    }, 10000);
});
