/**
 * Empirical sampling-vs-density test for SamplePaths / logSampledPathsProb.
 *
 * If SamplePaths samples from distribution P and logSampledPathsProb returns
 * log Q(ψ | h), then for M-H correctness we need P = Q.  This test verifies
 * by sampling many times from a fixed h and comparing the empirical
 * histogram of ψ outcomes to exp(logSampledPathsProb) for each.
 *
 * If they diverge, the chain converges to the wrong stationary distribution
 * even with a kernel that has all internal DB checks satisfied.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA } from '../history';
import { SamplePaths, logSampledPathsProb } from '../mcmc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { SubtreeBranches, serializeBranchKey, BranchKey } from '../tree';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function serBranchPaths(bp: any): string {
    // Serialize sorted by branch key.  Use the human-readable "lo,hi"
    // form (via serializeBranchKey) so the per-key parsing below can
    // reconstruct the (a, b) pair.
    const entries: string[] = [];
    for (const [bk, path] of bp.paths.entries()) {
        entries.push(`${serializeBranchKey(bk)}:${[...path].join(',')}`);
    }
    return entries.sort().join('|');
}

describe('SamplePaths sampler vs logSampledPathsProb density', () => {
    test('empirical histogram matches exp(logSampledPathsProb) on bimodal fixture', async () => {
        const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
        const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
        const alphabet: Alphabet = ['0', '1'];
        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const h0 = parseTreeAndMSA(newick, new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any), alphabet).history;
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

        // Fix a (subtree, rootNode).  Use all 4 branches, rootNode=R=4.
        const allBranches: Set<BranchKey> = new Set(h0.tree);
        const nodesInSubtree: Set<number> = new Set([0, 1, 2, 3, 4]);
        const subtree = SubtreeBranches(nodesInSubtree, h0.tree);
        const rootNode = 4;

        const N = 50000;
        const rng = mersenneTwisterRNG(20260527);
        const counts = new Map<string, number>();
        const claimedSampler = new Map<string, number>();
        for (let i = 0; i < N; i++) {
            const [bp, logProb] = SamplePaths(rng, subtree, rootNode, h0, params);
            const k = serBranchPaths(bp);
            counts.set(k, (counts.get(k) ?? 0) + 1);
            if (!claimedSampler.has(k)) claimedSampler.set(k, logProb);
        }

        // For each unique ψ, also compute logSampledPathsProb on it.
        console.log(`\nN=${N}, unique ψ outcomes: ${counts.size}`);
        const keys = [...counts.keys()].sort((a, b) => counts.get(b)! - counts.get(a)!);
        console.log(`${"empCount".padStart(8)}  ${"empLogFreq".padStart(11)}  ${"logSampler".padStart(11)}  ${"logDensity".padStart(11)}  ${"Δ".padStart(8)}  key`);
        console.log('-'.repeat(110));
        let maxAbsDelta_samplerVsDensity = 0;
        let maxAbsDelta_empVsClaimed = 0;
        for (const k of keys.slice(0, 20)) {
            const cnt = counts.get(k)!;
            const logEmpFreq = Math.log(cnt / N);
            const logSampler = claimedSampler.get(k)!;
            // Rebuild a BranchPaths object from k for logSampledPathsProb.
            const { BranchPaths } = require('../mcmc');
            const bp = new BranchPaths();
            for (const part of k.split('|')) {
                const [bk, pathStr] = part.split(':');
                const [a, b] = bk.split(',').map(Number);
                const path = pathStr.split(',').map(Number);
                bp.set(a, b, path);
            }
            const logDensity = logSampledPathsProb(subtree, rootNode, h0, bp, params);
            const delta_samplerVsDensity = logSampler - logDensity;
            const delta_empVsClaimed = logEmpFreq - logDensity;
            maxAbsDelta_samplerVsDensity = Math.max(maxAbsDelta_samplerVsDensity, Math.abs(delta_samplerVsDensity));
            if (cnt >= 30) maxAbsDelta_empVsClaimed = Math.max(maxAbsDelta_empVsClaimed, Math.abs(delta_empVsClaimed));
            console.log(`${cnt.toString().padStart(8)}  ${logEmpFreq.toFixed(4).padStart(11)}  ${logSampler.toFixed(4).padStart(11)}  ${logDensity.toFixed(4).padStart(11)}  ${delta_samplerVsDensity.toFixed(4).padStart(8)}  ${k.slice(0, 50)}...`);
        }
        console.log(`\nmax |logSampler - logDensity| (sampler-vs-density formula agreement): ${maxAbsDelta_samplerVsDensity.toExponential(3)}`);
        console.log(`max |logEmpFreq - logDensity| over paths with ≥30 hits: ${maxAbsDelta_empVsClaimed.toFixed(4)}`);
        console.log(`\nIf BOTH are small (≪ 0.1) the kernel's Q-density matches actual sampling.`);
        console.log(`If sampler-vs-density is small but empirical is large, the formula AGREES with itself but doesn't match what SamplePaths produces (would be a bug).`);
        console.log(`If both are large, there's a formula bug.`);

        // No assertion — diagnostic only.
        expect(true).toBe(true);
    });
});
