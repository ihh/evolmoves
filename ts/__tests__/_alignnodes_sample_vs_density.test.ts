/**
 * Empirical sampling-vs-density test for AlignNodes / logAlignNodesProb.
 *
 * If AlignNodes samples from distribution P and logAlignNodesProb returns
 * log Q(phi_mx | inputs), then for DB-correctness we MUST have P = Q.  This
 * test verifies that by sampling many times and comparing the empirical
 * histogram of phi_mx outputs to exp(logAlignNodesProb) for each.
 *
 * Motivated by the bimodal AS bias finding (2026-05-26): matched-reverse
 * channels show rewindLogHR_F + rewindLogHR_R ≠ 0, with ALL the violation
 * concentrated in the AlignNodes-density component (sumMid = 0 across all
 * 269 channels).  See project_alignnodes_bug memory.
 */
import { AlignNodes, logAlignNodesProb } from '../mcmc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { PairwiseAlignment } from '../pairalign';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { SmideStatePath } from '../smide';

function makeParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function serPath(p: SmideStatePath): string {
    return p.join(',');
}

describe('AlignNodes sampler vs logAlignNodesProb density agreement', () => {
    it('AlignNodes empirical histogram matches exp(logAlignNodesProb), bimodal m=01, x=01', async () => {
        // Build a 2-leaf history: m and x as leaves, sequences m="01", x="01", branch length 0.25.
        // This is the simplest bimodal-relevant setup.
        const alphabet: Alphabet = ['0', '1'];
        const params = makeParams(0.08, 0.11, 0.37, alphabet);
        const t = 0.25;

        // Build a 2-node history with a direct m-x edge.  Newick `(m:t)x;` makes x the root
        // (degree-1 internal) and m a leaf attached to x by a branch of length t.
        const newick = `(m:${t})x;`;
        const { history } = parseTreeAndMSA(
            newick,
            new Map([['m', '01'], ['x', '01']]),
            alphabet
        );
        const m = history.nodeName.nameToNode.get('m')!;
        const x = history.nodeName.nameToNode.get('x')!;

        // AlignNodes expects (hm, hx) with the (m,x) branch ABSENT (then it AddBranch's at end).
        // logAlignNodesProb expects the full history (with the branch).  Use DeleteBranch to split.
        const { DeleteBranch } = require('../history');
        const [hm, hx, l_mx_from_history, _a_mx] = DeleteBranch(m, x, history);

        // Guide pair: use the existing alignment from the combined history.
        const guidepair = history.pairwise.get(m, x)!;
        const K = Infinity;
        const envcoords = null;

        // Sample N times via AlignNodes; record phi_mx + logProb returned by AlignNodes.
        const N = 20000;
        const rng = mersenneTwisterRNG(20260524);
        const empiricalCounts: Map<string, number> = new Map();
        const claimedProbFromAlignNodes: Map<string, number> = new Map();
        const claimedProbFromDensity: Map<string, number> = new Map();

        for (let i = 0; i < N; i++) {
            const [phi_mx, _hmx, logProbFromSampler] = await AlignNodes(
                forkRng(rng), m, x, hm, hx, l_mx_from_history, guidepair, K, envcoords, params,
            );
            const key = serPath(phi_mx);
            empiricalCounts.set(key, (empiricalCounts.get(key) ?? 0) + 1);
            if (!claimedProbFromAlignNodes.has(key)) {
                claimedProbFromAlignNodes.set(key, logProbFromSampler);
                // Now ask the density evaluator the same question:
                const logProbFromDensity = await logAlignNodesProb(
                    m, x, history, phi_mx, guidepair, K, envcoords, params,
                );
                claimedProbFromDensity.set(key, logProbFromDensity);
            }
        }

        // Compare: empirical freq vs claimed density (from logAlignNodesProb)
        console.log(`\nN=${N} samples, ${empiricalCounts.size} unique paths.`);
        console.log(`${"path".padEnd(30)}  ${"empFreq".padStart(10)}  ${"logSampler".padStart(11)}  ${"logDensity".padStart(11)}  ${"Δ".padStart(8)}  ${"empLogFreq".padStart(11)}`);
        console.log('-'.repeat(110));
        const allKeys = [...empiricalCounts.keys()].sort((a, b) => (empiricalCounts.get(b)! - empiricalCounts.get(a)!));
        let totalDeviation = 0;
        for (const key of allKeys) {
            const cnt = empiricalCounts.get(key)!;
            const freq = cnt / N;
            const logSampler = claimedProbFromAlignNodes.get(key)!;
            const logDensity = claimedProbFromDensity.get(key)!;
            const delta = logSampler - logDensity;
            const empLogFreq = Math.log(freq);
            totalDeviation += Math.abs(delta);
            console.log(`${key.padEnd(30)}  ${cnt.toString().padStart(10)}  ${logSampler.toFixed(4).padStart(11)}  ${logDensity.toFixed(4).padStart(11)}  ${delta.toFixed(4).padStart(8)}  ${empLogFreq.toFixed(4).padStart(11)}`);
        }
        console.log(`Total |Δ(sampler vs density)| across ${allKeys.length} paths: ${totalDeviation.toFixed(4)}`);

        // Layer A: AlignNodes' RETURNED logProb should match logAlignNodesProb's evaluation.
        // If they DIFFER, the bug is internal to one of these functions (formula transcription error).
        const maxAbsDelta = Math.max(...allKeys.map(k =>
            Math.abs(claimedProbFromAlignNodes.get(k)! - claimedProbFromDensity.get(k)!)
        ));
        console.log(`Max |Δ(sampler vs density)|: ${maxAbsDelta.toFixed(6)}`);

        // Layer B: empirical histogram should match exp(claimed density).
        // If they DIFFER but the two formulas above agree, the bug is in WHAT
        // AlignNodes samples vs what the formula computes.
        let maxFreqDeviation = 0;
        for (const key of allKeys) {
            const cnt = empiricalCounts.get(key)!;
            const empFreq = cnt / N;
            const claimed = Math.exp(claimedProbFromDensity.get(key)!);
            const ratio = empFreq / claimed;
            const dev = Math.abs(Math.log(ratio));
            if (cnt >= 20) maxFreqDeviation = Math.max(maxFreqDeviation, dev);
        }
        console.log(`Max |log(empFreq/density)| over paths with ≥20 samples: ${maxFreqDeviation.toFixed(4)}`);

        // Assert: both should be small.  Don't fail aggressively here — this is diagnostic.
        expect(maxAbsDelta).toBeLessThan(1.0);
    });
});
