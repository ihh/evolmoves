/**
 * Direct SamplePaths vs logSampledPathsProb empirical consistency test.
 *
 * For bimodal source state #8 (|z|-rank 31): visits=60, bias 3.4×.
 * Reconstruct h_src by running chain briefly to find this state, then:
 *   1. Call SamplePaths N=50000 times to sample ψ.
 *   2. Per branch, tabulate distinct ψ outcomes and their frequencies.
 *   3. For each outcome, compute analytical density via
 *      logPathTransProb(path) - logPairAlignGapProb(alignment).
 *   4. Compare empirical fraction to exp(density). Compute z-scores.
 *
 * If sampler matches density: per-branch empirical → exp(per-branch density).
 * If not: SamplePaths samples from a different distribution than
 * logSampledPathsProb claims, which would break augmented MH (Gibbs step
 * preserves wrong distribution).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { SubtreeBranches, GetTreeNodes, parseBranch, makeBranchKey } from '../tree';
import { SamplePaths } from '../mcmc';
import { runMCMC, MoveType } from '../mcmc-runner';
import { logPathTransProb, logPairAlignGapProb } from '../hmm';
import { mersenneTwisterRNG } from '../rng';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function fullHistoryKey(h: History): string {
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b);
    const parts: string[] = [];
    const tb = [...h.tree].sort();
    const pw: string[] = [];
    for (const bk of tb) {
        const [a, b] = bk.split(',').map(Number);
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pw.join('|'));
    const se: string[] = [];
    for (const n of nodes) { const s = h.seqs.get(n); se.push(`${n}=${s ?? '?'}`); }
    parts.push('SEQS=' + se.join(','));
    return parts.join('||');
}

async function main() {
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;

    // Target keys to find via chain (the moderately-biased high-visit wrong states)
    // From the bias-table audit, state 8 = |z|-rank 31, visits=60, key starts with:
    //   PW=0,2:0-0;1-1|1,2:0-0;1-1|2,4:0-2;1-3|3,4:0-2;1-3
    const targetSubstr = '0,2:0-0;1-1|1,2:0-0;1-1|2,4:0-2;1-3|3,4:0-2;1-3';
    let foundSnapshot: History | null = null;
    await runMCMC(h0, {
        seed: 20260524, numIterations: 200000, params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity,
        thinning: 1, burnIn: 0, logScaleBound: 0.5,
        skipSampledHistoriesStorage: true,
        onProposal: (h_pre: History, _h_p, _i, moveType: MoveType, _a, _b: unknown) => {
            if (moveType !== 'alignSubtree') return;
            if (foundSnapshot) return;
            const key = fullHistoryKey(h_pre);
            if (key.includes(targetSubstr)) {
                foundSnapshot = h_pre;
            }
        },
    });

    if (!foundSnapshot) {
        console.log('Did not find target state. Aborting.');
        process.exit(1);
    }
    const h_target: History = foundSnapshot;
    console.log(`Found target snapshot. Key: ${fullHistoryKey(h_target).slice(0, 100)}`);
    console.log(`Branches: ${[...h_target.tree].join(', ')}`);

    // Now sample SamplePaths from this state N times
    const subtree = h_target.tree;
    const rootNode = [...GetTreeNodes(subtree)][0]; // arbitrary root choice
    const N = 50000;
    const perBranchCounts = new Map<string, Map<string, number>>();
    for (let i = 0; i < N; i++) {
        const rng = mersenneTwisterRNG(800000 + i);
        const [paths] = SamplePaths(rng, subtree, rootNode, h_target, params);
        for (const branch of subtree) {
            const [a, b] = parseBranch(branch);
            const ancestor = a === rootNode ? a : b;
            const descendant = a === rootNode ? b : a;
            const p = paths.get(ancestor, descendant)!;
            const key = p.join(',');
            if (!perBranchCounts.has(branch)) perBranchCounts.set(branch, new Map());
            const m = perBranchCounts.get(branch)!;
            m.set(key, (m.get(key) ?? 0) + 1);
        }
    }

    // Compute analytical density for each (branch, outcome) and compare to empirical
    for (const branch of [...subtree].sort()) {
        const [a, b] = parseBranch(branch);
        const ancestor = a === rootNode ? a : b;
        const descendant = a === rootNode ? b : a;
        const branchLength = h_target.branchLength.get(makeBranchKey(ancestor, descendant))!;
        const jointHMM = new TKF92JointPairHMM(params, branchLength);
        const alignment = h_target.pairwise.get(ancestor, descendant)!;
        const seqLenA = h_target.seqLen.get(ancestor)!;
        const seqLenD = h_target.seqLen.get(descendant)!;
        const logAlignGap = logPairAlignGapProb(jointHMM, alignment, seqLenA, seqLenD);

        const outcomes = perBranchCounts.get(branch)!;
        console.log(`\nBranch ${branch} (anc=${ancestor} t=${branchLength}, lens=${seqLenA},${seqLenD}, ${outcomes.size} distinct outcomes):`);
        const sorted = [...outcomes.entries()].sort((x, y) => y[1] - x[1]);
        let sumExpClaim = 0;
        let maxZ = 0;
        for (const [pathKey, count] of sorted.slice(0, 10)) {
            const pathArr = pathKey.split(',').map(Number);
            const logTrans = logPathTransProb(jointHMM, pathArr);
            const logClaim = logTrans - logAlignGap;
            const empFreq = count / N;
            const logEmp = Math.log(empFreq);
            const expected = Math.exp(logClaim) * N;
            const sigma = Math.sqrt(expected * Math.max(1 - Math.exp(logClaim), 1e-12));
            const z = (count - expected) / Math.max(sigma, 1e-9);
            if (Math.abs(z) > Math.abs(maxZ)) maxZ = z;
            sumExpClaim += Math.exp(logClaim);
            console.log(`  n=${String(count).padStart(6)}  emp=${empFreq.toFixed(5)}  logEmp=${logEmp.toFixed(4).padStart(8)}  logClaim=${logClaim.toFixed(4).padStart(8)}  Δ=${(logEmp-logClaim).toFixed(4).padStart(7)}  z=${z.toFixed(2).padStart(6)}  path=[${pathKey}]`);
        }
        let sumAll = 0;
        for (const [pathKey] of outcomes) {
            const pathArr = pathKey.split(',').map(Number);
            const logClaim = logPathTransProb(jointHMM, pathArr) - logAlignGap;
            sumAll += Math.exp(logClaim);
        }
        console.log(`  Σ exp(claim) over observed = ${sumAll.toFixed(6)}  (should ≈ 1)`);
        console.log(`  Max |z| in top 10: ${Math.abs(maxZ).toFixed(2)}`);
    }
}

await main();
