/**
 * Direct SamplePaths sampler/density consistency check on bimodal source histories.
 *
 * Reconstructs each top-bias source state from the bimodal fixture, then calls
 * SamplePaths N=20000 times. For each branch, tabulate empirical frequency of
 * each distinct path outcome and compare to exp(per-branch claim) where the
 * claim is computed via logPathTransProb(path) - logPairAlignGapProb(alignment)
 * (the analytical formula used by AlignTraceback as its returned logProb).
 *
 * If sampler/density match: per-branch empirical → exp(claim).
 * If not: SamplePaths has a sampler bug (or AlignTraceback's reported logProb
 * doesn't match its actual sampling distribution).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { SubtreeBranches, GetTreeNodes, parseBranch, makeBranchKey } from '../tree';
import { SamplePaths } from '../mcmc';
import { logPathTransProb, logPairAlignGapProb } from '../hmm';
import { mersenneTwisterRNG } from '../rng';
import { runMCMC, MoveType } from '../mcmc-runner';

function fullHistoryKey(h: History): string {
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b);
    const parts: string[] = [];
    const treeBranches = [...h.tree].sort();
    const pwKeys: string[] = [];
    for (const bk of treeBranches) {
        const [a, b] = bk.split(',').map(Number);
        const pw = h.pairwise.get(a, b);
        if (!pw) continue;
        const pairs = pw.getPairs();
        pwKeys.push(`${bk}:${pairs.map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pwKeys.join('|'));
    const seqEntries: string[] = [];
    for (const n of nodes) {
        const s = h.seqs.get(n);
        seqEntries.push(`${n}=${s ?? '?'}`);
    }
    parts.push('SEQS=' + seqEntries.join(','));
    return parts.join('||');
}

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function main() {
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h_A = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;

    // Test on h_A directly first (the initial state of the chain)
    console.log(`\n=== SamplePaths consistency on h_A (bimodal initial state) ===`);
    console.log(`Branches in subtreeToRealign: ${[...h_A.tree].join(', ')}`);

    const subtree = h_A.tree;  // full tree as subtree
    const nodes = [...GetTreeNodes(subtree)];
    const rootNode = nodes[nodes.length - 1];  // R
    console.log(`rootNode = ${rootNode}`);

    const N = 20000;
    const perBranchOutcomes = new Map<string, Map<string, number>>();  // branch → {path → count}
    let totalCalls = 0;

    for (let i = 0; i < N; i++) {
        const rng = mersenneTwisterRNG(900000 + i);
        const [paths] = SamplePaths(rng, subtree, rootNode, h_A, params);
        for (const branch of subtree) {
            const [a, b] = parseBranch(branch);
            const p = paths.get(a, b)!;
            const key = p.join(',');
            if (!perBranchOutcomes.has(branch)) perBranchOutcomes.set(branch, new Map());
            const m = perBranchOutcomes.get(branch)!;
            m.set(key, (m.get(key) ?? 0) + 1);
        }
        totalCalls++;
    }

    // For each branch, compute empirical freq and compare to claim
    for (const branch of [...subtree].sort()) {
        const [a, b] = parseBranch(branch);
        const ancestor = a === rootNode ? a : b;
        const descendant = a === rootNode ? b : a;
        const branchLength = h_A.branchLength.get(makeBranchKey(ancestor, descendant))!;
        const jointHMM = new TKF92JointPairHMM(params, branchLength);
        const alignment = h_A.pairwise.get(ancestor, descendant)!;
        const seqLenA = h_A.seqLen.get(ancestor)!;
        const seqLenD = h_A.seqLen.get(descendant)!;
        const logAlignGap = logPairAlignGapProb(jointHMM, alignment, seqLenA, seqLenD);

        const outcomes = perBranchOutcomes.get(branch)!;
        console.log(`\nBranch ${branch} (anc=${ancestor}, desc=${descendant}, t=${branchLength}):`);
        console.log(`  Distinct paths: ${outcomes.size}`);
        const sorted = [...outcomes.entries()].sort((x, y) => y[1] - x[1]);
        let sumExpClaim = 0;
        for (const [pathKey, count] of sorted.slice(0, 8)) {
            const path = pathKey.split(',').map(Number);
            const logTrans = logPathTransProb(jointHMM, path);
            const logClaim = logTrans - logAlignGap;
            const empFreq = count / totalCalls;
            const logEmp = Math.log(empFreq);
            const delta = logEmp - logClaim;
            sumExpClaim += Math.exp(logClaim);
            console.log(`  n=${count.toString().padStart(5)}  emp=${empFreq.toFixed(5)}  logEmp=${logEmp.toFixed(4).padStart(8)}  logClaim=${logClaim.toFixed(4).padStart(8)}  Δ=${delta.toFixed(4).padStart(7)}  path=[${pathKey}]`);
        }
        let sumAll = 0;
        for (const [pathKey, count] of outcomes) {
            const path = pathKey.split(',').map(Number);
            const logClaim = logPathTransProb(jointHMM, path) - logAlignGap;
            sumAll += Math.exp(logClaim);
        }
        console.log(`  Σ exp(claim) over observed = ${sumAll.toFixed(6)}  (should ≈ 1)`);
    }
}

main();
