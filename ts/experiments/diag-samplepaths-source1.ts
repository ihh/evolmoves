/**
 * SamplePaths sampler/density check on source #1 (the 1066× bias state from
 * focused-probe). This state has non-deterministic ψ on branch (1, 2) per
 * earlier analysis: 4 distinct paths with frequencies 0.5357, 0.4226, 0.0212,
 * 0.0204. Now compute the analytical density for each path and compare.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { GetTreeNodes, parseBranch, makeBranchKey } from '../tree';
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

    // Source #1 from focused-probe key (|z|-rank 2):
    const targetSubstr = '0,2:1-0;2-1;3-2|1,2:1-3|2,4:0-0;1-1;2-2;3-3|3,4:0-0;1-1';
    let snapshot: History | null = null;
    await runMCMC(h0, {
        seed: 20260524, numIterations: 200000, params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity,
        thinning: 1, burnIn: 0, logScaleBound: 0.5,
        skipSampledHistoriesStorage: true,
        onProposal: (h_pre: History, _h, _i, mt: MoveType, _a, _b: unknown) => {
            if (mt !== 'alignSubtree' || snapshot) return;
            if (fullHistoryKey(h_pre).includes(targetSubstr)) snapshot = h_pre;
        },
    });

    if (!snapshot) {
        console.log('Did not find source #1. Aborting.');
        process.exit(1);
    }
    const h: History = snapshot;
    console.log(`Found source #1. Key: ${fullHistoryKey(h).slice(0, 100)}`);

    // Sample N times using FULL subtree like AS does. Try multiple rootNodes since
    // SampleSubtree may pick any node.
    const subtree = h.tree;
    const nodes = [...GetTreeNodes(subtree)];
    const N = 50000;

    for (const rootNode of nodes) {
        console.log(`\n=== rootNode = ${rootNode} ===`);
        const perBranchCounts = new Map<string, Map<string, number>>();
        for (let i = 0; i < N; i++) {
            const rng = mersenneTwisterRNG(700000 + i);
            const [paths] = SamplePaths(rng, subtree, rootNode, h, params);
            for (const branch of subtree) {
                const [a, b] = parseBranch(branch);
                const m = a === rootNode ? a : b;
                const n = a === rootNode ? b : a;  // wrong heuristic, mirrors the code
                const ancestor = a === rootNode ? a : b;
                const descendant = a === rootNode ? b : a;
                const p = paths.get(ancestor, descendant)!;
                const key = p.join(',');
                if (!perBranchCounts.has(branch)) perBranchCounts.set(branch, new Map());
                const mp = perBranchCounts.get(branch)!;
                mp.set(key, (mp.get(key) ?? 0) + 1);
            }
        }

        for (const branch of [...subtree].sort()) {
            const [a, b] = parseBranch(branch);
            const ancestor = a === rootNode ? a : b;
            const descendant = a === rootNode ? b : a;
            const branchLength = h.branchLength.get(makeBranchKey(ancestor, descendant))!;
            const jointHMM = new TKF92JointPairHMM(params, branchLength);
            const alignment = h.pairwise.get(ancestor, descendant)!;
            const seqLenA = h.seqLen.get(ancestor)!;
            const seqLenD = h.seqLen.get(descendant)!;
            const logAlignGap = logPairAlignGapProb(jointHMM, alignment, seqLenA, seqLenD);
            const outcomes = perBranchCounts.get(branch)!;
            if (outcomes.size === 1) {
                console.log(`  ${branch}: 1 outcome (deterministic). OK.`);
                continue;
            }
            console.log(`  ${branch} (anc=${ancestor} desc=${descendant} t=${branchLength}, lens=${seqLenA},${seqLenD}, ${outcomes.size} distinct):`);
            const sorted = [...outcomes.entries()].sort((x, y) => y[1] - x[1]);
            let sumExpClaim = 0;
            for (const [pathKey, count] of sorted.slice(0, 10)) {
                const pathArr = pathKey.split(',').map(Number);
                const logTrans = logPathTransProb(jointHMM, pathArr);
                const logClaim = logTrans - logAlignGap;
                const empFreq = count / N;
                const logEmp = Math.log(empFreq);
                const expected = Math.exp(logClaim) * N;
                const sigma = Math.sqrt(expected * Math.max(1 - Math.exp(logClaim), 1e-12));
                const z = (count - expected) / Math.max(sigma, 1e-9);
                sumExpClaim += Math.exp(logClaim);
                console.log(`    n=${String(count).padStart(6)}  emp=${empFreq.toFixed(5)}  logClaim=${logClaim.toFixed(4).padStart(8)}  Δ=${(logEmp-logClaim).toFixed(4).padStart(7)}  z=${z.toFixed(2).padStart(6)}  path=[${pathKey}]`);
            }
            let sumAll = 0;
            for (const [pathKey] of outcomes) {
                const pathArr = pathKey.split(',').map(Number);
                sumAll += Math.exp(logPathTransProb(jointHMM, pathArr) - logAlignGap);
            }
            console.log(`    Σ exp(claim) over observed = ${sumAll.toFixed(6)} (top 10 partial Σ=${sumExpClaim.toFixed(6)})`);
        }
    }
}

await main();
