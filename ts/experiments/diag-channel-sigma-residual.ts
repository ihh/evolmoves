/**
 * Measure σ-invariance residual per (rootNode, leaves) channel on
 * the bimodal direct-repeat fixture, with the line 2873 fix applied.
 *
 * For each channel, sample N forward AS at h=S3 and N at h=S1.
 * Record mean(rewindLogHR fwd) and mean(rewindLogHR rev).  Under
 * detailed balance + correct framework, fwd + rev should = 0.
 *
 * After the fix, channels that previously failed (per prior agent's
 * data: root=3 full-tree at +0.975 nat, root=0/1/4 with 3-branch
 * subtree at +0.7 to +1.0 nat) should be re-checked.  Any remaining
 * non-zero residuals localize where the bias still lives.
 */
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { AlignSubtree } from '../mcmc';
import { mersenneTwisterRNG } from '../rng';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FIXTURE_ROOT = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases');
const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;

const h_S3 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '--01'], ['C', '01--'], ['P', '****'], ['R', '****'],
]), alphabet).history;
const h_S1 = parseTreeAndMSA(newick, new Map([
    ['A', '01--01'], ['B', '----01'], ['C', '--01--'], ['P', '----**'], ['R', '--****'],
]), alphabet).history;

function historyKey(h: History): string {
    const tb = [...h.tree].sort();
    const pw: string[] = [];
    for (const bk of tb) {
        const [a, b] = bk.split(',').map(Number);
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
    }
    const lens = [...h.seqLen.entries()].sort((a, b) => a[0] - b[0]).map(([n, l]) => `${n}=${l}`).join(',');
    return 'PW=' + pw.join('|') + '||LENS=' + lens;
}

const k_S3 = historyKey(h_S3);
const k_S1 = historyKey(h_S1);

const nodeA = h_S3.nodeName.nameToNode.get('A')!;
const nodeB = h_S3.nodeName.nameToNode.get('B')!;
const nodeC = h_S3.nodeName.nameToNode.get('C')!;
const nodeP = h_S3.nodeName.nameToNode.get('P')!;
const nodeR = h_S3.nodeName.nameToNode.get('R')!;
const allNodes = new Set([nodeA, nodeB, nodeC, nodeP, nodeR]);

async function measureChannel(
    src: History, target_key: string,
    rootNode: number, orderedLeaves: number[], nodes: Set<number>,
    N: number,
): Promise<{ reached: number; meanRewindLogHR: number; meanLogHR: number; iterRecordsExample?: unknown }> {
    let reached = 0;
    let sumRewindLogHR = 0;
    let sumLogHR = 0;
    for (let trial = 0; trial < N; trial++) {
        const rng = mersenneTwisterRNG(91000000 + trial);
        const [h_prime, logHR, breakdown] = await AlignSubtree(
            rng, nodes, rootNode, [...orderedLeaves], src, 50, params,
        );
        if (historyKey(h_prime) !== target_key) continue;
        reached++;
        const rewindLogHR = (breakdown.sumLog_h_2 ?? 0) - (breakdown.sumLog_h_1 ?? 0);
        sumRewindLogHR += rewindLogHR;
        sumLogHR += logHR;
    }
    return {
        reached,
        meanRewindLogHR: reached ? sumRewindLogHR / reached : NaN,
        meanLogHR: reached ? sumLogHR / reached : NaN,
    };
}

const N = 5000;
console.log(`N = ${N} forward AS proposals per direction per channel\n`);
console.log(`Bug channels are those with |meanRewindLogHR_fwd + meanRewindLogHR_rev| significantly > 0.\n`);

// Channels to test: cover (rootNode, orderedLeaves) for the bimodal fixture, including
// channels prior agent identified as failing σ-invariance with their full / partial trees.
const channels: Array<{ name: string; rootNode: number; leaves: number[]; subtreeNodes: Set<number> }> = [
    { name: 'root=1(B), leaves=[3,0]=[C,A]   (full T)', rootNode: nodeB, leaves: [nodeC, nodeA], subtreeNodes: allNodes },
    { name: 'root=3(C), leaves=[1,0]=[B,A]   (full T)', rootNode: nodeC, leaves: [nodeB, nodeA], subtreeNodes: allNodes },
    { name: 'root=1(B), leaves=[0,3]=[A,C]   (full T)', rootNode: nodeB, leaves: [nodeA, nodeC], subtreeNodes: allNodes },
    { name: 'root=3(C), leaves=[0,1]=[A,B]   (full T)', rootNode: nodeC, leaves: [nodeA, nodeB], subtreeNodes: allNodes },
    { name: 'root=0(A), leaves=[1,3]=[B,C]   (full T)', rootNode: nodeA, leaves: [nodeB, nodeC], subtreeNodes: allNodes },
    { name: 'root=0(A), leaves=[3,1]=[C,B]   (full T)', rootNode: nodeA, leaves: [nodeC, nodeB], subtreeNodes: allNodes },
    { name: 'root=4(R), leaves=[1,0]=[B,A]   (full T)', rootNode: nodeR, leaves: [nodeB, nodeA], subtreeNodes: allNodes },
    { name: 'root=4(R), leaves=[3,0]=[C,A]   (full T)', rootNode: nodeR, leaves: [nodeC, nodeA], subtreeNodes: allNodes },
];

console.log(`${'Channel'.padEnd(42)} ${'fwd reach'.padStart(10)} ${'rev reach'.padStart(10)} ${'fwd_rewLHR'.padStart(11)} ${'rev_rewLHR'.padStart(11)} ${'sum (σ-inv)'.padStart(12)}`);
console.log('-'.repeat(100));
for (const ch of channels) {
    const fwd = await measureChannel(h_S3, k_S1, ch.rootNode, ch.leaves, ch.subtreeNodes, N);
    const rev = await measureChannel(h_S1, k_S3, ch.rootNode, ch.leaves, ch.subtreeNodes, N);
    const sigmaSum = fwd.meanRewindLogHR + rev.meanRewindLogHR;
    console.log(
        `${ch.name.padEnd(42)} ${String(fwd.reached).padStart(10)} ${String(rev.reached).padStart(10)} `
        + `${fwd.meanRewindLogHR.toFixed(4).padStart(11)} ${rev.meanRewindLogHR.toFixed(4).padStart(11)} `
        + `${sigmaSum.toFixed(4).padStart(12)}`
    );
}
