/**
 * Broad involution check: scan ALL (subtree, leaves) configurations
 * supported by SampleSubtree on the tree, and for each, find a S3→S1
 * proposal and an S1→S3 proposal, then check involution.
 *
 * If some (subtree, leaves) configurations break involution, this localizes
 * which configuration triggers the bug.
 */

import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, isValidHistory } from '../history';
import { AlignSubtree, AlignSubtreeBreakdown, SampleSubtree } from '../mcmc';
import { GetTreeNodes } from '../tree';
import { mersenneTwisterRNG } from '../rng';
import { SmideStatePath, SmideStateIndex } from '../smide';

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
    const lenEntries: string[] = [];
    for (const n of nodes) {
        const l = h.seqLen.get(n);
        lenEntries.push(`${n}=${l ?? '?'}`);
    }
    parts.push('LENS=' + lenEntries.join(','));
    return parts.join('||');
}

async function findProposal(
    src: History, tgtKey: string, nodes: Set<number>, rootNode: number,
    leavesPop: number[], bandWidth: number, params: TKF92Params,
    seedStart: number, maxAttempts: number,
): Promise<{ seed: number, logHR: number, breakdown: AlignSubtreeBreakdown } | null> {
    for (let k = 0; k < maxAttempts; k++) {
        const seed = seedStart + k;
        const rng = mersenneTwisterRNG(seed);
        try {
            const [proposed, logHR, breakdown] = await AlignSubtree(
                rng, nodes, rootNode, [...leavesPop], src, bandWidth, params,
            );
            if (!isValidHistory(proposed) || Number.isNaN(logHR)) continue;
            const propKey = fullHistoryKey(proposed);
            if (propKey === tgtKey) return { seed, logHR, breakdown };
        } catch (e) { continue; }
    }
    return null;
}

async function main() {
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;

    const S3_msa = parseTreeAndMSA(newick, new Map([
        ['A', '0101'], ['B', '--01'], ['C', '01--'], ['P', '****'], ['R', '****'],
    ]), alphabet).history;
    const S1_msa = parseTreeAndMSA(newick, new Map([
        ['A', '01--01'], ['B', '----01'], ['C', '--01--'], ['P', '----**'], ['R', '--****'],
    ]), alphabet).history;

    const S3_key = fullHistoryKey(S3_msa);
    const S1_key = fullHistoryKey(S1_msa);

    const bandWidth = Infinity;

    // Enumerate (subtree, rootNode, leaves) by sampling many SampleSubtree outputs.
    // Tally unique (subtree-set, leaves-array) tuples.
    const expansionProb = 0.6;
    const tuples = new Map<string, { nodes: Set<number>, rootNode: number, leaves: number[], count: number }>();
    const seedRng = mersenneTwisterRNG(99999);
    for (let i = 0; i < 50000; i++) {
        const [subtree, rootNode, leaves] = SampleSubtree(seedRng, S3_msa.tree, expansionProb);
        if (leaves.length < 2) continue;
        const filteredLeaves = leaves.filter(l => l !== rootNode);
        if (filteredLeaves.length < 2) continue;
        const nodes = new Set(GetTreeNodes(subtree));
        nodes.add(rootNode);
        const key = `nodes=${[...nodes].sort()}|root=${rootNode}|leaves=${filteredLeaves}`;
        if (!tuples.has(key)) {
            tuples.set(key, { nodes, rootNode, leaves: filteredLeaves, count: 1 });
        } else {
            tuples.get(key)!.count++;
        }
    }
    process.stderr.write(`Found ${tuples.size} unique (subtree, root, leaves) tuples in 50000 SampleSubtree calls.\n\n`);

    // For each tuple, find S3→S1 and S1→S3 proposals; check involution.
    const results: Array<{
        key: string, count: number,
        fwd_logHR: number | null, rev_logHR: number | null, sum: number | null,
        fwd_breakdown: AlignSubtreeBreakdown | null, rev_breakdown: AlignSubtreeBreakdown | null,
    }> = [];
    for (const [key, t] of [...tuples.entries()].sort((a, b) => -(a[1].count - b[1].count))) {
        const fwd = await findProposal(S3_msa, S1_key, t.nodes, t.rootNode, t.leaves, bandWidth, params, 1, 5000);
        const rev = await findProposal(S1_msa, S3_key, t.nodes, t.rootNode, t.leaves, bandWidth, params, 1, 5000);
        const fwdLogHR = fwd ? fwd.logHR : null;
        const revLogHR = rev ? rev.logHR : null;
        const sum = (fwd && rev) ? fwd.logHR + rev.logHR : null;
        results.push({
            key, count: t.count,
            fwd_logHR: fwdLogHR, rev_logHR: revLogHR, sum,
            fwd_breakdown: fwd?.breakdown ?? null,
            rev_breakdown: rev?.breakdown ?? null,
        });
    }

    process.stderr.write(`Tuple | count | fwd_logHR | rev_logHR | sum (should be 0)\n`);
    process.stderr.write(`------|-------|-----------|-----------|--------------------\n`);
    for (const r of results) {
        const sumStr = r.sum !== null ? r.sum.toFixed(4) : 'n/a';
        const fwdStr = r.fwd_logHR !== null ? r.fwd_logHR.toFixed(4) : 'n/a';
        const revStr = r.rev_logHR !== null ? r.rev_logHR.toFixed(4) : 'n/a';
        process.stderr.write(`${r.key} | ${r.count} | ${fwdStr} | ${revStr} | ${sumStr}\n`);
    }

    process.stderr.write(`\n=== Tuples with non-zero sum (involution violation) ===\n`);
    for (const r of results) {
        if (r.sum !== null && Math.abs(r.sum) > 1e-3) {
            process.stderr.write(`${r.key}\n`);
            process.stderr.write(`  fwd_logHR=${r.fwd_logHR!.toFixed(4)}, rev_logHR=${r.rev_logHR!.toFixed(4)}, sum=${r.sum.toFixed(4)}\n`);
            if (r.fwd_breakdown && r.rev_breakdown) {
                process.stderr.write(`  fwd: rewindLogHR=${r.fwd_breakdown.rewindLogHR.toFixed(4)}, ψFwd=${r.fwd_breakdown.logProbSampledPathsFwd.toFixed(4)}, ψRev=${r.fwd_breakdown.logSampledPathsProbRev_usingPostRebuild.toFixed(4)}\n`);
                process.stderr.write(`  rev: rewindLogHR=${r.rev_breakdown.rewindLogHR.toFixed(4)}, ψFwd=${r.rev_breakdown.logProbSampledPathsFwd.toFixed(4)}, ψRev=${r.rev_breakdown.logSampledPathsProbRev_usingPostRebuild.toFixed(4)}\n`);
            }
        }
    }
}

main();
