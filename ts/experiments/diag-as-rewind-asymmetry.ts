/**
 * Tighten the statistical case for rewindLogHR asymmetry.
 *
 * For each fixture and each top-K destination from h0:
 *   1. Sample N AlignSubtree proposals from h0, bucket by destination
 *      key.  Record mean(rewindLogHR | h0 → key).
 *   2. Materialise an h_dest for each top destination.  Sample N
 *      proposals from h_dest, bucket by destination.  Record mean(
 *      rewindLogHR | h_dest → key).
 *   3. For each reciprocal pair (h0_key, h_dest_key): compute
 *      mean_fwd + mean_rev.  If kernel is DB-correct at the bucket
 *      level (mean rewindLogHR balances across reciprocal directions),
 *      this should ≈ 0.
 *
 * Test fixtures:
 *   - Balanced (01v01v01) — control, A=B=C=2.  Expected: sums ≈ 0.
 *   - Unbalanced (0101v01v01) — bimodal, A=4, B=C=2.  Expected: sums
 *     significantly nonzero (the 0.142-nat bias previously observed).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import {
    History, BuildMSA, parseTreeAndMSA, isValidHistory,
} from '../history';
import { GetTreeNodes } from '../tree';
import { mersenneTwisterRNG } from '../rng';
import { AlignSubtree, AlignSubtreeBreakdown, SampleSubtree } from '../mcmc';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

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

function historyKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h);
    const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(idx);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

interface ProposalRec {
    targetKey: string;
    rewindLogHR: number;
    proposed: History;
}

async function sampleProposals(
    source: History, leafMap: Map<string, number>, params: TKF92Params, seedBase: number, N: number,
): Promise<{ records: ProposalRec[]; nValid: number; sourceKey: string }> {
    const records: ProposalRec[] = [];
    const sourceKey = historyKey(source, leafMap);
    let nValid = 0;
    for (let i = 0; i < N; i++) {
        const rng = mersenneTwisterRNG(seedBase + i);
        const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, source.tree, 0.6);
        if (leaves.length < 2) continue;
        const filtered = leaves.filter(l => l !== subtreeRoot);
        if (filtered.length < 2) continue;
        const nodesToRealign = new Set(GetTreeNodes(subtree));
        nodesToRealign.add(subtreeRoot);
        try {
            const [proposed, logHR, breakdown] = await AlignSubtree(
                rng, nodesToRealign, subtreeRoot, filtered, source, Infinity, params,
            );
            if (!isValidHistory(proposed) || !Number.isFinite(logHR)) continue;
            records.push({
                targetKey: historyKey(proposed, leafMap),
                rewindLogHR: breakdown.rewindLogHR,
                proposed,
            });
            nValid++;
        } catch { }
    }
    return { records, nValid, sourceKey };
}

function mean(xs: number[]): number { return xs.reduce((s, x) => s + x, 0) / xs.length; }
function stderr(xs: number[]): number {
    const m = mean(xs);
    const v = xs.reduce((s, x) => s + (x - m) ** 2, 0) / xs.length;
    return Math.sqrt(v / xs.length);
}

async function runFixture(name: string, fixtureName: string, N: number): Promise<void> {
    process.stderr.write(`\n=== Fixture: ${name} (${fixtureName.slice(45, 75)}) ===\n`);
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, fixtureName), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', c.seq_A + '-'.repeat(L - c.seq_A.length)],
        ['B', c.seq_B + '-'.repeat(L - c.seq_B.length)],
        ['C', c.seq_C + '-'.repeat(L - c.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    process.stderr.write(`Sampling ${N} AlignSubtree proposals from h0=${historyKey(h0, leafMap)}...\n`);
    const fwd = await sampleProposals(h0, leafMap, params, 100000, N);
    process.stderr.write(`  Valid: ${fwd.nValid}\n`);

    // Top destinations
    const byKey = new Map<string, ProposalRec[]>();
    for (const r of fwd.records) {
        if (!byKey.has(r.targetKey)) byKey.set(r.targetKey, []);
        byKey.get(r.targetKey)!.push(r);
    }
    const top = [...byKey.entries()].sort((a, b) => b[1].length - a[1].length).slice(0, 8);

    process.stderr.write(`\nTop 8 destination keys from h0, with rewindLogHR stats:\n`);
    process.stderr.write(`  N(h0→key)  mean(rewindLogHR fwd)  SE_fwd   key\n`);
    for (const [k, recs] of top) {
        const xs = recs.map(r => r.rewindLogHR);
        process.stderr.write(`  ${String(recs.length).padStart(7)}    ${mean(xs).toFixed(4).padStart(10)}      ${stderr(xs).toFixed(4)}   ${k.slice(0, 60)}\n`);
    }

    // For each non-self top key, also do reverse direction
    process.stderr.write(`\nReciprocal asymmetry check:\n`);
    process.stderr.write(`  pair                                          N_fwd  N_rev  mean_fwd   mean_rev   sum  σ(sum)   z\n`);
    let n_checked = 0;
    for (const [destKey, recs] of top) {
        if (destKey === fwd.sourceKey) continue;
        // Materialise an h_dest
        const dest = recs[0].proposed;
        const rev = await sampleProposals(dest, leafMap, params, 200000 + n_checked * 1000, N);
        const revToSource = rev.records.filter(r => r.targetKey === fwd.sourceKey);
        if (revToSource.length < 50) continue;
        const xs_fwd = recs.map(r => r.rewindLogHR);
        const xs_rev = revToSource.map(r => r.rewindLogHR);
        const m_fwd = mean(xs_fwd); const m_rev = mean(xs_rev);
        const se_fwd = stderr(xs_fwd); const se_rev = stderr(xs_rev);
        const sum = m_fwd + m_rev;
        const sum_se = Math.sqrt(se_fwd * se_fwd + se_rev * se_rev);
        const z = sum / sum_se;
        process.stderr.write(
            `  ${(fwd.sourceKey.slice(0, 25) + '↔' + destKey.slice(0, 25)).padEnd(44)}  ` +
            `${String(recs.length).padStart(5)}  ${String(revToSource.length).padStart(5)}  ` +
            `${m_fwd.toFixed(3).padStart(8)}   ${m_rev.toFixed(3).padStart(8)}   ${sum.toFixed(3).padStart(5)}  ${sum_se.toFixed(3)}   ${z.toFixed(2)}\n`
        );
        n_checked++;
    }
}

async function main() {
    const N = parseInt(process.env.N_SAMPLES ?? '20000', 10);
    await runFixture('SYMMETRIC (control)',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v01v01.json', N);
    await runFixture('UNBALANCED (bimodal)',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json', N);
}

main();
