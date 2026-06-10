/**
 * Decompose rewindLogHR asymmetry into Mid and Align components.
 *
 * Uses the newly-added AlignSubtreeBreakdown.rewindLogHR_mid and
 * rewindLogHR_align fields.  For each reciprocal pair on the
 * unbalanced bimodal fixture, identify whether the asymmetry is
 * carried by:
 *   - The Mid component (SampleMidpoint / logSampledMidpointPathProb)
 *   - The Align component (AlignNodes / logAlignNodesProb)
 *   - Both
 *
 * Strategy:
 *   1. From h0 (bimodal), sample N AS proposals.  Bucket by destination
 *      key; track per-bucket statistics on rewindLogHR_mid and
 *      rewindLogHR_align separately.
 *   2. For top non-self destinations, materialize an h_dest, sample N
 *      proposals from h_dest, bucket back, find proposals returning to
 *      h0's bucket key.
 *   3. For each reciprocal pair, report mean(Mid_fwd) + mean(Mid_rev)
 *      and mean(Align_fwd) + mean(Align_rev) with SEs and z-scores.
 *   4. Total = Mid + Align should also be reported (sanity check).
 *
 * If Mid_fwd + Mid_rev ≈ 0 but Align_fwd + Align_rev ≠ 0 → bug in
 *   AlignNodes / logAlignNodesProb.
 * If Mid asymmetric but Align balanced → bug in SampleMidpoint /
 *   logSampledMidpointPathProb.
 * If both asymmetric → both have bugs.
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
import { AlignSubtree, SampleSubtree } from '../mcmc';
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
    rewindLogHR_mid: number;
    rewindLogHR_align: number;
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
                rewindLogHR_mid: breakdown.rewindLogHR_mid ?? 0,
                rewindLogHR_align: breakdown.rewindLogHR_align ?? 0,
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
    process.stderr.write(`\n=== Fixture: ${name} ===\n`);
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

    process.stderr.write(`Sampling ${N} proposals from h0=${historyKey(h0, leafMap)} ...\n`);
    const fwd = await sampleProposals(h0, leafMap, params, 100000, N);
    process.stderr.write(`  Valid: ${fwd.nValid}\n`);

    const byKey = new Map<string, ProposalRec[]>();
    for (const r of fwd.records) {
        if (!byKey.has(r.targetKey)) byKey.set(r.targetKey, []);
        byKey.get(r.targetKey)!.push(r);
    }
    const top = [...byKey.entries()].sort((a, b) => b[1].length - a[1].length).slice(0, 6);

    process.stderr.write(`\nPer-destination Mid/Align decomposition (forward):\n`);
    process.stderr.write(`  N    mean(total)  mean(Mid)  mean(Align)   destination\n`);
    for (const [k, recs] of top) {
        const totals = recs.map(r => r.rewindLogHR);
        const mids = recs.map(r => r.rewindLogHR_mid);
        const aligns = recs.map(r => r.rewindLogHR_align);
        process.stderr.write(
            `  ${String(recs.length).padStart(5)}  ${mean(totals).toFixed(4).padStart(11)}  ${mean(mids).toFixed(4).padStart(9)}  ${mean(aligns).toFixed(4).padStart(11)}   ${k.slice(0, 50)}\n`
        );
    }

    process.stderr.write(`\nReciprocal-pair Mid+Align decomposition:\n`);
    process.stderr.write(`  pair                                          N_fwd N_rev   Mid_fwd  Mid_rev  Σ_Mid  z_Mid  | Aln_fwd Aln_rev  Σ_Aln  z_Aln  |  Σ_tot  z_tot\n`);
    let nChecked = 0;
    for (const [destKey, recs] of top) {
        if (destKey === fwd.sourceKey) continue;
        const dest = recs[0].proposed;
        const rev = await sampleProposals(dest, leafMap, params, 200000 + nChecked * 1000, N);
        const revToSource = rev.records.filter(r => r.targetKey === fwd.sourceKey);
        if (revToSource.length < 50) continue;

        const fmid = recs.map(r => r.rewindLogHR_mid);
        const rmid = revToSource.map(r => r.rewindLogHR_mid);
        const falign = recs.map(r => r.rewindLogHR_align);
        const ralign = revToSource.map(r => r.rewindLogHR_align);
        const ftot = recs.map(r => r.rewindLogHR);
        const rtot = revToSource.map(r => r.rewindLogHR);

        const m_fmid = mean(fmid), m_rmid = mean(rmid);
        const m_falign = mean(falign), m_ralign = mean(ralign);
        const m_ftot = mean(ftot), m_rtot = mean(rtot);

        const se_fmid = stderr(fmid), se_rmid = stderr(rmid);
        const se_falign = stderr(falign), se_ralign = stderr(ralign);
        const se_ftot = stderr(ftot), se_rtot = stderr(rtot);

        const sum_mid = m_fmid + m_rmid;
        const sum_align = m_falign + m_ralign;
        const sum_tot = m_ftot + m_rtot;

        const se_sum_mid = Math.sqrt(se_fmid * se_fmid + se_rmid * se_rmid);
        const se_sum_align = Math.sqrt(se_falign * se_falign + se_ralign * se_ralign);
        const se_sum_tot = Math.sqrt(se_ftot * se_ftot + se_rtot * se_rtot);

        const z_mid = sum_mid / se_sum_mid;
        const z_align = sum_align / se_sum_align;
        const z_tot = sum_tot / se_sum_tot;

        const pair = `${fwd.sourceKey.slice(0, 22)}↔${destKey.slice(0, 22)}`.padEnd(46);
        process.stderr.write(
            `  ${pair} ${String(recs.length).padStart(5)} ${String(revToSource.length).padStart(5)}  ` +
            `${m_fmid.toFixed(3).padStart(7)} ${m_rmid.toFixed(3).padStart(7)} ${sum_mid.toFixed(3).padStart(6)} ${z_mid.toFixed(2).padStart(5)}  | ` +
            `${m_falign.toFixed(3).padStart(7)} ${m_ralign.toFixed(3).padStart(7)} ${sum_align.toFixed(3).padStart(6)} ${z_align.toFixed(2).padStart(5)}  | ` +
            `${sum_tot.toFixed(3).padStart(6)} ${z_tot.toFixed(2).padStart(5)}\n`
        );
        nChecked++;
    }
}

async function main() {
    const N = parseInt(process.env.N_SAMPLES ?? '30000', 10);
    await runFixture('SYMMETRIC (control, A=B=C=01)',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v01v01.json', N);
    await runFixture('UNBALANCED (bimodal, A=0101, B=C=01)',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json', N);
}

main();
