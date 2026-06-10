/**
 * Involution check for the S3↔S1 AS channel.
 *
 * Given the captured S3→S1 proposal (subtree=full, orderedLeaves=[3,0],
 * rootNode=1), call AlignSubtree from both S3 and S1 with the SAME inputs.
 * Find S3→S1 and S1→S3 proposals in each direction, capture their breakdown,
 * and check involution:
 *   logHR_S3→S1 + logHR_S1→S3 ≟ 0 (perfect involution, no bias)
 *   logHR_S3→S1 + logHR_S1→S3 = +1.62 (bug magnitude on this channel)
 *
 * Also captures the matched-reverse iter records to see WHICH iter's terms
 * disagree between forward and reverse directions.
 */

import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, isValidHistory } from '../history';
import { AlignSubtree, AlignSubtreeBreakdown } from '../mcmc';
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

function pathSummary(p: SmideStatePath | undefined): string {
    if (!p) return '<undefined>';
    return `[${p.map(s => SmideStateIndex[s] ?? s).join(',')}]`;
}

async function findProposal(
    src: History, tgtKey: string, nodes: Set<number>, rootNode: number,
    leavesPop: number[], bandWidth: number, params: TKF92Params,
    seedStart: number, maxAttempts: number,
): Promise<{ seed: number, logHR: number, breakdown: AlignSubtreeBreakdown, proposed: History } | null> {
    for (let k = 0; k < maxAttempts; k++) {
        const seed = seedStart + k;
        const rng = mersenneTwisterRNG(seed);
        try {
            const [proposed, logHR, breakdown] = await AlignSubtree(
                rng, nodes, rootNode, [...leavesPop], src, bandWidth, params,
            );
            if (!isValidHistory(proposed) || Number.isNaN(logHR)) continue;
            const propKey = fullHistoryKey(proposed);
            if (propKey === tgtKey) return { seed, logHR, breakdown, proposed };
        } catch (e) { continue; }
    }
    return null;
}

function dumpBreakdown(label: string, br: AlignSubtreeBreakdown, logHR: number) {
    process.stderr.write(`\n=== ${label} ===\n`);
    process.stderr.write(`logHR_kernel = ${logHR.toFixed(6)}\n`);
    process.stderr.write(`rewindLogHR = ${br.rewindLogHR.toFixed(6)}\n`);
    process.stderr.write(`sumLog_h_1 = ${br.sumLog_h_1!.toFixed(6)}\n`);
    process.stderr.write(`sumLog_h_2 = ${br.sumLog_h_2!.toFixed(6)}\n`);
    process.stderr.write(`  mid: h_1=${br.sumLog_h_1_mid!.toFixed(6)} h_2=${br.sumLog_h_2_mid!.toFixed(6)}\n`);
    process.stderr.write(`  align: h_1=${br.sumLog_h_1_align!.toFixed(6)} h_2=${br.sumLog_h_2_align!.toFixed(6)}\n`);
    process.stderr.write(`logProbSampledPathsFwd = ${br.logProbSampledPathsFwd.toFixed(6)}\n`);
    process.stderr.write(`logSampledPathsProbRev (postRebuild) = ${br.logSampledPathsProbRev_usingPostRebuild.toFixed(6)}\n`);
    process.stderr.write(`logTargetHistory = ${br.logTargetHistory.toFixed(6)}\n`);
    process.stderr.write(`logTargetHistoryPrime = ${br.logTargetHistoryPrime.toFixed(6)}\n`);
    process.stderr.write(`orderedLeaves = ${JSON.stringify(br.orderedLeaves)}\n`);
    process.stderr.write(`subtreeBranches = ${JSON.stringify(br.subtreeBranches)}\n`);
    process.stderr.write(`Iter records (${br.iterRecords!.length}):\n`);
    for (let i = 0; i < br.iterRecords!.length; i++) {
        const r = br.iterRecords![i];
        process.stderr.write(`  Iter ${i}: type=${r.type} l=${r.l} m=${r.m} n=${r.n} x=${r.x}\n`);
        if (r.phi_lm) process.stderr.write(`    phi_lm = ${pathSummary(r.phi_lm)}\n`);
        if (r.phi_mn) process.stderr.write(`    phi_mn = ${pathSummary(r.phi_mn)}\n`);
        process.stderr.write(`    phi_mx = ${pathSummary(r.phi_mx)}\n`);
        process.stderr.write(`    log_h1: mid=${r.log_h1_mid?.toFixed(4) ?? 'n/a'} align=${r.log_h1_align.toFixed(4)}\n`);
        process.stderr.write(`    log_h2: mid=${r.log_h2_mid?.toFixed(4) ?? 'n/a'} align=${r.log_h2_align.toFixed(4)}\n`);
    }
    process.stderr.write(`Initial sampledPaths:\n`);
    for (const [bk, p] of br.initialSampledPaths!) {
        process.stderr.write(`  ${bk}: ${pathSummary(p)}\n`);
    }
}

async function main() {
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;

    const S3_msa = parseTreeAndMSA(newick, new Map([
        ['A', '0101'],
        ['B', '--01'],
        ['C', '01--'],
        ['P', '****'],
        ['R', '****'],
    ]), alphabet).history;
    const S1_msa = parseTreeAndMSA(newick, new Map([
        ['A', '01--01'],
        ['B', '----01'],
        ['C', '--01--'],
        ['P', '----**'],
        ['R', '--****'],
    ]), alphabet).history;

    const S3_key = fullHistoryKey(S3_msa);
    const S1_key = fullHistoryKey(S1_msa);

    const bandWidth = Infinity;
    const rootNode = 1;
    const nodes = new Set([0, 1, 2, 3, 4]);
    const leaves = [3, 0];  // pop order

    process.stderr.write(`Searching for S3→S1 proposal...\n`);
    const fwd = await findProposal(S3_msa, S1_key, nodes, rootNode, leaves, bandWidth, params, 1, 200000);
    if (!fwd) { process.stderr.write(`No S3→S1 proposal.\n`); return; }
    process.stderr.write(`Found at seed=${fwd.seed}\n`);
    dumpBreakdown(`S3 → S1`, fwd.breakdown, fwd.logHR);

    process.stderr.write(`\n\nSearching for S1→S3 proposal...\n`);
    const rev = await findProposal(S1_msa, S3_key, nodes, rootNode, leaves, bandWidth, params, 1, 200000);
    if (!rev) { process.stderr.write(`No S1→S3 proposal.\n`); return; }
    process.stderr.write(`Found at seed=${rev.seed}\n`);
    dumpBreakdown(`S1 → S3`, rev.breakdown, rev.logHR);

    process.stderr.write(`\n=== INVOLUTION CHECK ===\n`);
    const sum = fwd.logHR + rev.logHR;
    process.stderr.write(`logHR_fwd + logHR_rev = ${fwd.logHR.toFixed(4)} + ${rev.logHR.toFixed(4)} = ${sum.toFixed(4)}\n`);
    process.stderr.write(`Expected if perfect involution: 0.0000\n`);
    process.stderr.write(`Expected bias: ~+1.617 nats\n`);

    // Per-component:
    const rewindSum = fwd.breakdown.rewindLogHR + rev.breakdown.rewindLogHR;
    process.stderr.write(`rewindLogHR_fwd + rewindLogHR_rev = ${rewindSum.toFixed(4)}\n`);
    const psiRevSum = fwd.breakdown.logSampledPathsProbRev_usingPostRebuild + rev.breakdown.logSampledPathsProbRev_usingPostRebuild;
    const psiFwdSum = fwd.breakdown.logProbSampledPathsFwd + rev.breakdown.logProbSampledPathsFwd;
    process.stderr.write(`psiRev_fwd + psiRev_rev = ${psiRevSum.toFixed(4)}\n`);
    process.stderr.write(`psiFwd_fwd + psiFwd_rev = ${psiFwdSum.toFixed(4)}\n`);
    const targetSum = (fwd.breakdown.logTargetHistoryPrime - fwd.breakdown.logTargetHistory)
                    + (rev.breakdown.logTargetHistoryPrime - rev.breakdown.logTargetHistory);
    process.stderr.write(`(target' - target)_fwd + (target' - target)_rev = ${targetSum.toFixed(4)}\n`);
    process.stderr.write(`Sum of components should = 0 by exact involution.\n`);

    // Per-iter rewind decomposition
    process.stderr.write(`\nrewind mid: fwd=${fwd.breakdown.rewindLogHR_mid!.toFixed(4)} rev=${rev.breakdown.rewindLogHR_mid!.toFixed(4)} sum=${(fwd.breakdown.rewindLogHR_mid! + rev.breakdown.rewindLogHR_mid!).toFixed(4)}\n`);
    process.stderr.write(`rewind align: fwd=${fwd.breakdown.rewindLogHR_align!.toFixed(4)} rev=${rev.breakdown.rewindLogHR_align!.toFixed(4)} sum=${(fwd.breakdown.rewindLogHR_align! + rev.breakdown.rewindLogHR_align!).toFixed(4)}\n`);
}

await main();
