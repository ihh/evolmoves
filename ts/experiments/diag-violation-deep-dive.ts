/**
 * Deep-dive on the (root=3, leaves=[1,0]) violation found by diag-broad-involution.
 *
 * Capture both directions' full iter records, captured inputs, then compare
 * what each iter does in forward vs reverse direction.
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

function dumpBreakdown(label: string, br: AlignSubtreeBreakdown, logHR: number, src: History) {
    process.stderr.write(`\n=== ${label} ===\n`);
    process.stderr.write(`Starting at: ${fullHistoryKey(src).substring(0,200)}...\n`);
    process.stderr.write(`logHR_kernel = ${logHR.toFixed(6)}\n`);
    process.stderr.write(`rewindLogHR = ${br.rewindLogHR.toFixed(6)}\n`);
    process.stderr.write(`sumLog_h_1 = ${br.sumLog_h_1!.toFixed(6)} = mid ${br.sumLog_h_1_mid!.toFixed(4)} + align ${br.sumLog_h_1_align!.toFixed(4)}\n`);
    process.stderr.write(`sumLog_h_2 = ${br.sumLog_h_2!.toFixed(6)} = mid ${br.sumLog_h_2_mid!.toFixed(4)} + align ${br.sumLog_h_2_align!.toFixed(4)}\n`);
    process.stderr.write(`logProbSampledPathsFwd = ${br.logProbSampledPathsFwd.toFixed(6)}\n`);
    process.stderr.write(`logSampledPathsProbRev_postRebuild = ${br.logSampledPathsProbRev_usingPostRebuild.toFixed(6)}\n`);
    process.stderr.write(`logSampledPathsProbRev_usingPsi = ${br.logSampledPathsProbRev_usingPsi.toFixed(6)}\n`);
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
        if (r._capturedInputs) {
            const ci = r._capturedInputs;
            process.stderr.write(`    INPUTS:\n`);
            process.stderr.write(`      l_lm=${ci.l_lm} l_mx=${ci.l_mx}\n`);
            if (ci.phi_ln_input) process.stderr.write(`      phi_ln = ${pathSummary(ci.phi_ln_input)}\n`);
            if (ci.psi_lm) process.stderr.write(`      psi_lm = ${pathSummary(ci.psi_lm)}\n`);
            if (ci.psi_mn) process.stderr.write(`      psi_mn = ${pathSummary(ci.psi_mn)}\n`);
            if (ci.psi_mx) process.stderr.write(`      psi_mx = ${pathSummary(ci.psi_mx)}\n`);
            if (ci.history_prime_pre_iter) {
                process.stderr.write(`      h_prime_pre_iter: ${fullHistoryKey(ci.history_prime_pre_iter).substring(0,200)}\n`);
            }
            if (ci.history_0) {
                process.stderr.write(`      h_0 (peel snapshot for reverse density): ${fullHistoryKey(ci.history_0).substring(0,200)}\n`);
            }
            if (ci.h_mx_post) {
                process.stderr.write(`      h_post (post-iter): ${fullHistoryKey(ci.h_mx_post).substring(0,200)}\n`);
            }
        }
    }
    process.stderr.write(`Initial sampledPaths (after AlignSubtreeRecordSplits):\n`);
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
        ['A', '0101'], ['B', '--01'], ['C', '01--'], ['P', '****'], ['R', '****'],
    ]), alphabet).history;
    const S1_msa = parseTreeAndMSA(newick, new Map([
        ['A', '01--01'], ['B', '----01'], ['C', '--01--'], ['P', '----**'], ['R', '--****'],
    ]), alphabet).history;

    const S3_key = fullHistoryKey(S3_msa);
    const S1_key = fullHistoryKey(S1_msa);

    const bandWidth = Infinity;
    const rootNode = 3;
    const nodes = new Set([0, 1, 2, 3, 4]);
    const leaves = [1, 0];  // pop returns 0 first

    process.stderr.write(`Probing tuple: root=${rootNode}, leaves=${leaves}\n\n`);

    const fwd = await findProposal(S3_msa, S1_key, nodes, rootNode, leaves, bandWidth, params, 1, 50000);
    if (!fwd) { process.stderr.write(`No S3→S1 proposal.\n`); return; }
    process.stderr.write(`Found S3→S1 at seed=${fwd.seed}\n`);
    dumpBreakdown(`S3 → S1`, fwd.breakdown, fwd.logHR, S3_msa);

    const rev = await findProposal(S1_msa, S3_key, nodes, rootNode, leaves, bandWidth, params, 1, 50000);
    if (!rev) { process.stderr.write(`No S1→S3 proposal.\n`); return; }
    process.stderr.write(`Found S1→S3 at seed=${rev.seed}\n`);
    dumpBreakdown(`S1 → S3`, rev.breakdown, rev.logHR, S1_msa);

    process.stderr.write(`\n=== Per-iter symmetry check ===\n`);
    process.stderr.write(`Per-iter log_h_1_fwd should equal log_h_2_rev (and vice versa).\n`);
    for (let i = 0; i < Math.min(fwd.breakdown.iterRecords!.length, rev.breakdown.iterRecords!.length); i++) {
        const f = fwd.breakdown.iterRecords![i];
        const r = rev.breakdown.iterRecords![i];
        process.stderr.write(`\nIter ${i}:\n`);
        process.stderr.write(`  fwd: type=${f.type} l=${f.l} m=${f.m} n=${f.n} x=${f.x}\n`);
        process.stderr.write(`  rev: type=${r.type} l=${r.l} m=${r.m} n=${r.n} x=${r.x}\n`);
        process.stderr.write(`  fwd.log_h1_mid=${f.log_h1_mid?.toFixed(4) ?? 'n/a'} -- rev.log_h2_mid=${r.log_h2_mid?.toFixed(4) ?? 'n/a'} (should match by involution)\n`);
        process.stderr.write(`  fwd.log_h2_mid=${f.log_h2_mid?.toFixed(4) ?? 'n/a'} -- rev.log_h1_mid=${r.log_h1_mid?.toFixed(4) ?? 'n/a'} (should match)\n`);
        process.stderr.write(`  fwd.log_h1_align=${f.log_h1_align.toFixed(4)} -- rev.log_h2_align=${r.log_h2_align.toFixed(4)} (should match)\n`);
        process.stderr.write(`  fwd.log_h2_align=${f.log_h2_align.toFixed(4)} -- rev.log_h1_align=${r.log_h1_align.toFixed(4)} (should match)\n`);
    }

    process.stderr.write(`\n=== Summary ===\n`);
    const fwdLogHR_total = fwd.logHR, revLogHR_total = rev.logHR;
    process.stderr.write(`logHR_fwd + logHR_rev = ${fwdLogHR_total.toFixed(4)} + ${revLogHR_total.toFixed(4)} = ${(fwdLogHR_total + revLogHR_total).toFixed(4)}\n`);
    const rewindSum = fwd.breakdown.rewindLogHR + rev.breakdown.rewindLogHR;
    process.stderr.write(`rewindLogHR_fwd + rewindLogHR_rev = ${fwd.breakdown.rewindLogHR.toFixed(4)} + ${rev.breakdown.rewindLogHR.toFixed(4)} = ${rewindSum.toFixed(4)}\n`);
    const psiSum = (fwd.breakdown.logSampledPathsProbRev_usingPostRebuild - fwd.breakdown.logProbSampledPathsFwd)
                  + (rev.breakdown.logSampledPathsProbRev_usingPostRebuild - rev.breakdown.logProbSampledPathsFwd);
    process.stderr.write(`(psiRev - psiFwd)_fwd + (psiRev - psiFwd)_rev = ${psiSum.toFixed(4)}\n`);
    const targetSum = (fwd.breakdown.logTargetHistoryPrime - fwd.breakdown.logTargetHistory)
                    + (rev.breakdown.logTargetHistoryPrime - rev.breakdown.logTargetHistory);
    process.stderr.write(`(target' - target)_fwd + (target' - target)_rev = ${targetSum.toFixed(4)}\n`);
}

void main();
