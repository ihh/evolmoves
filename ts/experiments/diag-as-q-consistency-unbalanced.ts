/**
 * Direct Q-consistency check for AlignSubtree on UNBALANCED siblings.
 *
 * Approach (per _stat_kernel_q_density.test.ts Measurement 1):
 *   1. Pick fixed source history h0 (bimodal fixture, unbalanced siblings).
 *   2. Run N AlignSubtree proposals from h0; bucket by destination
 *      multiLeafMatchKey.  Each proposal also records logHR and
 *      sub-components (logQ_fwd, logQ_rev, rewindLogHR, targetRatio).
 *   3. Identify the most-frequently-reached destination key.
 *      Materialize one h_dest matching that key.
 *   4. Run N AlignSubtree proposals from h_dest; bucket by destination.
 *      Find proposals that return to h0's bucket key.
 *   5. Compute:
 *      - log Q_emp(h0 → h_dest_key) = log(N(h0→h_dest_key) / N)
 *      - log Q_emp(h_dest → h0_key) = log(N(h_dest→h0_key) / N)
 *      - kernel-claimed log Q ratio = logHR − target_ratio
 *        (this should equal log Q_emp(rev) − log Q_emp(fwd) for DB to hold)
 *   6. If kernel-claimed and empirical Q ratios differ → kernel's Q
 *      computation is bugged.  Direct H-R violation.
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
    logHR: number;
    targetRatio: number;
    rewindLogHR: number;
    fwdQDensity: number;
    revQDensityPost: number;
    proposed: History;
}

async function sampleProposalsFrom(
    sourceHistory: History, leafMap: Map<string, number>, params: TKF92Params,
    rngSeedBase: number, N: number,
): Promise<{ sourceKey: string; records: ProposalRec[]; nValid: number; nSkipped: number }> {
    const sourceKey = historyKey(sourceHistory, leafMap);
    const records: ProposalRec[] = [];
    let nValid = 0, nSkipped = 0;
    for (let i = 0; i < N; i++) {
        const rng = mersenneTwisterRNG(rngSeedBase + i);
        const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, sourceHistory.tree, 0.6);
        if (leaves.length < 2) { nSkipped++; continue; }
        const filtered = leaves.filter(l => l !== subtreeRoot);
        if (filtered.length < 2) { nSkipped++; continue; }
        const nodesToRealign = new Set(GetTreeNodes(subtree));
        nodesToRealign.add(subtreeRoot);
        try {
            const [proposed, logHR, breakdown] = await AlignSubtree(
                rng, nodesToRealign, subtreeRoot, filtered, sourceHistory, Infinity, params,
            );
            if (!isValidHistory(proposed) || !Number.isFinite(logHR)) { nSkipped++; continue; }
            const targetRatio = breakdown.logTargetHistoryPrime - breakdown.logTargetHistory;
            records.push({
                targetKey: historyKey(proposed, leafMap), logHR, targetRatio,
                rewindLogHR: breakdown.rewindLogHR,
                fwdQDensity: breakdown.logProbSampledPathsFwd,
                revQDensityPost: breakdown.logSampledPathsProbRev_usingPostRebuild,
                proposed,
            });
            nValid++;
        } catch { nSkipped++; }
    }
    return { sourceKey, records, nValid, nSkipped };
}

async function main() {
    const N = parseInt(process.env.N_SAMPLES ?? '20000', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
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

    process.stderr.write(`Source h0 key: ${historyKey(h0, leafMap)}\n`);
    process.stderr.write(`Sampling N=${N} AlignSubtree proposals from h0...\n`);

    const fwd = await sampleProposalsFrom(h0, leafMap, params, 100000, N);
    process.stderr.write(`  Valid: ${fwd.nValid}, skipped: ${fwd.nSkipped}\n`);

    // Bucket destinations
    const destCounts = new Map<string, { count: number; logHRSum: number; targetRatioSum: number;
                                         fwdQSum: number; revQSum: number; rewindSum: number;
                                         representative: History | null }>();
    for (const rec of fwd.records) {
        let e = destCounts.get(rec.targetKey);
        if (!e) { e = { count: 0, logHRSum: 0, targetRatioSum: 0, fwdQSum: 0, revQSum: 0, rewindSum: 0, representative: rec.proposed }; destCounts.set(rec.targetKey, e); }
        e.count++;
        e.logHRSum += rec.logHR;
        e.targetRatioSum += rec.targetRatio;
        e.fwdQSum += rec.fwdQDensity;
        e.revQSum += rec.revQDensityPost;
        e.rewindSum += rec.rewindLogHR;
    }

    process.stderr.write(`\nTop-10 destination buckets from h0:\n`);
    process.stderr.write(`  count  freq    mean_logHR  mean_targetRatio  mean_fwdQ  mean_revQ_post  mean_rewindLogHR  dest_key\n`);
    const sorted = [...destCounts.entries()].sort((a, b) => b[1].count - a[1].count);
    for (const [k, v] of sorted.slice(0, 10)) {
        const n = v.count;
        process.stderr.write(`  ${String(n).padStart(5)}  ${(n / fwd.nValid).toFixed(4)}  ${(v.logHRSum / n).toFixed(3).padStart(10)}  ${(v.targetRatioSum / n).toFixed(3).padStart(16)}  ${(v.fwdQSum / n).toFixed(3).padStart(9)}  ${(v.revQSum / n).toFixed(3).padStart(14)}  ${(v.rewindSum / n).toFixed(3).padStart(16)}  ${k.slice(0, 50)}\n`);
    }

    // Pick most-frequent destination (other than self-loop) and run reverse
    const selfKey = historyKey(h0, leafMap);
    const top = sorted.find(([k]) => k !== selfKey);
    if (!top) { process.stderr.write(`\nNo non-self-loop destination found.\n`); return; }
    const [topKey, topEntry] = top;
    if (!topEntry.representative) { process.stderr.write(`\nNo representative for ${topKey}.\n`); return; }

    process.stderr.write(`\n=== Reverse-direction check ===\n`);
    process.stderr.write(`From the most-frequent non-self destination key: ${topKey}\n`);
    process.stderr.write(`Sampling N=${N} AlignSubtree proposals from h_dest...\n`);
    const rev = await sampleProposalsFrom(topEntry.representative, leafMap, params, 300000, N);
    process.stderr.write(`  Valid: ${rev.nValid}, skipped: ${rev.nSkipped}\n`);

    // Count proposals from h_dest that return to source key
    const revToSource = rev.records.filter(r => r.targetKey === selfKey).length;
    const fwdToTop = topEntry.count;

    // Empirical Q ratios
    const logQ_emp_fwd = Math.log(fwdToTop / fwd.nValid);
    const logQ_emp_rev = Math.log(revToSource / rev.nValid);
    const logQ_emp_ratio = logQ_emp_rev - logQ_emp_fwd;

    // Kernel-claimed Q ratios (from logHR − targetRatio, averaged)
    const mean_logHR_fwd = topEntry.logHRSum / topEntry.count;
    const mean_targetRatio_fwd = topEntry.targetRatioSum / topEntry.count;
    const kernel_logQ_ratio_fwd = mean_logHR_fwd - mean_targetRatio_fwd;

    // Compute analogous for reverse direction (mean over rev proposals to source key)
    const revToSourceRecs = rev.records.filter(r => r.targetKey === selfKey);
    let mean_logHR_rev = NaN, mean_targetRatio_rev = NaN, kernel_logQ_ratio_rev = NaN;
    if (revToSourceRecs.length > 0) {
        mean_logHR_rev = revToSourceRecs.reduce((s, r) => s + r.logHR, 0) / revToSourceRecs.length;
        mean_targetRatio_rev = revToSourceRecs.reduce((s, r) => s + r.targetRatio, 0) / revToSourceRecs.length;
        kernel_logQ_ratio_rev = mean_logHR_rev - mean_targetRatio_rev;
    }

    process.stderr.write(`\nReciprocal-pair Q analysis:\n`);
    process.stderr.write(`  N(h0 → h_dest_key):           ${fwdToTop}  (emp Q_fwd = ${(fwdToTop / fwd.nValid).toFixed(5)})\n`);
    process.stderr.write(`  N(h_dest → h0_key):           ${revToSource}  (emp Q_rev = ${(revToSource / rev.nValid).toFixed(5)})\n`);
    process.stderr.write(`  log Q_emp_rev − log Q_emp_fwd:    ${logQ_emp_ratio.toFixed(3)}\n`);
    process.stderr.write(`  kernel-claimed log Q ratio (fwd direction, h0→h_dest): ${kernel_logQ_ratio_fwd.toFixed(3)}\n`);
    process.stderr.write(`  kernel-claimed log Q ratio (rev direction, h_dest→h0): ${kernel_logQ_ratio_rev.toFixed(3)}\n`);
    process.stderr.write(`\n`);
    process.stderr.write(`If kernel-claimed Q ratio (fwd) matches empirical log(Q_rev/Q_fwd), the kernel's H-R is self-consistent at the Q level.\n`);
    process.stderr.write(`Discrepancy at this stage = direct evidence of Q misspecification.\n`);
    process.stderr.write(`\n  | kernel_logQ_ratio_fwd − log(Q_emp_rev/Q_emp_fwd) | = ${Math.abs(kernel_logQ_ratio_fwd - logQ_emp_ratio).toFixed(3)}\n`);
    process.stderr.write(`  | kernel_logQ_ratio_rev + log(Q_emp_rev/Q_emp_fwd) | = ${Math.abs(kernel_logQ_ratio_rev + logQ_emp_ratio).toFixed(3)}\n`);
}

main();
