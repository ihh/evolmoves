/**
 * Composition-bug localization, 2026-05-29.
 *
 * Goal: pick ONE specific S3→S1 AS proposal on the bimodal direct-repeat
 * fixture, capture every input to every per-iter sampler call inside
 * AlignSubtreeRewindSplits, then recompute log_h_1 and log_h_2 from scratch
 * by re-invoking the per-iter samplers / density functions with the
 * captured inputs.  Find which iter's term differs between the kernel's
 * reported value and what the sampler actually does.
 *
 * Strategy:
 *  1. Reconstruct S3_msa = canonical state (logπ ≈ -15.6).
 *  2. From S3, draw fresh AS proposals until one targets S1 (matching the
 *     full key from the chain dump).  Capture the seed and the resulting
 *     breakdown (with _capturedInputs per iter populated).
 *  3. For each iter:
 *      (a) Re-run the per-iter sampler from the captured pre-iter
 *          context with a NEW seed N=10000 times; tally how often the
 *          sampler produces the SPECIFIC outcome.  Compare empirical
 *          frequency to exp(log_h1).
 *      (b) Re-call the density function (logSplitAndAlignProbDecomposed
 *          or logAlignNodesProb) with the captured inputs and outcomes
 *          to verify the kernel's reported log_h1 / log_h2.
 *      (c) Empirically estimate log_h2: re-run AS rewind from the
 *          post-iter state N=10000 times, count how often the
 *          matched-reverse aux occurs.
 *
 * Run via: `ALIGNSUBTREE_DIAG_CAPTURE_INPUTS=1 npx ts-node ts/experiments/diag-composition-bug-localize.ts`
 */

import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, isValidHistory, BuildMSA } from '../history';
import {
    AlignSubtree, SampleSubtree, SamplePaths, SplitAndAlign, AlignNodes,
    logSplitAndAlignProbDecomposed, logAlignNodesProb,
    AlignSubtreeIterRecord, AlignSubtreeBreakdown,
} from '../mcmc';
import { GetTreeNodes } from '../tree';
import { seededRNG, mersenneTwisterRNG, withCallCount, fastForwardRNG } from '../rng';
import { SmideStatePath, SmideStateIndex } from '../smide';
import { StatePathToPairAlign } from '../hmm';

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

async function main() {
    if (process.env.ALIGNSUBTREE_DIAG_CAPTURE_INPUTS !== '1') {
        process.stderr.write(`WARNING: ALIGNSUBTREE_DIAG_CAPTURE_INPUTS env var not set; _capturedInputs will be missing.\n`);
        process.stderr.write(`Re-run with: ALIGNSUBTREE_DIAG_CAPTURE_INPUTS=1 npx ts-node ...\n`);
        return;
    }

    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;

    // Read S1, S3 keys from chain dump
    const chainPath = '/tmp/long-chain-postrefactor/db-report-seed-20260601.json';
    const chainData = JSON.parse(fs.readFileSync(chainPath, 'utf8'));
    const candidates: Array<{ key: string, visits: number, lp: number }> = [];
    for (const [k, v] of Object.entries(chainData.visits)) {
        const lp = chainData.logPi[k];
        if (lp === undefined || !Number.isFinite(lp)) continue;
        candidates.push({ key: k, visits: v as number, lp });
    }
    candidates.sort((a, b) => -(a.visits - b.visits));
    const S3 = candidates.find(cc => Math.abs(cc.lp - (-15.604)) < 0.05 && cc.visits > 100000);
    const S1 = candidates.find(cc => Math.abs(cc.lp - (-22.963)) < 0.05 && cc.visits > 300);
    if (!S3 || !S1) {
        process.stderr.write(`Failed to find S1/S3 in chain data. Found: S3=${!!S3}, S1=${!!S1}\n`);
        return;
    }
    process.stderr.write(`S1: logπ=${S1.lp.toFixed(4)} chain_visits=${S1.visits}\n`);
    process.stderr.write(`  key: ${S1.key}\n`);
    process.stderr.write(`S3: logπ=${S3.lp.toFixed(4)} chain_visits=${S3.visits}\n`);
    process.stderr.write(`  key: ${S3.key}\n\n`);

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

    const S3_keyConstructed = fullHistoryKey(S3_msa);
    const S1_keyConstructed = fullHistoryKey(S1_msa);
    process.stderr.write(`Constructed S3 key matches chain S3? ${S3_keyConstructed === S3.key}\n`);
    process.stderr.write(`Constructed S1 key matches chain S1? ${S1_keyConstructed === S1.key}\n\n`);
    if (S3_keyConstructed !== S3.key || S1_keyConstructed !== S1.key) {
        process.stderr.write(`Bailing out — synthesis mismatch.\n`);
        return;
    }

    // Find a S3→S1 proposal.
    const expansionProb = 0.6;
    const bandWidth = Infinity;
    const MAX_SEARCH = 200000;
    let foundSeed: number | null = null;
    let foundLogHR: number | null = null;
    let foundBreakdown: AlignSubtreeBreakdown | null = null;
    let foundProposed: History | null = null;

    process.stderr.write(`Searching for S3→S1 proposal (max ${MAX_SEARCH} iters)...\n`);
    const t0 = Date.now();
    const SEARCH_SEED = 20260601;
    const seedRng = seededRNG(SEARCH_SEED);

    let attempts = 0;
    for (let iter = 0; iter < MAX_SEARCH; iter++) {
        attempts++;
        const [subtree, rootNode, leaves] = SampleSubtree(seedRng, S3_msa.tree, expansionProb);
        if (leaves.length < 2) continue;
        const filteredLeaves = leaves.filter(l => l !== rootNode);
        if (filteredLeaves.length < 2) continue;
        const nodes = new Set(GetTreeNodes(subtree));
        nodes.add(rootNode);

        try {
            const [proposed, logHR, breakdown] = await AlignSubtree(
                seedRng, nodes, rootNode, filteredLeaves, S3_msa, bandWidth, params,
            );
            if (!isValidHistory(proposed)) continue;
            if (Number.isNaN(logHR)) continue;
            const tgtKey = fullHistoryKey(proposed);
            if (tgtKey === S1.key) {
                foundSeed = SEARCH_SEED;
                foundLogHR = logHR;
                foundBreakdown = breakdown;
                foundProposed = proposed;
                process.stderr.write(`Found S3→S1 proposal at iter=${iter}, attempts=${attempts}, time=${((Date.now() - t0) / 1000).toFixed(1)}s\n`);
                break;
            }
        } catch (e) { continue; }
    }

    if (foundSeed === null || foundBreakdown === null || foundLogHR === null) {
        process.stderr.write(`No S3→S1 proposal found in ${MAX_SEARCH} attempts.\n`);
        return;
    }

    process.stderr.write(`\n=== Captured S3→S1 proposal ===\n`);
    process.stderr.write(`logHR (kernel) = ${foundLogHR.toFixed(6)}\n`);
    process.stderr.write(`rewindLogHR = ${foundBreakdown.rewindLogHR.toFixed(6)}\n`);
    process.stderr.write(`sumLog_h_1 = ${foundBreakdown.sumLog_h_1!.toFixed(6)}\n`);
    process.stderr.write(`sumLog_h_2 = ${foundBreakdown.sumLog_h_2!.toFixed(6)}\n`);
    process.stderr.write(`sumLog_h_1_mid = ${foundBreakdown.sumLog_h_1_mid!.toFixed(6)}\n`);
    process.stderr.write(`sumLog_h_2_mid = ${foundBreakdown.sumLog_h_2_mid!.toFixed(6)}\n`);
    process.stderr.write(`sumLog_h_1_align = ${foundBreakdown.sumLog_h_1_align!.toFixed(6)}\n`);
    process.stderr.write(`sumLog_h_2_align = ${foundBreakdown.sumLog_h_2_align!.toFixed(6)}\n`);
    process.stderr.write(`logProbSampledPathsFwd = ${foundBreakdown.logProbSampledPathsFwd.toFixed(6)}\n`);
    process.stderr.write(`logSampledPathsProbRev_usingPostRebuild = ${foundBreakdown.logSampledPathsProbRev_usingPostRebuild.toFixed(6)}\n`);
    process.stderr.write(`logTargetHistory (S3) = ${foundBreakdown.logTargetHistory.toFixed(6)}\n`);
    process.stderr.write(`logTargetHistoryPrime (S1) = ${foundBreakdown.logTargetHistoryPrime.toFixed(6)}\n`);
    process.stderr.write(`nStdIters = ${foundBreakdown.nStdIters}, nDegIters = ${foundBreakdown.nDegIters}\n`);
    process.stderr.write(`subtreeBranches = ${JSON.stringify(foundBreakdown.subtreeBranches)}\n`);
    process.stderr.write(`orderedLeaves = ${JSON.stringify(foundBreakdown.orderedLeaves)}\n`);
    process.stderr.write(`\nInitial sampledPaths:\n`);
    for (const [bk, p] of foundBreakdown.initialSampledPaths!) {
        process.stderr.write(`  ${bk}: ${pathSummary(p)}\n`);
    }

    process.stderr.write(`\n=== Per-iter records ===\n`);
    for (let i = 0; i < foundBreakdown.iterRecords!.length; i++) {
        const rec = foundBreakdown.iterRecords![i];
        process.stderr.write(`\nIter ${i}: type=${rec.type}, l=${rec.l}, m=${rec.m}, n=${rec.n}, x=${rec.x}\n`);
        process.stderr.write(`  phi_lm = ${pathSummary(rec.phi_lm)}\n`);
        process.stderr.write(`  phi_mn = ${pathSummary(rec.phi_mn)}\n`);
        process.stderr.write(`  phi_mx = ${pathSummary(rec.phi_mx)}\n`);
        process.stderr.write(`  log_h1_mid = ${rec.log_h1_mid?.toFixed(6) ?? 'n/a'}, log_h1_align = ${rec.log_h1_align.toFixed(6)}\n`);
        process.stderr.write(`  log_h2_mid = ${rec.log_h2_mid?.toFixed(6) ?? 'n/a'}, log_h2_align = ${rec.log_h2_align.toFixed(6)}\n`);
        if (rec._capturedInputs) {
            const ci = rec._capturedInputs;
            process.stderr.write(`  CAPTURED INPUTS:\n`);
            process.stderr.write(`    l_lm=${ci.l_lm} l_mx=${ci.l_mx}\n`);
            if (ci.phi_ln_input) process.stderr.write(`    phi_ln (input to SplitAndAlign) = ${pathSummary(ci.phi_ln_input)}\n`);
            if (ci.psi_lm) process.stderr.write(`    psi_lm (sampledPaths.get(l,m)) = ${pathSummary(ci.psi_lm)}\n`);
            if (ci.psi_mn) process.stderr.write(`    psi_mn (sampledPaths.get(m,n)) = ${pathSummary(ci.psi_mn)}\n`);
            if (ci.psi_mx) process.stderr.write(`    psi_mx (sampledPaths.get(m,x)) = ${pathSummary(ci.psi_mx)}\n`);
            if (ci.history_prime_pre_iter) {
                process.stderr.write(`    history_prime_pre_iter key:\n`);
                process.stderr.write(`      ${fullHistoryKey(ci.history_prime_pre_iter)}\n`);
            }
            if (ci.history_0) {
                process.stderr.write(`    history_0 key (peel snapshot for reverse density):\n`);
                process.stderr.write(`      ${fullHistoryKey(ci.history_0)}\n`);
            }
            if (ci.h_mx_post) {
                process.stderr.write(`    h_mx_post (post-iter history):\n`);
                process.stderr.write(`      ${fullHistoryKey(ci.h_mx_post)}\n`);
            }
        }
    }

    process.stderr.write(`\n=== Recomputing log_h_1 and log_h_2 from captured inputs ===\n`);
    for (let i = 0; i < foundBreakdown.iterRecords!.length; i++) {
        const rec = foundBreakdown.iterRecords![i];
        if (!rec._capturedInputs) continue;
        const ci = rec._capturedInputs;
        process.stderr.write(`\n--- Iter ${i} (${rec.type}) ---\n`);

        if (rec.type === 'std') {
            // Recompute log_h2 via logSplitAndAlignProbDecomposed.
            const guideMSA = BuildMSA(S3_msa);  // = history at start
            const [log_h2_recomp, log_h2_mid_recomp, log_h2_align_recomp] = await logSplitAndAlignProbDecomposed(
                rec.l, rec.m, rec.n, rec.x,
                ci.history_0!, ci.phi_ln_input!,
                ci.psi_lm!, ci.psi_mn!, ci.psi_mx!,
                ci.h_mx_built_msa!, bandWidth, null, params,
            );
            process.stderr.write(`  log_h2_recomp: total=${log_h2_recomp.toFixed(6)} mid=${log_h2_mid_recomp.toFixed(6)} align=${log_h2_align_recomp.toFixed(6)}\n`);
            process.stderr.write(`  log_h2_kernel: mid=${rec.log_h2_mid?.toFixed(6) ?? 'n/a'} align=${rec.log_h2_align.toFixed(6)}\n`);
            const log_h2_kernel_total = (rec.log_h2_mid ?? 0) + rec.log_h2_align;
            process.stderr.write(`  log_h2 diff: total=${(log_h2_recomp - log_h2_kernel_total).toExponential(3)}\n`);

            // Empirical check: run SplitAndAlign N times from captured pre-iter context, count
            // how often it produces this specific (phi_lm, phi_mn, phi_mx) outcome.
            const phi_lm_target = rec.phi_lm!.join(',');
            const phi_mn_target = rec.phi_mn!.join(',');
            const phi_mx_target = rec.phi_mx!.join(',');
            const N_EMP = 20000;
            let nMatch = 0, nSampler = 0;
            // Use guideMSA from captured *history_prime_pre_iter*?  No: the kernel passes the
            // OUTER guideMSA (= BuildMSA(history) computed once at start of AS), so we do the same.
            for (let k = 0; k < N_EMP; k++) {
                const emprng = mersenneTwisterRNG(100000 + k);
                try {
                    const [phi_lm_s, phi_mn_s, phi_mx_s] = await SplitAndAlign(
                        emprng, rec.l, rec.m, rec.n, rec.x,
                        ci.history_prime_pre_iter!, ci.history_x!, ci.phi_ln_input!,
                        ci.l_lm!, ci.l_mx!,
                        guideMSA, bandWidth, null, params,
                        ci.history_0!.nodeName.nodeToName.get(rec.m),
                    );
                    nSampler++;
                    if (
                        phi_lm_s.join(',') === phi_lm_target &&
                        phi_mn_s.join(',') === phi_mn_target &&
                        phi_mx_s.join(',') === phi_mx_target
                    ) nMatch++;
                } catch (e) { continue; }
            }
            const p_emp = nMatch / nSampler;
            const log_p_emp = nMatch > 0 ? Math.log(p_emp) : -Infinity;
            const log_h1_kernel_total = (rec.log_h1_mid ?? 0) + rec.log_h1_align;
            process.stderr.write(`  EMPIRICAL forward: ${nMatch}/${nSampler} = ${p_emp.toExponential(4)}\n`);
            process.stderr.write(`  log(emp)=${log_p_emp.toFixed(4)}, log_h1_kernel=${log_h1_kernel_total.toFixed(4)}, diff=${(log_p_emp - log_h1_kernel_total).toFixed(4)}\n`);
        } else {
            // DEG iter
            // Recompute log_h2 via logAlignNodesProb at history_0 with sampledPaths.get(m, x) and guidepair_rev.
            const log_h2_recomp = await logAlignNodesProb(
                rec.m, rec.x,
                ci.history_0!,
                ci.psi_mx!,
                ci.guidepair_rev!,
                bandWidth, ci.envcoords_mx!, params,
            );
            process.stderr.write(`  log_h2_recomp: ${log_h2_recomp.toFixed(6)}\n`);
            process.stderr.write(`  log_h2_kernel: ${rec.log_h2_align.toFixed(6)}\n`);
            process.stderr.write(`  log_h2 diff: ${(log_h2_recomp - rec.log_h2_align).toExponential(3)}\n`);

            // Empirical check: AlignNodes from pre-iter context.
            const phi_mx_target = rec.phi_mx!.join(',');
            const N_EMP = 20000;
            let nMatch = 0, nSampler = 0;
            for (let k = 0; k < N_EMP; k++) {
                const emprng = mersenneTwisterRNG(200000 + k);
                try {
                    const [phi_mx_s] = await AlignNodes(
                        emprng, rec.m, rec.x,
                        ci.history_prime_pre_iter!, ci.history_x!,
                        ci.l_mx!, ci.a_mx!,
                        bandWidth, ci.envcoords_mx!, params,
                    );
                    nSampler++;
                    if (phi_mx_s.join(',') === phi_mx_target) nMatch++;
                } catch (e) { continue; }
            }
            const p_emp = nMatch / nSampler;
            const log_p_emp = nMatch > 0 ? Math.log(p_emp) : -Infinity;
            process.stderr.write(`  EMPIRICAL forward (DEG): ${nMatch}/${nSampler} = ${p_emp.toExponential(4)}\n`);
            process.stderr.write(`  log(emp)=${log_p_emp.toFixed(4)}, log_h1_kernel=${rec.log_h1_align.toFixed(4)}, diff=${(log_p_emp - rec.log_h1_align).toFixed(4)}\n`);
        }
    }

    // Magnitude check: bias on (S1, S3) channel is +1.62-nat over-shoot
    // (logHR over-claims by 1.62 in S3→S1 direction).
    // sumLog_h_2 - sumLog_h_1 should match the iter-by-iter sum.
    const total_log_h2 = foundBreakdown.iterRecords!.reduce((s, r) => s + (r.log_h2_mid ?? 0) + r.log_h2_align, 0);
    const total_log_h1 = foundBreakdown.iterRecords!.reduce((s, r) => s + (r.log_h1_mid ?? 0) + r.log_h1_align, 0);
    process.stderr.write(`\n=== Magnitude check ===\n`);
    process.stderr.write(`Σ log_h_2 (from records) = ${total_log_h2.toFixed(6)}\n`);
    process.stderr.write(`Σ log_h_1 (from records) = ${total_log_h1.toFixed(6)}\n`);
    process.stderr.write(`Σ log_h_2 - Σ log_h_1 = ${(total_log_h2 - total_log_h1).toFixed(6)}\n`);
    process.stderr.write(`rewindLogHR = ${foundBreakdown.rewindLogHR.toFixed(6)}\n`);
}

await main();
