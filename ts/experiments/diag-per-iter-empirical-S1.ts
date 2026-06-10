/**
 * Empirical per-iter forward Q calibration at S1's reverse-direction iters.
 *
 * The task says: at S1 the forward Q under-claims by 3.86×.  Let me verify
 * this on the specific (root=3, leaves=[1,0]) reverse-direction iter 0.
 *
 * Captured (root=3, leaves=[1,0]) S1→S3 iter 0 (DEG, m=4, x=1):
 *   phi_mx sampled = [S, M, D, D, M, E]
 *   log_h1_align reported = -1.7287
 *   h_prime_pre_iter at S1 = {(3,4) branch with align 0-0;1-1, ...}
 *   h_x = {1} alone with seq "01"
 *   l_mx = 0.67
 *
 * Empirically: sample AlignNodes many times from S1's iter 0 context.
 * Count how often [S,M,D,D,M,E] occurs.  Compare to exp(-1.7287) = 0.1779.
 *
 * Also check the FORWARD direction (S3→S1) iter 0's empirical match against
 * its log_h1 = -0.5926.
 */

import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, BuildMSA, isValidHistory } from '../history';
import {
    AlignSubtree, AlignSubtreeBreakdown,
    AlignNodes, SplitAndAlign,
} from '../mcmc';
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
            const propKey = fullHistoryKey(proposed).substring(0, 200);
            if (propKey === tgtKey.substring(0, 200)) return { seed, logHR, breakdown };
        } catch (e) { continue; }
    }
    return null;
}

async function main() {
    if (process.env.ALIGNSUBTREE_DIAG_CAPTURE_INPUTS !== '1') {
        process.stderr.write(`Set ALIGNSUBTREE_DIAG_CAPTURE_INPUTS=1\n`);
        return;
    }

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
    const leaves = [1, 0];

    // Get forward and reverse breakdowns.
    const fwd = await findProposal(S3_msa, S1_key, nodes, rootNode, leaves, bandWidth, params, 1, 50000);
    if (!fwd) { process.stderr.write(`No S3→S1.\n`); return; }
    const rev = await findProposal(S1_msa, S3_key, nodes, rootNode, leaves, bandWidth, params, 1, 50000);
    if (!rev) { process.stderr.write(`No S1→S3.\n`); return; }

    // === Empirical check on REVERSE direction iter 0 (DEG) ===
    const revIter0 = rev.breakdown.iterRecords![0];
    const ci_rev0 = revIter0._capturedInputs!;
    const phi_mx_rev_target = revIter0.phi_mx.join(',');
    const log_h1_rev_claim = revIter0.log_h1_align;
    process.stderr.write(`=== Reverse direction iter 0 (DEG, m=4, x=1) ===\n`);
    process.stderr.write(`Sampled phi_mx_rev = [${revIter0.phi_mx.map(s => SmideStateIndex[s]).join(',')}]\n`);
    process.stderr.write(`log_h1_align reported = ${log_h1_rev_claim.toFixed(4)}\n`);
    process.stderr.write(`exp(log_h1) = ${Math.exp(log_h1_rev_claim).toFixed(4)}\n`);
    process.stderr.write(`l_mx = ${ci_rev0.l_mx}\n`);
    process.stderr.write(`h_prime_pre_iter (S1 side, DEG iter): ${fullHistoryKey(ci_rev0.history_prime_pre_iter!).substring(0,200)}\n`);

    const N = 100000;
    let nMatch_rev = 0, nTotal_rev = 0;
    // Track outcome distribution
    const outcomes = new Map<string, number>();
    const t0 = Date.now();
    for (let k = 0; k < N; k++) {
        const emprng = mersenneTwisterRNG(300000 + k);
        try {
            const [phi_mx_s] = await AlignNodes(
                emprng, revIter0.m, revIter0.x,
                ci_rev0.history_prime_pre_iter!, ci_rev0.history_x!,
                ci_rev0.l_mx!, ci_rev0.a_mx!,
                bandWidth, ci_rev0.envcoords_mx!, params,
            );
            nTotal_rev++;
            const ok = phi_mx_s.map(s => SmideStateIndex[s]).join(',');
            outcomes.set(ok, (outcomes.get(ok) ?? 0) + 1);
            if (phi_mx_s.join(',') === phi_mx_rev_target) nMatch_rev++;
        } catch (e) { continue; }
    }
    const t1 = Date.now();
    process.stderr.write(`\nN=${N}, matched ${nMatch_rev}/${nTotal_rev} = ${(nMatch_rev/nTotal_rev).toExponential(4)} (time=${((t1-t0)/1000).toFixed(1)}s)\n`);
    const log_emp_rev = nMatch_rev > 0 ? Math.log(nMatch_rev / nTotal_rev) : -Infinity;
    process.stderr.write(`log(emp) = ${log_emp_rev.toFixed(4)}\n`);
    process.stderr.write(`log_h1 - log(emp) = ${(log_h1_rev_claim - log_emp_rev).toFixed(4)} ${Math.abs(log_h1_rev_claim - log_emp_rev) > 0.05 ? '<-- DISCREPANCY' : '(within noise)'}\n`);

    process.stderr.write(`\nOutcome distribution (top 20):\n`);
    const sortedOut = [...outcomes.entries()].sort((a, b) => -(a[1] - b[1]));
    for (let i = 0; i < Math.min(sortedOut.length, 20); i++) {
        const [k, v] = sortedOut[i];
        process.stderr.write(`  ${k}: ${v} (${(v/N).toExponential(3)}) log = ${Math.log(v/N).toFixed(4)}\n`);
    }

    // === Empirical check on FORWARD direction iter 0 (DEG) at same context ===
    const fwdIter0 = fwd.breakdown.iterRecords![0];
    const ci_fwd0 = fwdIter0._capturedInputs!;
    const phi_mx_fwd_target = fwdIter0.phi_mx.join(',');
    const log_h1_fwd_claim = fwdIter0.log_h1_align;
    process.stderr.write(`\n\n=== Forward direction iter 0 (DEG, m=4, x=1) ===\n`);
    process.stderr.write(`Sampled phi_mx_fwd = [${fwdIter0.phi_mx.map(s => SmideStateIndex[s]).join(',')}]\n`);
    process.stderr.write(`log_h1_align reported = ${log_h1_fwd_claim.toFixed(4)}\n`);
    process.stderr.write(`l_mx = ${ci_fwd0.l_mx}\n`);
    process.stderr.write(`h_prime_pre_iter (S3 side, DEG iter): ${fullHistoryKey(ci_fwd0.history_prime_pre_iter!).substring(0,200)}\n`);
    process.stderr.write(`Same h_prime_pre_iter as reverse? ${fullHistoryKey(ci_fwd0.history_prime_pre_iter!) === fullHistoryKey(ci_rev0.history_prime_pre_iter!)}\n`);
    process.stderr.write(`Same h_x? ${fullHistoryKey(ci_fwd0.history_x!) === fullHistoryKey(ci_rev0.history_x!)}\n`);
    process.stderr.write(`Same a_mx? ${JSON.stringify(ci_fwd0.a_mx!.getPairs()) === JSON.stringify(ci_rev0.a_mx!.getPairs())}\n`);
    process.stderr.write(`Same l_mx? ${ci_fwd0.l_mx === ci_rev0.l_mx}\n`);
    process.stderr.write(`\nForward target path: [${fwdIter0.phi_mx.map(s => SmideStateIndex[s]).join(',')}]\n`);
    const phi_mx_fwd_target_str = fwdIter0.phi_mx.map(s => SmideStateIndex[s]).join(',');
    const fwdCount = outcomes.get(phi_mx_fwd_target_str) ?? 0;
    process.stderr.write(`Forward target seen in the REV-DIR empirical: ${fwdCount}/${N} = ${(fwdCount/N).toExponential(3)}\n`);
    process.stderr.write(`Reverse target seen: ${nMatch_rev}/${N} = ${(nMatch_rev/N).toExponential(3)}\n`);
    process.stderr.write(`log_h1_fwd reported: ${log_h1_fwd_claim.toFixed(4)}, observed log = ${Math.log(fwdCount/N).toFixed(4)}\n`);
    process.stderr.write(`log_h1_rev reported: ${log_h1_rev_claim.toFixed(4)}, observed log = ${Math.log(nMatch_rev/N).toFixed(4)}\n`);
}

await main();
