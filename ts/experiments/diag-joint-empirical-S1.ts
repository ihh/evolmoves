/**
 * Empirical joint Q at S1.  Run AlignSubtree from S1 with fixed (nodes,
 * rootNode, leaves) N times.  Count occurrences of each outcome (the
 * iter outputs).  Compare to the kernel's claimed exp(sumLog_h_1) for
 * those outcomes.
 *
 * Tuple: root=3, leaves=[1,0].  This is the "violating" tuple.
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
    return parts.join('||');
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
    const leaves = [1, 0];

    process.stderr.write(`Probing tuple: root=${rootNode}, leaves=${leaves}\n\n`);

    // === Empirical joint Q at S1 ===
    process.stderr.write(`=== From S1 with seed varying ===\n`);
    const N = 30000;
    let nS3 = 0, nS1 = 0, nOther = 0, nError = 0;
    let sumLogHR_S1_to_S3 = 0, sumLogHR_S1_to_S1 = 0;
    const t0 = Date.now();
    for (let k = 0; k < N; k++) {
        const rng = mersenneTwisterRNG(50000 + k);
        try {
            const [proposed, logHR, br] = await AlignSubtree(
                rng, nodes, rootNode, [...leaves], S1_msa, bandWidth, params,
            );
            if (!isValidHistory(proposed) || Number.isNaN(logHR)) { nError++; continue; }
            const tk = fullHistoryKey(proposed);
            if (tk === S3_key) { nS3++; sumLogHR_S1_to_S3 += logHR; }
            else if (tk === S1_key) { nS1++; sumLogHR_S1_to_S1 += logHR; }
            else { nOther++; }
        } catch (e) { nError++; continue; }
    }
    process.stderr.write(`N=${N}, S3=${nS3}, S1=${nS1}, Other=${nOther}, Error=${nError}, time=${((Date.now()-t0)/1000).toFixed(1)}s\n`);
    process.stderr.write(`P(S1→S3) = ${nS3/N} log = ${Math.log(nS3/N).toFixed(4)}\n`);
    process.stderr.write(`P(S1→S1) = ${nS1/N} log = ${Math.log(nS1/N).toFixed(4)}\n`);
    process.stderr.write(`mean logHR (S1→S3) = ${(sumLogHR_S1_to_S3/Math.max(nS3,1)).toFixed(4)}\n`);
    process.stderr.write(`mean logHR (S1→S1) = ${(sumLogHR_S1_to_S1/Math.max(nS1,1)).toFixed(4)}\n`);

    // === Empirical joint Q at S3 ===
    process.stderr.write(`\n=== From S3 with seed varying ===\n`);
    let nS3f = 0, nS1f = 0, nOtherF = 0, nErrorF = 0;
    let sumLogHR_S3_to_S1 = 0, sumLogHR_S3_to_S3 = 0;
    const t2 = Date.now();
    for (let k = 0; k < N; k++) {
        const rng = mersenneTwisterRNG(60000 + k);
        try {
            const [proposed, logHR, br] = await AlignSubtree(
                rng, nodes, rootNode, [...leaves], S3_msa, bandWidth, params,
            );
            if (!isValidHistory(proposed) || Number.isNaN(logHR)) { nErrorF++; continue; }
            const tk = fullHistoryKey(proposed);
            if (tk === S1_key) { nS1f++; sumLogHR_S3_to_S1 += logHR; }
            else if (tk === S3_key) { nS3f++; sumLogHR_S3_to_S3 += logHR; }
            else { nOtherF++; }
        } catch (e) { nErrorF++; continue; }
    }
    process.stderr.write(`N=${N}, S1=${nS1f}, S3=${nS3f}, Other=${nOtherF}, Error=${nErrorF}, time=${((Date.now()-t2)/1000).toFixed(1)}s\n`);
    process.stderr.write(`P(S3→S1) = ${nS1f/N} log = ${Math.log(nS1f/N).toFixed(4)}\n`);
    process.stderr.write(`P(S3→S3) = ${nS3f/N} log = ${Math.log(nS3f/N).toFixed(4)}\n`);
    process.stderr.write(`mean logHR (S3→S1) = ${(sumLogHR_S3_to_S1/Math.max(nS1f,1)).toFixed(4)}\n`);
    process.stderr.write(`mean logHR (S3→S3) = ${(sumLogHR_S3_to_S3/Math.max(nS3f,1)).toFixed(4)}\n`);

    // === DB check ===
    process.stderr.write(`\n=== DB check on (S3, S1) channel ===\n`);
    const logPi_S3 = -15.604, logPi_S1 = -22.963;
    const p_S3_to_S1 = nS1f/N, p_S1_to_S3 = nS3/N;
    const meanAcc_S3_to_S1 = Math.exp(Math.min(0, sumLogHR_S3_to_S1/Math.max(nS1f,1)));
    const meanAcc_S1_to_S3 = Math.exp(Math.min(0, sumLogHR_S1_to_S3/Math.max(nS3,1)));
    process.stderr.write(`π(S3)=exp(${logPi_S3}), π(S1)=exp(${logPi_S1})\n`);
    process.stderr.write(`P(propose S1 | S3) = ${p_S3_to_S1.toExponential(3)}\n`);
    process.stderr.write(`P(propose S3 | S1) = ${p_S1_to_S3.toExponential(3)}\n`);
    process.stderr.write(`mean accept(S3→S1) = ${meanAcc_S3_to_S1.toExponential(3)}\n`);
    process.stderr.write(`mean accept(S1→S3) = ${meanAcc_S1_to_S3.toExponential(3)}\n`);
    const lhs = logPi_S3 + Math.log(p_S3_to_S1) + Math.log(meanAcc_S3_to_S1);
    const rhs = logPi_S1 + Math.log(p_S1_to_S3) + Math.log(meanAcc_S1_to_S3);
    process.stderr.write(`log[π(S3) · P(prop S1|S3) · acc(S3→S1)] = ${lhs.toFixed(4)}\n`);
    process.stderr.write(`log[π(S1) · P(prop S3|S1) · acc(S1→S3)] = ${rhs.toFixed(4)}\n`);
    process.stderr.write(`DB residual (LHS - RHS) = ${(lhs - rhs).toFixed(4)} nats\n`);

    // For each direction, also check sub-aux distribution of logHR.
    process.stderr.write(`\n=== Summary ===\n`);
    process.stderr.write(`Forward S3→S1 logHR distribution: ${nS1f} samples\n`);
    process.stderr.write(`  mean: ${(sumLogHR_S3_to_S1/Math.max(nS1f,1)).toFixed(4)}\n`);
    process.stderr.write(`Reverse S1→S3 logHR distribution: ${nS3} samples\n`);
    process.stderr.write(`  mean: ${(sumLogHR_S1_to_S3/Math.max(nS3,1)).toFixed(4)}\n`);
}

await main();
