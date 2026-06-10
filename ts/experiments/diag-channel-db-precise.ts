/**
 * Precise channel DB check for (root=3, leaves=[1,0]).
 *
 * Run N proposals from S3, count S3→S1's; sum min(1, exp(logHR)) over those.
 * Run N proposals from S1, count S1→S3's; sum min(1, exp(logHR)) over those.
 *
 * Compute rate(S3→S1) = sum_acc / N; rate(S1→S3) = sum_acc / N.
 * DB requires π(S3) × rate(S3→S1) = π(S1) × rate(S1→S3).
 */

import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, isValidHistory } from '../history';
import { AlignSubtree } from '../mcmc';
import { mersenneTwisterRNG } from '../rng';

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
    const treeBranches = [...h.tree].sort();
    const pwKeys: string[] = [];
    for (const bk of treeBranches) {
        const [a, b] = bk.split(',').map(Number);
        const pw = h.pairwise.get(a, b);
        if (!pw) continue;
        const pairs = pw.getPairs();
        pwKeys.push(`${bk}:${pairs.map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    return 'PW=' + pwKeys.join('|');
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
    const N = 50000;

    // Multiple tuples to check.
    const tuples = [
        { root: 1, leaves: [3, 0], label: 'root=1, leaves=[3,0]' },
        { root: 3, leaves: [1, 0], label: 'root=3, leaves=[1,0]' },
    ];

    for (const tp of tuples) {
        const nodes = new Set([0, 1, 2, 3, 4]);
        process.stderr.write(`\n${'='.repeat(60)}\n${tp.label}\n${'='.repeat(60)}\n`);

        // From S3
        let n_S3_total = 0, n_S3_to_S1 = 0;
        let sumAcc_S3_to_S1 = 0;
        for (let k = 0; k < N; k++) {
            const rng = mersenneTwisterRNG(1000 + k);
            try {
                const [proposed, logHR] = await AlignSubtree(
                    rng, nodes, tp.root, [...tp.leaves], S3_msa, bandWidth, params,
                );
                n_S3_total++;
                if (!isValidHistory(proposed) || Number.isNaN(logHR)) continue;
                if (fullHistoryKey(proposed) === S1_key) {
                    n_S3_to_S1++;
                    sumAcc_S3_to_S1 += Math.min(1, Math.exp(logHR));
                }
            } catch (e) { continue; }
        }

        // From S1
        let n_S1_total = 0, n_S1_to_S3 = 0;
        let sumAcc_S1_to_S3 = 0;
        for (let k = 0; k < N; k++) {
            const rng = mersenneTwisterRNG(2000 + k);
            try {
                const [proposed, logHR] = await AlignSubtree(
                    rng, nodes, tp.root, [...tp.leaves], S1_msa, bandWidth, params,
                );
                n_S1_total++;
                if (!isValidHistory(proposed) || Number.isNaN(logHR)) continue;
                if (fullHistoryKey(proposed) === S3_key) {
                    n_S1_to_S3++;
                    sumAcc_S1_to_S3 += Math.min(1, Math.exp(logHR));
                }
            } catch (e) { continue; }
        }

        const rate_S3_to_S1 = sumAcc_S3_to_S1 / N;
        const rate_S1_to_S3 = sumAcc_S1_to_S3 / N;
        const logPi_S3 = -15.604, logPi_S1 = -22.963;
        const lhs = logPi_S3 + Math.log(rate_S3_to_S1);
        const rhs = logPi_S1 + Math.log(rate_S1_to_S3);
        process.stderr.write(`From S3: ${n_S3_to_S1}/${N} → S1.  Σ min(1,α) = ${sumAcc_S3_to_S1.toFixed(4)}, rate = ${rate_S3_to_S1.toExponential(4)}\n`);
        process.stderr.write(`From S1: ${n_S1_to_S3}/${N} → S3.  Σ min(1,α) = ${sumAcc_S1_to_S3.toFixed(4)}, rate = ${rate_S1_to_S3.toExponential(4)}\n`);
        process.stderr.write(`log[π(S3) · rate(S3→S1)] = ${lhs.toFixed(4)}\n`);
        process.stderr.write(`log[π(S1) · rate(S1→S3)] = ${rhs.toFixed(4)}\n`);
        process.stderr.write(`DB residual (LHS - RHS) = ${(lhs - rhs).toFixed(4)} nats (S3 over-favored by exp(${(lhs-rhs).toFixed(2)}) = ${Math.exp(lhs-rhs).toFixed(3)}×)\n`);
    }
}

main();
