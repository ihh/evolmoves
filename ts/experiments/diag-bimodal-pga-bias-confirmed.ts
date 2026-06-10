/**
 * Confirm PGA has a P-length bias.  Pure PGA from h0 (P=R=4) at 100k
 * iter settles at P=2 (88%) instead of π's preferred P=4 (within the
 * R=4 manifold, since neither kernel can change R).
 *
 * Result (this driver):
 *   PGA-only from h0 (P=R=4), 100k iter:
 *     P=2: 88.0%
 *     P=4: 11.9%
 *     P=others: <1%
 *     R=4: 100% (frozen, expected — degree-2 root)
 *
 * Target π (conditional on R=4): dominant M1 history is P=R=4
 * (logπ=-15.51).  P=2, R=4 M1 history has logπ ≈ -20-ish (much less
 * likely).  So under correct π|R=4, P=4 should dominate within R=4
 * manifold.
 *
 * PGA puts 88% on P=2 instead.  PGA is NOT DB-correct w.r.t. π.
 *
 * Why pure PGA's bucket marginal TV=0.045 is misleading: the bias
 * toward short P affects all M_i buckets ~equally (symmetry), so the
 * bucket ratios M1:M2:M3:M4:M5 come out approximately right.  But
 * the within-bucket P-distribution is systematically biased.  Bucket
 * marginal checks don't detect this; within-bucket checks do.
 *
 * For mixing with AS: PGA's bias drives P-decreasing flow; AS
 * counters with P-increasing flow.  The combined chain at AS=PGA=0.5
 * lands at P=1 (94% mass), past PGA's P=2 attractor.
 *
 * Root cause is in PGA's H-R formula (or the regularized cond pair
 * HMM it uses): something biases toward decreasing P.  Worth a deep
 * LaTeX vs TS audit of the PruneGraftAlign algorithm.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';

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

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '100000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);
    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;

    const pLen = new Map<number, number>(); const rLen = new Map<number, number>();
    let samples = 0;
    const onSample = (h: History, it: number) => {
        if (it < 5000) return;
        samples++;
        pLen.set(h.seqLen.get(2)!, (pLen.get(h.seqLen.get(2)!) ?? 0) + 1);
        rLen.set(h.seqLen.get(4)!, (rLen.get(h.seqLen.get(4)!) ?? 0) + 1);
        if ((it + 1) % 20000 === 0) {
            const pm = [...pLen.entries()].sort((a, b) => b[1] - a[1])[0];
            const rm = [...rLen.entries()].sort((a, b) => b[1] - a[1])[0];
            process.stderr.write(`  iter ${it + 1}: P-mode=${pm[0]}(${(pm[1] / samples).toFixed(3)}) R-mode=${rm[0]}(${(rm[1] / samples).toFixed(3)})\n`);
        }
    };

    await runMCMC(h0, {
        seed: SEED, numIterations: NUM_ITER, params,
        moveWeights: { alignSubtree: 0, pruneGraftAlign: 1.0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
        onSample, skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nPure PGA P distribution (from h0 = P=R=4):\n`);
    for (const [l, c] of [...pLen.entries()].sort((a, b) => b[1] - a[1]))
        process.stderr.write(`  P=${l}: ${(c / samples).toFixed(4)}\n`);
    process.stderr.write(`\nR distribution:\n`);
    for (const [l, c] of [...rLen.entries()].sort((a, b) => b[1] - a[1]))
        process.stderr.write(`  R=${l}: ${(c / samples).toFixed(4)}\n`);
    process.stderr.write(`\nExpected under π|R=4: dominant M1 history has P=4 (logπ=-15.51).\n`);
    process.stderr.write(`P=2, R=4 M1 history would have logπ ≈ -20, much less likely.\n`);
    process.stderr.write(`If PGA gave correct π|R=4: P-mode should be 4, not 2.\n`);
}

main();
