/**
 * Localise the AS+PGA composition bug.  Run each kernel from different
 * P=L initial states and record where the chain settles.
 *
 * Findings on bimodal fixture (all 50k iter):
 *   AS-only from P=1, R=4 → settles at P=4 (99.1%), R=4 (100%)
 *   PGA-only from P=1, R=4 → settles at P=2 (86.6%), R=4 (100%)
 *   AS+PGA=0.5 from P=4, R=4 (h0) → drifts to P=1 (94%) at 100k iter
 *
 * AS and PGA have DIFFERENT P-attractors (P=4 vs P=2).  Mixing them
 * produces a chain that drifts to P=1 — past EITHER kernel's preferred
 * attractor.  This is the composition-bug fingerprint.
 *
 * For DB-correct kernels A and B with the same target π, mixing
 * preserves π.  Our kernels effectively target different stationaries
 * (AS targets π|long-internal-class, PGA targets close-to-π but with
 * P=2 instead of π's P=R=2 dominant within R=4 manifold).  Their
 * mixture targets neither — drifts to a third stationary at P=1.
 *
 * For a fix, the kernels' H-R needs to satisfy DB w.r.t. a common π.
 * Likely there's a subtle bug in AS's H-R when proposing across
 * different P-length classes, and/or in PGA's H-R that biases toward
 * shorter P.
 *
 * Driver parameterised by AS_WEIGHT, PGA_WEIGHT, INIT_P env vars
 * (INIT_P ∈ {1, 2, 3, 4, 5}).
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

function makeInitHistory(
    newick: string, alphabet: Alphabet, seq_A: string, seq_B: string, seq_C: string,
    P_len: number, R_len: number, L: number,
): History {
    const P_str = '*'.repeat(P_len) + '-'.repeat(L - P_len);
    const R_str = '*'.repeat(R_len) + '-'.repeat(L - R_len);
    return parseTreeAndMSA(newick, new Map([
        ['A', seq_A + '-'.repeat(L - seq_A.length)],
        ['B', seq_B + '-'.repeat(L - seq_B.length)],
        ['C', seq_C + '-'.repeat(L - seq_C.length)],
        ['P', P_str],
        ['R', R_str],
    ]), alphabet).history;
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '50000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const AS_WEIGHT = parseFloat(process.env.AS_WEIGHT ?? '1.0');
    const PGA_WEIGHT = parseFloat(process.env.PGA_WEIGHT ?? '0.0');
    const INIT_P = parseInt(process.env.INIT_P ?? '1', 10);
    const INIT_R = parseInt(process.env.INIT_R ?? '4', 10);

    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length, INIT_P, INIT_R);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = makeInitHistory(newick, alphabet, cTarget.seq_A, cTarget.seq_B, cTarget.seq_C, INIT_P, INIT_R, L);

    process.stderr.write(`Init: seqLens=${Array.from(h0.seqLen.entries()).sort((a, b) => a[0] - b[0]).map(([n, l]) => `${n}:${l}`).join(',')}\n`);
    process.stderr.write(`AS_WEIGHT=${AS_WEIGHT}, PGA_WEIGHT=${PGA_WEIGHT}, NUM_ITER=${NUM_ITER}, SEED=${SEED}\n\n`);

    const pLen = new Map<number, number>();
    const rLen = new Map<number, number>();
    let samples = 0;
    const onSample = (h: History, it: number) => {
        if (it < 1000) return;
        samples++;
        pLen.set(h.seqLen.get(2)!, (pLen.get(h.seqLen.get(2)!) ?? 0) + 1);
        rLen.set(h.seqLen.get(4)!, (rLen.get(h.seqLen.get(4)!) ?? 0) + 1);
        if ((it + 1) % 10000 === 0) {
            const pm = [...pLen.entries()].sort((a, b) => b[1] - a[1])[0];
            const rm = [...rLen.entries()].sort((a, b) => b[1] - a[1])[0];
            process.stderr.write(`  iter ${it + 1}: P-mode=${pm[0]}(${(pm[1] / samples).toFixed(3)}) R-mode=${rm[0]}(${(rm[1] / samples).toFixed(3)})\n`);
        }
    };

    await runMCMC(h0, {
        seed: SEED,
        numIterations: NUM_ITER,
        params,
        moveWeights: { alignSubtree: AS_WEIGHT, pruneGraftAlign: PGA_WEIGHT, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onSample,
        skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nFinal P distribution:\n`);
    for (const [l, c] of [...pLen.entries()].sort((a, b) => b[1] - a[1]))
        process.stderr.write(`  P=${l}: ${(c / samples).toFixed(4)}\n`);
    process.stderr.write(`Final R distribution:\n`);
    for (const [l, c] of [...rLen.entries()].sort((a, b) => b[1] - a[1]))
        process.stderr.write(`  R=${l}: ${(c / samples).toFixed(4)}\n`);
}

await main();
