/**
 * Trace seqLen distribution over time during AS+PGA mixed chain on
 * bimodal fixture.  Confirms whether the bad-middle TV pathology is
 * driven by drift in internal sequence lengths.
 *
 * Finding (at AS=0.5, PGA=0.5, 100k iter):
 *   - R stays at length 4 throughout (P=R=4 in init)
 *   - P drifts: at 20k iter P=1 has 67% mass; at 100k iter, 94% mass
 *   - The chain converges to a "P=1, R=4" attractor
 *
 * For comparison, the dominant M1 history has P=R=2 (logπ=-12.43).
 * A P=1 history has logπ ≈ -17 (about 100× less likely).
 *
 * So the mixed chain converges to a state ~5 nats away from any
 * single-kernel attractor — composition bug.  Neither pure AS nor
 * pure PGA drifts to P=1; only the mixture does.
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

function seqLensSig(h: History): string {
    const e = Array.from(h.seqLen.entries()).sort((a, b) => a[0] - b[0]);
    return e.map(([n, l]) => `${n}:${l}`).join(',');
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '100000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const AS_WEIGHT = parseFloat(process.env.AS_WEIGHT ?? '0.5');
    const PGA_WEIGHT = parseFloat(process.env.PGA_WEIGHT ?? '0.5');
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

    process.stderr.write(`SeqLen drift trace on bimodal: AS=${AS_WEIGHT}, PGA=${PGA_WEIGHT}, ${NUM_ITER} iter, seed=${SEED}\n`);

    const pLen = new Map<number, number>();
    const rLen = new Map<number, number>();
    const sigCounts = new Map<string, number>();
    let samples = 0;
    const onSample = (h: History, it: number) => {
        if (it < 2000) return;
        samples++;
        const P = h.seqLen.get(2)!;  // P is node index 2 in this tree
        const R = h.seqLen.get(4)!;  // R is node index 4
        pLen.set(P, (pLen.get(P) ?? 0) + 1);
        rLen.set(R, (rLen.get(R) ?? 0) + 1);
        sigCounts.set(seqLensSig(h), (sigCounts.get(seqLensSig(h)) ?? 0) + 1);
        if ((it + 1) % 20000 === 0) {
            const pm = [...pLen.entries()].sort((a, b) => b[1] - a[1])[0];
            const rm = [...rLen.entries()].sort((a, b) => b[1] - a[1])[0];
            process.stderr.write(`  iter ${it + 1}: P-mode=${pm[0]}(${(pm[1] / samples).toFixed(3)}) R-mode=${rm[0]}(${(rm[1] / samples).toFixed(3)})  |sigs|=${sigCounts.size}\n`);
        }
    };

    await runMCMC(h0, {
        seed: SEED,
        numIterations: NUM_ITER,
        params,
        moveWeights: {
            alignSubtree: AS_WEIGHT,
            pruneGraftAlign: PGA_WEIGHT,
            pruneGraft: 0,
            treeScale: 0,
            branchSlide: 0,
        },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onSample,
        skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nP length distribution (top 10):\n`);
    for (const [l, c] of [...pLen.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10))
        process.stderr.write(`  P=${l}: ${(c / samples).toFixed(4)}\n`);
    process.stderr.write(`\nR length distribution (top 10):\n`);
    for (const [l, c] of [...rLen.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10))
        process.stderr.write(`  R=${l}: ${(c / samples).toFixed(4)}\n`);
    process.stderr.write(`\nDistinct seqLen sigs visited: ${sigCounts.size}\n`);
    process.stderr.write(`\nTop 10 seqLen sigs by frequency:\n`);
    for (const [s, c] of [...sigCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10))
        process.stderr.write(`  ${s}: ${(c / samples).toFixed(4)}\n`);
}

main();
