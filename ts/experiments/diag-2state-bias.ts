/**
 * Restricted (S1, S3) chain to measure bias with other states excluded.
 * Reject any proposal whose destination is not S3 or S1.
 */
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History, isValidHistory } from '../history';
import { AlignSubtree, SampleSubtree, makeTKFLogLikelihood } from '../mcmc';
import { GetTreeNodes } from '../tree';
import { mersenneTwisterRNG } from '../rng';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FIXTURE_ROOT = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases');
const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;

const h_S3 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '--01'], ['C', '01--'], ['P', '****'], ['R', '****'],
]), alphabet).history;
const h_S1 = parseTreeAndMSA(newick, new Map([
    ['A', '01--01'], ['B', '----01'], ['C', '--01--'], ['P', '----**'], ['R', '--****'],
]), alphabet).history;

function historyKey(h: History): string {
    const tb = [...h.tree].sort();
    const pw: string[] = [];
    for (const bk of tb) {
        const [a, b] = bk.split(',').map(Number);
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
    }
    const lens = [...h.seqLen.entries()].sort((a, b) => a[0] - b[0]).map(([n, l]) => `${n}=${l}`).join(',');
    return 'PW=' + pw.join('|') + '||LENS=' + lens;
}

const k_S3 = historyKey(h_S3);
const k_S1 = historyKey(h_S1);
const logTarget = makeTKFLogLikelihood(params);
const target_ratio = Math.exp(await logTarget(h_S3) - await logTarget(h_S1));

console.log(`Target π(S3)/π(S1) = ${target_ratio.toFixed(2)}`);

const N = 50000;
const rng = mersenneTwisterRNG(42424242);
let current = h_S1;
let visits_S3 = 0, visits_S1 = 0;
let n_attempted = 0, n_acc = 0, n_rej_outside = 0;
const startT = Date.now();
for (let i = 0; i < N; i++) {
    const [subtree, rootNode, leaves] = SampleSubtree(rng, current.tree, 0.5);
    if (leaves.length >= 2) {
        const filtered = leaves.filter((l: number) => l !== rootNode);
        if (filtered.length >= 2) {
            const nodes = new Set(GetTreeNodes(subtree));
            nodes.add(rootNode);
            const [proposed, logHR] = await AlignSubtree(
                rng, nodes, rootNode, filtered, current, Infinity, params,
            );
            n_attempted++;
            const k = historyKey(proposed);
            const inTarget = (k === k_S3 || k === k_S1);
            if (!inTarget) {
                n_rej_outside++;
            } else if (isValidHistory(proposed) && !Number.isNaN(logHR) && Math.log(rng()) < logHR) {
                current = proposed;
                n_acc++;
            }
        }
    }
    const ck = historyKey(current);
    if (ck === k_S3) visits_S3++;
    else if (ck === k_S1) visits_S1++;
    if ((i + 1) % 5000 === 0) {
        const r = visits_S1 > 0 ? visits_S3 / visits_S1 : NaN;
        const elapsed = (Date.now() - startT) / 1000;
        console.log(`  ${i+1}/${N}: S1=${visits_S1} S3=${visits_S3} ratio=${r.toFixed(2)} acc=${n_acc} rej-outside=${n_rej_outside} elapsed=${elapsed.toFixed(1)}s`);
    }
}
const empRatio = visits_S3 / visits_S1;
console.log(`\n=== Restricted (S3, S1) chain, N=${N} ===`);
console.log(`  Visits: S1=${visits_S1}, S3=${visits_S3}`);
console.log(`  Empirical ratio = ${empRatio.toFixed(2)}, target = ${target_ratio.toFixed(2)}`);
console.log(`  Bias = ${(empRatio/target_ratio).toFixed(4)} (1.0 = on target; < 1.0 = over-visit S1)`);
console.log(`  log diff = ${(Math.log(empRatio) - Math.log(target_ratio)).toFixed(4)} nat`);
