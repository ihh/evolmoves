/**
 * Examine S1's visit count and a few comparable low-π states in a 100K chain.
 * Hypothesis: 3× residual bias in 20K chain may be noise on rare S1 visits.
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
const lp_S3 = await logTarget(h_S3);
const lp_S1 = await logTarget(h_S1);

console.log(`S1 key: ${k_S1}`);
console.log(`S3 key: ${k_S3}`);
console.log(`logπ(S3) = ${lp_S3.toFixed(4)}, logπ(S1) = ${lp_S1.toFixed(4)}`);
console.log(`Target S3/S1 ratio = ${Math.exp(lp_S3 - lp_S1).toFixed(2)}\n`);

const N = 100000;
const rng = mersenneTwisterRNG(98989898);
let current = h_S1;  // start at S1
const visits = new Map<string, number>();
const logPi = new Map<string, number>();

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
            if (isValidHistory(proposed) && !Number.isNaN(logHR) && Math.log(rng()) < logHR) {
                current = proposed;
            }
        }
    }
    const ck = historyKey(current);
    visits.set(ck, (visits.get(ck) ?? 0) + 1);
    if (!logPi.has(ck)) logPi.set(ck, await logTarget(current));
    if ((i+1) % 20000 === 0) {
        const v_S1 = visits.get(k_S1) ?? 0;
        const v_S3 = visits.get(k_S3) ?? 0;
        console.log(`  ${i+1}/${N}: visits S1=${v_S1}, S3=${v_S3}, ratio=${v_S1?(v_S3/v_S1).toFixed(1):'inf'}`);
    }
}

const v_S1 = visits.get(k_S1) ?? 0;
const v_S3 = visits.get(k_S3) ?? 0;
console.log(`\nFinal: S1=${v_S1}, S3=${v_S3}, ratio=${v_S1?(v_S3/v_S1).toFixed(2):'inf'}`);
console.log(`Target ratio = ${Math.exp(lp_S3 - lp_S1).toFixed(2)}`);
if (v_S1 > 0) {
    const empRatio = v_S3 / v_S1;
    const tgt = Math.exp(lp_S3 - lp_S1);
    console.log(`Bias = ${(empRatio/tgt).toFixed(4)} (= over-visit of S1 by 1/bias = ${(tgt/empRatio).toFixed(2)}×)`);
    // Poisson CI on S1 visits (95%): roughly v ± 2*sqrt(v)
    const v_low = Math.max(1, v_S1 - 2*Math.sqrt(v_S1));
    const v_high = v_S1 + 2*Math.sqrt(v_S1);
    console.log(`S1 visits Poisson 95% CI: [${v_low.toFixed(1)}, ${v_high.toFixed(1)}]`);
    console.log(`Implied bias 95% CI: [${(v_high/v_S3*tgt).toFixed(3)}, ${(v_low/v_S3*tgt).toFixed(3)}] (= range of "true" bias factor)`);
}

// Also examine alternative low-π states at logπ ≈ -23 to see if they're visited similarly
console.log(`\nAll states with logπ in [-24, -22]:`);
const candidates: Array<{key:string,v:number,lp:number}> = [];
for (const [k, v] of visits.entries()) {
    const lp = logPi.get(k)!;
    if (lp >= -24 && lp <= -22) candidates.push({key: k, v, lp});
}
candidates.sort((a, b) => b.v - a.v);
const totalExp = [...logPi.values()].reduce((s, lp) => s + Math.exp(lp), 0);
for (const c of candidates.slice(0, 20)) {
    const empFreq = c.v / N;
    const tgtFreq = Math.exp(c.lp) / totalExp;
    const bias = empFreq / tgtFreq;
    console.log(`  v=${String(c.v).padStart(5)} logπ=${c.lp.toFixed(3)} bias=${bias.toFixed(2)} ${c.key.slice(0, 70)}`);
}
