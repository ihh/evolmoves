/**
 * Run a free chain, tally visits + logπ per unique history.
 * Identify states that are most over/under-visited vs their target π.
 * That pinpoints which transitions still have residual bias.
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

const h_init = parseTreeAndMSA(newick, new Map([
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

const logTarget = makeTKFLogLikelihood(params);

const N = 50000;
const rng = mersenneTwisterRNG(42424242);
let current = h_init;
const visits = new Map<string, number>();
const logPi = new Map<string, number>();
const historyByKey = new Map<string, History>();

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
    if (!logPi.has(ck)) {
        logPi.set(ck, await logTarget(current));
        historyByKey.set(ck, current);
    }
}

// Sort by visits descending. Compute relative bias = (visits / sum_visits) / (exp(logπ) / sum_exp_logπ).
// Pick top-K most-visited; report bias.
const sumVisits = N;
const allKeys = [...visits.keys()];
const sumExpLogPi = allKeys.reduce((s, k) => s + Math.exp(logPi.get(k)!), 0);

interface Entry {
    key: string;
    visits: number;
    logPi: number;
    empFreq: number;
    targetFreq: number;
    bias: number;  // empFreq / targetFreq
}
const entries: Entry[] = allKeys.map(k => {
    const v = visits.get(k)!;
    const lp = logPi.get(k)!;
    const empFreq = v / sumVisits;
    const targetFreq = Math.exp(lp) / sumExpLogPi;
    const bias = empFreq / targetFreq;
    return { key: k, visits: v, logPi: lp, empFreq, targetFreq, bias };
});

// Show top-20 most-visited
entries.sort((a, b) => b.visits - a.visits);
console.log(`Top 20 most-visited (chain bias = empirical visit prob / target prob):`);
console.log(`${'#'.padStart(3)} ${'visits'.padStart(8)} ${'logπ'.padStart(8)} ${'empFreq'.padStart(10)} ${'targetFreq'.padStart(10)} ${'bias'.padStart(8)}  key`);
for (let i = 0; i < Math.min(20, entries.length); i++) {
    const e = entries[i];
    console.log(`${String(i+1).padStart(3)} ${String(e.visits).padStart(8)} ${e.logPi.toFixed(3).padStart(8)} ${e.empFreq.toExponential(2).padStart(10)} ${e.targetFreq.toExponential(2).padStart(10)} ${e.bias.toFixed(3).padStart(8)}  ${e.key.slice(0, 70)}`);
}
console.log();

// Show top 20 most-over-visited (bias > 1) by visit count (where statistics are good)
const overVisited = entries.filter(e => e.visits >= 100).sort((a, b) => b.bias - a.bias);
console.log(`Top 10 over-visited (visits ≥ 100, sorted by bias descending):`);
console.log(`${'visits'.padStart(8)} ${'logπ'.padStart(8)} ${'bias'.padStart(8)}  key`);
for (let i = 0; i < Math.min(10, overVisited.length); i++) {
    const e = overVisited[i];
    console.log(`${String(e.visits).padStart(8)} ${e.logPi.toFixed(3).padStart(8)} ${e.bias.toFixed(3).padStart(8)}  ${e.key.slice(0, 70)}`);
}
console.log();
// Show top 10 most-under-visited
const underVisited = entries.filter(e => e.visits >= 100).sort((a, b) => a.bias - b.bias);
console.log(`Top 10 under-visited (visits ≥ 100, sorted by bias ascending):`);
console.log(`${'visits'.padStart(8)} ${'logπ'.padStart(8)} ${'bias'.padStart(8)}  key`);
for (let i = 0; i < Math.min(10, underVisited.length); i++) {
    const e = underVisited[i];
    console.log(`${String(e.visits).padStart(8)} ${e.logPi.toFixed(3).padStart(8)} ${e.bias.toFixed(3).padStart(8)}  ${e.key.slice(0, 70)}`);
}
