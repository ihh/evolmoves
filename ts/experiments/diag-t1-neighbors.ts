/**
 * Identify T1's chain neighbors and check per-edge DB rates.
 * (b) of investigation plan.
 *
 *  1. From T1 as source, run N AS proposals.  Bucket destinations.
 *  2. Top-visited destinations (by Q_emp) are T1's "in-edge neighbors".
 *  3. For each, run N proposals from that source AND from T1, compute
 *     forward and reverse rates with the proper MH acceptance, then check
 *     DB ratio = F/R / exp(Δπ).
 *  4. Identify which edges have largest DB deviation.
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
const h_T1 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '-0-1'], ['C', '01--'], ['P', '****'], ['R', '****'],
]), alphabet).history;

const targetLogLik = makeTKFLogLikelihood(params);
const logPi_T1 = await targetLogLik(h_T1);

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
const k_T1 = historyKey(h_T1);

// Step 1: Identify T1's neighbors via N proposals from T1.
const N1 = 30000;
console.log(`\n=== Step 1: Enumerate T1's neighbors via ${N1} AS proposals from T1 (using SampleSubtree). ===`);

const neighborCounts = new Map<string, { count: number; history: History; logPi: number }>();
let staysAtSelf = 0;
for (let i = 0; i < N1; i++) {
    const rng = mersenneTwisterRNG(120_000_000 + i);
    try {
        const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, h_T1.tree, 0.6);
        if (leaves.length < 2) continue;
        const filtered = leaves.filter(l => l !== subtreeRoot);
        if (filtered.length < 2) continue;
        const nodesToRealign = new Set(GetTreeNodes(subtree));
        nodesToRealign.add(subtreeRoot);
        const [h_prime, logHR] = await AlignSubtree(
            rng, nodesToRealign, subtreeRoot, filtered, h_T1, 50, params,
        );
        if (!isValidHistory(h_prime) || !Number.isFinite(logHR)) continue;
        const key = historyKey(h_prime);
        if (key === k_T1) { staysAtSelf++; continue; }
        if (!neighborCounts.has(key)) {
            neighborCounts.set(key, { count: 0, history: h_prime, logPi: await targetLogLik(h_prime) });
        }
        neighborCounts.get(key)!.count++;
    } catch (_e) { /* */ }
}
console.log(`Total proposals: ${N1}.  staysAtSelf=${staysAtSelf}, distinct non-self neighbors: ${neighborCounts.size}.`);

// Print top 12 by count.
const sorted = [...neighborCounts.entries()].sort((a, b) => b[1].count - a[1].count);
console.log(`\nTop 12 neighbors of T1 by Q_emp (proposed from T1):`);
console.log(`  ${'count'.padStart(6)} ${'Q_emp'.padStart(8)} ${'Δπ vs T1'.padStart(11)} ${'logπ'.padStart(8)}  key (≤60 chars)`);
for (const [key, info] of sorted.slice(0, 12)) {
    const dPi = info.logPi - logPi_T1;
    console.log(`  ${info.count.toString().padStart(6)} ${(info.count / N1).toExponential(2).padStart(8)} ${dPi.toFixed(3).padStart(11)} ${info.logPi.toFixed(3).padStart(8)}  "${key.slice(0, 60)}"`);
}

// Step 2: For top neighbors (≥30 visits), compute integrated DB rate vs T1.
const N2 = 30000;
console.log(`\n=== Step 2: Integrated DB rate vs T1 for top neighbors, N=${N2} forward + N=${N2} reverse per edge. ===`);
console.log(`\n  ${'logπ'.padStart(8)} ${'Δπ'.padStart(8)} ${'F (T1→other)'.padStart(14)} ${'R (other→T1)'.padStart(14)} ${'F/R'.padStart(12)} ${'DB target'.padStart(12)} ${'DB nat'.padStart(10)} ${'95% CI nat'.padStart(20)}  key`);
console.log('  ' + '-'.repeat(160));

async function measureEdge(src: History, target_key: string, N: number, seedBase: number): Promise<{
    nReach: number;
    sumAlpha: number;
}> {
    let reached = 0, sum_alpha = 0;
    for (let i = 0; i < N; i++) {
        const rng = mersenneTwisterRNG(seedBase + i);
        try {
            const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, src.tree, 0.6);
            if (leaves.length < 2) continue;
            const filtered = leaves.filter(l => l !== subtreeRoot);
            if (filtered.length < 2) continue;
            const nodesToRealign = new Set(GetTreeNodes(subtree));
            nodesToRealign.add(subtreeRoot);
            const [h_prime, logHR] = await AlignSubtree(
                rng, nodesToRealign, subtreeRoot, filtered, src, 50, params,
            );
            if (!isValidHistory(h_prime) || !Number.isFinite(logHR)) continue;
            if (historyKey(h_prime) !== target_key) continue;
            reached++;
            sum_alpha += Math.min(1, Math.exp(logHR));
        } catch (_e) { /* */ }
    }
    return { nReach: reached, sumAlpha: sum_alpha };
}

const interesting: Array<{ key: string; info: typeof sorted[0][1]; dbNat: number; ciLo: number; ciHi: number }> = [];
for (const [key, info] of sorted.slice(0, 12)) {
    if (info.count < 30) continue;  // too rare for meaningful DB test
    const dPi = info.logPi - logPi_T1;
    const fwd = await measureEdge(h_T1, key, N2, 130_000_000);
    const rev = await measureEdge(info.history, k_T1, N2, 140_000_000);
    if (fwd.nReach < 5 || rev.nReach < 5) {
        console.log(`  ${info.logPi.toFixed(3).padStart(8)} ${dPi.toFixed(3).padStart(8)} ${('('+fwd.nReach+', '+rev.nReach+' reach)').padStart(28)}  (insufficient)  "${key.slice(0, 50)}"`);
        continue;
    }
    const F = fwd.sumAlpha / N2;
    const R = rev.sumAlpha / N2;
    const FoverR = F / R;
    const dbTarget = Math.exp(dPi);   // π(other)/π(T1)
    const dbRatio = FoverR / dbTarget;
    const dbNat = Math.log(dbRatio);
    const sd = Math.sqrt(1/fwd.nReach + 1/rev.nReach);
    const ciLo = dbNat - 1.96 * sd;
    const ciHi = dbNat + 1.96 * sd;
    interesting.push({ key, info, dbNat, ciLo, ciHi });
    console.log(
        `  ${info.logPi.toFixed(3).padStart(8)} ${dPi.toFixed(3).padStart(8)} ${F.toExponential(3).padStart(14)} ${R.toExponential(3).padStart(14)} `
        + `${FoverR.toExponential(3).padStart(12)} ${dbTarget.toExponential(3).padStart(12)} ${dbNat.toFixed(4).padStart(10)} `
        + `${('['+ciLo.toFixed(3)+', '+ciHi.toFixed(3)+']').padStart(20)}  "${key.slice(0, 50)}"`
    );
}

console.log(`\nEdges with CI excluding 0 are real DB violations:`);
for (const e of interesting) {
    if (e.ciLo * e.ciHi > 0) {
        console.log(`  KEY="${e.key.slice(0, 60)}"  DB nat = ${e.dbNat.toFixed(3)}  CI = [${e.ciLo.toFixed(3)}, ${e.ciHi.toFixed(3)}]`);
    }
}
