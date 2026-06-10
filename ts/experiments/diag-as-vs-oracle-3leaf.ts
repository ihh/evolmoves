/**
 * AS-only vs oracle on 3-leaf 01v10v1 fixture, identical measurement
 * protocol to diag-pga-vs-oracle-3leaf.ts.  Used as control to
 * isolate PGA's bias from slow mixing.
 *
 * AS doesn't change topology so all samples are at the target
 * topology.  Top-cell ratios should be ~1.0 (per existing
 * `_stat_chain_vs_oracle_3leaf` test, which asserts <5%).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory } from '../history';
import { GetTreeNodes } from '../tree';
import { AlignSubtree, SampleSubtree } from '../mcmc';
import { mersenneTwisterRNG } from '../rng';
import {
    tokensToMultiLeafPartialOrder,
    multiLeafMatchKey,
    TreeShape,
} from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } },
    right: { kind: 'leaf', leaf: 2 },
};

interface ThreeLeafCase { params: Record<string, number>; seq_A: string; seq_B: string; seq_C: string; log_z: number; log_z_exact?: number; per_alignment: Array<{ alignment: string[]; log_p: number }>; }

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function logSumExp(xs: number[]): number {
    const m = Math.max(...xs.filter(Number.isFinite));
    if (!Number.isFinite(m)) return -Infinity;
    return m + Math.log(xs.reduce((s, x) => s + Math.exp(x - m), 0));
}

function alignmentKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h);
    const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(idx);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

const c: ThreeLeafCase = JSON.parse(fs.readFileSync(
    path.join(FIXTURE_ROOT, 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json'), 'utf8',
));
const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
const h0 = parseTreeAndMSA(newick, new Map([
    ['A', padA], ['B', padB], ['C', padC],
    ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
]), alphabet).history;
const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

const buckets = new Map<string, number[]>();
for (const entry of c.per_alignment) {
    const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
    const key = multiLeafMatchKey(matches);
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key)!.push(entry.log_p);
}
const logZ = c.log_z_exact ?? c.log_z;
const reference = new Map<string, number>();
for (const [key, logPs] of buckets) reference.set(key, Math.exp(logSumExp(logPs) - logZ));

console.log('# AS-only vs oracle on 3-leaf 01v10v1');
console.log(`# Reference cells: ${reference.size}, total=${[...reference.values()].reduce((a, b) => a + b, 0).toFixed(6)}`);

const N = 200000;
const BURN = 10000;
let current = h0;
const empirical = new Map<string, number>();
let nSamples = 0;
for (let iter = -BURN; iter < N; iter++) {
    const rng = mersenneTwisterRNG(20260601 + (iter < 0 ? -iter + 100000 : iter));
    try {
        const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, current.tree, 0.6);
        if (leaves.length >= 2) {
            const filtered = leaves.filter(l => l !== subtreeRoot);
            if (filtered.length >= 2) {
                const nodes = new Set(GetTreeNodes(subtree));
                nodes.add(subtreeRoot);
                const [h_prime, logHR] = await AlignSubtree(rng, nodes, subtreeRoot, filtered, current, Infinity, params);
                if (isValidHistory(h_prime) && Number.isFinite(logHR) && Math.log(rng()) < logHR) {
                    current = h_prime;
                }
            }
        }
    } catch (_e) { /* */ }
    if (iter >= 0) {
        const ak = alignmentKey(current, leafMap);
        empirical.set(ak, (empirical.get(ak) ?? 0) + 1);
        nSamples++;
    }
}

console.log(`# Total samples: ${nSamples}, distinct cells visited: ${empirical.size}`);
console.log(`# Comparison (cells with reference probability ≥ 0.01):`);
console.log(`# ${'cell'.padEnd(50)}  ${'p_ref'.padStart(10)}  ${'p_emp'.padStart(10)}  ${'ratio'.padStart(8)}`);
const cells = [...reference.entries()].sort((a, b) => b[1] - a[1]).filter(([, p]) => p >= 0.01);
for (const [key, p_ref] of cells) {
    const ct = empirical.get(key) ?? 0;
    const p_emp = ct / nSamples;
    const ratio = p_emp > 0 && p_ref > 0 ? p_emp / p_ref : NaN;
    console.log(`  ${key.slice(0, 50).padEnd(50)}  ${p_ref.toFixed(4).padStart(10)}  ${p_emp.toFixed(4).padStart(10)}  ${ratio.toFixed(3).padStart(8)}`);
}

let tv = 0;
const allKeys = new Set([...reference.keys(), ...empirical.keys()]);
for (const k of allKeys) {
    tv += Math.abs((reference.get(k) ?? 0) - (empirical.get(k) ?? 0) / nSamples);
}
tv /= 2;
console.log(`# TV distance: ${tv.toFixed(4)}`);
