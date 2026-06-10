/**
 * PGA vs oracle: chain marginal on the oracle's topology compared
 * to exact π_target.
 *
 * The oracle gives exact P(alignment | leaves) for ONE specific
 * topology (the fixture's newick).  PGA changes topology, so the
 * chain visits multiple topologies.  This diagnostic filters chain
 * samples to those at the oracle's topology and compares their
 * alignment marginal to the oracle's reference distribution.
 *
 * If PGA's chain is DB-correct, the filtered marginal should match
 * the oracle.  If not, PGA is biased.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory } from '../history';
import { GetTreeNodes, parseBranch, degree, makeBranchKey, Node } from '../tree';
import { PruneGraftAlign } from '../mcmc';
import { mersenneTwisterRNG } from '../rng';
import {
    tokensToMultiLeafPartialOrder,
    multiLeafMatchKey,
    TreeShape,
} from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases',
);

const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } },
    right: { kind: 'leaf', leaf: 2 },
};

interface ThreeLeafCase {
    name: string;
    newick: string;
    params: Record<string, number>;
    leaves: string[];
    seq_A: string;
    seq_B: string;
    seq_C: string;
    log_z: number;
    log_z_exact?: number;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
}

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function logSumExp(xs: number[]): number {
    const finite = xs.filter(x => Number.isFinite(x));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((s, x) => s + Math.exp(x - m), 0));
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
        if (subset.length >= 2) {
            matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        }
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

function collectLeavesViaDFS(h: History, start: number, blocked: number, leafSet: Set<number>): Set<number> {
    const result = new Set<number>();
    const visited = new Set<number>([blocked]);
    const stack = [start];
    while (stack.length > 0) {
        const node = stack.pop()!;
        if (visited.has(node)) continue;
        visited.add(node);
        if (leafSet.has(node)) result.add(node);
        for (const bk of h.tree) {
            const [a, b] = parseBranch(bk);
            if (a === node && !visited.has(b)) stack.push(b);
            if (b === node && !visited.has(a)) stack.push(a);
        }
    }
    return result;
}

function topologyKey(h: History, leafSet: Set<number>): string {
    const bipartitions: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const leavesA = collectLeavesViaDFS(h, a, b, leafSet);
        const leavesB = collectLeavesViaDFS(h, b, a, leafSet);
        const sA = [...leavesA].sort().join(',');
        const sB = [...leavesB].sort().join(',');
        bipartitions.push(sA < sB ? `${sA}|${sB}` : `${sB}|${sA}`);
    }
    bipartitions.sort();
    return bipartitions.join(';');
}

function buildReference(c: ThreeLeafCase): Map<string, number> {
    const buckets = new Map<string, number[]>();
    for (const entry of c.per_alignment) {
        const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
        const key = multiLeafMatchKey(matches);
        if (!buckets.has(key)) buckets.set(key, []);
        buckets.get(key)!.push(entry.log_p);
    }
    const logZ = c.log_z_exact ?? c.log_z;
    const ref = new Map<string, number>();
    for (const [key, logPs] of buckets) ref.set(key, Math.exp(logSumExp(logPs) - logZ));
    return ref;
}

function reachableSet(h: History, start: Node, blockedEdge: string): Set<Node> {
    const visited = new Set<Node>([start]);
    const stack = [start];
    while (stack.length > 0) {
        const node = stack.pop()!;
        for (const bk of h.tree) {
            if (bk === blockedEdge) continue;
            const [u, v] = parseBranch(bk);
            const other = u === node ? v : (v === node ? u : null);
            if (other !== null && !visited.has(other)) {
                visited.add(other);
                stack.push(other);
            }
        }
    }
    return visited;
}

function pickEndpoints(rng: () => number, h: History) {
    const nodes = [...GetTreeNodes(h.tree)];
    const internal: Node[] = [];
    for (const n of nodes) if (degree(n, h.tree) >= 3) internal.push(n);
    if (internal.length === 0) return null;
    const j = internal[Math.floor(rng() * internal.length)];
    const neighbors: Node[] = [];
    for (const bk of h.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v);
        else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 3) return null;
    const x = neighbors[Math.floor(rng() * neighbors.length)];
    const reachableFromJSansX = reachableSet(h, j, makeBranchKey(j, x));
    const candidates: string[] = [];
    for (const bk of h.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j || v === j) continue;
        if (!reachableFromJSansX.has(u) || !reachableFromJSansX.has(v)) continue;
        candidates.push(bk);
    }
    if (candidates.length === 0) return null;
    const targetBranch = candidates[Math.floor(rng() * candidates.length)];
    const [tA, tB] = parseBranch(targetBranch);
    let i: Node | null = null;
    for (const nb of neighbors) {
        if (nb === x) continue;
        const reach = reachableSet(h, nb, makeBranchKey(j, nb));
        if (reach.has(tA) || reach.has(tB)) { i = nb; break; }
    }
    if (i === null) return null;
    const k = neighbors.find(nb => nb !== i && nb !== x)!;
    const reachableFromJ = reachableSet(h, j, targetBranch);
    let l: Node, n: Node;
    if (reachableFromJ.has(tA)) { l = tA; n = tB; }
    else if (reachableFromJ.has(tB)) { l = tB; n = tA; }
    else return null;
    const l_ln = h.branchLength.get(targetBranch)!;
    const u_frac = rng();
    const l_lm = u_frac * l_ln;
    const l_jx = h.branchLength.get(makeBranchKey(j, x))!;
    return { i, j, x, k, l, n, l_lm, l_mx: l_jx, l_ln };
}

function logLengthCorrection(h: History, i: Node, j: Node, k: Node, l: Node, n: Node): number {
    const l_ij = h.branchLength.get(makeBranchKey(i, j))!;
    const l_jk = h.branchLength.get(makeBranchKey(j, k))!;
    const l_ln = h.branchLength.get(makeBranchKey(l, n))!;
    return Math.log(l_ln) - Math.log(l_ij + l_jk);
}

const fixturePath = path.join(FIXTURE_ROOT, 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json');
const c: ThreeLeafCase = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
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
const leafSet = new Set<number>();
for (const name of ['A', 'B', 'C']) leafSet.add(h0.nodeName.nameToNode.get(name)!);
const targetTopologyKey = topologyKey(h0, leafSet);

const reference = buildReference(c);
const refTotal = Array.from(reference.values()).reduce((a, b) => a + b, 0);
console.log(`# PGA vs oracle on 3-leaf 01v10v1 fixture`);
console.log(`# Reference cells: ${reference.size}, total probability=${refTotal.toFixed(6)}`);
console.log(`# Top-5 reference cells:`);
const sortedRef = [...reference.entries()].sort((a, b) => b[1] - a[1]);
for (let i = 0; i < Math.min(5, sortedRef.length); i++) {
    console.log(`  ${sortedRef[i][0].slice(0, 50)}: p=${sortedRef[i][1].toFixed(4)}`);
}

console.log(`\n# Target topology: ${targetTopologyKey}`);

const N = 200000;
const BURN = 10000;
let current = h0;
const empiricalAlignAtTargetTopo = new Map<string, number>();
let visitsAtTargetTopo = 0;
let topologyVisits = new Map<string, number>();

for (let iter = -BURN; iter < N; iter++) {
    const rng = mersenneTwisterRNG(20260601 + (iter < 0 ? -iter + 100000 : iter));
    try {
        const ep = pickEndpoints(rng, current);
        if (ep) {
            const { i, j, x, k, l, n, l_lm, l_mx } = ep;
            const res = await PruneGraftAlign(rng, i, j, x, l, n, current, l_lm, l_mx, 50, params);
            if (isValidHistory(res.h_prime) && Number.isFinite(res.logHastingsRatio)) {
                const lc = logLengthCorrection(current, i, j, k, l, n);
                const logAccept = res.logHastingsRatio + lc;
                if (Math.log(rng()) < logAccept) current = res.h_prime;
            }
        }
    } catch (_e) { /* */ }
    if (iter >= 0) {
        const tk = topologyKey(current, leafSet);
        topologyVisits.set(tk, (topologyVisits.get(tk) ?? 0) + 1);
        if (tk === targetTopologyKey) {
            const ak = alignmentKey(current, leafMap);
            empiricalAlignAtTargetTopo.set(ak, (empiricalAlignAtTargetTopo.get(ak) ?? 0) + 1);
            visitsAtTargetTopo++;
        }
    }
}

console.log(`\n# Chain stats:`);
console.log(`# total iters: ${N}, visits at target topology: ${visitsAtTargetTopo} (${(100*visitsAtTargetTopo/N).toFixed(1)}%)`);
console.log(`# distinct topologies visited: ${topologyVisits.size}`);
for (const [tk, ct] of [...topologyVisits.entries()].sort((a, b) => b[1] - a[1])) {
    console.log(`  ${tk}: ${ct} visits (${(100*ct/N).toFixed(1)}%)`);
}

// Compare empirical to reference for top-K cells.
console.log(`\n# Comparison (cells with reference probability ≥ 0.01):`);
console.log(`# ${'cell'.padEnd(50)}  ${'p_ref'.padStart(10)}  ${'p_emp'.padStart(10)}  ${'ratio'.padStart(8)}`);
const cells = [...reference.entries()].sort((a, b) => b[1] - a[1]).filter(([, p]) => p >= 0.01);
for (const [key, p_ref] of cells) {
    const ct = empiricalAlignAtTargetTopo.get(key) ?? 0;
    const p_emp = ct / visitsAtTargetTopo;
    const ratio = p_emp > 0 && p_ref > 0 ? p_emp / p_ref : NaN;
    console.log(`  ${key.slice(0, 50).padEnd(50)}  ${p_ref.toFixed(4).padStart(10)}  ${p_emp.toFixed(4).padStart(10)}  ${ratio.toFixed(3).padStart(8)}`);
}

// TV distance on the filtered marginal
let tv = 0;
const allKeys = new Set([...reference.keys(), ...empiricalAlignAtTargetTopo.keys()]);
for (const k of allKeys) {
    const p_ref = reference.get(k) ?? 0;
    const p_emp = (empiricalAlignAtTargetTopo.get(k) ?? 0) / Math.max(1, visitsAtTargetTopo);
    tv += Math.abs(p_ref - p_emp);
}
tv /= 2;
console.log(`\n# TV distance (empirical at target topology vs reference): ${tv.toFixed(4)}`);
