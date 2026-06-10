/**
 * PGA chain transition matrix on 3-leaf 01v10v1 oracle fixture.
 *
 * Run PGA-only chain for N iters; tally N(s → t accepted) per
 * (source_cell, target_cell) pair where cell = (topology, alignment).
 *
 * Analyses:
 *   1. Top-cell pairs: check flux symmetry N(s→t) vs N(t→s).
 *      Asymmetry => chain doesn't have DB at its own stationary
 *      (M-H formula wrong).  Symmetry => chain has DB but possibly
 *      at wrong stationary.
 *   2. Empirical stationary π̃ via visit counts.  Compare to π_target.
 *      Localize biggest π̃ - π_target deviations.
 *   3. For top biased cells, list largest flux contributors.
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

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');
const ABC_TREE_SHAPE: TreeShape = { kind: 'pair', left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } }, right: { kind: 'leaf', leaf: 2 } };
interface ThreeLeafCase { params: Record<string, number>; seq_A: string; seq_B: string; seq_C: string; log_z: number; log_z_exact?: number; per_alignment: Array<{ alignment: string[]; log_p: number }>; }

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < alphabet.length; i++) for (let j = 0; j < alphabet.length; j++) if (i !== j) Q.setRate(i, j, 1 / alphabet.length);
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
function reachableSet(h: History, start: Node, blockedEdge: string): Set<Node> {
    const visited = new Set<Node>([start]);
    const stack = [start];
    while (stack.length > 0) {
        const node = stack.pop()!;
        for (const bk of h.tree) {
            if (bk === blockedEdge) continue;
            const [u, v] = parseBranch(bk);
            const other = u === node ? v : (v === node ? u : null);
            if (other !== null && !visited.has(other)) { visited.add(other); stack.push(other); }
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
    if (reachableFromJ.has(tA)) { l = tA; n = tB; } else if (reachableFromJ.has(tB)) { l = tB; n = tA; } else return null;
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
const h0 = parseTreeAndMSA(newick, new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]]), alphabet).history;
const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
const leafSet = new Set<number>();
for (const name of ['A', 'B', 'C']) leafSet.add(h0.nodeName.nameToNode.get(name)!);
const targetTopo = topologyKey(h0, leafSet);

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

// Cell = topology/alignment.  Cell at target topology has full
// reference; other topologies' π is unknown to us but we still tally
// transitions.
function cellKey(topo: string, align: string): string { return `${topo}//${align}`; }
function isTargetTopo(topo: string): boolean { return topo === targetTopo; }

const visits = new Map<string, number>();
const transitions = new Map<string, number>();  // accepted only

const N = 1_000_000;
const BURN = 10_000;
let current = h0;
let currentTopo = topologyKey(current, leafSet);
let currentAlign = alignmentKey(current, leafMap);
let currentCell = cellKey(currentTopo, currentAlign);

for (let iter = -BURN; iter < N; iter++) {
    const rng = mersenneTwisterRNG(20260603 + (iter < 0 ? -iter + 100000 : iter));
    try {
        const ep = pickEndpoints(rng, current);
        if (ep) {
            const { i, j, x, k, l, n, l_lm, l_mx } = ep;
            const res = await PruneGraftAlign(rng, i, j, x, l, n, current, l_lm, l_mx, 50, params);
            if (isValidHistory(res.h_prime) && Number.isFinite(res.logHastingsRatio)) {
                const lc = logLengthCorrection(current, i, j, k, l, n);
                const logAccept = res.logHastingsRatio + lc;
                if (Math.log(rng()) < logAccept) {
                    const proposedTopo = topologyKey(res.h_prime, leafSet);
                    const proposedAlign = alignmentKey(res.h_prime, leafMap);
                    const proposedCell = cellKey(proposedTopo, proposedAlign);
                    if (iter >= 0 && proposedCell !== currentCell) {
                        const transKey = `${currentCell} -> ${proposedCell}`;
                        transitions.set(transKey, (transitions.get(transKey) ?? 0) + 1);
                    }
                    current = res.h_prime;
                    currentTopo = proposedTopo;
                    currentAlign = proposedAlign;
                    currentCell = proposedCell;
                }
            }
        }
    } catch (_e) { /* */ }
    if (iter >= 0) visits.set(currentCell, (visits.get(currentCell) ?? 0) + 1);
}

console.log(`# PGA transition matrix, N=${N}, BURN=${BURN}`);
console.log(`# distinct cells visited: ${visits.size}`);
console.log(`# distinct accepted transitions: ${transitions.size}`);

// Top-visited cells.
const sortedCells = [...visits.entries()].sort((a, b) => b[1] - a[1]);
console.log(`\n# Top-20 visited cells:`);
for (const [k, ct] of sortedCells.slice(0, 20)) {
    const fracEmp = ct / N;
    const [topo, align] = k.split('//');
    const isTarget = topo === targetTopo;
    let pRef = NaN;
    if (isTarget) pRef = reference.get(align) ?? 0;
    const ratio = (isTarget && pRef > 0) ? fracEmp / pRef : NaN;
    console.log(`  ${k.slice(0, 70)}: visits=${ct} (${(100 * fracEmp).toFixed(2)}%)${isTarget ? ` p_ref=${pRef.toFixed(4)} ratio=${ratio.toFixed(3)}` : ''}`);
}

// Flux symmetry for top transitions.
console.log(`\n# Top-30 accepted transitions (count s→t and reverse t→s):`);
const sortedTrans = [...transitions.entries()].sort((a, b) => b[1] - a[1]);
for (const [k, ct] of sortedTrans.slice(0, 30)) {
    const [src, tgt] = k.split(' -> ');
    const revKey = `${tgt} -> ${src}`;
    const ctRev = transitions.get(revKey) ?? 0;
    const ratio = ctRev > 0 ? ct / ctRev : Infinity;
    console.log(`  ${k.slice(0, 100)}: N(s→t)=${ct}, N(t→s)=${ctRev}, ratio=${ratio.toFixed(3)}`);
}

// Total flux symmetry asymmetry: sum_{s<t} |N(s→t) - N(t→s)|.
let totalAsymm = 0;
const seen = new Set<string>();
for (const [k, ct] of sortedTrans) {
    const [src, tgt] = k.split(' -> ');
    const revKey = `${tgt} -> ${src}`;
    if (seen.has(k) || seen.has(revKey)) continue;
    seen.add(k);
    seen.add(revKey);
    const ctRev = transitions.get(revKey) ?? 0;
    totalAsymm += Math.abs(ct - ctRev);
}
const totalAcceptedTrans = [...transitions.values()].reduce((a, b) => a + b, 0);
console.log(`\n# Flux symmetry: total |N(s→t) - N(t→s)| = ${totalAsymm}, total accepted transitions = ${totalAcceptedTrans}.`);
console.log(`# Asymmetry fraction = ${(totalAsymm / totalAcceptedTrans).toFixed(4)}`);
