/**
 * PGA breakdown analysis v2: aggregate breakdowns by (source_cell)
 * regardless of where the chain transitions.  Source cell = (topo,
 * alignment).  Focus on cells A and B from oracle reference.
 *
 * For each acceptance leaving (target_topo, A) or (target_topo, B),
 * record h_1, h_2, p_1, p_2, target_diff, logHR, lc.  Aggregate by
 * source cell.
 *
 * Hypothesis: PGA's chain transitions OUT OF (target_topo, A) at
 * the wrong rate relative to (target_topo, B), even after accounting
 * for π differences.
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

const CELL_A = "0@0,1@0|0@1,1@1,2@0";  // p_ref = 0.516
const CELL_B = "0@0,1@0,2@0|0@1,1@1";  // p_ref = 0.384

interface BucketStats { count: number; h1Sum: number; h2Sum: number; p1Sum: number; p2Sum: number; targetSum: number; logHRSum: number; lcSum: number; targetCells: Map<string, number>; }
function newBucket(): BucketStats { return { count: 0, h1Sum: 0, h2Sum: 0, p1Sum: 0, p2Sum: 0, targetSum: 0, logHRSum: 0, lcSum: 0, targetCells: new Map() }; }
function recordBucket(b: BucketStats, h1: number, h2: number, p1: number, p2: number, target: number, logHR: number, lc: number, tgtKey: string) {
    b.count++;
    b.h1Sum += h1; b.h2Sum += h2; b.p1Sum += p1; b.p2Sum += p2;
    b.targetSum += target; b.logHRSum += logHR; b.lcSum += lc;
    b.targetCells.set(tgtKey, (b.targetCells.get(tgtKey) ?? 0) + 1);
}

const N = 500000;
const BURN = 10000;
let current = h0;
let currentTopo = topologyKey(current, leafSet);
let currentAlign = alignmentKey(current, leafMap);

const accFromA = newBucket();
const accFromB = newBucket();
const rejFromA = newBucket();
const rejFromB = newBucket();

for (let iter = -BURN; iter < N; iter++) {
    const rng = mersenneTwisterRNG(20260602 + (iter < 0 ? -iter + 100000 : iter));
    try {
        const ep = pickEndpoints(rng, current);
        if (ep) {
            const { i, j, x, k, l, n, l_lm, l_mx } = ep;
            const res = await PruneGraftAlign(rng, i, j, x, l, n, current, l_lm, l_mx, 50, params);
            if (isValidHistory(res.h_prime) && Number.isFinite(res.logHastingsRatio)) {
                const lc = logLengthCorrection(current, i, j, k, l, n);
                const logAccept = res.logHastingsRatio + lc;
                const proposedTopo = topologyKey(res.h_prime, leafSet);
                const proposedAlign = alignmentKey(res.h_prime, leafMap);
                const proposedKey = `${proposedTopo}/${proposedAlign}`;
                const accepted = Math.log(rng()) < logAccept;
                if (iter >= 0 && currentTopo === targetTopo) {
                    const srcIsA = currentAlign === CELL_A;
                    const srcIsB = currentAlign === CELL_B;
                    if (srcIsA || srcIsB) {
                        const bucket = (srcIsA ? (accepted ? accFromA : rejFromA) : (accepted ? accFromB : rejFromB));
                        recordBucket(bucket,
                            res.breakdown.logProbSplit, res.breakdown.logProbSplitPrime,
                            res.breakdown.logProbSampledPathsRev, res.breakdown.logProbSampledPathsFwd,
                            res.breakdown.logTargetHistoryPrime - res.breakdown.logTargetHistory,
                            res.logHastingsRatio, lc, proposedKey);
                    }
                }
                if (accepted) {
                    current = res.h_prime;
                    currentTopo = proposedTopo;
                    currentAlign = proposedAlign;
                }
            }
        }
    } catch (_e) { /* */ }
}

function summarizeBucket(name: string, b: BucketStats) {
    if (b.count === 0) { console.log(`\n# ${name}: NO DATA`); return; }
    console.log(`\n# ${name}: n=${b.count}`);
    console.log(`  means: h_1=${(b.h1Sum/b.count).toFixed(4)}, h_2=${(b.h2Sum/b.count).toFixed(4)}, p_2=${(b.p2Sum/b.count).toFixed(4)}, p_1=${(b.p1Sum/b.count).toFixed(4)}, target_diff=${(b.targetSum/b.count).toFixed(4)}, lc=${(b.lcSum/b.count).toFixed(4)}, logHR=${(b.logHRSum/b.count).toFixed(4)}`);
    console.log(`  M-H components: h_2-h_1=${((b.h2Sum-b.h1Sum)/b.count).toFixed(4)}, p_1-p_2=${((b.p1Sum-b.p2Sum)/b.count).toFixed(4)}`);
    console.log(`  Target cells (proposed):`);
    for (const [k, ct] of [...b.targetCells.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5)) {
        console.log(`    ${k.slice(0, 60)}: ${ct} (${(100*ct/b.count).toFixed(1)}%)`);
    }
}

console.log(`# PGA breakdown v2: bucketed by source state (cells A and B at target topology)`);
console.log(`# N=${N}, target topo='${targetTopo.slice(0, 40)}...'`);
summarizeBucket('Accepted from A', accFromA);
summarizeBucket('Accepted from B', accFromB);
summarizeBucket('Rejected from A', rejFromA);
summarizeBucket('Rejected from B', rejFromB);

const totalA = accFromA.count + rejFromA.count;
const totalB = accFromB.count + rejFromB.count;
console.log(`\n# Acceptance rates:`);
console.log(`  from A: ${accFromA.count}/${totalA} = ${(100*accFromA.count/totalA).toFixed(1)}%`);
console.log(`  from B: ${accFromB.count}/${totalB} = ${(100*accFromB.count/totalB).toFixed(1)}%`);
console.log(`\n# Per-source-cell mean logAccept:`);
console.log(`  from A: ${((accFromA.logHRSum+accFromA.lcSum + rejFromA.logHRSum+rejFromA.lcSum)/(totalA||1)).toFixed(4)} (all attempts)`);
console.log(`  from B: ${((accFromB.logHRSum+accFromB.lcSum + rejFromB.logHRSum+rejFromB.lcSum)/(totalB||1)).toFixed(4)} (all attempts)`);
