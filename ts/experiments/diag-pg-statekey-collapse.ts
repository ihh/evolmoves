/**
 * Test whether the visit-ratio diagnostic's stateKey (topology +
 * leafAlignment) silently collapses configurations with DIFFERENT
 * continuous branch lengths (and thus DIFFERENT logπ values).
 *
 * If yes, the visit-ratio test comparison `visits / exp(logπ - logπ_ref)`
 * uses ONE specific configuration's logπ, not the marginal over branch
 * lengths.  Under DB at the FULL-configuration level, the chain's
 * visit count to a stateKey equals N × π_marg(K) / Z, NOT N × π_full
 * (specific) / Z.  So the test detects a spurious "bias" that's just
 * its own binning artifact.
 *
 * Diagnostic: run a PG-only chain for many iters.  For each visited
 * stateKey, record ALL logπ values observed.  Report the (min, max,
 * range) of logπ per stateKey.  If the range is significant
 * (> 0.1 nats) for any stateKey, the test is broken for PG.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory } from '../history';
import { PruneGraft, makeTKFLogLikelihood } from '../mcmc';
import {
    GetTreeNodes, parseBranch, degree, makeBranchKey, Node,
} from '../tree';
import { mersenneTwisterRNG } from '../rng';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases',
);

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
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

function leafAlignmentKey(h: History, leafMap: Map<string, number>): string {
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

const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT,
    'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json'),
    'utf8'));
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
const targetLogLik = makeTKFLogLikelihood(params);

function stateKey(h: History): string {
    return `${topologyKey(h, leafSet)}::${leafAlignmentKey(h, leafMap)}`;
}

function branchLensFingerprint(h: History): string {
    const lens: [string, number][] = [];
    for (const bk of h.tree) lens.push([bk, h.branchLength.get(bk)!]);
    lens.sort((a, b) => a[0].localeCompare(b[0]));
    return lens.map(([bk, l]) => `${bk}=${l.toFixed(4)}`).join(',');
}

const N = 50000;
const BURN = 1000;

const visits = new Map<string, { count: number; logPiSamples: number[]; brlenSamples: Set<string> }>();
let current = h0;
let currentKey = stateKey(current);

for (let i = -BURN; i < N; i++) {
    const rng = mersenneTwisterRNG(800_000_000 + (i < 0 ? -i + 100000 : i));
    try {
        const ep = pickEndpoints(rng, current);
        if (ep) {
            const { i: ni, j, x, l, n, l_lm, l_mx, k: kk } = ep;
            const res = await PruneGraft(rng, ni, j, x, l, n, current, l_lm, l_mx, params);
            if (isValidHistory(res.h_prime) && Number.isFinite(res.logHastingsRatio)) {
                const lc = logLengthCorrection(current, ni, j, kk, l, n);
                const logAccept = res.logHastingsRatio + lc;
                if (Math.log(rng()) < logAccept) {
                    current = res.h_prime;
                    currentKey = stateKey(current);
                }
            }
        }
    } catch (_e) { /* */ }
    if (i >= 0) {
        const rec = visits.get(currentKey) ?? { count: 0, logPiSamples: [], brlenSamples: new Set() };
        rec.count += 1;
        rec.logPiSamples.push(await targetLogLik(current));
        rec.brlenSamples.add(branchLensFingerprint(current));
        visits.set(currentKey, rec);
    }
}

console.log(`\n# StateKey collapse test (PG chain, N=${N}, BURN=${BURN})\n`);
const sorted = [...visits.entries()].sort((a, b) => b[1].count - a[1].count);
console.log(`# Total distinct stateKeys: ${sorted.length}`);
for (const [k, rec] of sorted.slice(0, 5)) {
    const lps = rec.logPiSamples;
    const minLp = Math.min(...lps);
    const maxLp = Math.max(...lps);
    const meanLp = lps.reduce((a, b) => a + b, 0) / lps.length;
    let varLp = 0;
    for (const lp of lps) varLp += (lp - meanLp) ** 2;
    varLp /= lps.length;
    const sdLp = Math.sqrt(varLp);
    console.log(`stateKey="${k.slice(0, 50)}..."`);
    console.log(`  visits=${rec.count}, distinct branch-length fingerprints=${rec.brlenSamples.size}`);
    console.log(`  logπ: min=${minLp.toFixed(4)}, max=${maxLp.toFixed(4)}, range=${(maxLp-minLp).toFixed(4)}, mean=${meanLp.toFixed(4)}, sd=${sdLp.toFixed(4)}`);
}
