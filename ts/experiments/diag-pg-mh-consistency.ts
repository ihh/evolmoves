/**
 * PG M-H ratio internal-consistency test.
 *
 * For a forward step (s, tuple_f) → t (= h_prime), the kernel returns
 * logHR_f.  Then we apply the matched reverse: from t with the
 * specific tuple_r that exactly undoes tuple_f, the kernel should
 * return logHR_r.
 *
 * Under M-H, logHR_r = -logHR_f.  Check this empirically over many
 * forward attempts.  This is a sign- and formula-consistency check
 * on the kernel + the length correction together — independent of
 * whether DB holds at the chain level.
 *
 * If the SUM logHR_f + logHR_r (each with their length corrections)
 * is consistently zero (within MC noise), the kernel formula is
 * internally consistent and the sign of the length correction is
 * confirmed.  If non-zero, there's a real formula error.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, isValidHistory } from '../history';
import { PruneGraft, makeTKFLogLikelihood } from '../mcmc';
import {
    GetTreeNodes, parseBranch, degree, makeBranchKey, Node,
} from '../tree';
import { mersenneTwisterRNG } from '../rng';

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

function logLengthCorrectionAt(h: History, i: Node, j: Node, k: Node, l: Node, n: Node, sign: 'pos' | 'neg'): number {
    const l_ij = h.branchLength.get(makeBranchKey(i, j))!;
    const l_jk = h.branchLength.get(makeBranchKey(j, k))!;
    const l_ln = h.branchLength.get(makeBranchKey(l, n))!;
    const v = Math.log(l_ln) - Math.log(l_ij + l_jk);
    return sign === 'pos' ? v : -v;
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

// For each forward sample, identify the matched-reverse tuple in h_t
// and call PG in reverse, then check logHR_f + logHR_r ≈ 0.
//
// Matched reverse for PG: forward (i, j, x, l, n, l_lm) → t with new
// midpoint m = j (reused index).  Reverse from t: new "j" is m
// (same index), new "x" is the same x, new "l" is i (the j-side of
// new (i, k) target branch), new "n" is k, new "l_lm" is the
// ORIGINAL l_ij (the position where j was on (i, k)).

function matchedReverse(h_t: History, original_i: Node, original_j: Node, original_x: Node, original_k: Node, original_l_ij: number) {
    // In h_t: m is at original_j's index.  l = original_i (j-side
    // of original (i, k)).  n = original_k.  x = original_x.
    return {
        i: original_l_ij,  // placeholder; we want the new "i" (= original l)
    };
}

// Actually for cleanest test, just pick random forward, run kernel,
// then run reverse PG with the SAME (l_ij, path-implied by t's
// alignments) and check the sum.  Easier:

let sumAbs = 0;
let maxAbs = 0;
let nSamples = 0;

const N = 1000;
for (let iter = 0; iter < N; iter++) {
    const rng_f = mersenneTwisterRNG(1_000_000 + iter);
    const ep_f = pickEndpoints(rng_f, h0);
    if (!ep_f) continue;
    const { i, j, x, k, l, n, l_lm, l_mx, l_ln } = ep_f;
    let res_f;
    try {
        res_f = await PruneGraft(rng_f, i, j, x, l, n, h0, l_lm, l_mx, params);
    } catch (_e) { continue; }
    if (!isValidHistory(res_f.h_prime) || !Number.isFinite(res_f.logHastingsRatio)) continue;
    const h_t = res_f.h_prime;

    // Reverse: from h_t, identify the matched-reverse tuple.
    // In h_t: m has reused j's index.  The branch (l, m) and (m, n) exist;
    // (i, k) replaces (i, j) and (j, k).
    const m = j;
    const l_jx = h0.branchLength.get(makeBranchKey(j, x))!;
    const original_l_ij = h0.branchLength.get(makeBranchKey(i, j))!;

    // Matched reverse from h_t: j_rev=m, x_rev=x, target=(i,k).
    // PG convention: i_rev = neighbor of j_rev on path to target = l
    // (m's neighbor going to (i, k) via the (l, m) branch).
    // k_rev = remaining m-neighbor = n.
    // l_rev = endpoint of target reachable from j_rev = i.  n_rev = k.
    // l_lm_rev = original l_ij (the position where j was on the merged branch).
    let res_r;
    try {
        res_r = await PruneGraft(rng_f, l, m, x, i, k, h_t, original_l_ij, l_jx, params);
    } catch (_e) { continue; }
    if (!isValidHistory(res_r.h_prime) || !Number.isFinite(res_r.logHastingsRatio)) continue;

    const lc_f = logLengthCorrectionAt(h0, i, j, k, l, n, 'pos');
    const lc_r = logLengthCorrectionAt(h_t, l, m, n, i, k, 'pos');

    const logHR_f = res_f.logHastingsRatio + lc_f;
    const logHR_r = res_r.logHastingsRatio + lc_r;
    const sum = logHR_f + logHR_r;

    sumAbs += Math.abs(sum);
    maxAbs = Math.max(maxAbs, Math.abs(sum));
    nSamples++;
    if (nSamples <= 5) {
        console.log(`Sample ${nSamples}: logHR_f=${logHR_f.toFixed(4)}, logHR_r=${logHR_r.toFixed(4)}, sum=${sum.toFixed(4)}`);
    }
}

console.log(`\nOver ${nSamples} matched fwd/rev samples:`);
console.log(`  mean |logHR_f + logHR_r| = ${(sumAbs/nSamples).toFixed(4)}`);
console.log(`  max  |logHR_f + logHR_r| = ${maxAbs.toFixed(4)}`);
console.log(`Under correct M-H, this should be 0.`);
