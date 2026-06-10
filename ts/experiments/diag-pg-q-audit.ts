/**
 * Per-source Q-vs-claimed audit for PruneGraft on the 3-leaf
 * 01v10v1 fixture.
 *
 * From each of the 3 topologies (canonical alignment), run the PG
 * kernel N times in propose-only mode (no accept).  For each
 * (h_source, h_target) pair where N(propose) >= 30, compute:
 *
 *   empirical Q_fwd   = N(propose h_t | from h_s) / N_total(from h_s)
 *                       [bin by stateKey for the proposed h']
 *   claimed Q_ratio   = exp(logHR + logLengthCorrection - logπ(h_t) + logπ(h_s))
 *                       [from kernel + caller, where logHR includes Q_rev/Q_fwd]
 *
 * For DB at the SAMPLED π_target to hold, we need
 *   π(h_s) Q(h_s, h_t) α(h_s→h_t) = π(h_t) Q(h_t, h_s) α(h_t→h_s)
 *
 * which is equivalent to ∀(h_s, h_t):
 *   the chain's invariant distribution = π_target.
 *
 * If the chain's stationary diverges from π_target (as the visit-
 * ratio test shows), the bug is in either:
 *   - Q(h_s, h_t) the kernel uses internally vs. our model of it,
 *   - α the kernel claims (= the logHR value),
 *   - the assumed π_target.
 *
 * This diagnostic: compare empirical Q ratios from (h_s, h_t) and
 * (h_t, h_s) measurements against logHR's implied Q ratio.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory } from '../history';
import {
    PruneGraft, makeTKFLogLikelihood,
} from '../mcmc';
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

function stateKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>): string {
    return `${topologyKey(h, leafSet)}::${leafAlignmentKey(h, leafMap)}`;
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

// --- Setup fixture ---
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

const N = 50_000;

// Discover the 3 topologies by running a normal chain briefly.
async function discoverTopologies(): Promise<History[]> {
    const topos = new Map<string, History>();
    let current = h0;
    topos.set(stateKey(current, leafMap, leafSet), current);
    for (let i = 0; i < 5000 && topos.size < 3; i++) {
        const rng = mersenneTwisterRNG(900_000_000 + i);
        const ep = pickEndpoints(rng, current);
        if (!ep) continue;
        const { i: ni, j, x, l, n, l_lm, l_mx } = ep;
        try {
            const res = await PruneGraft(rng, ni, j, x, l, n, current, l_lm, l_mx, params);
            if (!isValidHistory(res.h_prime) || !Number.isFinite(res.logHastingsRatio)) continue;
            const corr = logLengthCorrection(current, ep.i, ep.j, ep.k, ep.l, ep.n);
            const logAccept = res.logHastingsRatio + corr;
            if (Math.log(rng()) < logAccept) {
                current = res.h_prime;
                const k = stateKey(current, leafMap, leafSet);
                if (!topos.has(k)) topos.set(k, current);
            }
        } catch (_e) { /* */ }
    }
    return [...topos.values()];
}
const sources = await discoverTopologies();
console.log(`# Discovered ${sources.length} topologies\n`);

console.log(`# Per-source Q-vs-claimed audit for PG on 3-leaf 01v10v1`);
console.log(`# N=${N} per source, sign-corrected logLengthCorrection (= log(l_ln) - log(l_ik))\n`);

for (const h_s of sources) {
    const srcKey = stateKey(h_s, leafMap, leafSet);
    const srcLogPi = await targetLogLik(h_s);
    console.log(`\n## Source: ${srcKey.slice(0, 60)}...`);
    console.log(`   logπ(source) = ${srcLogPi.toFixed(4)}`);

    // From h_s, run PG kernel N times in propose-only mode.
    const proposalCount = new Map<string, { propose: number; accept: number; logHRSum: number; logHRMin: number; logHRMax: number; logPi: number }>();
    let nullCount = 0;
    let invalidCount = 0;

    for (let iter = 0; iter < N; iter++) {
        const rng = mersenneTwisterRNG(700_000_000 + iter);
        const ep = pickEndpoints(rng, h_s);
        if (!ep) { nullCount++; continue; }
        const { i, j, x, l, n, l_lm, l_mx } = ep;
        let h_prime: History;
        let logHR: number;
        try {
            const res = await PruneGraft(rng, i, j, x, l, n, h_s, l_lm, l_mx, params);
            h_prime = res.h_prime;
            logHR = res.logHastingsRatio;
        } catch (_e) { invalidCount++; continue; }
        if (!isValidHistory(h_prime) || !Number.isFinite(logHR)) { invalidCount++; continue; }

        // Check if PG actually moved (vs internal-reject keeping history).
        const propKey = stateKey(h_prime, leafMap, leafSet);
        if (propKey === srcKey) { nullCount++; continue; }

        const lengthCorr = logLengthCorrection(h_s, ep.i, ep.j, ep.k, ep.l, ep.n);
        const logAccept = logHR + lengthCorr;
        const propLogPi = await targetLogLik(h_prime);
        const accepted = Math.log(rng()) < logAccept;

        const rec = proposalCount.get(propKey) ?? { propose: 0, accept: 0, logHRSum: 0, logHRMin: Infinity, logHRMax: -Infinity, logPi: propLogPi };
        rec.propose += 1;
        if (accepted) rec.accept += 1;
        rec.logHRSum += logAccept;
        rec.logHRMin = Math.min(rec.logHRMin, logAccept);
        rec.logHRMax = Math.max(rec.logHRMax, logAccept);
        proposalCount.set(propKey, rec);
    }

    console.log(`   total iter=${N}, null=${nullCount}, invalid=${invalidCount}, distinct targets=${proposalCount.size}`);
    const sorted = [...proposalCount.entries()].sort((a, b) => b[1].propose - a[1].propose);
    for (const [tgtKey, rec] of sorted) {
        const Q_fwd_emp = rec.propose / N;
        const alpha_emp = rec.accept / rec.propose;
        const alpha_pred = Math.min(1, Math.exp(rec.logHRSum / rec.propose));
        const targetLogRatio = rec.logPi - srcLogPi;
        // Q_rev/Q_fwd ratio implied by mean logHR:
        // mean logHR = log(Q_rev/Q_fwd) + log(π_t/π_s) (averaged)
        const meanLogHR = rec.logHRSum / rec.propose;
        const impliedLogQRatio = meanLogHR - targetLogRatio;
        console.log(`   → tgt=${tgtKey.slice(0, 50)}...`);
        console.log(`     propose=${rec.propose} (Q_fwd_emp=${Q_fwd_emp.toFixed(4)}), accept=${rec.accept}`);
        console.log(`     α_emp=${alpha_emp.toFixed(4)}, mean(α_pred)=${alpha_pred.toFixed(4)}`);
        console.log(`     mean logHR=${meanLogHR.toFixed(4)} (range [${rec.logHRMin.toFixed(3)}, ${rec.logHRMax.toFixed(3)}])`);
        console.log(`     log(π_t/π_s)=${targetLogRatio.toFixed(4)}, implied log(Q_rev/Q_fwd)=${impliedLogQRatio.toFixed(4)}`);
    }
}
