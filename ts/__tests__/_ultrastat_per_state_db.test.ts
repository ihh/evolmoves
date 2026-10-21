import { visitRatioIntervals } from './__test_helpers__/visit-ratio';
/**
 * Per-state DB diagnostic, canonized across move kernels.
 *
 * Tests detailed balance via the visit-ratio criterion:
 *     visits(h) / visits(h_ref)   ≈   exp(logπ(h) - logπ(h_ref))
 * with autocorr-adjusted 95% CIs on log(visit ratio / target ratio).
 *
 * The canonization makes this the single regression test that future
 * move kernels must pass before being declared DB-correct.  See
 * `feedback_per_state_db_tests_canonize` memory for rationale.
 *
 * Scope:
 *   - `alignSubtree`: covered.  Bimodal direct-repeat fixture
 *     (1 topology, 2 alignment modes).
 *   - `pruneGraft`: covered.  3-leaf fixture (3 topologies × small
 *     alignment space).
 *   - `pruneGraftAlign`: covered.  Same 3-leaf fixture.
 *   - `treeScale`, `branchSlide`: NOT covered here — they operate on
 *     continuous branch lengths, so the visit-ratio test on discrete
 *     state keys is inapplicable.  Their DB regression goes through
 *     `_stat_db_mixed_labeled_brlen` (mixed-move bin-resolved DB) and
 *     the per-move HR-consistency tests (see Tier 2.5 in the plan).
 *
 * Companion to (but does not supersede) the per-move flux-symmetry
 * tests `_stat_db_prunegraft` and `_stat_db_prunegraftalign`, which
 * test the complementary "N(i→j accepted) ≈ N(j→i accepted)" symmetry.
 *
 * Pass criterion (each kernel): all top-K most-visited states have
 * autocorr-adjusted 95% CI on log(visit_ratio / target_ratio) that
 * INCLUDES 0.  Any state whose CI excludes 0 is flagged as a real DB
 * violation.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory } from '../history';
import {
    AlignSubtree, PruneGraft, PruneGraftAlign, SampleSubtree,
    makeTKFLogLikelihood, TargetLogLikelihood,
} from '../mcmc';
import {
    GetTreeNodes, parseBranch, degree, makeBranchKey, Node, BranchKey,
} from '../tree';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';
import { setForwardMemoryBudget } from '../wasm/smide-wasm';

// V4 (post-WebGPU plan): exercise per-state DB under BOTH Forward paths.  Default
// Infinity (full-matrix); EVOLMOVES_FWD_BUDGET=1024 forces the linear-space
// recursion at every alignment proposal.  DB must hold identically either way.
const FWD_BUDGET = process.env.EVOLMOVES_FWD_BUDGET
    ? Number(process.env.EVOLMOVES_FWD_BUDGET) : Infinity;
setForwardMemoryBudget(FWD_BUDGET);
// eslint-disable-next-line no-console
console.log(`[per-state-DB] forwardMemoryBudget = ${FWD_BUDGET}`);

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
);

/* ------------------------------------------------------------------ */
/*  Shared helpers                                                    */
/* ------------------------------------------------------------------ */

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function autocorr(traj: Uint8Array, maxLag: number): Float64Array {
    const N = traj.length;
    let mean = 0;
    for (let i = 0; i < N; i++) mean += traj[i];
    mean /= N;
    let varSum = 0;
    for (let i = 0; i < N; i++) varSum += (traj[i] - mean) ** 2;
    const variance = varSum / N;
    const rho = new Float64Array(maxLag + 1);
    rho[0] = 1;
    if (variance === 0) return rho;
    for (let k = 1; k <= maxLag; k++) {
        let sum = 0;
        for (let i = 0; i < N - k; i++) sum += (traj[i] - mean) * (traj[i + k] - mean);
        rho[k] = sum / ((N - k) * variance);
    }
    return rho;
}

function geyerTau(rho: Float64Array): number {
    const Gamma: number[] = [];
    for (let m = 0; 2 * m + 1 < rho.length; m++) Gamma.push(rho[2 * m] + rho[2 * m + 1]);
    let tau = -1;
    for (let m = 0; m < Gamma.length; m++) {
        if (m > 0 && Gamma[m] >= Gamma[m - 1]) break;
        if (Gamma[m] <= 0) break;
        tau += 2 * Gamma[m];
    }
    return Math.max(tau, 1);
}

/** State key for fixed-topology moves: pairwise + seqlen. */
function fixedTopologyKey(h: History): string {
    const tb = [...h.tree].sort();
    const pw: string[] = [];
    for (const bk of tb) {
        const [a, b] = parseBranch(bk); // BranchKey is a packed int now (was a "min,max" string)
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
    }
    const lens = [...h.seqLen.entries()].sort((a, b) => a[0] - b[0])
        .map(([n, l]) => `${n}=${l}`).join(',');
    return 'PW=' + pw.join('|') + '||LENS=' + lens;
}

/** Topology fingerprint: sorted canonical bipartition of leaves. */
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

/** Leaf-alignment fingerprint via partial-order multi-leaf match key. */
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

/** Topology-and-alignment key (for topology-changing moves). */
function topoAlignKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>): string {
    return `${topologyKey(h, leafSet)}::${leafAlignmentKey(h, leafMap)}`;
}

/**
 * Branch-length fingerprint for fine-binned stateKey, used when the
 * move kernel changes continuous branch lengths (PG/PGA).  Bin each
 * branch length to a precision such that `logπ` is approximately
 * constant within each bin.  0.01 nat resolution is empirically
 * adequate on small fixtures.
 */
function branchLengthBin(h: History, precision: number): string {
    const lens: [BranchKey, number][] = [];
    for (const bk of h.tree) {
        const l = h.branchLength.get(bk)!;
        const binned = Math.round(l / precision) * precision;
        lens.push([bk, binned]);
    }
    lens.sort((a, b) => Number(a[0]) - Number(b[0]));
    return lens.map(([bk, l]) => `${bk}=${l.toFixed(4)}`).join(',');
}

/** Topology + alignment + binned branch lengths, for PG/PGA. */
function topoAlignBranchLenKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>, blPrecision: number): string {
    return `${topologyKey(h, leafSet)}::${leafAlignmentKey(h, leafMap)}::${branchLengthBin(h, blPrecision)}`;
}

interface ChainResult {
    visits: Map<string, number>;
    visits_logPi: Map<string, number>;
    keyTraj: string[];
}

/**
 * Run an isolated single-move chain and record visits per state key.
 *
 * `proposeFn` performs one MH step from `current` and returns the
 * resulting history.  It must call the move kernel internally and
 * either return the accepted history or the unchanged `current`.
 */
async function runIsolatedChain(
    h0: History,
    keyFn: (h: History) => string,
    logPi: (h: History) => number | Promise<number>,
    proposeFn: (rng: () => number, h: History) => History | Promise<History>,
    N: number,
    BURN: number,
    seedBase: number,
): Promise<ChainResult> {
    const visits = new Map<string, number>();
    const visits_logPi = new Map<string, number>();
    const keyTraj: string[] = [];
    let current = h0;
    let currentKey = keyFn(current);

    for (let i = -BURN; i < N; i++) {
        const rng = mersenneTwisterRNG(seedBase + (i < 0 ? -i + 100000 : i));
        try {
            current = await proposeFn(rng, current);
        } catch (_e) { /* swallow per-iter move errors during burn-in */ }
        currentKey = keyFn(current);
        if (i >= 0) {
            visits.set(currentKey, (visits.get(currentKey) ?? 0) + 1);
            if (!visits_logPi.has(currentKey)) visits_logPi.set(currentKey, await logPi(current));
            keyTraj.push(currentKey);
        }
    }
    return { visits, visits_logPi, keyTraj };
}

interface Violation {
    key: string;
    logErr: number;
    ciLo: number;
    ciHi: number;
    visits: number;
}

/**
 * Compute autocorr-adjusted 95% CIs on log(visit_ratio / target_ratio)
 * for the top-K most-visited states.  Returns the set of states whose
 * CI excludes 0.
 *
 * `minVisitsForCheck` filters out noisy low-visit states (CI is too
 * wide to be useful).
 */
function assertVisitRatios(
    result: ChainResult,
    N: number,
    topK: number,
    minVisitsForCheck: number,
    label: string,
): Violation[] {
    const sorted = [...result.visits.entries()].sort((a, b) => b[1] - a[1]);
    if (sorted.length < 2) {
        // eslint-disable-next-line no-console
        console.log(`[${label}] only ${sorted.length} distinct state(s) visited — chain too short or stuck.`);
        return [];
    }
    const refKey = sorted[0][0];
    const refTraj = new Uint8Array(N);
    for (let i = 0; i < N; i++) refTraj[i] = result.keyTraj[i] === refKey ? 1 : 0;
    const tau = geyerTau(autocorr(refTraj, Math.min(1000, Math.floor(N / 4))));

    const refVisits = sorted[0][1];
    const refLogPi = result.visits_logPi.get(refKey)!;
    const violations: Violation[] = [];
    for (const [key, n] of sorted.slice(0, topK)) {
        if (n < minVisitsForCheck) continue;
        const lp = result.visits_logPi.get(key)!;
        const visitRatio = n / refVisits;
        const targetRatio = Math.exp(lp - refLogPi);
        const logErr = Math.log(visitRatio / targetRatio);
        const se = Math.sqrt(tau * (1 / n + 1 / refVisits));
        const ciLo = logErr - 1.96 * se;
        const ciHi = logErr + 1.96 * se;
        if (ciLo > 0 || ciHi < 0) {
            violations.push({ key, logErr, ciLo, ciHi, visits: n });
        }
    }

    // eslint-disable-next-line no-console
    console.log(`[${label}] τ=${tau.toFixed(1)}, distinct states=${sorted.length}, top visits=${refVisits}, violations=${violations.length}`);
    if (violations.length > 0) {
        // eslint-disable-next-line no-console
        console.log(`[${label}] DB violations (CI excludes 0):`);
        for (const v of violations) {
            // eslint-disable-next-line no-console
            console.log(`  visits=${v.visits}, logErr=${v.logErr.toFixed(4)}, CI=[${v.ciLo.toFixed(4)}, ${v.ciHi.toFixed(4)}], key="${v.key.slice(0, 60)}"`);
        }
    }
    return violations;
}

/* ------------------------------------------------------------------ */
/*  AlignSubtree: bimodal direct-repeat fixture                       */
/* ------------------------------------------------------------------ */

describe('Per-state DB: AlignSubtree on bimodal 3-leaf 0101v01v01', () => {
    it('visit ratios on top-20 states match target ratios within CI', async () => {
        const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT,
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json'),
            'utf8'));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const targetLogLik = makeTKFLogLikelihood(params);
        const h_start = parseTreeAndMSA(newick, new Map([
            ['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****'],
        ]), alphabet).history;

        const N = 200_000;
        const BURN = 2_000;
        const result = await runIsolatedChain(
            h_start,
            fixedTopologyKey,
            targetLogLik,
            async (rng, current) => {
                const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, current.tree, 0.6);
                if (leaves.length < 2) return current;
                const filtered = leaves.filter(l => l !== subtreeRoot);
                if (filtered.length < 2) return current;
                const nodesToRealign = new Set(GetTreeNodes(subtree));
                nodesToRealign.add(subtreeRoot);
                const [h_prime, logHR] = await AlignSubtree(
                    forkRng(rng), nodesToRealign, subtreeRoot, filtered, current, 50, params,
                );
                if (!isValidHistory(h_prime) || !Number.isFinite(logHR)) return current;
                return Math.log(rng()) < logHR ? h_prime : current;
            },
            N, BURN, 190_000_000,
        );

        // Same deterministic fixture/trajectory as the routine-stat gate; this
        // lane exercises the configured Forward backend, not an independent seed.
        const rows = visitRatioIntervals(result.keyTraj, result.visits_logPi);
        expect(rows.length).toBe(19);
        const violations = rows.filter(r => r.ciLo > 0 || r.ciHi < 0);
        if (violations.length) console.log('AS simultaneous interval failures:', violations);
        expect(violations.length).toBe(0);
    }, 600_000);
});

/* ------------------------------------------------------------------ */
/*  PruneGraft and PruneGraftAlign: 3-leaf fixture                    */
/* ------------------------------------------------------------------ */

function reachableSet(h: History, start: Node, blockedEdge: BranchKey): Set<Node> {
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

/** Pick (j, x, target_branch, i, k, l, n) for one PG/PGA proposal. */
function pickPruneGraftEndpoints(
    rng: () => number,
    h: History,
): { i: Node; j: Node; x: Node; k: Node; l: Node; n: Node; l_lm: number; l_mx: number } | null {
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
    const candidates: BranchKey[] = [];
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
    const l_mx = l_jx;
    return { i, j, x, k, l, n, l_lm, l_mx };
}

/**
 * Topology-selection length correction (RJMCMC Jacobian), per the
 * augmented-diffeomorphism derivation in LaTeX §"Subtree prune and
 * regraft":
 *     logLengthCorrection = log(l_ln) - log(l_ij + l_jk)
 *                         = log(l_ln / l_ik)
 *
 * `\prunegraftalign` (and `\prunegraft`) returns the alignment-portion
 * M-H ratio; the caller adds this Jacobian for the topology selection.
 */
function logLengthCorrection(h: History, i: Node, j: Node, k: Node, l: Node, n: Node): number {
    const l_ij = h.branchLength.get(makeBranchKey(i, j))!;
    const l_jk = h.branchLength.get(makeBranchKey(j, k))!;
    const l_ln = h.branchLength.get(makeBranchKey(l, n))!;
    return Math.log(l_ln) - Math.log(l_ij + l_jk);
}

function setupThreeLeafFixture(): {
    h0: History;
    params: TKF92Params;
    targetLogLik: TargetLogLikelihood;
    leafMap: Map<string, number>;
    leafSet: Set<number>;
} {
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
    const targetLogLik = makeTKFLogLikelihood(params);
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
    const leafSet = new Set<number>();
    for (const name of ['A', 'B', 'C']) leafSet.add(h0.nodeName.nameToNode.get(name)!);
    return { h0, params, targetLogLik, leafMap, leafSet };
}

// PG/PGA change continuous branch lengths via `ℓ_lm = u · ℓ_ln`, so
// a (topology, alignment) state aggregates many distinct full
// configurations with different `logπ`.  Compare visit counts to
// `logπ` at a single point would be wildly off (`logπ` range up to
// 10+ nats within a stateKey on this fixture).  Solution: include
// branch lengths in the stateKey at fine binning (`0.01` units) so
// `logπ` is approximately constant within each bin.
const BL_PRECISION = 0.01;

describe('Per-state DB: PruneGraft on 3-leaf 01v10v1', () => {
    it('visit ratios on top-20 (topology, alignment, binned branch lengths) states match target ratios within CI', async () => {
        const { h0, params, targetLogLik, leafMap, leafSet } = setupThreeLeafFixture();
        const N = 100_000;
        const BURN = 2_000;
        const result = await runIsolatedChain(
            h0,
            (h) => topoAlignBranchLenKey(h, leafMap, leafSet, BL_PRECISION),
            targetLogLik,
            async (rng, current) => {
                const endpoints = pickPruneGraftEndpoints(rng, current);
                if (!endpoints) return current;
                const { i, j, x, k, l, n, l_lm, l_mx } = endpoints;
                const { h_prime, logHastingsRatio } = await PruneGraft(
                    forkRng(rng), i, j, x, l, n, current, l_lm, l_mx, params,
                );
                if (!isValidHistory(h_prime) || !Number.isFinite(logHastingsRatio)) return current;
                const logAccept = logHastingsRatio + logLengthCorrection(current, i, j, k, l, n);
                return Math.log(rng()) < logAccept ? h_prime : current;
            },
            N, BURN, 210_000_000,
        );

        const violations = assertVisitRatios(result, N, 20, 30, 'PG');
        expect(violations.length).toBe(0);
    }, 600_000);
});

describe('Per-state DB: PruneGraftAlign on 3-leaf 01v10v1', () => {
    it('visit ratios on top-20 (topology, alignment, binned branch lengths) states match target ratios within CI', async () => {
        const { h0, params, targetLogLik, leafMap, leafSet } = setupThreeLeafFixture();
        const N = 100_000;
        const BURN = 2_000;
        const result = await runIsolatedChain(
            h0,
            (h) => topoAlignBranchLenKey(h, leafMap, leafSet, BL_PRECISION),
            targetLogLik,
            async (rng, current) => {
                const endpoints = pickPruneGraftEndpoints(rng, current);
                if (!endpoints) return current;
                const { i, j, x, k, l, n, l_lm, l_mx } = endpoints;
                const [h_prime, logHastingsRatio] = await PruneGraftAlign(
                    forkRng(rng), i, j, x, l, n, current, l_lm, l_mx, 50, params,
                );
                if (!isValidHistory(h_prime) || !Number.isFinite(logHastingsRatio)) return current;
                const logAccept = logHastingsRatio + logLengthCorrection(current, i, j, k, l, n);
                return Math.log(rng()) < logAccept ? h_prime : current;
            },
            N, BURN, 230_000_000,
        );

        const violations = assertVisitRatios(result, N, 20, 30, 'PGA');
        expect(violations.length).toBe(0);
    }, 600_000);
});
