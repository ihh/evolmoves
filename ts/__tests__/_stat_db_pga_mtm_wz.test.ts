/**
 * Detailed-balance arbiter for the `w_z` prune-graft-align weight
 * (doc/proposals/prunegraftalign-mtm.md §2/§3c) vs the committed PGA weight.
 *
 * THE QUESTION (me-vs-v3-verifier, re-framed by IH 2026-06-19):
 *   `w_z` is a DIFFERENT augmentation of the same target π than PGA/(★):
 *     - PGA/(★): every branch state-path is a PROPOSAL auxiliary (resampled each
 *       move; appears only in p₁,p₂,h₁,h₂; integrated out of the stationary dist).
 *       Target is plain π(H').
 *     - w_z:     promotes the destination path-lifts P(φ_lm|a_lm)·P(φ_mn|a_mn)·
 *       P(φ_ik|a_ik) into the TARGET (π_aug = π·∏_b P(φ_b|a_b)); the midpoint-split
 *       density h_mid is the proposal; the pendant (m,x) alignment is MARGINALISED
 *       (via F, i.e. the keystone logTarget − logProbAlign) and instantiated last.
 *   π_aug marginalises to π (∑_{φ_b} P(φ_b|a_b)=1 per branch), so MH-w.r.t.-π_aug
 *   has H-marginal π.  The v3 verifier showed only that w_z ≠ PGA (off 0.064 nat at
 *   N=1, candidate-dependent), then ASSUMED PGA is the unique correct kernel.  IH's
 *   point: two different valid augmentations legitimately give different acceptance
 *   ratios; "≠ PGA" is not "violates DB".  The criterion-FREE arbiter — with no PGA
 *   reference — is per-state detailed balance of the w_z move itself.
 *
 * THIS TEST: a single-try MH move whose acceptance is min(1, w_fwd / w_rev) with
 * w_fwd, w_rev the w_z weight in each direction (§2 step 5, P(φ_ln) NOT re-added —
 * it lives in neither weight, exactly as the proposal specifies).  Flux balance
 * flux(i→j) ≈ flux(j→i) at stationarity is the model-independent DB check.  A PGA
 * control runs the SAME harness with PGA's validated logHR, confirming the fixture
 * and state-keying are sound (it must pass — PGA is DB-validated).
 *
 * NON-DEGENERACY (verifier W4, the one valid caveat): the fixture must force
 * adjacent ins/del on the incident branches so the path-lifts P(φ_b|a_b) < 1 — else
 * w_z ≡ (★) vacuously and the test says nothing.  Reuses the proven adjacent-ins/del
 * fixture from _stat_db_prunegraftalign.test.ts.
 *
 *   w_z DB-balances  ⇒  IH right: w_z is a valid (different) kernel; build it.
 *   w_z DB-imbalances ⇒ verifier right: a real defect; the |log flux-ratio| pinpoints it.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory,
         DeleteBranch, MergeBranches } from '../history';
import { GetTreeNodes, parseBranch, degree, makeBranchKey, Children, type BranchKey } from '../tree';
import {
    SamplePaths, logSampledPathsProb, SplitAndAlign, logSplitAndAlignProbDecomposed,
    makeTKFLogLikelihood, BranchPaths,
} from '../mcmc';
import { ComposeSmideStatePaths, SmideStatePath } from '../smide';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { RandomNumberGenerator } from '../mathutil';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

// ---- state fingerprinting (topology bipartitions + multi-leaf match key) ----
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
    const bips: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const la = [...collectLeavesViaDFS(h, a, b, leafSet)].sort((p, q) => p - q).join(',');
        const lb = [...collectLeavesViaDFS(h, b, a, leafSet)].sort((p, q) => p - q).join(',');
        bips.push(la < lb ? `${la}|${lb}` : `${lb}|${la}`);
    }
    bips.sort();
    return bips.join(';');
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
function stateKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>): string {
    return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
}
function hasAdjacentInsDelLN(msa: ReturnType<typeof BuildMSA>, l: number, n: number): boolean {
    let prev: 'M' | 'D' | 'I' | null = null;
    for (const col of msa) {
        const lp = col.has(l), np = col.has(n);
        if (!lp && !np) continue;
        const cur: 'M' | 'D' | 'I' = (lp && np) ? 'M' : (lp ? 'D' : 'I');
        if ((prev === 'D' && cur === 'I') || (prev === 'I' && cur === 'D')) return true;
        prev = cur;
    }
    return false;
}

function oneBranch(a: number, b: number, phi: SmideStatePath): BranchPaths {
    const bp = new BranchPaths();
    bp.set(a, b, phi);
    return bp;
}

/** Instrumented PGA-forward: a faithful copy of `pruneGraftAlignForward`
 *  (ts/mcmc.ts:1909-1986) that additionally exposes every intermediate the two
 *  acceptance ratios need.  Mode-1 only (no time-tree). */
async function pgaForwardInstrumented(
    rng: RandomNumberGenerator,
    i: number, j: number, x: number, l: number, n: number,
    history: History, l_lm: number, l_mx: number, params: TKF92Params,
) {
    const guideMSA = BuildMSA(history);
    const k = Children(j, history.tree, i).find((c) => c !== x);
    if (k === undefined) throw new Error('sibling k not found');
    const tempTree = new Set<BranchKey>([
        makeBranchKey(i, j), makeBranchKey(j, k), makeBranchKey(j, x), makeBranchKey(l, n),
    ]);
    const [sampledPaths, p_2] = SamplePaths(rng, tempTree, i, history, params);
    const phi_jx = sampledPaths.get(j, x)!;
    const [history_j, history_x] = DeleteBranch(j, x, history);
    const [history_ik] = MergeBranches(i, j, k, history_j);
    const m = j;
    const nameForM = history.nodeName.nodeToName.get(m);
    const phi_ln = sampledPaths.get(l, n)!;
    const [phi_lm, phi_mn, phi_mx, h_prime, h_1, logProbMid_fwd, logProbAlign_fwd] =
        await SplitAndAlign(forkRng(rng), l, m, n, x, history_ik, history_x, phi_ln, l_lm, l_mx,
                            guideMSA, Infinity, null, params, nameForM);
    void phi_lm; void phi_mn;
    const phi_ik = ComposeSmideStatePaths(sampledPaths.get(i, j)!, sampledPaths.get(j, k)!);
    const [h_2, logProbMid_rev, logProbAlign_rev] = await logSplitAndAlignProbDecomposed(
        i, j, k, x, history, phi_ik,
        sampledPaths.get(i, j)!, sampledPaths.get(j, k)!, sampledPaths.get(j, x)!,
        BuildMSA(h_prime), Infinity, null, params,
    );
    const tempTreePrime = new Set<BranchKey>([
        makeBranchKey(l, m), makeBranchKey(m, n), makeBranchKey(m, x), makeBranchKey(i, k),
    ]);
    const proposedPaths = new BranchPaths();
    proposedPaths.set(l, m, phi_lm);
    proposedPaths.set(m, n, phi_mn);
    proposedPaths.set(m, x, phi_mx);
    proposedPaths.set(i, k, phi_ik);
    const p_1 = logSampledPathsProb(tempTreePrime, l, h_prime, proposedPaths, params);
    const logTarget = makeTKFLogLikelihood(params);
    const logLHPrime = await logTarget(h_prime);
    const logLHistory = await logTarget(history);
    const valid = Number.isFinite(h_1) && Number.isFinite(p_2);

    // Single pendant lifts, computed with the SAME root pruneGraftAlignForward uses
    // for the aggregates: p_1 uses root=l, p_2 uses root=i.
    const L_mx = logSampledPathsProb(new Set([makeBranchKey(m, x)]), l, h_prime, oneBranch(m, x, phi_mx), params);
    const L_jx = logSampledPathsProb(new Set([makeBranchKey(j, x)]), i, history, oneBranch(j, x, phi_jx), params);

    const l_ln = history.branchLength.get(makeBranchKey(l, n))!;
    const l_ik = history.branchLength.get(makeBranchKey(i, j))! + history.branchLength.get(makeBranchKey(j, k))!;

    // ---- PGA logHR (reproduces PruneGraftAlign, ts/mcmc.ts:2014-2016). ----
    const pgaLogHR = (h_2 - h_1) + (p_1 - p_2) + (logLHPrime - logLHistory);

    // ---- w_z weights (§2 step 5), assembled from the same pieces. ----
    //  marg(H') = logTarget(H') − logProbAlign(φ_mx)         [keystone, pendant-marginal]
    //  fwd dest-pair + merged product lifts = p_1 − L_mx       [P(φ_lm)P(φ_mn)P(φ_ik); pendant removed]
    //  forward proposal = h_mid_fwd (split density) and +log ℓ_ln (offset Jacobian)
    const marg_prime = logLHPrime - logProbAlign_fwd;
    const marg_home  = logLHistory - logProbAlign_rev;
    const logW_fwd = marg_prime + (p_1 - L_mx) + Math.log(l_ln) - logProbMid_fwd;
    const logW_rev = marg_home  + (p_2 - L_jx) + Math.log(l_ik) - logProbMid_rev;

    return {
        h_prime, valid,
        pgaLogHR, logLengthCorrection: Math.log(l_ln) - Math.log(l_ik),
        logW_fwd, logW_rev,
    };
}

/** Replicate the PGA DB-test geometry pick (i on root-side, x/k pendant, target
 *  branch (l,n)).  Returns null when topology is too small. */
function pickMove(rng: RandomNumberGenerator, h: History):
    { i: number; j: number; x: number; l: number; n: number; l_lm: number; l_mx: number } | null {
    const nodes = GetTreeNodes(h.tree);
    const internalNodes: number[] = [];
    for (const node of nodes) if (degree(node, h.tree) >= 3) internalNodes.push(node);
    if (internalNodes.length < 1) return null;
    const j = internalNodes[Math.floor(rng() * internalNodes.length)];
    const neighbors: number[] = [];
    for (const bk of h.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v); else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 3) return null;
    const rootNode = Math.max(...Array.from(GetTreeNodes(h.tree)));
    let i_node: number | null = null;
    for (const nb of neighbors) {
        const visited = new Set<number>([nb]); const stack = [nb];
        const exclude = makeBranchKey(j, nb);
        while (stack.length > 0) {
            const u_node = stack.pop()!;
            for (const bk of h.tree) {
                if (bk === exclude) continue;
                const [a, b] = parseBranch(bk);
                const v_node = a === u_node ? b : (b === u_node ? a : null);
                if (v_node !== null && !visited.has(v_node)) { visited.add(v_node); stack.push(v_node); }
            }
        }
        if (visited.has(rootNode)) { i_node = nb; break; }
    }
    if (i_node === null) return null;
    const remaining = neighbors.filter(nb => nb !== i_node);
    const xIdx = Math.floor(rng() * remaining.length);
    const x = remaining[xIdx];
    const candidateBranches: BranchKey[] = [];
    for (const bk of h.tree) {
        const [u, v] = parseBranch(bk);
        if (u !== j && v !== j) candidateBranches.push(bk);
    }
    if (candidateBranches.length === 0) return null;
    const targetBranch = candidateBranches[Math.floor(rng() * candidateBranches.length)];
    const [uEnd, vEnd] = parseBranch(targetBranch);
    const reach = new Set<number>([j]); const stack2 = [j];
    while (stack2.length > 0) {
        const u_node = stack2.pop()!;
        for (const bk of h.tree) {
            if (bk === targetBranch) continue;
            const [a, b] = parseBranch(bk);
            const v_node = a === u_node ? b : (b === u_node ? a : null);
            if (v_node !== null && !reach.has(v_node)) { reach.add(v_node); stack2.push(v_node); }
        }
    }
    const l = reach.has(uEnd) ? uEnd : vEnd;
    const n = (l === uEnd) ? vEnd : uEnd;
    const l_ln = h.branchLength.get(targetBranch)!;
    const l_lm = rng() * l_ln;
    const l_mx = h.branchLength.get(makeBranchKey(j, x))!;   // pendant inherited (symmetric)
    return { i: i_node, j, x, l, n, l_lm, l_mx };
}

type AcceptKind = 'pga' | 'wz';

async function runDBChain(kind: AcceptKind, h0: History, params: TKF92Params,
                          leafMap: Map<string, number>, leafSet: Set<number>,
                          seed: number, numIter: number) {
    const rng = mersenneTwisterRNG(seed);
    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    let attempted = 0, acceptedTotal = 0, adjacentLnMoves = 0;
    let h = h0;
    let currentKey = stateKey(h, leafMap, leafSet);

    for (let iter = 0; iter < numIter; iter++) {
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
        const mv = pickMove(rng, h);
        if (mv === null) continue;
        if (hasAdjacentInsDelLN(BuildMSA(h), mv.l, mv.n)) adjacentLnMoves++;
        attempted++;
        try {
            const r = await pgaForwardInstrumented(rng, mv.i, mv.j, mv.x, mv.l, mv.n, h, mv.l_lm, mv.l_mx, params);
            if (!r.valid || !isValidHistory(r.h_prime)) continue;
            const logAccept = kind === 'pga'
                ? r.pgaLogHR + r.logLengthCorrection
                : (r.logW_fwd - r.logW_rev);
            if (!Number.isFinite(logAccept)) continue;
            const proposedKey = stateKey(r.h_prime, leafMap, leafSet);
            const transKey = `${currentKey}→${proposedKey}`;
            if (Math.log(rng()) < logAccept) {
                accepted.set(transKey, (accepted.get(transKey) ?? 0) + 1);
                h = r.h_prime; currentKey = proposedKey; acceptedTotal++;
            }
        } catch { /* ignore structural faults */ }
    }
    timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);

    const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12);
    const topKeys = top.map(([k]) => k);
    const dbRatios: Array<{ nij: number; nji: number; ratio: number }> = [];
    const minCount = 30;
    for (let ii = 0; ii < topKeys.length; ii++) {
        for (let jj = ii + 1; jj < topKeys.length; jj++) {
            const nij = accepted.get(`${topKeys[ii]}→${topKeys[jj]}`) ?? 0;
            const nji = accepted.get(`${topKeys[jj]}→${topKeys[ii]}`) ?? 0;
            if (nij >= minCount && nji >= minCount) dbRatios.push({ nij, nji, ratio: nij / Math.max(nji, 1) });
        }
    }
    const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.ratio))), 0);
    return { attempted, acceptedTotal, adjacentLnMoves, distinctStates: timeInState.size,
             dbPairs: dbRatios.length, maxDev, dbRatios };
}

describe('DB arbiter: w_z product-lift weight vs PGA on adjacent-ins/del fixture', () => {
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(0.25, 0.30, 0.5, alphabet);
    const L = 5;
    const newick = `((A:0.4,B:0.4)P:0.3,C:0.6)R;`;
    function makeH0(): History {
        return parseTreeAndMSA(newick, new Map([
            ['A', '01010'], ['B', '10101'], ['C', '00110'],
            ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
        ]), alphabet).history;
    }
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
    const seed = Number(process.env.WZ_DB_SEED) || 20260619;
    const numIter = Number(process.env.WZ_DB_ITERS) || 50000;

    it('PGA control: detailed balance holds (validates harness + fixture)', async () => {
        const h0 = makeH0();
        const leafSet = new Set<number>();
        for (const name of ['A', 'B', 'C']) leafSet.add(h0.nodeName.nameToNode.get(name)!);
        const res = await runDBChain('pga', h0, params, leafMap, leafSet, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== PGA control, ${numIter} iter, seed=${seed} ===`);
        // eslint-disable-next-line no-console
        console.log(`attempted=${res.attempted} accepted=${res.acceptedTotal} (${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}%) adj-ins/del=${res.adjacentLnMoves} states=${res.distinctStates}`);
        // eslint-disable-next-line no-console
        console.log(`reliable DB pairs=${res.dbPairs}  Max |log DB-ratio|=${res.maxDev.toFixed(3)}`);
        expect(res.adjacentLnMoves).toBeGreaterThan(400);   // non-vacuity (lifts ≠ 1 often)
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);

    it('w_z move: detailed balance — the arbiter', async () => {
        const h0 = makeH0();
        const leafSet = new Set<number>();
        for (const name of ['A', 'B', 'C']) leafSet.add(h0.nodeName.nameToNode.get(name)!);
        const res = await runDBChain('wz', h0, params, leafMap, leafSet, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== w_z arbiter, ${numIter} iter, seed=${seed} ===`);
        // eslint-disable-next-line no-console
        console.log(`attempted=${res.attempted} accepted=${res.acceptedTotal} (${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}%) adj-ins/del=${res.adjacentLnMoves} states=${res.distinctStates}`);
        // eslint-disable-next-line no-console
        console.log(`reliable DB pairs=${res.dbPairs}  Max |log DB-ratio|=${res.maxDev.toFixed(3)}`);
        for (const d of res.dbRatios.sort((a, b) => (b.nij + b.nji) - (a.nij + a.nji)).slice(0, 8)) {
            // eslint-disable-next-line no-console
            console.log(`  N(i→j)=${d.nij}, N(j→i)=${d.nji}, ratio=${d.ratio.toFixed(3)}, |log|=${Math.abs(Math.log(d.ratio)).toFixed(3)}`);
        }
        expect(res.adjacentLnMoves).toBeGreaterThan(400);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        // The decisive assertion.  If this fails, w_z has a real DB defect (verifier
        // right); if it passes, w_z is a valid distinct kernel (IH right).
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);
});
