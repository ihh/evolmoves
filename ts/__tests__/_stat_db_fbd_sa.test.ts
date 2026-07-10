/**
 * F3.1 FBD sampled ancestors (`\secref{fbdsa}`, Gavryushkina et al. 2014) — detailed-balance
 * validation of the reversible-jump sampled-ancestor toggle.
 *
 * On a MINIMAL dated fixture the state space is a two-mode mixture that we can integrate in
 * closed form (1-D quadrature), giving an INDEPENDENT reference the RJMCMC move must reproduce:
 *
 *   - SA MODE: fossil node 1 (age t_f=0.3) is a degree-2 SAMPLED ANCESTOR on the edge
 *     grandparent(3)→c(0); tips {0,4}; ONE branching node (the root at t_g=1.0).  A single
 *     point (no free continuous coordinate — every age is fixed data / the fixed root).
 *   - LEAF MODE: fossil node 1 is a degree-1 terminal tip whose parent is a branching node p
 *     at a FREE age t_p ∈ (t_f, t_g); tips {0,1,4}; two branching nodes.  A 1-D continuum.
 *
 * The stationary target is ∝ exp(fbdLogDensitySA) on {SA point} ⊔ {LEAF × t_p}.  The toggle
 * move (`makeSampledAncestorToggle`, RJMCMC, Jacobian 1, proposal factor ±log(t_g−t_f)) flips
 * modes; a uniform-in-interval resample mixes t_p within the leaf mode.  The runner accept rule
 * is mirrored exactly.  We check (i) the mode-occupancy P(SA) and (ii) the leaf-mode t_p mean
 * against the quadrature reference (cf. `_stat_fbd_db`; [[reason-dont-experiment-for-db]] — the
 * reduction + independent density cross-check in `fbd.test.ts` are the proof, this the backstop).
 */
import { makeBranchKey, parseBranch, GetTreeNodes, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, nodeTimesFromState, rootFromState, deriveBranchLengths, isTimeTreeMode } from '../tree-state';
import { fbdTermFixed, fbdLogDensitySA, sampledAncestorSet, makeSampledAncestorToggle } from '../timetree/fbd';
import { getDirectedTopology } from '../tree';
import { computeLogSub, computeLogIndel } from '../mcmc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { setBackend, resetBackend } from '../backend-policy';
import { mersenneTwisterRNG } from '../rng';

// Fixed FBD parameters (r<1 ⇒ sampled ancestors admissible).
const LAMBDA = 1.5, MU = 0.4, PSI = 0.8, RHO = 1, R = 0.5, COND = false, ROOT_RATE = 1;
const T_F = 0.3, T_G = 1.0;

function emptyHistory(t: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree: t, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function makeState(tree: Tree, nodeTimes: Map<Node, number>, root: Node, sa: number[]): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['fbd.sampledAncestors', { kind: 'IntegerArray', value: sa }],
    ]);
    return { history: emptyHistory(tree), extra };
}
function leafState(tp: number): ChainState {
    const tree = new Set<BranchKey>([
        makeBranchKey(0, 2), makeBranchKey(1, 2), makeBranchKey(2, 3), makeBranchKey(4, 3),
    ]);
    return makeState(tree, new Map<Node, number>([[0, 0], [1, T_F], [2, tp], [3, T_G], [4, 0]]), 3, []);
}
function saStartState(): ChainState {
    const tree = new Set<BranchKey>([makeBranchKey(0, 1), makeBranchKey(1, 3), makeBranchKey(4, 3)]);
    return makeState(tree, new Map<Node, number>([[0, 0], [1, T_F], [3, T_G], [4, 0]]), 3, [1]);
}

/** A uniform-in-interval resample of the fossil's parent age (t_p), mixing the LEAF mode.  A
 *  no-op (always-accept) in SA mode, where there is no free t_p.  Symmetric ⇒ logHR = 0. */
function resampleTp(state: ChainState, rng: () => number): { proposed: ChainState; logHR: number } {
    const sa = sampledAncestorSet(state);
    if (sa.has(1)) return { proposed: state, logHR: 0 };   // SA mode: nothing to resample
    const root = rootFromState(state.extra)!;
    const p = getDirectedTopology(state.history.tree, root).parent.get(1);
    if (p === undefined) return { proposed: state, logHR: 0 };
    const nt = new Map(nodeTimesFromState(state.extra)!);
    nt.set(p, T_F + rng() * (T_G - T_F));                   // t_p ~ Uniform(t_f, t_g)
    const extra = new Map(state.extra);
    extra.set('tree.nodeTimes', nodeTimesStateSlot(nt));
    return { proposed: { history: state.history, extra }, logHR: 0 };
}

describe('F3.1 FBD sampled-ancestor toggle — detailed balance (\\secref{fbdsa})', () => {
    it('the RJMCMC toggle reproduces the closed-form (SA-mode, leaf-mode t_p) posterior', () => {
        const term = fbdTermFixed(LAMBDA, MU, PSI, { samplingFraction: RHO, conditionOnSampling: COND, removalProb: R, rootAgePriorRate: ROOT_RATE });
        const logTarget = (st: ChainState) => term.logProb(st);

        // --- Independent reference: 1-D quadrature over the leaf-mode t_p continuum ---------
        // The root-age prior is the SAME constant (rootAge = t_g) in both modes ⇒ cancels; we
        // integrate the density part (fbdLogDensitySA) directly.
        const lpSA = fbdLogDensitySA([T_G], [], [T_F], 2, LAMBDA, MU, PSI, RHO, R, COND);
        const GRID = 200000, dt = (T_G - T_F) / GRID;
        let zLeaf = 0, tpMeanNum = 0;
        for (let i = 0; i <= GRID; i++) {
            const tp = T_F + i * dt;
            if (tp <= T_F || tp >= T_G) continue;
            const lp = fbdLogDensitySA([tp, T_G], [T_F], [], 2, LAMBDA, MU, PSI, RHO, R, COND);
            const w = Math.exp(lp) * dt;
            zLeaf += w; tpMeanNum += w * tp;
        }
        const zSA = Math.exp(lpSA);
        const pSARef = zSA / (zSA + zLeaf);
        const tpMeanRef = tpMeanNum / zLeaf;

        // --- The sampler: cycle [SA toggle, t_p resample] with the runner's accept rule -----
        const rng = mersenneTwisterRNG(20260710);
        const toggle = makeSampledAncestorToggle(1);
        let st = leafState(0.6);
        let cur = logTarget(st);
        const ITERS = 400_000, BURN = 20_000, THIN = 4;
        let nSA = 0, nRec = 0, tpSum = 0, tpCount = 0;
        for (let it = 0; it < ITERS; it++) {
            const { proposed, logHR } = (it % 2 === 0) ? toggle.propose(st, rng) : resampleTp(st, rng);
            const prop = logTarget(proposed);
            const logAcc = logHR + (prop - cur);
            let u = rng(); while (u <= 0) u = rng();
            if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                nRec++;
                const inSA = sampledAncestorSet(st).has(1);
                if (inSA) nSA++;
                else { const tp = nodeTimesFromState(st.extra)!.get(getDirectedTopology(st.history.tree, rootFromState(st.extra)!).parent.get(1)!)!; tpSum += tp; tpCount++; }
            }
        }
        const pSAemp = nSA / nRec;
        const tpMeanEmp = tpSum / tpCount;

        // Report + gate (mirrors _stat_fbd_db's mean/TV pattern).
        // eslint-disable-next-line no-console
        console.log(`FBD-SA DB: P(SA) ref=${pSARef.toFixed(4)} emp=${pSAemp.toFixed(4)}; t_p mean ref=${tpMeanRef.toFixed(4)} emp=${tpMeanEmp.toFixed(4)}; records=${nRec}`);
        expect(pSAemp).toBeCloseTo(pSARef, 1);          // mode occupancy within ~0.05
        expect(tpMeanEmp).toBeCloseTo(tpMeanRef, 1);    // leaf-mode t_p mean within ~0.05
    });
});

// ===========================================================================
// End-to-end DB: the SA toggle WITH the real substitution + indel likelihood.
//
// The degree-2 sampled-ancestor node's sequence is OBSERVED, so the target now
// carries a genuine substitution factor (observed-internal Felsenstein on the SA
// node) and indel factor (its sequence on BOTH incident edges) — not just the
// tree-prior density.  On the length-1-sequence fixture the alignment is a single
// forced column (no indel DOF), so the toggle is a deterministic Jacobian-1
// involution and the two-mode target is again 1-D-quadrature-integrable — an
// INDEPENDENT reference the end-to-end sampler must reproduce.  Because the SA
// node is observed and the leaf-mode substitution/indel factors vary with t_p (via
// the branch lengths), this exercises the degree-2 likelihood integration for real.
//
// SMOKE by default (E2E_SA_ITERS); the parent runs the full length.
// ===========================================================================
const dnaAlphabet = ['A', 'C', 'G', 'T'];
function e2eParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.07 + 0.01 * ((i + j) % 3));
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.05, mu: 0.055, r: 0.4 } };
}
// Observed length-1 residues at nodes {0(c), 1(f), 4(other leaf)}; nodes 2(p), 3(root) unobserved.
const E2E_RES = new Map<number, number[]>([[0, [0 /*A*/]], [1, [1 /*C*/]], [4, [2 /*G*/]]]);

/** Populate a state's history with observed length-1 sequences + identity (single-match)
 *  alignments + derived branch lengths, so the substitution + indel likelihood is active. */
function populate(state: ChainState): ChainState {
    const tree = state.history.tree;
    const nodes = GetTreeNodes(tree);
    const seqs = new Map<Node, number[]>();
    const seqLen = new Map<Node, number>();
    for (const n of nodes) seqLen.set(n, 1);
    for (const [n, s] of E2E_RES) if (nodes.has(n)) seqs.set(n, s);
    const pairwise = new PairwiseAlignmentMap();
    for (const bk of tree) { const [m, n] = parseBranch(bk); pairwise.set(m, n, new PairwiseAlignment([[0, 0]], 1, 1)); }
    const branchLength = deriveBranchLengths(state.extra, tree);
    const history: History = { tree, seqs, seqLen, branchLength, pairwise,
        nodeName: { nodeToName: new Map(), nameToNode: new Map() } };
    return { history, extra: state.extra };
}

describe('F3.1 FBD sampled-ancestor toggle — END-TO-END detailed balance with subst+indel (\\secref{fbdsa})', () => {
    // Pin the TS Felsenstein backend so both modes (SA→TS-routed, leaf→default) share the
    // SAME ColumnLogProb code and the DB comparison is not a WASM-vs-TS f64 artefact.
    beforeAll(() => setBackend('ts'));
    afterAll(() => resetBackend());

    it('the toggle samples the correct joint over (SA-status, t_p) with the real likelihood', () => {
        const params = e2eParams();
        const untempered: TKF92Params = { ...params, temperature: 1, temperatureSub: 1, temperatureIndel: 1 };
        const term = fbdTermFixed(LAMBDA, MU, PSI, { samplingFraction: RHO, conditionOnSampling: COND, removalProb: R, rootAgePriorRate: ROOT_RATE });

        // The single target the reference AND the sampler both score: tree-prior density +
        // observed-sequence substitution + indel, branch lengths derived from the live ages.
        const logTarget = (st: ChainState): number => {
            const h = isTimeTreeMode(st.extra)
                ? { ...st.history, branchLength: deriveBranchLengths(st.extra, st.history.tree) }
                : st.history;
            return term.logProb(st) + computeLogSub(h, params.sub) + computeLogIndel(h, untempered);
        };

        // --- Independent reference: 1-D quadrature over the leaf-mode t_p continuum -------
        const lpSA = logTarget(populate(saStartState()));
        const GRID = 4000, dt = (T_G - T_F) / GRID;
        let zLeaf = 0, tpMeanNum = 0;
        for (let i = 1; i < GRID; i++) {
            const tp = T_F + i * dt;
            const lp = logTarget(populate(leafState(tp)));
            const w = Math.exp(lp) * dt;
            zLeaf += w; tpMeanNum += w * tp;
        }
        const zSA = Math.exp(lpSA);
        const pSARef = zSA / (zSA + zLeaf);
        const tpMeanRef = tpMeanNum / zLeaf;

        // --- The sampler: cycle [SA toggle, t_p resample] with the runner's accept rule ----
        const rng = mersenneTwisterRNG(20260710);
        const toggle = makeSampledAncestorToggle(1);
        // A t_p resample that ALSO re-derives branch lengths (the moved p shifts them).
        const resampleTpE = (st: ChainState): { proposed: ChainState; logHR: number } => {
            if (sampledAncestorSet(st).has(1)) return { proposed: st, logHR: 0 };   // SA mode: no free t_p
            const root = rootFromState(st.extra)!;
            const p = getDirectedTopology(st.history.tree, root).parent.get(1);
            if (p === undefined) return { proposed: st, logHR: 0 };
            const nt = new Map(nodeTimesFromState(st.extra)!);
            nt.set(p, T_F + rng() * (T_G - T_F));
            const extra = new Map(st.extra); extra.set('tree.nodeTimes', nodeTimesStateSlot(nt));
            const branchLength = deriveBranchLengths(extra, st.history.tree);
            return { proposed: { history: { ...st.history, branchLength }, extra }, logHR: 0 };
        };

        let st = populate(leafState(0.6));
        let cur = logTarget(st);
        const ITERS = Number(process.env.E2E_SA_ITERS ?? 40_000), BURN = Math.floor(ITERS * 0.1), THIN = 4;
        let nSA = 0, nRec = 0, tpSum = 0, tpCount = 0;
        for (let it = 0; it < ITERS; it++) {
            const { proposed, logHR } = (it % 2 === 0) ? toggle.propose(st, rng) : resampleTpE(st);
            const prop = logTarget(proposed);
            const logAcc = logHR + (prop - cur);
            let u = rng(); while (u <= 0) u = rng();
            if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                nRec++;
                if (sampledAncestorSet(st).has(1)) nSA++;
                else { const tp = nodeTimesFromState(st.extra)!.get(getDirectedTopology(st.history.tree, rootFromState(st.extra)!).parent.get(1)!)!; tpSum += tp; tpCount++; }
            }
        }
        const pSAemp = nSA / nRec, tpMeanEmp = tpSum / tpCount;
        // eslint-disable-next-line no-console
        console.log(`FBD-SA E2E DB (subst+indel): P(SA) ref=${pSARef.toFixed(4)} emp=${pSAemp.toFixed(4)}; t_p mean ref=${tpMeanRef.toFixed(4)} emp=${tpMeanEmp.toFixed(4)}; records=${nRec} iters=${ITERS}`);
        expect(pSAemp).toBeCloseTo(pSARef, 1);          // mode occupancy within ~0.05
        expect(tpMeanEmp).toBeCloseTo(tpMeanRef, 1);    // leaf-mode t_p mean within ~0.05
    });
});
