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
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, nodeTimesFromState, rootFromState } from '../tree-state';
import { fbdTermFixed, fbdLogDensitySA, sampledAncestorSet, makeSampledAncestorToggle } from '../timetree/fbd';
import { getDirectedTopology } from '../tree';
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
