/**
 * F3 time-tree (Mode-2) structural moves (\secref{timetreemoves}).
 *
 * These sample the node ages `{t_n}` of a timed genealogy.  They are delivered
 * as operators on a single `LogTargetTerm` (`timeTreeMovesTerm`) that owns no
 * slot and contributes no density — it is a pure move bundle.  This routes them
 * through the runner's term-operator accept path, which is exactly what a
 * Mode-2 move needs: the operator returns a proposed `History` (with the
 * re-derived `branchLength` the likelihood reads) AND a proposed `extra` (the
 * updated `tree.nodeTimes` slot the tree prior reads), and the runner forms the
 * full M-H ratio `logHR + (newLL − LL) + (newPrior − prior)`.
 *
 * This increment ships the two TIME-axis moves, whose Jacobians are independent
 * of the clock parameterisation:
 *   - Node-height slide (\secref{nodeheightslide}): symmetric, no Jacobian.
 *   - Times-only tree scaling (\secref{timescalingmoves}): single shared
 *     log-scale on the internal node ages, Jacobian `s^(N−1)` (κ↑ = N−1 internal
 *     ages, κ↓ = 0 rates; \eqref{eq:scalejacobian}).
 *
 * The RATE-axis moves — up-down (whose `s^(−(N−1))` exponent assumes the UCLN's
 * 2N−2 free per-branch rates) and clock-rate slide/swap (which need per-branch
 * rates to be meaningful) — ship with the UCLN clock in the next increment.
 */
import { Tree, Node, GetTreeNodes, degree, Children, Parent } from '../tree';
import { Real, RandomNumberGenerator } from '../mathutil';
import { ChainState, StateSlot, LogTargetTerm, Operator } from '../priors';
import {
    nodeTimesFromState, rootFromState, nodeTimesStateSlot, deriveBranchLengths,
} from '../tree-state';

/** The non-root internal nodes of a rooted tree (degree > 1, excluding root). */
function nonRootInternalNodes(tree: Tree, root: Node): Node[] {
    const out: Node[] = [];
    for (const n of GetTreeNodes(tree)) {
        if (n === root) continue;
        if (degree(n, tree) > 1) out.push(n);
    }
    return out;
}

/** Build the proposed `ChainState` for a node-time change: write the new
 *  `tree.nodeTimes` slot and re-derive `history.branchLength` from it (the
 *  likelihood reads branch lengths, never the ages directly). */
function withNewNodeTimes(state: ChainState, tree: Tree, newTimes: Map<Node, Real>): ChainState {
    const newExtra = new Map(state.extra);
    newExtra.set('tree.nodeTimes', nodeTimesStateSlot(newTimes));
    const newBL = deriveBranchLengths(newExtra, tree);
    return { history: { ...state.history, branchLength: newBL }, extra: newExtra };
}

/**
 * Node-height slide (\secref{nodeheightslide}): pick a non-root internal node
 * `m` uniformly; propose `t_m' ~ Uniform(max_child_age, parent_age)`.  The
 * window is fixed (the children's and parent's ages do not move), so the
 * proposal is symmetric forward/reverse and `logHR = 0` — acceptance is the
 * pure target ratio (rates fixed ⇒ the clock prior cancels).  Identity no-op
 * when the tree has no non-root internal node (N ≤ 2).
 */
export function nodeHeightSlideOp(): Operator {
    return {
        name: 'nodeHeightSlide',
        constraints: { preserves: [] },
        propose: (state: ChainState, rng: RandomNumberGenerator) => {
            const tree = state.history.tree;
            const root = rootFromState(state.extra);
            const nodeTimes = nodeTimesFromState(state.extra);
            if (root === undefined || nodeTimes === undefined) throw new Error('nodeHeightSlide requires Mode 2 (tree.root, tree.nodeTimes)');
            const candidates = nonRootInternalNodes(tree, root);
            if (candidates.length === 0) return { proposed: state, logHR: 0 }; // nothing to slide
            const m = candidates[Math.floor(rng() * candidates.length)];
            const ageOf = (n: Node): Real => {
                const t = nodeTimes.get(n);
                if (t === undefined) throw new Error(`nodeHeightSlide: missing age for node ${n}`);
                return t;
            };
            const parent = Parent(m, tree, root);
            if (parent === null) throw new Error(`nodeHeightSlide: non-root node ${m} has no parent`);
            const lo = Math.max(...Children(m, tree, root).map(ageOf));
            const hi = ageOf(parent);
            const tNew = lo + rng() * (hi - lo);
            const newTimes = new Map(nodeTimes);
            newTimes.set(m, tNew);
            return { proposed: withNewNodeTimes(state, tree, newTimes), logHR: 0 };
        },
    };
}

/**
 * Times-only tree scaling (\secref{timescalingmoves}): draw a shared log-scale
 * `δ ~ Uniform(−D, D)`, set `s = e^δ`, and scale every internal node age by `s`
 * (leaves — contemporaneous or tip-dated — are fixed input and are NOT scaled).
 * Rates fixed ⇒ each `B_n = rate·dur_n → s·B_n`.  The single-shared-`δ` Jacobian
 * is `s^(κ↑−κ↓) = s^(N−1)` with κ↑ = #internal ages, κ↓ = 0
 * (\eqref{eq:scalejacobian}); the proposal is symmetric in `δ`, so
 * `logHR = (N−1)·δ` (the bare Jacobian — NB *not* the BEAST `−2`, which belongs
 * to a linearly-uniform `s`).
 */
export function timesScalingOp(opts: { logScaleBound?: Real } = {}): Operator {
    const D = opts.logScaleBound ?? 0.5;
    if (!(D > 0) || !Number.isFinite(D)) throw new Error(`timesScalingOp: logScaleBound must be positive finite, got ${D}`);
    return {
        name: 'timesScaling',
        constraints: { preserves: [] },
        propose: (state: ChainState, rng: RandomNumberGenerator) => {
            const tree = state.history.tree;
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('timesScaling requires Mode 2 (tree.nodeTimes)');
            const delta = (rng() * 2 - 1) * D; // Uniform(-D, D)
            const s = Math.exp(delta);
            const newTimes = new Map(nodeTimes);
            let kUp = 0; // count of internal ages scaled = N-1
            for (const n of GetTreeNodes(tree)) {
                if (degree(n, tree) <= 1) continue; // leaf: fixed input, not scaled
                const t = nodeTimes.get(n);
                if (t === undefined) throw new Error(`timesScaling: missing age for internal node ${n}`);
                newTimes.set(n, t * s);
                kUp += 1;
            }
            // Jacobian s^kUp ⇒ logHR = kUp·δ (proposal symmetric in δ).
            return { proposed: withNewNodeTimes(state, tree, newTimes), logHR: kUp * delta };
        },
    };
}

/**
 * Time-tree structural-move bundle (\secref{timetreemoves}): a slot-less,
 * density-free `LogTargetTerm` whose operators are the Mode-2 node-time moves.
 * Add it to a Mode-2 chain's `priorTerms` alongside a tree prior (and, later, a
 * relaxed clock) to enable node-time sampling.  `providesTimeCalibration` is
 * NOT set — this term supplies moves, not a calibration source.
 */
export function timeTreeMovesTerm(opts: { logScaleBound?: Real } = {}): LogTargetTerm {
    return {
        name: 'timeTreeMoves',
        stateSchema: [],
        requiredConstraints: {},
        logProb: (): Real => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp(opts)],
        sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}
