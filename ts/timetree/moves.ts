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
import { Tree, BranchKey, Node, GetTreeNodes, degree, Children, Parent } from '../tree';
import { Real, RandomNumberGenerator , Util } from '../mathutil';
import { ChainState, StateSlot, LogTargetTerm, Operator, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import type { MoveDescriptor, MoveCost } from '../moves/move-descriptor';
import {
    nodeTimesFromState, rootFromState, nodeTimesStateSlot, deriveBranchLengths,
    clockRatesFromState, clockRatesStateSlot,
} from '../tree-state';

/** A cheap O(1)-proposal node-time / scale move (an O(N·L·A) likelihood + tree-prior re-score follows on accept). */
const TIME_MOVE_COST: MoveCost = { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'cheap' };

/** Inline {@link MoveDescriptor} builder for the Mode-2 structural time-tree moves (stateless ⇒ `adapts:false`,
 *  no serializeState).  Kept local (not the `move-registry.ts` core factory — these enable as a bundle under
 *  `--time-tree`, not via an individual weight flag).  Pure metadata; behaviour is unchanged from the closures. */
function timeMoveDescriptor(o: {
    name: string; label: string; summary: string; specRef: string; policy: string;
    samples: EffectClass[]; preserves: EffectClass[]; whenToEnable: string; fixes: string;
}): MoveDescriptor {
    return {
        name: o.name, cliFlag: '--time-tree', weightKey: 'timeTree', label: o.label, tier: 'core',
        summary: o.summary, samples: o.samples, preserves: o.preserves, kind: 'mh', policy: o.policy,
        cost: TIME_MOVE_COST, gpuKernel: false, batchable: false,
        db: 'db-validated', adapts: false, specRef: o.specRef,
        modes: ['dated-time-tree'], chainTypes: ['single', 'replica', 'multi-family'], compat: [],
        whenToEnable: o.whenToEnable, fixes: o.fixes, defaultOn: true, defaultWeight: 1,
    };
}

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

/** The time-order constraint `\eqref{eq:timeorder}`: every non-root node is strictly younger
 *  than its parent.  Under TIP-DATING the scale-about-origin moves (`timesScaling`, `upDown`)
 *  can push an internal age below a fixed dated leaf; this lets those moves reject the
 *  out-of-support proposal cleanly (a `−∞` self-reject) instead of emitting a negative branch
 *  length that would throw inside the likelihood.  Always true for contemporaneous data (leaves
 *  at 0 ≤ every internal age). */
function timeOrderValid(times: Map<Node, Real>, tree: Tree, root: Node): boolean {
    for (const n of GetTreeNodes(tree)) {
        const p = Parent(n, tree, root);
        if (p === null) continue;                        // root
        if (!((times.get(p) as Real) > (times.get(n) as Real))) return false;
    }
    return true;
}

/**
 * Node-height slide (\secref{nodeheightslide}): pick a non-root internal node
 * `m` uniformly; propose `t_m' ~ Uniform(max_child_age, parent_age)`.  The
 * window is fixed (the children's and parent's ages do not move), so the
 * proposal is symmetric forward/reverse and `logHR = 0` — acceptance is the
 * pure target ratio (rates fixed ⇒ the clock prior cancels).  Identity no-op
 * when the tree has no non-root internal node (N ≤ 2).
 */
class NodeHeightSlideMove implements Move {
    readonly name = 'nodeHeightSlide';
    readonly constraints = { preserves: ['derivedBranchLengths' as const] };
    readonly effectClass: EffectClass[] = ['branchLength'];
    readonly descriptor: MoveDescriptor = timeMoveDescriptor({
        name: 'nodeHeightSlide', label: 'Node-height slide',
        summary: 'Slide one non-root internal node age uniformly within its (child, parent) window (symmetric, no Jacobian).',
        specRef: '\\secref{nodeheightslide}', policy: 'uniform resample of one internal node age within its fixed (child, parent) window',
        samples: ['branchLength'], preserves: ['topology', 'alignment'],
        whenToEnable: 'dated time-tree chains — the local node-age mixer', fixes: 'internal node-age mixing',
    });
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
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
    }
}

export function nodeHeightSlideOp(): Operator {
    return new NodeHeightSlideMove();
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
class TimesScalingMove implements Move {
    readonly name = 'timesScaling';
    readonly constraints = { preserves: ['derivedBranchLengths' as const] };
    readonly effectClass: EffectClass[] = ['branchLength'];
    readonly descriptor: MoveDescriptor = timeMoveDescriptor({
        name: 'timesScaling', label: 'Times-only tree scaling',
        summary: 'Scale every internal node age by a shared log-uniform factor (leaves fixed); Jacobian s^(N−1).',
        specRef: '\\secref{timescalingmoves}', policy: 'single shared log-scale on all internal node ages',
        samples: ['branchLength'], preserves: ['topology', 'alignment'],
        whenToEnable: 'dated time-tree chains — mixes the overall time scale', fixes: 'global tree-height (time-scale) mixing',
    });
    constructor(private readonly D: Real) {}
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const D = this.D;
        const tree = state.history.tree;
        const nodeTimes = nodeTimesFromState(state.extra);
        const root = rootFromState(state.extra);
        if (nodeTimes === undefined || root === undefined) throw new Error('timesScaling requires Mode 2 (tree.nodeTimes, tree.root)');
        const delta = (rng() * 2 - 1) * D; // Uniform(-D, D)
        const s = Util.exp(delta);
        const newTimes = new Map(nodeTimes);
        let kUp = 0; // count of internal ages scaled = N-1
        for (const n of GetTreeNodes(tree)) {
            if (degree(n, tree) <= 1) continue; // leaf: fixed input, not scaled
            const t = nodeTimes.get(n);
            if (t === undefined) throw new Error(`timesScaling: missing age for internal node ${n}`);
            newTimes.set(n, t * s);
            kUp += 1;
        }
        // Tip-dating: scaling internal ages about origin 0 can push one below a fixed dated
        // leaf ⇒ out of support.  Reject cleanly (−∞) rather than emit a negative branch.
        if (!timeOrderValid(newTimes, tree, root)) return { proposed: state, logHR: -Infinity };
        // Jacobian s^kUp ⇒ logHR = kUp·δ (proposal symmetric in δ).
        return { proposed: withNewNodeTimes(state, tree, newTimes), logHR: kUp * delta };
    }
}

export function timesScalingOp(opts: { logScaleBound?: Real } = {}): Operator {
    const D = opts.logScaleBound ?? 0.5;
    if (!(D > 0) || !Number.isFinite(D)) throw new Error(`timesScalingOp: logScaleBound must be positive finite, got ${D}`);
    return new TimesScalingMove(D);
}

/**
 * Root-height slide (\secref{nodeheightslide}, the root case): the root has no
 * parent, so its age is unbounded above and the bounded-window node-height slide
 * cannot move it; it is moved only indirectly (coupled to all other ages) by
 * times-scaling.  This is a {\em direct} root-age mixer.  Let `h = t_root −
 * max_child_age > 0` be the root's height above its oldest child; propose
 * `h' = h·e^δ`, `δ ~ U(−D,D)`, `t_root' = max_child_age + h'`.  A multiplicative
 * (scale) proposal on the single positive coordinate `h` — equivalently on the
 * state coordinate `t_root` (its children, hence `max_child_age`, are fixed) —
 * with Jacobian `e^δ` (the κ↑=1, κ↓=0 case of \eqref{eq:scalejacobian}) ⇒
 * `logHR = δ`.  Both root-branch lengths `B = ρ·(t_root − t_child)` lengthen
 * together, so the likelihood AND coalescent prior are re-scored by the term-op
 * accept path; rates are fixed ⇒ the clock prior is unchanged.  No new alignment
 * is sampled (the move is a fixed-alignment re-score, like the clock-rate slide).
 * Identity no-op if the root has no children or already sits on its oldest child.
 */
class RootHeightSlideMove implements Move {
    readonly name = 'rootHeightSlide';
    readonly constraints = { preserves: ['derivedBranchLengths' as const] };
    readonly effectClass: EffectClass[] = ['branchLength'];
    readonly descriptor: MoveDescriptor = timeMoveDescriptor({
        name: 'rootHeightSlide', label: 'Root-height slide',
        summary: 'Multiplicatively slide the root height above its oldest child (Jacobian e^δ) — the direct root-age mixer.',
        specRef: '\\secref{nodeheightslide}', policy: 'multiplicative (scale) proposal on the root height above its oldest child',
        samples: ['branchLength'], preserves: ['topology', 'alignment'],
        whenToEnable: 'dated time-tree chains — the direct root-age mixer', fixes: 'root-age mixing',
    });
    constructor(private readonly D: Real) {}
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const D = this.D;
        const tree = state.history.tree;
        const root = rootFromState(state.extra);
        const nodeTimes = nodeTimesFromState(state.extra);
        if (root === undefined || nodeTimes === undefined) throw new Error('rootHeightSlide requires Mode 2 (tree.root, tree.nodeTimes)');
        const kids = Children(root, tree, root);
        if (kids.length === 0) return { proposed: state, logHR: 0 };
        const maxChildAge = Math.max(...kids.map((c) => {
            const t = nodeTimes.get(c);
            if (t === undefined) throw new Error(`rootHeightSlide: missing age for root child ${c}`);
            return t;
        }));
        const tRoot = nodeTimes.get(root);
        if (tRoot === undefined) throw new Error(`rootHeightSlide: missing root age for ${root}`);
        const h = tRoot - maxChildAge;
        if (!(h > 0)) return { proposed: state, logHR: 0 }; // degenerate (root at its oldest child)
        const delta = (rng() * 2 - 1) * D; // Uniform(-D, D)
        const newTimes = new Map(nodeTimes);
        newTimes.set(root, maxChildAge + h * Util.exp(delta));
        // Jacobian e^δ on the single scaled coordinate ⇒ logHR = δ.
        return { proposed: withNewNodeTimes(state, tree, newTimes), logHR: delta };
    }
}

export function rootHeightSlideOp(opts: { logScaleBound?: Real } = {}): Operator {
    const D = opts.logScaleBound ?? 0.5;
    if (!(D > 0) || !Number.isFinite(D)) throw new Error(`rootHeightSlideOp: logScaleBound must be positive finite, got ${D}`);
    return new RootHeightSlideMove(D);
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
        operators: [nodeHeightSlideOp(), timesScalingOp(opts), rootHeightSlideOp(opts)],
        sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

// ============================================================================
// Rate-axis moves (\secref{clockratemoves}, \secref{timescalingmoves}).
//
// These touch the per-branch `tree.clockRates` and so are meaningful ONLY under
// a per-branch clock (UCLN, \secref{ucln}): under a strict clock the rates must
// stay equal, which clock-rate slide breaks and swap no-ops, and the up-down
// Jacobian exponent s^(−(N−1)) assumes the UCLN's 2N−2 free rate coordinates.
// They are bundled separately from the time-axis moves for that reason.
// ============================================================================

/** Build the proposed `ChainState` for a clock-rate change: write the new
 *  `tree.clockRates` slot and re-derive `history.branchLength`. */
function withNewClockRates(state: ChainState, tree: Tree, newRates: Map<BranchKey, Real>): ChainState {
    const newExtra = new Map(state.extra);
    newExtra.set('tree.clockRates', clockRatesStateSlot(newRates));
    const newBL = deriveBranchLengths(newExtra, tree);
    return { history: { ...state.history, branchLength: newBL }, extra: newExtra };
}

/**
 * Up-down operator (\secref{timescalingmoves}): the essential Mode-2 mixer.
 * Draw a shared log-scale `δ ~ Uniform(−D, D)`, set `s = e^δ`, scale internal
 * ages UP by `s` (leaves fixed) and every stored per-branch rate DOWN by `1/s`.
 * Then `B_n = rate·dur_n` is invariant — the likelihood ratio is exactly 1 — and
 * only the tree-/clock-prior ratios and the Jacobian remain.  The single-shared-`δ`
 * exponent is `κ↑−κ↓` (\eqref{eq:scalejacobian}) with κ↑ = #internal ages and κ↓ =
 * the number of INDEPENDENT rate coordinates scaled by `1/s`:
 *   - UCLN (`strict:false`, default): each of the 2N−2 per-branch rates is a free
 *     coordinate, so κ↓ = 2N−2 and the exponent is `s^(−(N−1))` (\eqref{eq:updownacc}).
 *   - STRICT clock (`strict:true`): all branches share ONE rate scalar ρ, so the
 *     2N−2 stored copies (kept equal by dividing them all by the same `s`) are a
 *     SINGLE degree of freedom ⇒ κ↓ = 1 and the exponent is `s^(N−2)` — the κ↓=1
 *     instance of the SAME \eqref{eq:scalejacobian}.  Using the UCLN κ↓=2N−2 here
 *     biases the shared-rate marginal (empirically ~0.75 nat on a 3-leaf fixture).
 * `logHR = (κ↑−κ↓)·δ` (the bare exponent — NOT BEAST's `−2`, which belongs to a
 * linearly-uniform `s`).
 */
class UpDownMove implements Move {
    readonly name = 'upDown';
    readonly constraints = { preserves: ['derivedBranchLengths' as const] };
    readonly effectClass: EffectClass[] = ['branchLength'];
    readonly descriptor: MoveDescriptor = timeMoveDescriptor({
        name: 'upDown', label: 'Up-down (time ↕ rate)',
        summary: 'Scale internal ages up and per-branch rates down by the same factor (likelihood-invariant ridge move).',
        specRef: '\\secref{timescalingmoves}', policy: 'shared log-scale: internal ages ×s, per-branch rates ×1/s',
        samples: ['branchLength'], preserves: ['topology', 'alignment'],
        whenToEnable: 'dated time-tree chains — the essential rate↕height mixer', fixes: 'time/rate ridge (identifiability) mixing',
    });
    constructor(private readonly D: Real, private readonly strict: boolean) {}
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const D = this.D;
        const strict = this.strict;
        const tree = state.history.tree;
        const nodeTimes = nodeTimesFromState(state.extra);
        const rates = clockRatesFromState(state.extra);
        const root = rootFromState(state.extra);
        if (nodeTimes === undefined || rates === undefined || root === undefined) throw new Error('upDown requires Mode 2 (tree.nodeTimes, tree.clockRates, tree.root)');
        const delta = (rng() * 2 - 1) * D;
        const s = Util.exp(delta);
        const newTimes = new Map(nodeTimes);
        let kUp = 0;
        for (const n of GetTreeNodes(tree)) {
            if (degree(n, tree) <= 1) continue; // leaf: fixed
            const t = nodeTimes.get(n);
            if (t === undefined) throw new Error(`upDown: missing age for internal node ${n}`);
            newTimes.set(n, t * s);
            kUp += 1;
        }
        // Tip-dating: same out-of-support guard as timesScaling (clean −∞ self-reject).
        if (!timeOrderValid(newTimes, tree, root)) return { proposed: state, logHR: -Infinity };
        const newRates = new Map<BranchKey, Real>();
        let nRates = 0;
        for (const [bk, r] of rates) { newRates.set(bk, r / s); nRates += 1; }
        // κ↓ = the number of INDEPENDENT rate coordinates: 2N−2 free per-branch
        // rates under UCLN, but exactly 1 (the shared scalar ρ) under a strict
        // clock even though 2N−2 equal copies are stored (see the doc-comment).
        const kDown = strict ? 1 : nRates;
        const newExtra = new Map(state.extra);
        newExtra.set('tree.nodeTimes', nodeTimesStateSlot(newTimes));
        newExtra.set('tree.clockRates', clockRatesStateSlot(newRates));
        const newBL = deriveBranchLengths(newExtra, tree);
        // Jacobian s^(kUp − kDown) ⇒ logHR = (kUp − kDown)·δ.
        return { proposed: { history: { ...state.history, branchLength: newBL }, extra: newExtra }, logHR: (kUp - kDown) * delta };
    }
}

export function upDownOp(opts: { logScaleBound?: Real; strict?: boolean } = {}): Operator {
    const D = opts.logScaleBound ?? 0.5;
    if (!(D > 0) || !Number.isFinite(D)) throw new Error(`upDownOp: logScaleBound must be positive finite, got ${D}`);
    const strict = !!opts.strict;
    return new UpDownMove(D, strict);
}

/**
 * Clock-rate slide (\secref{clockratemoves}): pick a branch `n` uniformly;
 * propose `rho_n' = rho_n·e^δ`, `δ ~ Uniform(−D, D)`.  A multiplicative (scale)
 * proposal on one positive parameter, Jacobian `e^δ` (the κ↑=1, κ↓=0 case of
 * \eqref{eq:scalejacobian}) ⇒ `logHR = δ`; only `B_n` changes.
 */
class ClockRateSlideMove implements Move {
    readonly name = 'clockRateSlide';
    readonly constraints = { preserves: ['derivedBranchLengths' as const] };
    readonly effectClass: EffectClass[] = ['branchLength'];
    readonly descriptor: MoveDescriptor = timeMoveDescriptor({
        name: 'clockRateSlide', label: 'Clock-rate slide',
        summary: 'Multiplicatively slide one branch\'s clock rate (Jacobian e^δ) — the per-branch (UCLN) rate mixer.',
        specRef: '\\secref{clockratemoves}', policy: 'multiplicative (scale) proposal on one per-branch clock rate',
        samples: ['branchLength'], preserves: ['topology', 'alignment'],
        whenToEnable: 'dated time-tree chains with a per-branch (UCLN) clock', fixes: 'per-branch clock-rate mixing',
    });
    constructor(private readonly D: Real) {}
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const D = this.D;
        const rates = clockRatesFromState(state.extra);
        if (rates === undefined) throw new Error('clockRateSlide requires Mode 2 (tree.clockRates)');
        // CANONICAL ascending-BranchKey order (ledger reproducibility): the rng draw indexes this
        // list, so a build-history-dependent Map order would map the SAME rng draw to a DIFFERENT
        // branch (divergent trajectory / resume-unsafe).  Sort by content-derived key first.
        const keys = [...rates.keys()].sort((a, b) => a - b);
        const bk = keys[Math.floor(rng() * keys.length)];
        const delta = (rng() * 2 - 1) * D;
        const newRates = new Map(rates);
        newRates.set(bk, rates.get(bk)! * Util.exp(delta));
        return { proposed: withNewClockRates(state, state.history.tree, newRates), logHR: delta };
    }
}

export function clockRateSlideOp(opts: { logScaleBound?: Real } = {}): Operator {
    const D = opts.logScaleBound ?? 0.5;
    if (!(D > 0) || !Number.isFinite(D)) throw new Error(`clockRateSlideOp: logScaleBound must be positive finite, got ${D}`);
    return new ClockRateSlideMove(D);
}

/**
 * Clock-rate swap (\secref{clockratemoves}): pick two distinct branches and swap
 * their rates.  Symmetric, no Jacobian (`logHR = 0`); under the exchangeable
 * i.i.d. UCLN prior the rate multiset is unchanged so the clock-prior factor is
 * invariant — a likelihood-only move that relocates a rate across the tree.
 * Identity no-op when fewer than two branches carry rates.
 */
class ClockRateSwapMove implements Move {
    readonly name = 'clockRateSwap';
    readonly constraints = { preserves: ['derivedBranchLengths' as const] };
    readonly effectClass: EffectClass[] = ['branchLength'];
    readonly descriptor: MoveDescriptor = timeMoveDescriptor({
        name: 'clockRateSwap', label: 'Clock-rate swap',
        summary: 'Swap the clock rates of two distinct branches (symmetric, no Jacobian) — relocates a rate across the tree.',
        specRef: '\\secref{clockratemoves}', policy: 'swap the rates of two uniformly-chosen distinct branches',
        samples: ['branchLength'], preserves: ['topology', 'alignment'],
        whenToEnable: 'dated time-tree chains with a per-branch (UCLN) clock', fixes: 'clock-rate relocation (exchangeable-prior) mixing',
    });
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const rates = clockRatesFromState(state.extra);
        if (rates === undefined) throw new Error('clockRateSwap requires Mode 2 (tree.clockRates)');
        // CANONICAL ascending-BranchKey order (ledger reproducibility): the two rng draws index this
        // list; a non-canonical order would map the same draws to different branches.
        const keys = [...rates.keys()].sort((a, b) => a - b);
        if (keys.length < 2) return { proposed: state, logHR: 0 };
        const i = Math.floor(rng() * keys.length);
        let j = Math.floor(rng() * (keys.length - 1));
        if (j >= i) j += 1; // j ≠ i, uniform over the other keys
        const newRates = new Map(rates);
        newRates.set(keys[i], rates.get(keys[j])!);
        newRates.set(keys[j], rates.get(keys[i])!);
        return { proposed: withNewClockRates(state, state.history.tree, newRates), logHR: 0 };
    }
}

export function clockRateSwapOp(): Operator {
    return new ClockRateSwapMove();
}

/**
 * Per-branch rate-move bundle (\secref{clockratemoves}, \secref{timescalingmoves}):
 * a slot-less, density-free `LogTargetTerm` whose operators are the up-down
 * mixer + the clock-rate slide and swap.  Add it to a Mode-2 chain that uses a
 * per-branch clock (UCLN) — NOT a strict clock (its rates must stay equal).
 */
export function timeTreeRateMovesTerm(opts: { logScaleBound?: Real; strict?: boolean } = {}): LogTargetTerm {
    // Under a STRICT clock all branches share ONE rate, so the per-branch moves (clockRateSlide / swap)
    // would violate the all-rates-equal invariant.  Only the global upDown move (which scales every rate
    // together against the tree height) is strict-safe — it samples the single shared rate.
    return {
        name: 'timeTreeRateMoves',
        stateSchema: [],
        requiredConstraints: {},
        logProb: (): Real => 0,
        operators: opts.strict ? [upDownOp(opts)] : [upDownOp(opts), clockRateSlideOp(opts), clockRateSwapOp()],
        sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}
