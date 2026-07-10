/**
 * F3.5 sampled tip-date uncertainty — a leaf-age prior + a bounded leaf-age
 * move (proposed spec: `doc/proposals/tip-date-uncertainty-latex-amendment.md`,
 * an additive increment on the serial coalescent's `\secref{coalescent}` leaf
 * ages; NOT yet in main.tex).
 *
 * Today `--dates` seeds FIXED nonzero leaf ages (`ts/run-analysis.ts`; the
 * most-recent tip is age 0, older tips positive), consumed by the dated tree
 * priors (serial coalescent, MASCO, FBD/BDSKY/BDSIR/growth/PhyDyn) through the
 * `tree.nodeTimes` slot.  When a sampling date is known only to a month / year,
 * the tip age is a RANDOM VARIABLE with its own prior.  This module adds:
 *
 *   1. a per-tip leaf-age PRIOR (`LeafAgePriorFamily`: bounded-uniform or
 *      normal), scored by `tipDatePriorTerm.logProb` — the uncertain leaves'
 *      ages read from `tree.nodeTimes`; and
 *   2. a bounded leaf-age MOVE (`TipDateSlideMove`): a symmetric random walk on
 *      one uncertain tip's age, guarded so the tip stays strictly younger than
 *      its parent (else a negative pendant branch length).
 *
 * The move is a SYMMETRIC proposal (`logHR = 0`); the runner's term-operator
 * accept path adds the full target ratio
 *   `(newLL − LL) + (newPrior − prior)`,
 * where `newPrior` re-scores EVERY prior term — so the dated tree-prior density
 * (recomputed with the changed leaf age, via `coalescentIntervals` etc.) AND
 * the leaf-age prior ratio are both folded in automatically, and `newLL`
 * re-scores the likelihood through the re-derived pendant branch length
 * (`B = ρ·(t_parent − t_leaf)`).  This mirrors the node-height-slide discipline
 * in `ts/timetree/moves.ts` — leaf ages live in the SAME system-owned
 * `tree.nodeTimes` slot; the tip-date move is simply the leaf-node analogue of
 * the internal-node-height slide, with the leaf-age prior as its "window".
 *
 * OPT-IN: when no tip is declared uncertain, this term is NOT added and a dated
 * run is byte-identical (the ages stay fixed input, as before).
 */
import { Tree, Node, Parent, degree, GetTreeNodes } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, Operator, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor, type MoveCost } from '../moves/move-descriptor';
import { nodeTimesFromState, nodeTimesStateSlot, rootFromState, deriveBranchLengths } from '../tree-state';
import { Real, RandomNumberGenerator, Util } from '../mathutil';

const LOG_2PI = Math.log(2 * Math.PI);

/**
 * A leaf-age prior family, expressed in AGE units (time before present; the
 * CLI converts a date-window to this via `age = dateOrigin − date`).  Two
 * families cover the common tip-dating cases:
 *   - `uniform` — the sampling date is known to lie in an interval (a calendar
 *     month/year window); the age is uniform on the bounded support `[lo, hi]`.
 *   - `normal` — a Gaussian date uncertainty (mean = point age, sd); UNBOUNDED
 *     above/below, so the move relies on the tip < parent guard for its bound.
 */
export type LeafAgePriorFamily =
    | { kind: 'uniform'; lo: Real; hi: Real }
    | { kind: 'normal'; mean: Real; sd: Real };

/** A per-tip uncertainty declaration: which leaf `node`, under which age prior. */
export interface TipDateSpec {
    /** The uncertain leaf node (a `degree ≤ 1` node of the tree). */
    node: Node;
    /** Optional leaf name (diagnostics / serialization only). */
    name?: string;
    /** The leaf-age prior family (AGE units). */
    family: LeafAgePriorFamily;
}

/** Log-density of a leaf age under its prior family (`−∞` outside a bounded
 *  support).  `uniform`: `−log(hi−lo)` on `[lo,hi]`; `normal`: the Gaussian log-pdf. */
export function leafAgeLogDensity(family: LeafAgePriorFamily, age: Real): Real {
    if (!Number.isFinite(age)) return -Infinity;
    if (family.kind === 'uniform') {
        if (!(family.hi > family.lo)) return -Infinity;             // degenerate/inverted support
        if (age < family.lo || age > family.hi) return -Infinity;
        return -Util.log(family.hi - family.lo);
    }
    // normal
    if (!(family.sd > 0)) return -Infinity;
    const z = (age - family.mean) / family.sd;
    return -0.5 * LOG_2PI - Util.log(family.sd) - 0.5 * z * z;
}

/** The characteristic scale of a family — the base random-walk window for the
 *  bounded move (`uniform`: half-width; `normal`: 2σ).  Any symmetric window is
 *  DB-correct; this only affects mixing. */
export function leafAgeFamilyScale(family: LeafAgePriorFamily): Real {
    return family.kind === 'uniform' ? (family.hi - family.lo) / 2 : 2 * family.sd;
}

const TIP_DATE_MOVE_COST: MoveCost = { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'cheap' };

/**
 * Bounded leaf-age slide (\secref{coalescent}, tip-date uncertainty): pick an
 * uncertain leaf uniformly; propose `t' = t + Uniform(−W, W)` (a SYMMETRIC
 * random walk ⇒ `logHR = 0`).  The single hard constraint is the time order
 * `t' < t_parent` (a leaf must be strictly younger than its coalescence, else
 * the derived pendant branch length `ρ·(t_parent − t')` goes negative and the
 * likelihood throws): an out-of-order proposal self-rejects cleanly with `−∞`,
 * exactly as `timeOrderValid` guards the scale-about-origin moves.  Every other
 * constraint (staying inside a bounded prior support) is enforced by the
 * `tipDatePriorTerm.logProb` returning `−∞` — the runner then rejects on the
 * target ratio, no throw needed.  Identity no-op when no tip is uncertain.
 */
class TipDateSlideMove implements Move {
    readonly name = 'tipDateSlide';
    readonly kind = 'mh' as const;
    readonly constraints = { preserves: ['derivedBranchLengths' as const] };
    readonly effectClass: EffectClass[] = ['branchLength'];
    readonly weight: Real;
    readonly descriptor: MoveDescriptor = {
        name: 'tipDateSlide', cliFlag: '--weight-tip-date', weightKey: 'weight_tip_date',
        label: 'Tip-date slide', tier: 'plugin', owner: 'tipDatePrior',
        summary: 'Symmetric random-walk slide of one uncertain tip\'s age within its prior support (tip stays younger than its parent).',
        samples: ['branchLength'], preserves: ['topology', 'alignment'], kind: 'mh',
        policy: 'symmetric random walk on one uncertain leaf age; tip < parent guard',
        cost: TIP_DATE_MOVE_COST, gpuKernel: false, batchable: false,
        db: 'db-validated', adapts: false, specRef: '\\secref{coalescent}',
        modes: ['dated-time-tree'], chainTypes: ['single', 'replica', 'multi-family'], compat: [],
        whenToEnable: 'dated time-tree chains where a tip\'s sampling date is uncertain (--date-uncertainty)',
        fixes: 'samples an uncertain tip\'s age under its leaf-age prior', defaultOn: true, defaultWeight: 1,
    };

    constructor(private readonly specs: TipDateSpec[], private readonly windows: Map<Node, Real>, weight: Real) {
        this.weight = weight;
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        if (this.specs.length === 0) return { proposed: state, logHR: 0 }; // nothing uncertain
        const tree = state.history.tree;
        const root = rootFromState(state.extra);
        const nodeTimes = nodeTimesFromState(state.extra);
        if (root === undefined || nodeTimes === undefined) throw new Error('tipDateSlide requires Mode 2 (tree.root, tree.nodeTimes)');
        const spec = this.specs[Math.floor(rng() * this.specs.length)];
        const n = spec.node;
        const parent = Parent(n, tree, root);
        if (parent === null) throw new Error(`tipDateSlide: uncertain leaf ${n} has no parent (is it the root?)`);
        const tOld = nodeTimes.get(n);
        const tParent = nodeTimes.get(parent);
        if (tOld === undefined || tParent === undefined) throw new Error(`tipDateSlide: missing node age for leaf ${n} or its parent`);
        const W = this.windows.get(n) ?? leafAgeFamilyScale(spec.family);
        const tNew = tOld + (rng() * 2 - 1) * W;   // Uniform(−W, W): symmetric ⇒ logHR = 0
        // Time-order guard: the leaf must stay strictly younger than its parent (else a negative
        // pendant branch length would throw in the likelihood).  Clean −∞ self-reject.
        if (!Number.isFinite(tNew) || !(tNew < tParent)) return { proposed: state, logHR: -Infinity };
        const newTimes = new Map(nodeTimes);
        newTimes.set(n, tNew);
        // Write the new nodeTimes slot + re-derive branch lengths (the likelihood reads
        // history.branchLength; the tree prior + leaf-age prior read the ages).
        const newExtra = new Map(state.extra);
        newExtra.set('tree.nodeTimes', nodeTimesStateSlot(newTimes));
        const newBL = deriveBranchLengths(newExtra, tree);
        return { proposed: { history: { ...state.history, branchLength: newBL }, extra: newExtra }, logHR: 0 };
    }
}

/** Factory for the bounded leaf-age slide operator (exported for tests). */
export function tipDateSlideOp(specs: TipDateSpec[], opts: { windowScale?: Real; weight?: Real } = {}): Operator {
    const windowScale = opts.windowScale ?? 1;
    if (!(windowScale > 0) || !Number.isFinite(windowScale)) throw new Error(`tipDateSlideOp: windowScale must be positive finite, got ${windowScale}`);
    const windows = new Map<Node, Real>();
    for (const s of specs) windows.set(s.node, leafAgeFamilyScale(s.family) * windowScale);
    return new TipDateSlideMove(specs, windows, opts.weight ?? 1);
}

/**
 * Leaf-age prior term (\secref{coalescent}, tip-date uncertainty): scores each
 * uncertain tip's age under its `LeafAgePriorFamily` and supplies the bounded
 * leaf-age move.  Owns NO slot (leaf ages live in the system-owned
 * `tree.nodeTimes`); a sibling of `constantCoalescentTermFixedNe` in that it
 * only READS the node-times slot.  `providesTimeCalibration` holds: a proper
 * informative leaf-age prior anchors the absolute time scale (\secref{calibration}).
 */
export function tipDatePriorTerm(opts: { specs: TipDateSpec[]; windowScale?: Real; weight?: Real }): LogTargetTerm {
    const specs = opts.specs;
    return {
        name: 'tipDatePrior',
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            if (specs.length === 0) return 0;
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('tipDatePrior requires Mode 2 (tree.nodeTimes)');
            let lp = 0;
            for (const s of specs) {
                const age = nodeTimes.get(s.node);
                if (age === undefined) throw new Error(`tipDatePrior: missing age for uncertain leaf ${s.node}`);
                const d = leafAgeLogDensity(s.family, age);
                if (d === -Infinity) return -Infinity;
                lp += d;
            }
            return lp;
        },
        operators: [tipDateSlideOp(specs, { windowScale: opts.windowScale, weight: opts.weight })],
        sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/**
 * Validate that a leaf declared uncertain is a real leaf of the tree.  Throws a
 * clear message (used at CLI setup); returns nothing.
 */
export function validateTipDateSpecs(specs: TipDateSpec[], tree: Tree): void {
    const leaves = new Set<Node>();
    for (const n of GetTreeNodes(tree)) if (degree(n, tree) <= 1) leaves.add(n);
    for (const s of specs) {
        if (!leaves.has(s.node)) throw new Error(`tip-date uncertainty: node ${s.node} (${s.name ?? '?'}) is not a leaf of the tree`);
    }
}
