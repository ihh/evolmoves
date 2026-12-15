/**
 * F3 Yule (pure-birth) tree prior (`\secref{yuleprior}`).
 *
 * A Mode-2 `LogTargetTerm` over the timed genealogy, the diversification sibling of
 * the coalescent (`ts/timetree/coalescent.ts`).  It scores the node ages carried in
 * the `tree.nodeTimes` slot under the crown-conditioned pure-birth density
 *
 *   log P(tree, {t_n} | λ) = (N-2) log λ − λ L        (\eqref{eq:yuledensity})
 *
 * where L = Σ_{n≠root} dur_n is the total time-length of the tree, and owns the birth
 * rate `λ` with the conditionally-conjugate hyperprior `λ ~ Exp(lambdaPriorRate)`:
 * the full conditional of `λ` given the tree is `Gamma(shape=N-1, rate=L+lambdaPriorRate)`
 * (integer shape N-1 ⇒ Erlang = sum of N-1 exponentials), sampled exactly by the
 * `λ`-Gibbs operator.
 *
 * Root age (Option 1 of `\secref{yuleprior}`): the crown-conditioned density does not
 * itself score the root age, so a default `t_root ~ Exp(rootAgePriorRate)` hyperprior
 * is added — this makes the prior proper and sets the Mode-2 time scale
 * (`providesTimeCalibration`), composing with any explicit calibration.
 *
 * Ownership: reads the SYSTEM-OWNED `tree.nodeTimes` slot; OWNS `yule.lambda`.  Node-
 * time / topology moves are built-in (`\secref{timetreemoves}`); this term supplies the
 * prior + the λ-Gibbs move only.
 */
import { Tree, Node, degree, GetTreeNodes, parseBranch } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, Operator, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState } from '../tree-state';
import { Real, RandomNumberGenerator, Util } from '../mathutil';

/** The Yule log-density (data part of `\eqref{eq:yuledensity}`, WITHOUT the λ / root
 *  hyperpriors): `(N-2) log λ − λ L`. */
export function yuleLogDensity(N: number, treeLen: Real, lambda: Real): Real {
    if (!(lambda > 0) || !Number.isFinite(lambda)) return -Infinity;
    if (!(treeLen >= 0) || !Number.isFinite(treeLen)) return -Infinity;
    return (N - 2) * Util.log(lambda) - lambda * treeLen;
}

/** Total time-length of the tree `L = Σ_branches |t_anc − t_desc| = Σ_{n≠root} dur_n`,
 *  plus the leaf count `N` and the root (oldest) age.  A negative branch duration
 *  (time-order violation) is surfaced as `L = NaN` so the density returns −∞. */
export function yuleTreeStats(tree: Tree, nodeTimes: Map<Node, Real>): { N: number; treeLen: Real; rootAge: Real } {
    let N = 0, rootAge = 0;
    for (const n of GetTreeNodes(tree)) {
        if (degree(n, tree) <= 1) N += 1;                 // leaf
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`yule: missing age for node ${n}`);
        if (t > rootAge) rootAge = t;                     // root = oldest node
    }
    let treeLen = 0;
    // CANONICAL ascending-BranchKey order (ledger reproducibility): the tree-length sum is
    // order-dependent in f64, so iterate a content-derived order, NOT the tree Set's insertion order.
    for (const branch of [...tree].sort((a, b) => a - b)) {
        const [i, j] = parseBranch(branch);
        const ti = nodeTimes.get(i)!, tj = nodeTimes.get(j)!;
        treeLen += Math.abs(ti - tj);
    }
    return { N, treeLen, rootAge };
}

/** log density of the default root-age hyperprior `t_root ~ Exp(rate)`. */
export function rootAgeLogPrior(rootAge: Real, rate: Real): Real {
    if (!(rootAge >= 0) || !Number.isFinite(rootAge)) return -Infinity;
    return Util.log(rate) - rate * rootAge;
}

/** log density of the birth-rate hyperprior `λ ~ Exp(rate)`. */
function lambdaLogPrior(lambda: Real, rate: Real): Real {
    if (!(lambda > 0) || !Number.isFinite(lambda)) return -Infinity;
    return Util.log(rate) - rate * lambda;
}

/** Draw `Gamma(shape=k, rate=b)` for INTEGER k ≥ 1 as an Erlang (sum of k Exp(b)).
 *  Exported so sibling conjugate-Gibbs terms (e.g. the growth coalescent's Ne0-Gibbs)
 *  reuse the SAME draw stream rather than copy it (avoids RNG-stream drift). */
export function drawErlang(k: number, b: Real, rng: RandomNumberGenerator): Real {
    let logprod = 0;
    for (let i = 0; i < k; i++) { let u = rng(); while (u <= 0) u = rng(); logprod += Util.log(u); }
    return -logprod / b;
}

/** Gibbs operator on `λ`: draws `λ ~ Gamma(N-1, L+lambdaPriorRate)` exactly.  For N=2
 *  the shape is 1 (Exp); the density's `λ^{N-2}=λ^0` factor is constant, so the
 *  conditional is just the prior tilted by the length — still exact.  Stateless (a
 *  conjugate draw — no adaptation) ⇒ no serializeState. */
class LambdaGibbsOperator implements Move {
    readonly name = 'yule.lambdaGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;

    constructor(private readonly lambdaPriorRate: Real, weight: Real) {
        this.weight = weight;
        this.descriptor = {
            name: this.name, cliFlag: '--weight-yule-lambda', weightKey: 'weight_yule_lambda', label: this.name,
            tier: 'plugin', owner: 'yule',
            summary: 'Conjugate Gibbs draw of the Yule birth rate λ ~ Gamma(N-1, L+rate) (Erlang).',
            samples: ['param'], preserves: [], kind: 'gibbs',
            policy: 'conjugate Gamma (Erlang) full-conditional draw',
            cost: { total: 'N', span: '1', memory: '1', class: 'cheap' },
            gpuKernel: false, batchable: false,
            db: 'gibbs-exact', adapts: false, specRef: '\\secref{yuleprior}',
            modes: ['dated-time-tree'],
            chainTypes: ['single', 'replica', 'multi-family'],
            compat: [],
            whenToEnable: 'auto-enabled with the Yule tree prior',
            fixes: 'resamples the Yule birth rate λ', defaultOn: true, defaultWeight: 1,
        };
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const nodeTimes = nodeTimesFromState(state.extra);
        if (nodeTimes === undefined) throw new Error('yule.lambdaGibbs requires Mode 2 (tree.nodeTimes)');
        const { N, treeLen } = yuleTreeStats(state.history.tree, nodeTimes);
        const lambda = drawErlang(Math.max(1, N - 1), treeLen + this.lambdaPriorRate, rng);
        const newExtra = new Map(state.extra);
        newExtra.set('yule.lambda', { kind: 'RealArray', value: [lambda] });
        return { proposed: { history: state.history, extra: newExtra }, logHR: 0 };
    }
}

/** Thin factory wrapper (keeps the call site / any external reference unchanged in shape). */
function lambdaGibbsOperator(lambdaPriorRate: Real, weight: Real): Move {
    return new LambdaGibbsOperator(lambdaPriorRate, weight);
}

/** Yule with a KNOWN (fixed) birth rate `λ` — the degenerate `yuleTerm` with no
 *  sampled rate and no λ-Gibbs (the clean fixed-λ target for the node-time move / DB
 *  tests, mirroring `constantCoalescentTermFixedNe`).  Includes the root-age prior. */
export function yuleTermFixedLambda(lambda: Real, opts: { rootAgePriorRate?: Real } = {}): LogTargetTerm {
    if (!(lambda > 0) || !Number.isFinite(lambda)) throw new Error(`yuleTermFixedLambda: lambda must be positive finite, got ${lambda}`);
    const rootRate = opts.rootAgePriorRate ?? 1;
    return {
        name: 'yuleFixedLambda',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('yuleFixedLambda requires Mode 2 (tree.nodeTimes)');
            const { N, treeLen, rootAge } = yuleTreeStats(state.history.tree, nodeTimes);
            return yuleLogDensity(N, treeLen, lambda) + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The Yule (pure-birth) tree-prior term (`\secref{yuleprior}`). */
export function yuleTerm(opts: { lambdaPriorRate?: Real; rootAgePriorRate?: Real; lambdaWeight?: Real } = {}): LogTargetTerm {
    const lambdaRate = opts.lambdaPriorRate ?? 1;
    const rootRate = opts.rootAgePriorRate ?? 1;
    if (!(lambdaRate > 0) || !Number.isFinite(lambdaRate)) throw new Error(`yuleTerm: lambdaPriorRate must be positive finite, got ${lambdaRate}`);
    if (!(rootRate > 0) || !Number.isFinite(rootRate)) throw new Error(`yuleTerm: rootAgePriorRate must be positive finite, got ${rootRate}`);
    return {
        name: 'yule',
        stateSchema: [{ slotName: 'yule.lambda', kind: 'RealArray' }],
        requiredConstraints: {},
        // The root-age Exp prior fixes the height scale ⇒ self-contained Mode-2
        // calibration source (\secref{calibration}, \secref{yuleprior} Option 1).
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const slot = state.extra.get('yule.lambda');
            if (slot === undefined) throw new Error('yule: yule.lambda slot absent');
            const lambda = (slot.value as number[])[0];
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('yule requires Mode 2 (tree.nodeTimes)');
            const { N, treeLen, rootAge } = yuleTreeStats(state.history.tree, nodeTimes);
            return yuleLogDensity(N, treeLen, lambda)
                + lambdaLogPrior(lambda, lambdaRate)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [lambdaGibbsOperator(lambdaRate, opts.lambdaWeight ?? 1)],
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            let u = rng(); while (u <= 0) u = rng();
            const lambda = -Util.log(u) / lambdaRate;   // λ ~ Exp(lambdaRate)
            return new Map<string, StateSlot>([['yule.lambda', { kind: 'RealArray', value: [lambda] }]]);
        },
    };
}
