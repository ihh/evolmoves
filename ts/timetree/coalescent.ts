/**
 * F3 constant-size (Kingman) coalescent tree prior (\secref{coalescent}).
 *
 * A Mode-2 `LogTargetTerm` over the timed genealogy: it scores the node ages
 * carried in the `tree.nodeTimes` slot under
 *
 *   log P(tree, {t_n} | Ne) = -(N-1) log Ne - (1/Ne) sum_i C(k_i,2) w_i      (\eqref{eq:coalescentdensity})
 *
 * (contemporaneous leaves at age 0; tip-dating is a later increment), and owns
 * the effective size `Ne` with the conditionally-conjugate hyperprior
 * `1/Ne ~ Exp(neHyperRate)` -- the full conditional of `x = 1/Ne` given the
 * coalescent intervals is `Gamma(shape=N, rate=S+neHyperRate)` with
 * `S = sum_i C(k_i,2) w_i`, sampled exactly by the `Ne`-Gibbs operator (shape
 * `N` is integer, so the Gamma is an Erlang = sum of N exponentials).
 *
 * Ownership: reads the SYSTEM-OWNED `tree.nodeTimes` slot; OWNS `coalescent.Ne`.
 * Node-time / topology moves are built-in (\secref{timetreemoves}); this term
 * supplies the prior + the Ne-Gibbs move only.
 */
import { Tree, Node, degree, GetTreeNodes } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, Operator, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState } from '../tree-state';
import { Real, RandomNumberGenerator , Util } from '../mathutil';

/**
 * The constant-Ne coalescent log-density from the pre-computed interval sum
 * `S = Σ_i C(k_i,2) w_i` (the data part of `\eqref{eq:coalescentdensity}`, WITHOUT the Ne
 * hyperprior): `−(N−1) log Ne − S/Ne`.  `S` comes from the heterochronous-aware
 * {@link coalescentIntervals}; the `−(N−1)` prefactor is the number of coalescences, which is
 * `N−1` whether or not the tips are dated (`\secref{coalescent}`, serial coalescent).
 */
export function coalescentLogDensityFromS(S: Real, N: number, Ne: Real): Real {
    if (!(Ne > 0) || !Number.isFinite(Ne)) return -Infinity;
    if (!(S >= 0) || !Number.isFinite(S)) return -Infinity;
    return -(N - 1) * Util.log(Ne) - S / Ne;
}

/**
 * The Kingman coalescent log-density for CONTEMPORANEOUS leaves (all at age 0), computed from
 * the internal (coalescence) ages directly (`k` starts at `N` and drops by one at each
 * coalescence).  This is the Kingman special case of the serial coalescent (`\secref{coalescent}`)
 * and is used as the reduction reference; for a general (possibly tip-dated) timed tree use
 * {@link coalescentIntervals} + {@link coalescentLogDensityFromS}.
 *
 * @param internalAgesAsc  the N-1 internal node ages, ASCENDING.
 * @param N                number of leaves (contemporaneous, at age 0).
 * @param Ne               effective population size (>0).
 */
export function coalescentLogDensity(internalAgesAsc: number[], N: number, Ne: Real): Real {
    if (!(Ne > 0) || !Number.isFinite(Ne)) return -Infinity;
    let S = 0, prev = 0, k = N;
    for (const age of internalAgesAsc) {
        const w = age - prev;
        if (w < 0) return -Infinity;               // time-order violation
        S += (k * (k - 1) / 2) * w;                 // C(k,2) * w
        prev = age; k -= 1;
    }
    return coalescentLogDensityFromS(S, N, Ne);
}

/**
 * Heled-Drummond calibrated-tree-prior marginal (`\secref{nodecalibration}`, Heled & Drummond
 * 2012): the EXACT marginal log-density of the ROOT age (TMRCA) of an `N`-tip CONTEMPORANEOUS
 * constant-size Kingman coalescent.  Under the coalescent `TMRCA = Σ_{k=2}^N X_k` with
 * `X_k ~ Exp(λ_k)`, `λ_k = C(k,2)/Ne = k(k−1)/(2·Ne)`, independent — a hypoexponential with the
 * (all-distinct, strictly increasing) rates `{λ_k}`.  Density via the distinct-rate
 * partial-fraction mixture `f(t) = Σ_k C_k λ_k e^{−λ_k t}`, `C_k = ∏_{j≠k} λ_j/(λ_j−λ_k)`,
 * evaluated with the smallest rate factored out of the exponentials for numerical range.
 *
 * This is the "double-counted marginal" that the Heled-Drummond correction removes: multiplying
 * the coalescent tree prior by a user calibration density on the root age would make the root's
 * induced marginal the PRODUCT of this density and the user's; conditioning the tree prior on the
 * root age (dividing by this marginal) leaves the user's density as the only prior on that node.
 *
 * At `cladeSize=2` it reduces to `Exp(1/Ne)`.  EXACT for modest sizes; the partial-fraction form
 * suffers catastrophic cancellation for very large sizes (a documented limit).
 *
 * The SAME hypoexponential is the marginal age of the MRCA of ANY size-`cladeSize` monophyletic
 * SUB-CLADE, by Kingman's sampling-consistency (the sub-genealogy of a subsample is itself a
 * `cladeSize`-coalescent, so its root — the calibrated node — has this density);
 * {@link coalescentInternalAgeMarginalLogDensity} is that shared core, with the whole-tree root the
 * `cladeSize=N` case (see the internal-node docstring for the one approximation it makes).
 */
export function coalescentRootAgeMarginalLogDensity(N: number, Ne: Real, age: Real): Real {
    if (!Number.isInteger(N) || N < 2) throw new Error(`coalescentRootAgeMarginalLogDensity: need N≥2 leaves, got ${N}`);
    return coalescentInternalAgeMarginalLogDensity(N, Ne, age);
}

/**
 * Heled-Drummond calibrated-tree-prior marginal for a NON-ROOT internal clade
 * (`\secref{calibratedtreeprior}`, internal-node paragraph): the marginal log-density of the age of
 * the MRCA of a monophyletic clade of `cladeSize` (≥2) leaves, under the constant-size Kingman
 * coalescent.  By Kingman's sampling-consistency (the genealogy of any subsample is itself a Kingman
 * coalescent on that subsample), the MRCA age of the clade is the hypoexponential
 * `Σ_{k=2}^{cladeSize} X_k`, `X_k ~ Exp(C(k,2)/Ne)` — the SAME closed form as the root marginal with
 * `N → cladeSize` (so `cladeSize = N` is bit-identical to {@link coalescentRootAgeMarginalLogDensity},
 * and the two share this implementation).  Density via the distinct-rate partial-fraction mixture,
 * evaluated with the smallest rate factored out for numerical range; at `cladeSize=2` it is
 * `Exp(1/Ne)`.
 *
 * SCOPE / approximation.  This is the marginal of the clade-MRCA age WITHOUT conditioning on the
 * clade being monophyletic (which the calibration term also imposes).  The two coincide at the root
 * (`cladeSize = N`, where monophyly is automatic — the correction is EXACT there); for a proper
 * internal clade the monophyly-conditioned marginal differs.  The EXACT monophyly-conditioned
 * marginal is now available as {@link coalescentMonophyleticCladeAgeMarginalLogDensity} (which the
 * CLI `--calibrate-correction` uses for internal clades); this sampling-consistency form is retained
 * as the cheaper `cladeSize`-only approximation (needs no `n`) and as the shared root-marginal core.
 */
export function coalescentInternalAgeMarginalLogDensity(cladeSize: number, Ne: Real, age: Real): Real {
    if (!Number.isInteger(cladeSize) || cladeSize < 2) {
        throw new Error(`coalescentInternalAgeMarginalLogDensity: need cladeSize≥2, got ${cladeSize}`);
    }
    if (!(Ne > 0) || !Number.isFinite(Ne)) return -Infinity;
    if (!Number.isFinite(age) || age < 0) return -Infinity;
    const lam: Real[] = [];
    for (let k = 2; k <= cladeSize; k++) lam.push((k * (k - 1)) / (2 * Ne));   // ascending; λ_2 = 1/Ne smallest
    const lamMin = lam[0];
    // f(t) = e^{−λ_min t} · Σ_k C_k λ_k e^{−(λ_k−λ_min) t}  (factor the smallest rate for range).
    let sum = 0;
    for (let k = 0; k < lam.length; k++) {
        let Ck = 1;
        for (let j = 0; j < lam.length; j++) if (j !== k) Ck *= lam[j] / (lam[j] - lam[k]);
        sum += Ck * lam[k] * Util.exp(-(lam[k] - lamMin) * age);
    }
    if (!(sum > 0)) return -Infinity;   // numerical underflow far in the tail / out of support
    return -lamMin * age + Util.log(sum);
}

/**
 * A `treePriorMarginalLogDensity` provider (for {@link nodeAgeCalibrationTerm}'s Heled-Drummond
 * opt-in) for a ROOT-age calibration under the constant-size coalescent: returns
 * `log P_tree,marg(t_root)` = {@link coalescentRootAgeMarginalLogDensity} at the calibrated age,
 * reading `Ne` from a fixed value (the `constantCoalescentTermFixedNe` case) or the sampled
 * `coalescent.Ne` slot (the `constantCoalescentTerm` case).
 */
export function coalescentRootAgeMarginalProvider(N: number, fixedNe?: Real): (age: Real, state: ChainState) => Real {
    return coalescentInternalAgeMarginalProvider(N, fixedNe);
}

/**
 * A `treePriorMarginalLogDensity` provider for a NON-ROOT internal-clade calibration under the
 * constant-size coalescent (`\secref{calibratedtreeprior}`, internal-node case): returns
 * `log P_tree,marg(t_MRCA)` = {@link coalescentInternalAgeMarginalLogDensity} at the calibrated age
 * for a clade of `cladeSize` leaves, reading `Ne` from a fixed value or the sampled `coalescent.Ne`
 * slot.  With `cladeSize = N` this is the whole-tree root provider (they share one implementation;
 * {@link coalescentRootAgeMarginalProvider} delegates here).  See the density docstring for the
 * sampling-consistency approximation the internal case makes.
 */
export function coalescentInternalAgeMarginalProvider(cladeSize: number, fixedNe?: Real): (age: Real, state: ChainState) => Real {
    return (age: Real, state: ChainState): Real => {
        let Ne = fixedNe;
        if (Ne === undefined) {
            const slot = state.extra.get('coalescent.Ne');
            if (slot === undefined) throw new Error('coalescentInternalAgeMarginalProvider: no fixed Ne and coalescent.Ne slot absent');
            Ne = (slot.value as number[])[0];
        }
        return coalescentInternalAgeMarginalLogDensity(cladeSize, Ne, age);
    };
}

/**
 * Heled-Drummond calibrated-tree-prior marginal for a NON-ROOT internal clade, EXACT under the
 * monophyly conditioning (`\secref{calibratedtreeprior}`, `\eqref{eq:coalmonoclademarginal}`): the
 * marginal log-density of the age of the MRCA of a monophyletic clade of `m` (2 ≤ m ≤ n) leaves
 * within an `n`-leaf constant-size Kingman coalescent, CONDITIONED on that clade being monophyletic
 * (which a `--calibrate` node-age prior also imposes).  Unlike
 * {@link coalescentInternalAgeMarginalLogDensity} (the sampling-consistency sub-genealogy marginal,
 * which IGNORES the monophyly conditioning), this is the exact conditioned marginal.
 *
 * Derivation (ranked-history / coalescent-interval combinatorics).  Track `(a, b)` = (# in-clade,
 * # out-clade lineages), starting `(m, n−m)`.  Going back in time the next coalescence among the
 * `k = a+b` lineages is IN-IN (`C(a,2)` pairs → `a−1`), OUT-OUT (`C(b,2)` → `b−1`) or IN-OUT
 * (`a·b` pairs).  The clade is monophyletic iff the in-clade group reaches ONE lineage (`a → 1`) via
 * in-in coalescences BEFORE any in-out coalescence; the clade-MRCA age is the time of that final
 * in-in.  Crucially the sojourn at each level is `Exp(C(k,2)/Ne)` INDEPENDENT of the event TYPE
 * (competing exponentials), and `k` drops by exactly one per event, so the age is always a sum of
 * independent `Exp(C(k,2)/Ne)` over the visited levels — a mixture (over how many out-clade
 * coalescences happen) of hypoexponentials with the DISTINCT rates `{C(k,2)/Ne}`.  A polynomial-size
 * dynamic program over the `(a,b)` states accumulates the sub-density
 *   `φ_sub(t) = Σ_k A_k e^{−(C(k,2)/Ne) t}`   (leaks probability into the in-out "fail" absorption),
 * with monophyly probability `P_mono = ∫ φ_sub = Σ_k A_k·Ne/C(k,2)`; the conditioned density is
 * `φ_sub / P_mono`.  Every coefficient stays a PURE exponential (no `t·e^{−ρt}` factor) because each
 * DP convolution mixes a child rate `c < C` strictly (child levels have fewer lineages, hence a
 * strictly smaller `C(k,2)`), so a repeated rate never builds a polynomial term.
 *
 * Reductions (all machine-precision): `m=2, n=3 ⇒ Exp(3/Ne)` (the conditioning inflates the
 * lone-pair coalescence rate from `C(2,2)=1` to `C(3,2)=3`); `m=n ⇒` the whole clade IS the tree,
 * monophyly automatic (`P_mono=1`) ⇒ {@link coalescentRootAgeMarginalLogDensity}(n) — in particular
 * `m=n=2 ⇒ Exp(1/Ne)`.  EXACT for modest sizes (polynomial-time, no path enumeration); the
 * alternating-sign coefficient sum loses precision for very large `n` (a documented limit shared
 * with the root partial-fraction form).
 */
export function coalescentMonophyleticCladeAgeMarginalLogDensity(n: number, m: number, Ne: Real, age: Real): Real {
    if (!Number.isInteger(n) || !Number.isInteger(m) || m < 2 || n < m) {
        throw new Error(`coalescentMonophyleticCladeAgeMarginalLogDensity: need integers 2≤m≤n, got n=${n}, m=${m}`);
    }
    if (!(Ne > 0) || !Number.isFinite(Ne)) return -Infinity;
    if (!Number.isFinite(age) || age < 0) return -Infinity;
    const binom2 = (k: number): number => (k * (k - 1)) / 2;
    // DP: sub-density coefficients keyed by the integer combinatorial rate c=C(k,2) (t-rate = c/Ne).
    // recurse(a,b) → Map<c, coeff> for the sub-density in τ = t/Ne units from state (a,b).  Child
    // rates are always < C (fewer lineages), so every convolution stays a pure exponential.
    const memo = new Map<string, Map<number, number>>();
    const recurse = (a: number, b: number): Map<number, number> => {
        const key = `${a},${b}`;
        const hit = memo.get(key);
        if (hit) return hit;
        const C = binom2(a + b);                       // total exit rate C(k,2)
        const result = new Map<number, number>();
        const add = (c: number, v: number): void => { result.set(c, (result.get(c) ?? 0) + v); };
        // IN-IN: C(a,2) pairs.
        const rii = binom2(a);
        if (a === 2) {
            add(C, rii);                               // reaches the clade MRCA: done term rii·e^{−Cτ}
        } else {
            for (const [c, A] of recurse(a - 1, b)) { const al = C - c; add(c, (rii * A) / al); add(C, -(rii * A) / al); }
        }
        // OUT-OUT: C(b,2) pairs (b≥2); does not affect monophyly, but changes the level rates.
        const roo = binom2(b);
        if (roo > 0) {
            for (const [c, A] of recurse(a, b - 1)) { const al = C - c; add(c, (roo * A) / al); add(C, -(roo * A) / al); }
        }
        memo.set(key, result);
        return result;
    };
    const coeffs = recurse(m, n - m);
    let pMono = 0;                                      // ∫ φ_sub dτ = Σ_c A_c / c
    for (const [c, A] of coeffs) pMono += A / c;
    if (!(pMono > 0)) return -Infinity;
    const tau = age / Ne;
    let cMin = Infinity;
    for (const c of coeffs.keys()) if (c < cMin) cMin = c;
    let inner = 0;                                      // e^{cMin·τ}·φ_sub(τ) (smallest rate factored for range)
    for (const [c, A] of coeffs) inner += A * Util.exp(-(c - cMin) * tau);
    if (!(inner > 0)) return -Infinity;                 // tail underflow / out of support
    // f_t(t) = (1/Ne)·φ_sub(t/Ne)/P_mono ⇒ log = −log Ne − cMin·τ + log(inner) − log P_mono.
    return -Util.log(Ne) - cMin * tau + Util.log(inner) - Util.log(pMono);
}

/**
 * A `treePriorMarginalLogDensity` provider (for {@link nodeAgeCalibrationTerm}'s Heled-Drummond
 * opt-in) for a NON-ROOT internal-clade calibration under the constant-size coalescent, using the
 * EXACT monophyly-conditioned marginal {@link coalescentMonophyleticCladeAgeMarginalLogDensity} for
 * a clade of `m` leaves in an `n`-leaf tree.  Reads `Ne` from a fixed value (the
 * `constantCoalescentTermFixedNe` case) or the sampled `coalescent.Ne` slot.  With `m = n` it is the
 * whole-tree root provider (monophyly automatic); {@link coalescentRootAgeMarginalProvider} is the
 * cheaper `n`-only sibling for that root case.
 */
export function coalescentMonophyleticCladeAgeMarginalProvider(n: number, m: number, fixedNe?: Real): (age: Real, state: ChainState) => Real {
    return (age: Real, state: ChainState): Real => {
        let Ne = fixedNe;
        if (Ne === undefined) {
            const slot = state.extra.get('coalescent.Ne');
            if (slot === undefined) throw new Error('coalescentMonophyleticCladeAgeMarginalProvider: no fixed Ne and coalescent.Ne slot absent');
            Ne = (slot.value as number[])[0];
        }
        return coalescentMonophyleticCladeAgeMarginalLogDensity(n, m, Ne, age);
    };
}

/** log density of `Ne` under the hyperprior `1/Ne ~ Exp(rate)`
 *  (Jacobian `|d(1/Ne)/dNe| = 1/Ne^2`): `log rate - rate/Ne - 2 log Ne`. */
export function neHyperLogPrior(Ne: Real, rate: Real): Real {
    if (!(Ne > 0) || !Number.isFinite(Ne)) return -Infinity;
    return Util.log(rate) - rate / Ne - 2 * Util.log(Ne);
}

/** A single merged-coalescent interval `[a,b]` over which `k` lineages coexist, `w = b − a`.
 *  The coalescent likelihood weights each by `C(k,2) = k(k−1)/2` (and the growth coalescent
 *  weights it by `C(k,2)·∫_a^b dt/Ne(t)`); see {@link coalescentIntervalList}. */
export interface CoalescentInterval {
    /** number of extant lineages over the interval. */
    k: number;
    /** interval start age (younger endpoint). */
    a: number;
    /** interval end age (older endpoint). */
    b: number;
    /** interval width `w = b − a` (≥ 0). */
    w: number;
}

/**
 * The merged-coalescent interval list over the HETEROCHRONOUS timeline (`\secref{coalescent}`,
 * serial coalescent): the sorted merge of SAMPLING events (leaf ages — `k` rises by one going
 * back in time) and COALESCENCE events (internal ages — `k` falls by one), split into
 * per-interval records `{k, a, b, w}` in EXACT event order.  This is the shared backbone of
 * BOTH the constant-Ne coalescent (`S = Σ_i C(k_i,2) w_i`) and the growth coalescent
 * (`Σ_i C(k_i,2)·∫_{a_i}^{b_i} dt/Ne(t)`).  `{@link coalescentIntervals}` delegates here, so the
 * constant-Ne `S` accumulation and the growth-coalescent `B(g)` accumulation walk the intervals
 * in the SAME order — keeping the `g → 0` growth-coalescent reduction BIT-IDENTICAL to the
 * constant-Ne density.  Reads leaf ages from `nodeTimes`, so it scores TIP-DATED trees; for
 * contemporaneous data (all leaf ages 0) all samplings collapse at time 0 and `k` starts at `N`.
 */
export function coalescentIntervalList(tree: Tree, nodeTimes: Map<Node, Real>): { N: number; internalAgesAsc: number[]; intervals: CoalescentInterval[] } {
    const internalAges: number[] = [];
    const events: { age: number; delta: number }[] = [];   // +1 sampling, −1 coalescence
    let N = 0;
    for (const n of GetTreeNodes(tree)) {
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`constantCoalescent: missing age for node ${n}`);
        if (degree(n, tree) <= 1) { N += 1; events.push({ age: t, delta: +1 }); }   // leaf = sampling
        else { internalAges.push(t); events.push({ age: t, delta: -1 }); }           // internal = coalescence
    }
    internalAges.sort((a, b) => a - b);
    // Sort by age; at ties process samplings (+1) before coalescences (−1).  Ties have w=0, so
    // the ordering is immaterial to S (it only keeps k well-defined).
    events.sort((a, b) => (a.age - b.age) || (b.delta - a.delta));
    const intervals: CoalescentInterval[] = [];
    let k = 0, prev = events.length ? events[0].age : 0;
    for (const e of events) {
        // k lineages coexist over [prev, e.age].  Zero-width tie intervals contribute nothing
        // (C(k,2)·0 = 0, x+0 === x) — skip them so downstream never processes a w=0 record, but
        // NEVER reorder (that would break the bit-identical S accumulation).
        if (e.age > prev) intervals.push({ k, a: prev, b: e.age, w: e.age - prev });
        k += e.delta;
        prev = e.age;
    }
    return { N, internalAgesAsc: internalAges, intervals };
}

/**
 * Extract `(N, internal ages ascending, S = Σ_i C(k_i,2) w_i)` from the timed tree, with `S`
 * over the HETEROCHRONOUS merged timeline (`\secref{coalescent}`, serial coalescent).  Delegates
 * to {@link coalescentIntervalList} and accumulates `S = Σ_i C(k_i,2) w_i` over the returned
 * intervals in event order — so `S` and `internalAgesAsc` are Object.is-identical to the previous
 * single-accumulator walk (MASCO / mascot / serial-coalescent tests depend on this).  For
 * contemporaneous data `S` is BIT-IDENTICAL to the old Kingman `k=N, prev=0` walk.  Exported for
 * the time-tree move tests + the Ne-Gibbs.
 */
export function coalescentIntervals(tree: Tree, nodeTimes: Map<Node, Real>): { N: number; internalAgesAsc: number[]; S: number } {
    const { N, internalAgesAsc, intervals } = coalescentIntervalList(tree, nodeTimes);
    let S = 0;
    for (const iv of intervals) S += (iv.k * (iv.k - 1) / 2) * iv.w;   // C(k,2) * w
    return { N, internalAgesAsc, S };
}

/** Gibbs operator on `Ne`: draws `x = 1/Ne ~ Gamma(N, S+neHyperRate)` (Erlang,
 *  integer shape `N`) and sets `Ne = 1/x`.  Accepts deterministically.  Stateless (a
 *  conjugate draw — no adaptation) ⇒ no serializeState. */
class NeGibbsOperator implements Move {
    readonly name = 'coalescent.NeGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;

    constructor(private readonly neHyperRate: Real, weight: Real) {
        this.weight = weight;
        this.descriptor = {
            name: this.name, cliFlag: '--weight-coalescent-ne', weightKey: 'weight_coalescent_ne', label: this.name,
            tier: 'plugin', owner: 'constantCoalescent',
            summary: 'Conjugate Gibbs draw of the coalescent Ne: 1/Ne ~ Gamma(N, S+rate) (Erlang).',
            samples: ['param'], preserves: [], kind: 'gibbs',
            policy: 'conjugate Gamma (Erlang) full-conditional draw',
            cost: { total: 'N', span: '1', memory: '1', class: 'cheap' },
            gpuKernel: false, batchable: false,
            db: 'gibbs-exact', adapts: false, specRef: '\\secref{coalescent}',
            modes: ['dated-time-tree'],
            chainTypes: ['single', 'replica', 'multi-family'],
            compat: [],
            whenToEnable: 'auto-enabled with the constant-size coalescent tree prior',
            fixes: 'resamples the coalescent effective size Ne', defaultOn: true, defaultWeight: 1,
        };
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const nodeTimes = nodeTimesFromState(state.extra);
        if (nodeTimes === undefined) throw new Error('coalescent.NeGibbs requires Mode 2 (tree.nodeTimes)');
        const { N, S } = coalescentIntervals(state.history.tree, nodeTimes);
        // x | times ~ Gamma(shape=N, rate=S+neHyperRate) = Erlang(N): sum of N Exp(beta).
        const beta = S + this.neHyperRate;
        let logprod = 0;
        for (let i = 0; i < N; i++) { let u = rng(); while (u <= 0) u = rng(); logprod += Util.log(u); }
        const x = -logprod / beta;
        const Ne = 1 / x;
        const newExtra = new Map(state.extra);
        newExtra.set('coalescent.Ne', { kind: 'RealArray', value: [Ne] });
        return { proposed: { history: state.history, extra: newExtra }, logHR: 0 };
    }
}

/** Thin factory wrapper (keeps the call site unchanged in shape). */
function neGibbsOperator(neHyperRate: Real, weight = 1): Move {
    return new NeGibbsOperator(neHyperRate, weight);
}

/**
 * Constant-size Kingman coalescent with a KNOWN (fixed) `Ne` — the degenerate
 * `constantCoalescentTerm` with no sampled hyperparameter and no Ne-Gibbs move.
 * Useful when `Ne` is pinned by external information, and as the clean fixed-Ne
 * target for the node-time move DB tests (\secref{nodeheightslide},
 * \secref{timescalingmoves}).  `providesTimeCalibration` holds (the height scale
 * is fixed by `Ne`).
 */
export function constantCoalescentTermFixedNe(Ne: Real): LogTargetTerm {
    if (!(Ne > 0) || !Number.isFinite(Ne)) {
        throw new Error(`constantCoalescentTermFixedNe: Ne must be positive finite, got ${Ne}`);
    }
    return {
        name: 'constantCoalescentFixedNe',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('constantCoalescentFixedNe requires Mode 2 (tree.nodeTimes)');
            const { N, S } = coalescentIntervals(state.history.tree, nodeTimes);   // heterochronous-aware S
            return coalescentLogDensityFromS(S, N, Ne);
        },
        operators: [],
        sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** Constant-size Kingman coalescent tree-prior term (\secref{coalescent}). */
export function constantCoalescentTerm(opts: { neHyperRate?: Real } = {}): LogTargetTerm {
    const neHyperRate = opts.neHyperRate ?? 1;
    if (!(neHyperRate > 0) || !Number.isFinite(neHyperRate)) {
        throw new Error(`constantCoalescentTerm: neHyperRate must be positive finite, got ${neHyperRate}`);
    }
    return {
        name: 'constantCoalescent',
        stateSchema: [{ slotName: 'coalescent.Ne', kind: 'RealArray' }],
        requiredConstraints: {},
        // The constant-size coalescent's exp(-S/Ne) term ties the genealogy
        // height to Ne (proper hyperprior) -> it fixes the time scale, so it is
        // a self-contained Mode-2 calibration source (\secref{calibration} (4)).
        providesTimeCalibration: true,
        ownsTreePrior: true,   // F3.6: single genealogy-prior ownership (vs Yule/BD/FBD/MASCO).

        logProb: (state: ChainState): Real => {
            const neSlot = state.extra.get('coalescent.Ne');
            if (neSlot === undefined) throw new Error('constantCoalescent: coalescent.Ne slot absent');
            const Ne = (neSlot.value as number[])[0];
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('constantCoalescent requires Mode 2 (tree.nodeTimes)');
            const { N, S } = coalescentIntervals(state.history.tree, nodeTimes);   // heterochronous-aware S
            return coalescentLogDensityFromS(S, N, Ne) + neHyperLogPrior(Ne, neHyperRate);
        },
        operators: [neGibbsOperator(neHyperRate)],
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            // 1/Ne ~ Exp(neHyperRate): x = -log(u)/neHyperRate, Ne = 1/x.
            let u = rng(); while (u <= 0) u = rng();
            const Ne = 1 / (-Util.log(u) / neHyperRate);
            return new Map<string, StateSlot>([['coalescent.Ne', { kind: 'RealArray', value: [Ne] }]]);
        },
    };
}
