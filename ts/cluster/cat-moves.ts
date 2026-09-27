/**
 * CAT (F2.5) MCMC operators — Increment 2 (`\secref{cat-inference}`).
 *
 *   - {@link catReassignGibbsOperator}: the Dirichlet-process site-reassignment
 *     Gibbs sweep via Neal's Algorithm 8 (`\cite{Neal2000}`).  Non-conjugate (the
 *     Felsenstein column likelihood is not conjugate to the Dirichlet base measure),
 *     so a fresh class is proposed by `m` auxiliary profiles drawn from `G_0`; when
 *     the column being moved is a singleton, one auxiliary reuses its current
 *     equilibrium so the augmented sweep is an exact Gibbs step (`kind:'gibbs'`).
 *   - {@link catAlphaSliceOperator}: the concentration α_c slice sampler
 *     (`\cite{Neal2003}`), the CAT-slot analogue of `cluster.alphaZSlice`.
 *
 * Both read/write only the CAT slots (`column.catClass`, `cat.profiles`,
 * `cat.alphaZ`); the reassignment sweep scores columns with the SAME F81 Q and
 * `ColumnLogProb` the term's `'substitution-felsenstein'` override uses, so the
 * Gibbs targets the model's own conditional.
 *
 * The operators are `Move` classes (self-describing, `\secref{cat-inference}`):
 * each carries a {@link MoveDescriptor} for the property matrix.  None ADAPTS
 * (`cat.reassignGibbs`/`cat.alphaZSlice` are Gibbs/slice; `cat.profileSlide` is a
 * fixed-κ Dirichlet-RW MH), and their only per-call caches are PURE per-history
 * memoization (a fresh cache recomputes identically), so none carries checkpoint
 * state (no serializeState/restoreState).
 */
import { Real, RandomNumberGenerator, logSumExp , Util } from '../mathutil';
import { TKF92Params } from '../tkf';
import { Operator, ChainState, EffectClass } from '../priors';
import { precomputeFelsensteinParams, computeFelsensteinMatrix, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues, ColumnNodes, type MSAColumn } from '../msa';
import { SubtreeRoot } from '../tree';
import { buildClusterContext } from './cluster-likelihood';
import { crpLogDensity } from './cap2-crp';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import { sliceSample } from '../slice';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import {
    buildCatClassQ, readCatClass, readProfiles, writeProfiles, catBlockSizes,
    readRho, normaliseSimplex,
    CAT_CLASS_SLOT, CAT_PROFILES_SLOT, CAT_ALPHA_SLOT, CAT_RHO_SLOT,
} from './cat';

/** Draw index i with probability ∝ exp(logW[i]) (subtractive cumulative, logSumExp-normalised). */
function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
    const Z = logSumExp(logW);
    let u = rng();
    for (let i = 0; i < logW.length; i++) { u -= Util.exp(logW[i] - Z); if (u <= 0) return i; }
    return logW.length - 1;
}

/** Inline `MoveDescriptor` for a CAT plugin operator (all stateless — no adapt).  `paramSlideDescriptor`
 *  can't be reused: it forces `adapts:true` + the multiplicative-slide policy/kind. */
function catDescriptor(o: {
    name: string; summary: string; samples: EffectClass[]; kind: 'gibbs' | 'mh'; policy: string;
    db: MoveDescriptor['db']; fixes: string;
}): MoveDescriptor {
    return {
        name: o.name, cliFlag: `--weight-${o.name}`, weightKey: `weight_${o.name}`, label: o.name,
        tier: 'plugin', owner: 'sampleCat',
        summary: o.summary, samples: o.samples, preserves: [], kind: o.kind,
        policy: o.policy,
        cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
        gpuKernel: false, batchable: false,
        db: o.db, adapts: false, specRef: '\\secref{cat-inference}',
        modes: ['free-branch-lengths', 'dated-time-tree'],
        chainTypes: ['single', 'replica', 'multi-family'],
        compat: [],
        whenToEnable: 'auto-enabled with its owning model factor', fixes: o.fixes,
        defaultOn: true, defaultWeight: 1,
    };
}

export interface CatReassignConfig {
    /** Symmetric Dirichlet base-measure concentration a_π (default 1). */
    dirichletConc?: Real;
    /** Neal Algorithm-8 auxiliary count m (default 3). */
    auxClasses?: number;
    /** Fraction of columns swept per call (default 1.0 = a full systematic scan,
     *  exactly π-invariant; lower for cheaper cost under a static alignment). */
    subsampleFraction?: number;
    /** Move-selection weight (default 1). */
    weight?: Real;
    /** Initial α_c fallback when the slot is absent (default 1). */
    alphaZ?: Real;
}

/**
 * The CAT site-reassignment Gibbs sweep (Neal Algorithm 8).  `kind:'gibbs'` —
 * every single-column update is an exact draw from its full conditional, so the
 * runner accepts deterministically.  Stateless (the per-call prefels cache is pure
 * per-history memoization) ⇒ no serializeState.
 */
class CatReassignGibbsOperator implements Move {
    readonly name = 'cat.reassignGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['partition'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;
    private readonly aPi: Real;
    private readonly m: number;
    private readonly subsample: number;
    private readonly alphaZ0: Real;
    private readonly A: number;

    constructor(private readonly base: TKF92Params, cfg: CatReassignConfig = {}) {
        this.aPi = cfg.dirichletConc ?? 1;
        this.m = cfg.auxClasses ?? 3;
        this.subsample = cfg.subsampleFraction ?? 1.0;
        this.alphaZ0 = cfg.alphaZ ?? 1;
        this.A = base.sub.getRepresentativeDense().getSize();
        this.weight = cfg.weight ?? 1;
        this.descriptor = catDescriptor({
            name: this.name, samples: ['partition'], kind: 'gibbs',
            summary: 'CAT site-reassignment Gibbs sweep (Neal Algorithm 8) over the DP site classes.',
            policy: 'Neal Alg-8 augmented Gibbs reassignment with singleton auxiliary reuse',
            db: 'gibbs-exact', fixes: 'resamples the per-column CAT class assignment',
        });
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const base = this.base, aPi = this.aPi, m = this.m, subsample = this.subsample, alphaZ0 = this.alphaZ0, A = this.A;
        const ctx = buildClusterContext(state.history);
        const { root } = ctx;
        const alphaZ = (state.extra.get(CAT_ALPHA_SLOT)?.value as number[] | undefined)?.[0] ?? alphaZ0;
        const rho = readRho(state.extra);   // CAT-GTR shared exchangeabilities (undefined ⇒ F81/Poisson)

        // Working state: assignment (coord-key → class-id) + profiles (class-id → π).
        // Class-ids are arbitrary integers here (a monotonic counter); the final slot
        // renumbers occupied classes to a contiguous 0..K-1.
        const assign = readCatClass(state.extra);               // coord-key → class-id
        const profArr = readProfiles(state.extra);              // index = class-id 0..K-1
        const profiles = new Map<number, Real[]>();
        profArr.forEach((p, c) => profiles.set(c, p));
        // Any column whose class-id is missing a profile (should not happen) or is
        // class 0 with no profiles at all: seed class 0 = base equilibrium.
        if (profiles.size === 0) profiles.set(0, [...base.sub.getRepresentativeDense().getEqmProbs()]);

        // Running occupancy + a prefels cache (rebuilt when a class's π changes; π's
        // are static across this sweep, so each occupied class is precomputed once).
        const occ = new Map<number, number>();
        for (const col of ctx.msa) {
            const c = assign.get(ctx.colHash.get(col)!) ?? 0;
            occ.set(c, (occ.get(c) ?? 0) + 1);
        }
        const prefelsCache = new Map<number, PrecomputedFelsensteinParams>();
        const prefelsFor = (c: number): PrecomputedFelsensteinParams => {
            let pf = prefelsCache.get(c);
            if (pf === undefined) {
                const Qc = buildCatClassQ(profiles.get(c)!, rho, base.sub);
                pf = precomputeFelsensteinParams(Qc, state.history.branchLength, state.history.tree, root);
                prefelsCache.set(c, pf);
            }
            return pf;
        };
        const colLL = (col: typeof ctx.msa[number], pf: PrecomputedFelsensteinParams): Real =>
            ColumnLogProb(ColumnResidues(col, state.history.seqs), col, state.history.tree, pf, root);

        let nextId = Math.max(0, ...profiles.keys()) + 1;

        // Draw the sweep set first (only rng before the per-column resamples).
        const sweep = ctx.msa.filter(() => subsample >= 1 || rng() < subsample);

        for (const colI of sweep) {
            const hI = ctx.colHash.get(colI)!;
            const ci = assign.get(hI) ?? 0;
            // Remove column i from its class.
            const remaining = (occ.get(ci) ?? 1) - 1;
            occ.set(ci, remaining);
            const wasSingleton = remaining === 0;

            // Candidate weights: existing occupied classes + m Algorithm-8 auxiliaries.
            const logW: Real[] = [];
            const candId: (number | null)[] = [];   // existing class-id, or null = fresh
            const candPi: Real[][] = [];
            // CANONICAL ascending class-id order (ledger reproducibility): the candidate list is
            // rng-selected (drawCategoricalLog maps the draw to a candidate by cumulative order), so its
            // order must be content-derived, NOT the `occ` Map's mutate-during-sweep insertion order.
            for (const c of [...occ.keys()].sort((a, b) => a - b)) {
                const n = occ.get(c)!;
                if (n <= 0) continue;                // ci may now be 0-occupancy (skip)
                logW.push(Util.log(n) + colLL(colI, prefelsFor(c)));
                candId.push(c); candPi.push(profiles.get(c)!);
            }
            // Auxiliaries: if i was a singleton, reuse its π as auxiliary 1 (Neal Alg 8),
            // else all m fresh from G_0 = Dirichlet(a_π·1).
            const aVec = new Array(A).fill(aPi);
            const auxPis: Real[][] = [];
            if (wasSingleton) auxPis.push(profiles.get(ci)!);
            while (auxPis.length < m) auxPis.push(sampleDirichlet(aVec, rng));
            for (const pi of auxPis) {
                const Qa = buildCatClassQ(pi, rho, base.sub);
                const pf = precomputeFelsensteinParams(Qa, state.history.branchLength, state.history.tree, root);
                logW.push(Util.log(alphaZ / m) + colLL(colI, pf));
                candId.push(null); candPi.push(pi);
            }

            // Draw + commit.
            const k = drawCategoricalLog(logW, rng);
            // The vacated singleton class ci is gone regardless of the draw (a chosen
            // reused-aux is re-instantiated as a fresh class below — an id relabel only).
            if (wasSingleton) { occ.delete(ci); profiles.delete(ci); prefelsCache.delete(ci); }

            if (candId[k] !== null) {
                const c = candId[k] as number;
                assign.set(hI, c); occ.set(c, (occ.get(c) ?? 0) + 1);
            } else {
                const newId = nextId++;
                profiles.set(newId, candPi[k]); occ.set(newId, 1); assign.set(hI, newId);
                // (prefelsCache for newId is filled lazily by prefelsFor if it is revisited.)
            }
        }

        // Renumber occupied classes to contiguous 0..K-1 and serialize.  CANONICAL ascending old-id order
        // (ledger reproducibility): the old→new relabel — and hence the stored class-ids + profile order —
        // is a pure function of content, not the `occ` Map's mutate-during-sweep insertion order.
        const occupied = [...occ.entries()].filter(([, n]) => n > 0).map(([c]) => c).sort((a, b) => a - b);
        const relabel = new Map<number, number>();
        occupied.forEach((c, idx) => relabel.set(c, idx));
        const newAssign = new Map<string, string>();
        for (const col of ctx.msa) {
            const c = assign.get(ctx.colHash.get(col)!) ?? 0;
            newAssign.set(ctx.colHash.get(col)!, String(relabel.get(c)!));
        }
        const newProfiles: Real[][] = occupied.map((c) => profiles.get(c)!);

        const newExtra = new Map(state.extra);
        newExtra.set(CAT_CLASS_SLOT, { kind: 'StringMap', value: newAssign });
        newExtra.set(CAT_PROFILES_SLOT, writeProfiles(newProfiles));
        return { proposed: { history: state.history, extra: newExtra }, logHR: 0 };
    }
}

/** The CAT site-reassignment Gibbs sweep (Neal Algorithm 8). */
export function catReassignGibbsOperator(base: TKF92Params, cfg: CatReassignConfig = {}): Operator {
    return new CatReassignGibbsOperator(base, cfg);
}

/**
 * The per-class profile resample (`\secref{cat-inference}`) — a per-class Dirichlet
 * random-walk Metropolis move on one occupied class's equilibrium `π^(c)`.
 *
 * `kind:'mh'`: the operator returns ONLY the proposal Hastings ratio
 * `log q(π|π') − log q(π'|π)`; the runner adds the target-likelihood delta (the
 * `'substitution-felsenstein'` override re-scores under the proposed `π^(c)` via
 * `bindExtra`) and the prior delta (the term's `logProb` carries the `Dirichlet(a_π)`
 * base-measure prior on each `π^(c)`).  Proposal `π' ~ Dirichlet(κ·π)`; a larger κ ⇒
 * smaller steps.  This is the DB-exact but un-data-informed profile move; the
 * uniformization-Dirichlet data-informed form of `\secref{subparamgibbsmix}` (which
 * needs a column-restricted Holmes–Rubin E-step) is a later perf increment.
 *
 * The step size κ is FIXED (not adapted) ⇒ no checkpoint state (no serializeState).
 */
class CatProfileSlideOperator implements Move {
    readonly name = 'cat.profileSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;

    constructor(private readonly kappa: Real, weight: Real) {
        this.weight = weight;
        this.descriptor = catDescriptor({
            name: this.name, samples: ['param'], kind: 'mh',
            summary: 'Per-class Dirichlet random-walk Metropolis resample of one occupied class profile π^(c).',
            policy: 'Dirichlet(κ·π) random-walk proposal on one occupied class equilibrium',
            db: 'db-validated', fixes: 'resamples the per-class CAT profile',
        });
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const kappa = this.kappa;
        const ctx = buildClusterContext(state.history);
        const profiles = readProfiles(state.extra);
        const occupied = [...new Set(ctx.msa.map(col => (readCatClass(state.extra).get(ctx.colHash.get(col)!) ?? 0)))];
        if (occupied.length === 0 || profiles.length === 0) return { proposed: state, logHR: 0 };
        // Pick one occupied class uniformly.
        const c = occupied[Math.min(occupied.length - 1, Math.floor(rng() * occupied.length))];
        const piOld = profiles[c];
        const alphaFwd = piOld.map(p => kappa * p);
        const piNew = sampleDirichlet(alphaFwd, rng);
        const alphaRev = piNew.map(p => kappa * p);
        // Hastings ratio for the Dirichlet-RW proposal: q(old|new)/q(new|old).
        const logHR = logDirichletDensity(piOld, alphaRev) - logDirichletDensity(piNew, alphaFwd);
        // Numerical guard: a profile component that underflows toward 0 makes κ·π have a ~0
        // Dirichlet concentration, whose density (log Γ(≈0)) blows up to a non-finite value; a
        // non-finite proposal Hastings ratio is a clean self-reject (returning −∞ leaves the state
        // unchanged — DB-safe, no NaN into the runner's logAccept).  Never fires in the typical
        // (near-uniform) profile regime, so it is bit-neutral for the fixed-alignment sampler.
        if (!Number.isFinite(logHR)) return { proposed: state, logHR: -Infinity };

        const newProfiles = profiles.map((p, i) => i === c ? piNew : p);
        const extra = new Map(state.extra);
        extra.set(CAT_PROFILES_SLOT, writeProfiles(newProfiles));
        return { proposed: { history: state.history, extra }, logHR };
    }
}

/** The per-class profile resample (Dirichlet-RW MH). */
export function catProfileSlideOperator(kappa = 500, weight = 1): Operator {
    return new CatProfileSlideOperator(kappa, weight);
}

export interface CatProfileInformedConfig {
    /** Dirichlet base concentration δ added to the expected occupancy (default = the base
     *  measure a_π ⇒ at zero data the proposal reduces to G_0 = Dir(a_π)). */
    priorConc?: Real;
    /** Move-selection weight (default 0 = off). */
    weight?: Real;
}

/**
 * The DATA-INFORMED per-class profile resample (`\secref{cat-datainformed-profile}`) — the
 * uniformization/expected-count-Dirichlet analogue of {@link CatProfileSlideOperator}.  Instead
 * of a blind random walk it proposes a class equilibrium from the DATA in that class's columns:
 *
 *   π' ~ Dir( n(π) ),   n(π)_a = δ + Σ_{c ∈ class}[ #{leaves observed = a in c}
 *                                                   + P(root of c = a | column c, Q^(π)) ]
 *
 * i.e. the expected residue OCCUPANCY over the class's columns — the observed leaf residues
 * (a π-independent one-hot vote, distributed uniformly over an ambiguous leaf's residues) plus
 * the posterior root marginal under the CURRENT class generator `Q^(π) = buildCatClassQ(π,ρ)`
 * (the π-DEPENDENT E-step, computed by exact Felsenstein pruning — {@link computeFelsensteinMatrix}
 * + the root prior `logPi`).  Pooling the columns' composition makes the proposal land near the
 * class's data-implied equilibrium ⇒ far better mixing at protein/large scale than the blind
 * Dirichlet-RW.
 *
 * **`kind:'mh'` — exact detailed balance by the reverse-E-step FIREWALL.**  The occupancy `n(·)`
 * is a DETERMINISTIC function of a profile, so the proposal is a genuine Metropolis-Hastings kernel
 * with an exactly computable Hastings ratio:
 *
 *   logHR = log Dir(π | n(π'))  −  log Dir(π' | n(π))
 *
 * The forward density uses the E-step at π; the REVERSE density needs the SAME occupancy recomputed
 * at the proposed π' — the reverse E-step.  Because `n` is deterministic, both directions are exact,
 * so DB holds for ANY choice of the occupancy statistic (its quality only affects mixing, never
 * correctness — the correctness rests entirely on evaluating the identical `n(·)` at π and π').  The
 * kernel returns ONLY this proposal ratio; the runner adds the target-likelihood delta (the
 * `'substitution-felsenstein'` override rescored under π') and the `Dir(a_π)` base-measure prior
 * delta (the term's `logProb`), so the accepted chain targets the true CAT profile posterior.
 *
 * Stateless (a fresh per-history prefels rebuild recomputes identically) ⇒ no serializeState.
 */
class CatProfileInformedOperator implements Move {
    readonly name = 'cat.profileInformed';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;
    private readonly delta: Real;
    private readonly A: number;

    constructor(private readonly base: TKF92Params, cfg: CatProfileInformedConfig = {}) {
        this.delta = cfg.priorConc ?? 1;
        this.A = base.sub.getRepresentativeDense().getSize();
        this.weight = cfg.weight ?? 0;
        this.descriptor = catDescriptor({
            name: this.name, samples: ['param'], kind: 'mh',
            summary: 'Data-informed (uniformization/expected-count Dirichlet) resample of one occupied class profile π^(c).',
            policy: 'Dir(expected residue occupancy under the current class Q) proposal + reverse-E-step Hastings',
            db: 'db-validated', fixes: 'resamples the per-class CAT profile from the columns assigned to the class',
        });
    }

    /**
     * The deterministic data-informed pseudo-count vector `n(π) = δ·1 + Σ_col[leaf-obs + root-marginal(π)]`.
     * Evaluated at BOTH the current and the proposed profile (the reverse-E-step firewall).
     */
    private occupancy(state: ChainState, root: number, cols: MSAColumn[], pi: Real[], rho: Real[] | undefined): Real[] {
        const A = this.A;
        const occ = new Array<Real>(A).fill(this.delta);
        const Qc = buildCatClassQ(pi, rho, this.base.sub);
        const pf = precomputeFelsensteinParams(Qc, state.history.branchLength, state.history.tree, root);
        for (const col of cols) {
            const colRes = ColumnResidues(col, state.history.seqs);
            // Observed leaf residues: one categorical vote each (an ambiguous leaf splits uniformly
            // over its allowed residues via the felsenstein observation map).  π-INDEPENDENT.
            for (const [, obsSym] of colRes) {
                const augs = pf.invertedObservationMap.get(obsSym) ?? [];
                if (augs.length === 0) continue;
                const w = 1 / augs.length;
                for (const a of augs) occ[a] += w;
            }
            // Posterior root marginal under Q^(π): the π-DEPENDENT E-step (exact Felsenstein pruning).
            const fmat = computeFelsensteinMatrix(pf, col, colRes);
            const subRoot = SubtreeRoot(ColumnNodes(col), root, state.history.tree);
            const logPost = pf.logPi.map((lp, s) => lp + fmat[subRoot][s]);
            const Z = logSumExp(logPost);
            for (let a = 0; a < A; a++) occ[a] += Util.exp(logPost[a] - Z);
        }
        return occ;
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const ctx = buildClusterContext(state.history);
        const catClass = readCatClass(state.extra);
        const profiles = readProfiles(state.extra);
        const rho = readRho(state.extra);
        // Group the current columns by class (so the E-step pools only the class's own columns).
        const colByClass = new Map<number, MSAColumn[]>();
        for (const col of ctx.msa) {
            const c = catClass.get(ctx.colHash.get(col)!) ?? 0;
            let list = colByClass.get(c);
            if (list === undefined) { list = []; colByClass.set(c, list); }
            list.push(col);
        }
        const occupied = [...colByClass.keys()];
        if (occupied.length === 0 || profiles.length === 0) return { proposed: state, logHR: 0 };
        // Pick one occupied class uniformly.
        const c = occupied[Math.min(occupied.length - 1, Math.floor(rng() * occupied.length))];
        const cols = colByClass.get(c)!;
        const piOld = profiles[c];
        if (piOld === undefined) return { proposed: state, logHR: 0 };

        const alphaFwd = this.occupancy(state, ctx.root, cols, piOld, rho);   // forward E-step at π
        const piNew = sampleDirichlet(alphaFwd, rng);
        const alphaRev = this.occupancy(state, ctx.root, cols, piNew, rho);   // REVERSE E-step at π' (firewall)
        const logHR = logDirichletDensity(piOld, alphaRev) - logDirichletDensity(piNew, alphaFwd);
        // Numerical guard (mirrors cat.profileSlide): a non-finite proposal Hastings ratio (an occupancy
        // component underflowing toward 0) is a clean self-reject — DB-safe (state unchanged, no NaN).
        if (!Number.isFinite(logHR)) return { proposed: state, logHR: -Infinity };

        const newProfiles = profiles.map((p, i) => (i === c ? piNew : p));
        const extra = new Map(state.extra);
        extra.set(CAT_PROFILES_SLOT, writeProfiles(newProfiles));
        return { proposed: { history: state.history, extra }, logHR };
    }
}

/** The data-informed per-class profile resample (uniformization/expected-count Dirichlet MH). */
export function catProfileInformedOperator(base: TKF92Params, cfg: CatProfileInformedConfig = {}): Operator {
    return new CatProfileInformedOperator(base, cfg);
}

/**
 * The CAT concentration α_c slice sampler (`\cite{Neal2003}`) — the CAT-slot analogue
 * of `cluster.alphaZSlice`.  Slices `log α_c` against the Ewens density over the class
 * occupancies + a `Gamma(shape, rate)` prior (+ the log-Jacobian).  `kind:'gibbs'`.
 * Stateless (the slice draw IS the exact full conditional) ⇒ no serializeState.
 */
class CatAlphaSliceOperator implements Move {
    readonly name = 'cat.alphaZSlice';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;

    constructor(
        private readonly priorShape: Real,
        private readonly priorRate: Real,
        private readonly sliceWidth: Real,
        weight: Real,
    ) {
        this.weight = weight;
        this.descriptor = catDescriptor({
            name: this.name, samples: ['param'], kind: 'gibbs',
            summary: 'Slice-sample log α_c against the Ewens occupancy density + a Gamma(shape,rate) prior.',
            policy: 'stepping-out slice sampler on log α_c (Ewens + Gamma prior + Jacobian)',
            db: 'gibbs-exact', fixes: 'resamples the CAT concentration α_c',
        });
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const priorShape = this.priorShape, priorRate = this.priorRate, sliceWidth = this.sliceWidth;
        const slot = state.extra.get(CAT_ALPHA_SLOT);
        if (!slot) throw new Error('cat.alphaZSlice: cat.alphaZ slot absent');
        const alphaZ = (slot.value as Real[])[0];
        const ctx = buildClusterContext(state.history);
        const blockSizes = catBlockSizes(readCatClass(state.extra), ctx);
        const logDensity = (t: Real): Real => {
            const al = Util.exp(t);
            return crpLogDensity(blockSizes, al) + (priorShape - 1) * t - priorRate * al + t;
        };
        const tNew = sliceSample({ logDensity }, Util.log(alphaZ), sliceWidth, 50, rng);
        const extra = new Map(state.extra);
        extra.set(CAT_ALPHA_SLOT, { kind: 'RealArray', value: [Util.exp(tNew)] });
        return { proposed: { history: state.history, extra }, logHR: 0 };
    }
}

/** The CAT concentration α_c slice sampler (Gibbs). */
export function catAlphaSliceOperator(priorShape: Real, priorRate: Real, sliceWidth: Real, weight: Real): Operator {
    return new CatAlphaSliceOperator(priorShape, priorRate, sliceWidth, weight);
}

/**
 * CAT-GTR (`\secref{cat-gtr}`) — the SHARED exchangeability resample: a symmetric
 * Dirichlet random-walk Metropolis move on the one `cat.rho` vector shared across all
 * DP classes (each class keeps its own π).  `kind:'mh'`: the operator returns only the
 * proposal Hastings ratio `log q(ρ|ρ') − log q(ρ'|ρ)`; the runner adds the target delta
 * (every column rescored under its class matrix `Q^(c)=ρ·π^(c)` via the term's
 * `'substitution-felsenstein'` override with the proposed ρ bound in `extra`) and the
 * `Dirichlet(a_ρ)` prior delta (the term's `logProb`).
 *
 * ρ is scale-free (Q is unit-rate-rescaled per class); the identifiable quantity is the
 * NORMALISED simplex `s=ρ/Σρ`, so the walk proposes `s' ~ Dirichlet(κ·s)` and STORES the
 * simplex `s'` directly.  A fixed κ ⇒ no checkpoint state.
 */
class CatRhoSlideOperator implements Move {
    readonly name = 'cat.rhoSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;

    constructor(private readonly kappa: Real, weight: Real) {
        this.weight = weight;
        this.descriptor = catDescriptor({
            name: this.name, samples: ['param'], kind: 'mh',
            summary: 'CAT-GTR shared-ρ Dirichlet random-walk Metropolis resample of the pooled exchangeabilities.',
            policy: 'Dirichlet(κ·ρ) random-walk proposal on the shared GTR exchangeability simplex',
            db: 'db-validated', fixes: 'resamples the shared CAT-GTR exchangeabilities ρ',
        });
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const kappa = this.kappa;
        const rho = readRho(state.extra);
        if (rho === undefined) return { proposed: state, logHR: 0 };   // not CAT-GTR (should not be scheduled)
        const s = normaliseSimplex(rho);
        const alphaFwd = s.map((p) => kappa * p);
        const sNew = sampleDirichlet(alphaFwd, rng);
        const alphaRev = sNew.map((p) => kappa * p);
        // Hastings ratio for the Dirichlet-RW proposal: q(ρ|ρ')/q(ρ'|ρ).
        const logHR = logDirichletDensity(s, alphaRev) - logDirichletDensity(sNew, alphaFwd);
        // Numerical guard (mirrors cat.profileSlide): a component underflowing toward 0 makes κ·s a ~0
        // Dirichlet concentration whose density blows up non-finite; a non-finite proposal HR is a clean
        // self-reject.  Bit-neutral in the near-uniform regime.
        if (!Number.isFinite(logHR)) return { proposed: state, logHR: -Infinity };
        const extra = new Map(state.extra);
        extra.set(CAT_RHO_SLOT, { kind: 'RealArray', value: sNew });
        return { proposed: { history: state.history, extra }, logHR };
    }
}

/** The CAT-GTR shared-ρ Dirichlet-RW MH resample. */
export function catRhoSlideOperator(kappa = 500, weight = 1): Operator {
    return new CatRhoSlideOperator(kappa, weight);
}
