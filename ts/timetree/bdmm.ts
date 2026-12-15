/**
 * P2 BDMM — multi-type / structured birth-death (birth-death-migration) tree prior.
 *
 * The CORE of the multi-type reconstructed birth-death process (Stadler & Bonhoeffer 2013;
 * Kühnert, Stadler, Vaughan, Drummond 2016): a Mode-2 `LogTargetTerm` over the timed tree in
 * which each lineage carries a discrete TYPE i ∈ [0,K).  Each type has a birth rate λ_i (a
 * SAME-TYPE birth — a parent of type i begets two children of type i), a death rate μ_i, a
 * serial sampling rate ψ_i, present-day sampling ρ_i, and FORWARD-in-time migration rates m_ij
 * (type i → type j).  It is the forward-time multi-type sibling of the MASCOT structured
 * coalescent (`ts/phylogeo/mascot.ts`) and the multi-type generalisation of the birth-death
 * skyline (`ts/timetree/bdsky.ts`) — at K=1 (single type, empty migration) it reduces EXACTLY
 * to `bdskyLogDensity` (a bit-checked, load-bearing reduction).
 *
 * The likelihood is assembled by two backward-in-time (age τ from the most-recent tip) ODE
 * systems, per type:
 *
 *  (1) E_i(τ) — the probability a lineage of type i and age τ leaves NO sampled descendant
 *      (`E_i(0) = 1 − ρ_i`).  The CORRECTED-sign extinction system (the shipped `fbdE`
 *      convention, `\secref{fbd}`, verified to be the exact negative of the naive form):
 *
 *        dE_i/dτ = −(λ_i + μ_i + ψ_i + Σ_{j≠i} m_ij)·E_i + λ_i·E_i² + μ_i + Σ_{j≠i} m_ij·E_j.
 *
 *  (2) g_i(age) — the (unnormalised) propagator density along an EXTANT branch, carried as a
 *      K-vector (one entry per possible current type).  The +logQ-direction flow with the
 *      linear migration cross-term:
 *
 *        dg_i/d(age) = g_i·(2·λ_i·E_i(age) − (λ_i + μ_i + ψ_i + Σ_{j≠i} m_ij))  −  Σ_{j≠i} m_ij·g_j.
 *
 *      Tip entry (leaf of OBSERVED type t sampled at age y): g_i(y) = ψ_i·[i==t] (one-hot;
 *      v1 requires OBSERVED leaf types, via `leafDemes`, which throws on a missing annotation).
 *      Coalescence/branching at an internal node with children a,b: g_par,i = λ_i·ĝ_a,i·ĝ_b,i
 *      (same-type birth).  Root readout: log P = logSumExp_i (log π_i + log g_root,i), with the
 *      v1 origin type-prior π_i = UNIFORM (1/K) — a SAMPLED origin-frequency vector is a named
 *      later increment.  Conditioning on ≥1 sampled lineage subtracts log(1 − Σ_i π_i·E_i(τ_orig)).
 *
 * MIGRATION CONVENTION (adversarial-critical, differs from MASCOT).  `bdmm.migration` stores
 * FORWARD rates m_ij (the Kühnert epidemiological convention).  The K×K matrix is built with
 * the SAME `migrationGenerator` packer that MASCOT uses (K(K−1) off-diagonals, rows summing to
 * 0), but applied WITHOUT transpose in both the E and g couplings: E_i / g_i couple to the
 * type-j quantities via m_ij DIRECTLY.  MASCOT transposes G for its backward-p propagation;
 * BDMM must NOT (its coupling is already written in the forward direction).  A symmetric
 * migration fixture cannot detect a transpose error, so the reduction and DB fixtures use
 * ASYMMETRIC migration (m_01 ≠ m_10).
 *
 * LOG-RESCALING (mandatory).  g is an UNNORMALISED density vector that underflows on long
 * branches; there is no shipped rescaling to copy (MASCOT normalises p by dividing the merge by
 * λ — which BDMM must NOT do, that would change the density).  After each branch-flow
 * integration AND each merge we factor out m = max_i |ĝ_i|, set ĝ_i /= m, and accumulate
 * logD += log(m); both children's offsets are carried into logD at each merge.  We do NOT
 * normalise g to sum 1 and do NOT divide the merge by λ.
 *
 * TIME-SKYLINE (`\secref{bdmmskyline}`): per-type R_e may be PIECEWISE-CONSTANT over L intervals
 * `[α_ℓ,α_{ℓ+1}]` (α_0=0 present, α_L=root age; the multi-type generalisation of the BDSKY skyline).
 * The E-system \eqref{eq:bdmmEsystem} and the g-propagator \eqref{eq:bdmmGsystem} integrate
 * interval-by-interval with the per-interval rates, and each event contributes λ_i / ψ_i at its own
 * interval (`intervalOf(event age)`), exactly as BDSKY looks up per-interval rates.  δ, s and the
 * FORWARD migration matrix are SHARED across intervals (only R_e is skyline in v1 — keeps scope
 * tight).  L=1 (the default, empty `changeTimesAsc`) is BIT-IDENTICAL to the old constant-R_e BDMM
 * (the load-bearing reduction).  The `bdmm.Re` slot is length L·K, interval-major (`Re[ℓ·K+i]`,
 * interval 0 = present).
 *
 * Density only (NO reconstruction of ancestral node types under the skyline — the node-label /
 * prevalence readouts run at L=1; a named deferred increment).  Ownership: reads `tree.nodeTimes`;
 * OWNS `bdmm.Re` (length L·K), `bdmm.delta`, `bdmm.s`, `bdmm.migration` (length K(K−1)).
 */
import { Tree, Node, degree, GetTreeNodes, Children, makeBranchKey, BranchKey } from '../tree';
import { History } from '../history';
import { ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState } from '../tree-state';
import { rootAgeLogPrior } from './yule';
import { lambdaMuPsiFromReDeltaS, intervalOf, equidistantChangeTimes } from './bdsky';
import { migrationGenerator, leafDemes, PositiveVectorSlide } from '../phylogeo/mascot';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import { logSumExp, Real, RandomNumberGenerator , Util } from '../mathutil';

const RE_SLOT = 'bdmm.Re';               // per-(interval,type) R_e skyline (RealArray length L·K, interval-major)
const DELTA_SLOT = 'bdmm.delta';         // becoming-uninfectious rate δ (RealArray length 1, or L if --bdmm-skyline-delta)
const S_SLOT = 'bdmm.s';                 // sampling proportion s ∈ (0,1) (RealArray length 1, or L if --bdmm-skyline-s)
const MIG_SLOT = 'bdmm.migration';       // forward off-diagonal migration rates m_ij (RealArray length K(K−1), or L·K(K−1) if --bdmm-skyline-mig)
const ORIGINFREQ_SLOT = 'bdmm.originFreq'; // sampled origin type-frequency simplex π (RealArray length K; opt-in --bdmm-origin-freq)

/** A tip at an age below this is EXTANT (present-day, ρ-sampled) when ρ>0; when ρ=0 all
 *  tips (incl. age 0) are serial ψ-samples. */
const EXTANT_AGE_TOL = 1e-9;

// ---------------------------------------------------------------------------
// (1) The per-type extinction (E) system, integrated backward with RK4
// ---------------------------------------------------------------------------

/** The RK4 E-grid: `E[k]` is the K-vector `E_i(τ_k)` at grid ages `age[k]`, τ_0 = 0. */
export interface BdmmEGrid {
    tau: number[];         // grid ages (ascending, tau[0]=0, tau[last]=maxAge)
    E: number[][];         // E[k][i] = E_i(tau[k])
    h: number;             // uniform substep width
}

/** The E-system right-hand side `dE_i/dτ` (the CORRECTED sign — matches `fbdE`):
 *    dE_i/dτ = −(λ_i+μ_i+ψ_i+ρout_i)·E_i + λ_i·E_i² + μ_i + Σ_{j≠i} m_ij·E_j,
 *  where ρout_i = Σ_{j≠i} m_ij (the forward total migration OUT of type i, i.e. −G[i][i]). */
function eRHS(E: number[], out: number[], K: number, lambda: number[], mu: number[], psi: number[], migOut: number[], G: number[][]): void {
    for (let i = 0; i < K; i++) {
        let migIn = 0;                                   // Σ_{j≠i} m_ij E_j  (FORWARD m_ij = G[i][j], NO transpose)
        for (let j = 0; j < K; j++) if (j !== i) migIn += G[i][j] * E[j];
        out[i] = -(lambda[i] + mu[i] + psi[i] + migOut[i]) * E[i] + lambda[i] * E[i] * E[i] + mu[i] + migIn;
    }
}

/**
 * Integrate the per-type extinction system BACKWARD in age from τ=0 (`E_i(0)=1−ρ_i`) to
 * `maxAge` with classic RK4 on a uniform grid, storing the full grid.  Returns null on any
 * `E_i ∉ [0,1]` or non-finite value (→ −∞ density).
 *
 * Pure function — recomputed every `logProb`, NEVER memoised (a stale E-grid would break
 * detailed balance under the parameter / time moves).
 *
 * @param nEvents number of tree events (samplings + coalescences); the default substep count is
 *   `M = max(400, 250·nEvents)` — chosen (with the O(h⁴) cubic E-interpolation of `eAt`) so the
 *   K=1 reconstructed density matches the closed-form `bdskyLogDensity` to < 1e-8 on the
 *   reduction fixture (the load-bearing gate).
 * @param subSteps optional explicit RK4 substep count (overrides the `nEvents`-derived default).
 *   A COARSER grid trades reduction-gate precision for speed; a DB test that uses the SAME
 *   `subSteps` for both the sampler and the importance-sampling reference stays DB-exact (both
 *   share the identical density code), so the DB gate can run a cheap grid without bias.
 */
export function bdmmEsystem(
    K: number, lambda: number[], mu: number[], psi: number[], migOffdiag: number[], rho: number[],
    maxAge: number, nEvents: number, subSteps?: number,
): BdmmEGrid | null {
    return bdmmEsystemSkyline(K, [], [lambda], [mu], [psi], migOffdiag, rho, maxAge, nEvents, subSteps);
}

/**
 * The per-interval-SKYLINE generalisation of {@link bdmmEsystem}: per-type rates are
 * PIECEWISE-CONSTANT over L intervals `[α_ℓ,α_{ℓ+1}]` (α_0=0, α_L=maxAge), with the L−1 interior
 * boundaries `changeTimesAsc` (ascending; `[]` ⇒ L=1 ⇒ BYTE-IDENTICAL to the constant-rate
 * `bdmmEsystem`).  Migration is SHARED across intervals (a single `migOffdiag`); only λ,μ,ψ (i.e.
 * R_e) vary by interval.
 *
 * The uniform RK4 grid uses `M` substeps ROUNDED UP to a multiple of L, so the L−1 EQUIDISTANT
 * boundaries land exactly on grid nodes and no RK4 step straddles a rate discontinuity (each step's
 * rates come from `intervalOf(step-start age)`).  With explicit (non-equidistant) change-times a
 * boundary may fall mid-step ⇒ an O(h) local smear in E there — DB-neutral (the sampler + its
 * reference share this density code) and negligible on the fine grid.  L=1 ⇒ `M` unchanged.
 *
 * Migration is SHARED across intervals via the single `migOffdiag` UNLESS `migOffdiagSky` (length L)
 * is supplied, in which case each interval carries its own forward off-diagonal migration
 * (`\secref{bdmmskyline}` skyline-migration).  `migOffdiagSky` undefined ⇒ the same `G` object is
 * reused for every interval ⇒ BYTE-IDENTICAL to the shared-migration path (the load-bearing reduction).
 */
export function bdmmEsystemSkyline(
    K: number, changeTimesAsc: number[], lambdaSky: number[][], muSky: number[][], psiSky: number[][],
    migOffdiag: number[], rho: number[], maxAge: number, nEvents: number, subSteps?: number,
    migOffdiagSky?: number[][],
): BdmmEGrid | null {
    const L = lambdaSky.length;
    if (L < 1 || muSky.length !== L || psiSky.length !== L) return null;
    if (changeTimesAsc.length !== L - 1) return null;
    if (!(maxAge > 0) || !Number.isFinite(maxAge)) return null;
    // Per-interval migration generators: shared `G` reused for all L intervals unless a per-interval
    // `migOffdiagSky` overrides (filling with the SAME `G` reference keeps the shared path bit-identical).
    let GSky: number[][][];
    if (migOffdiagSky !== undefined) {
        if (migOffdiagSky.length !== L) return null;
        GSky = migOffdiagSky.map((m) => migrationGenerator(m, K));
    } else {
        const G0 = migrationGenerator(migOffdiag, K);
        GSky = new Array<number[][]>(L).fill(G0);
    }
    const migOutSky: number[][] = GSky.map((G) => { const o = new Array<number>(K); for (let i = 0; i < K; i++) o[i] = -G[i][i]; return o; });
    const M0 = subSteps ?? Math.max(400, 250 * Math.max(1, nEvents));
    const M = L > 1 ? Math.ceil(M0 / L) * L : M0;         // land equidistant boundaries on grid nodes
    const h = maxAge / M;
    const tau = new Array<number>(M + 1);
    const E = new Array<number[]>(M + 1);
    let cur = new Array<number>(K);
    for (let i = 0; i < K; i++) {
        const r = rho[i];
        if (!(r >= 0) || !(r <= 1) || !Number.isFinite(r)) return null;
        cur[i] = 1 - r;
    }
    tau[0] = 0; E[0] = cur.slice();
    const k1 = new Array<number>(K), k2 = new Array<number>(K), k3 = new Array<number>(K), k4 = new Array<number>(K);
    const tmp = new Array<number>(K);
    for (let k = 0; k < M; k++) {
        const ell = intervalOf(k * h, changeTimesAsc);   // interval of this step's start age
        const lambda = lambdaSky[ell], mu = muSky[ell], psi = psiSky[ell];
        const G = GSky[ell], migOut = migOutSky[ell];    // per-interval migration
        eRHS(cur, k1, K, lambda, mu, psi, migOut, G);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + (h / 2) * k1[i];
        eRHS(tmp, k2, K, lambda, mu, psi, migOut, G);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + (h / 2) * k2[i];
        eRHS(tmp, k3, K, lambda, mu, psi, migOut, G);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + h * k3[i];
        eRHS(tmp, k4, K, lambda, mu, psi, migOut, G);
        const next = new Array<number>(K);
        for (let i = 0; i < K; i++) {
            const v = cur[i] + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
            if (!(v >= 0) || !(v <= 1) || !Number.isFinite(v)) return null;   // E must stay a probability
            next[i] = v;
        }
        cur = next;
        tau[k + 1] = (k + 1) * h;
        E[k + 1] = cur.slice();
    }
    return { tau, E, h };
}

/** `E_i(age)` for every type, CUBIC (Catmull–Rom) interpolated on the E-grid (O(h⁴), so the
 *  interpolation error does not dominate the RK4 solve — needed for the 1e-8 reduction gate).
 *  `age` may be 0..maxAge. */
function eAt(grid: BdmmEGrid, age: number): number[] {
    const K = grid.E[0].length;
    if (age <= 0) return grid.E[0].slice();
    const M = grid.E.length - 1;
    const x = age / grid.h;
    let kk = Math.floor(x);
    if (kk >= M) return grid.E[M].slice();
    if (kk < 0) kk = 0;
    const t = x - kk;
    const p0 = grid.E[Math.max(0, kk - 1)], p1 = grid.E[kk], p2 = grid.E[Math.min(M, kk + 1)], p3 = grid.E[Math.min(M, kk + 2)];
    const out = new Array<number>(K);
    for (let i = 0; i < K; i++) {
        out[i] = 0.5 * ((2 * p1[i]) + (-p0[i] + p2[i]) * t
            + (2 * p0[i] - 5 * p1[i] + 4 * p2[i] - p3[i]) * t * t
            + (-p0[i] + 3 * p1[i] - 3 * p2[i] + p3[i]) * t * t * t);
    }
    return out;
}

// ---------------------------------------------------------------------------
// (2) The g-propagator flow along one branch (RK4, forward-in-age, with log-rescale)
// ---------------------------------------------------------------------------

/**
 * The g-system right-hand side `dg_i/d(age)` (+logQ direction, forward migration, NO transpose):
 *
 *   dg_i/da = g_i·(2·λ_i·E_i(age) − (λ_i+μ_i+ψ_i+Σ_{j≠i} m_ij))  +  Σ_{j≠i} m_ij·g_j.
 *
 * The diagonal carries the migration OUTFLOW `−Σ_{j≠i} m_ij` (a lineage of type i that migrates
 * leaves type i); the off-diagonal cross-term is the matched INFLOW `+Σ_{j≠i} m_ij·g_j` (a
 * type-i lineage, looking back in age, may have been type j and migrated i←j via the FORWARD
 * rate m_ij).  Together they are the generator action `Σ_j G_ij g_j` (G_ii = −Σ_{j≠i} m_ij), so
 * the cross-term MUST be `+m_ij g_j`.
 *
 * NB — SPEC-DEVIATION (flagged): the P2 design note wrote the cross-term as `−Σ m_ij g_j`, but a
 * minus makes g go NEGATIVE (traced: a type-0 leaf flowed back in age gets g_1 < 0), and g_i is a
 * CONDITIONAL LIKELIHOOD (density of the subtree given the lineage is type i at age a) which is
 * provably non-negative.  The standard Kühnert–Stadler MTBD backward g-equation uses `+Σ m_ij g_j`
 * (the generator-inflow matched to the diagonal outflow); the K=1 reduction is sign-agnostic
 * (no migration), so only physical correctness / the migration-sensitivity + MASCOT-limit gates
 * decide — all of which require the PLUS.  The FORWARD-rate / no-transpose convention is UNCHANGED
 * (m_ij = G[i][j], not G[j][i]); only the double-counted sign is corrected.
 */
function gRHS(g: number[], out: number[], Eage: number[], K: number, lambda: number[], mu: number[], psi: number[], migOut: number[], G: number[][]): void {
    for (let i = 0; i < K; i++) {
        let migIn = 0;                                   // Σ_{j≠i} m_ij g_j  (FORWARD m_ij = G[i][j], NO transpose)
        for (let j = 0; j < K; j++) if (j !== i) migIn += G[i][j] * g[j];
        const diag = 2 * lambda[i] * Eage[i] - (lambda[i] + mu[i] + psi[i] + migOut[i]);
        out[i] = g[i] * diag + migIn;
    }
}

/**
 * Flow the g-vector from `ageLo` to `ageHi` (ageHi > ageLo) with RK4 on a uniform grid, using
 * the E-grid for E(age) at each RK4 stage.  Returns the flowed g-vector; log-rescaling of the
 * result is done by the caller (which folds the offset into logD).  Sub-step count matches the
 * E-grid resolution over the interval (never coarser than the E-grid).
 */
function flowBranch(
    g: number[], ageLo: number, ageHi: number, grid: BdmmEGrid,
    K: number, lambda: number[], mu: number[], psi: number[], migOut: number[], G: number[][],
): number[] | null {
    const w = ageHi - ageLo;
    if (w <= 0) return g.slice();
    const steps = Math.max(1, Math.ceil(w / grid.h));
    const h = w / steps;
    let cur = g.slice();
    const k1 = new Array<number>(K), k2 = new Array<number>(K), k3 = new Array<number>(K), k4 = new Array<number>(K);
    const tmp = new Array<number>(K);
    for (let s = 0; s < steps; s++) {
        const a0 = ageLo + s * h;
        const E0 = eAt(grid, a0);
        const Ehalf = eAt(grid, a0 + h / 2);
        const E1 = eAt(grid, a0 + h);
        gRHS(cur, k1, E0, K, lambda, mu, psi, migOut, G);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + (h / 2) * k1[i];
        gRHS(tmp, k2, Ehalf, K, lambda, mu, psi, migOut, G);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + (h / 2) * k2[i];
        gRHS(tmp, k3, Ehalf, K, lambda, mu, psi, migOut, G);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + h * k3[i];
        gRHS(tmp, k4, E1, K, lambda, mu, psi, migOut, G);
        const next = new Array<number>(K);
        for (let i = 0; i < K; i++) {
            const v = cur[i] + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
            if (!Number.isFinite(v)) return null;
            next[i] = v;
        }
        cur = next;
    }
    return cur;
}

/**
 * The per-interval-SKYLINE g-flow: flow `g` from `ageLo` to `ageHi`, SPLITTING at every interior
 * change-time crossed within the branch so each sub-segment is flowed with its interval's constant
 * rates + migration (via `flowBranch` verbatim).  `migOutSky`/`GSky` are per-interval (a single-entry
 * shared migration is passed as L copies of the same reference by the caller, keeping the shared path
 * byte-identical).  `changeTimesAsc=[]` ⇒ one segment ⇒ BYTE-IDENTICAL to a single
 * `flowBranch(g,ageLo,ageHi,…,lambdaSky[0],…,migOutSky[0],GSky[0])` call.
 */
function flowBranchSky(
    g: number[], ageLo: number, ageHi: number, grid: BdmmEGrid,
    K: number, lambdaSky: number[][], muSky: number[][], psiSky: number[][], migOutSky: number[][], GSky: number[][][],
    changeTimesAsc: number[],
): number[] | null {
    if (ageHi <= ageLo) return g.slice();
    const bounds = [ageLo];
    for (const ct of changeTimesAsc) if (ct > ageLo && ct < ageHi) bounds.push(ct);
    bounds.push(ageHi);
    let cur = g.slice();
    for (let seg = 0; seg < bounds.length - 1; seg++) {
        const lo = bounds[seg], hi = bounds[seg + 1];
        const ell = intervalOf((lo + hi) / 2, changeTimesAsc);   // interval of this segment
        const res = flowBranch(cur, lo, hi, grid, K, lambdaSky[ell], muSky[ell], psiSky[ell], migOutSky[ell], GSky[ell]);
        if (res === null) return null;
        cur = res;
    }
    return cur;
}

/** Factor out `m = max_i |g_i|` from `g` in place; returns `log(m)` (0 if m ≤ 0 — a dead
 *  branch, left unscaled).  The mandatory log-rescale that keeps g from underflowing. */
function rescale(g: number[]): number {
    let m = 0;
    for (const x of g) { const a = Math.abs(x); if (a > m) m = a; }
    if (!(m > 0) || !Number.isFinite(m)) return 0;
    for (let i = 0; i < g.length; i++) g[i] /= m;
    return Util.log(m);
}

// ---------------------------------------------------------------------------
// The assembled multi-type density
// ---------------------------------------------------------------------------

interface BdmmEvent { node: Node; age: number; sample: boolean; }

/**
 * The origin-conditioned BDMM reconstructed-tree log-density (density only; WITHOUT the
 * parameter / root-age hyperpriors).  At K=1 (empty migration) bit-reduces to `bdskyLogDensity`.
 *
 * @param typeOf   maps each LEAF node to its observed type index [0,K) (v1: required for every
 *   leaf; from `leafDemes`, which throws on a missing annotation).
 * @param rho      per-type present-day sampling fractions (length K; default all 0 — serial).
 * @param conditionOnSampling  subtract log(1 − Σ_i π_i E_i(τ_origin)); default true.
 * @param originPrior  the origin type-prior π (length K); v1 default uniform 1/K.
 * @param subSteps  optional RK4 substep count for the E-grid (and, via `grid.h`, the g-flow);
 *   a coarser grid is cheaper (used by the DB test for BOTH sampler and IS reference — DB-exact
 *   since they share the density code).  Default = `bdmmEsystem`'s `nEvents`-derived resolution.
 * @param clampType  optional `node → type` map that CLAMPS the branching type of the given internal
 *   node(s): at that node's merge every type-component except the clamped one is zeroed, so the
 *   returned density is the joint marginal restricted to "node = that type" (Σ over all other typed
 *   histories).  Undefined (every production call) leaves the walk BIT-IDENTICAL — it is the
 *   independent, clamp-and-marginalise reference for {@link bdmmNodeTypePosteriors} (Z_i / Σ_j Z_j =
 *   the per-node type posterior).
 */
export function bdmmLogDensity(
    tree: Tree, nodeTimes: Map<Node, Real>, typeOf: Map<Node, number>,
    K: number, lambda: number[], mu: number[], psi: number[], migOffdiag: number[], rho: number[],
    conditionOnSampling: boolean, originPrior?: number[], subSteps?: number, clampType?: Map<Node, number>,
): Real {
    return bdmmLogDensitySkyline(
        tree, nodeTimes, typeOf, K, [], [lambda], [mu], [psi], migOffdiag, rho,
        conditionOnSampling, originPrior, subSteps, clampType);
}

/**
 * The per-interval-SKYLINE generalisation of {@link bdmmLogDensity}: per-type R_e (⇒ λ,μ,ψ) is
 * PIECEWISE-CONSTANT over L intervals `[α_ℓ,α_{ℓ+1}]` (α_0=0, α_L=root age), with the L−1 interior
 * boundaries `changeTimesAsc` (ascending; `[]` ⇒ L=1 ⇒ BYTE-IDENTICAL to `bdmmLogDensity`).  Each
 * event contributes λ_i / ψ_i at the interval containing its OWN age (`intervalOf(event age)`,
 * exactly as BDSKY \eqref{eq:bdskydensity} looks up per-interval rates), the E-system and the g-flow
 * integrate interval-by-interval (see {@link bdmmEsystemSkyline} / {@link flowBranchSky}).  Migration is
 * SHARED across intervals via `migOffdiag` UNLESS `migOffdiagSky` (length L) is supplied, in which case
 * δ, s and R_e may ALL be per-interval (`\secref{bdmmskyline}` skyline δ/s/migration).  `lambdaSky[ℓ][i]`
 * etc. are indexed [interval][type]; per-interval δ/s enter through `muSky`/`psiSky` (built upstream).
 * `migOffdiagSky` undefined ⇒ the shared `G` is reused for every interval ⇒ byte-identical.
 */
export function bdmmLogDensitySkyline(
    tree: Tree, nodeTimes: Map<Node, Real>, typeOf: Map<Node, number>,
    K: number, changeTimesAsc: number[], lambdaSky: number[][], muSky: number[][], psiSky: number[][],
    migOffdiag: number[], rho: number[],
    conditionOnSampling: boolean, originPrior?: number[], subSteps?: number, clampType?: Map<Node, number>,
    migOffdiagSky?: number[][],
): Real {
    if (K < 1) return -Infinity;
    const L = lambdaSky.length;
    if (L < 1 || muSky.length !== L || psiSky.length !== L) return -Infinity;
    if (changeTimesAsc.length !== L - 1) return -Infinity;
    for (let ell = 0; ell < L; ell++) {
        for (let i = 0; i < K; i++) {
            if (!(lambdaSky[ell][i] > 0) || !Number.isFinite(lambdaSky[ell][i])) return -Infinity;
            if (!(muSky[ell][i] >= 0) || !Number.isFinite(muSky[ell][i])) return -Infinity;
            if (!(psiSky[ell][i] >= 0) || !Number.isFinite(psiSky[ell][i])) return -Infinity;
        }
    }
    for (const m of migOffdiag) if (!(m >= 0) || !Number.isFinite(m)) return -Infinity;
    if (migOffdiagSky !== undefined) {
        if (migOffdiagSky.length !== L) return -Infinity;
        for (const row of migOffdiagSky) for (const m of row) if (!(m >= 0) || !Number.isFinite(m)) return -Infinity;
    }

    // --- Build the event timeline (samplings + coalescences), find root + origin age -------
    const events: BdmmEvent[] = [];
    let root: Node | undefined; let rootAge = -Infinity;
    let nLeaf = 0, nInternal = 0;
    for (const n of GetTreeNodes(tree)) {
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`bdmm: missing age for node ${n}`);
        if (degree(n, tree) <= 1) {
            nLeaf += 1;
            const ty = typeOf.get(n);
            if (ty === undefined || ty < 0 || ty >= K) throw new Error(`bdmm: leaf ${n} has no valid type (got ${ty}, K=${K})`);
            events.push({ node: n, age: t, sample: true });
        } else {
            nInternal += 1;
            events.push({ node: n, age: t, sample: false });
            if (t > rootAge) { rootAge = t; root = n; }
        }
    }
    if (root === undefined) return -Infinity;                    // need ≥1 coalescence
    if (nInternal !== nLeaf - 1) return -Infinity;               // binary reconstructed tree
    if (!(rootAge > 0) || !Number.isFinite(rootAge)) return -Infinity;

    // --- Integrate the E-system once over [0, rootAge] (skyline: interval-by-interval) -----
    const grid = bdmmEsystemSkyline(K, changeTimesAsc, lambdaSky, muSky, psiSky, migOffdiag, rho, rootAge, events.length, subSteps, migOffdiagSky);
    if (grid === null) return -Infinity;
    // Per-interval migration generators for the g-flow (shared `G` reused for all L intervals unless
    // `migOffdiagSky` overrides — the shared-migration path stays byte-identical).
    let GSky: number[][][];
    if (migOffdiagSky !== undefined) GSky = migOffdiagSky.map((m) => migrationGenerator(m, K));
    else { const G0 = migrationGenerator(migOffdiag, K); GSky = new Array<number[][]>(L).fill(G0); }
    const migOutSky: number[][] = GSky.map((G) => { const o = new Array<number>(K); for (let i = 0; i < K; i++) o[i] = -G[i][i]; return o; });

    // --- Sort events young→old; at ties a sampling precedes a coalescence ------------------
    events.sort((a, b) => (a.age - b.age) || (a.sample === b.sample ? 0 : a.sample ? -1 : 1));

    // --- Walk the timeline carrying a g-vector per extant lineage, log-rescaling as we go ---
    const g = new Map<Node, number[]>();          // node → g-vector at its CURRENT (last-processed) age
    const gAge = new Map<Node, number>();          // the age at which g.get(node) is valid
    const extant = new Set<Node>();
    let logD = 0;

    for (const ev of events) {
        if (ev.sample) {                            // leaf enters as a one-hot ψ_i at its sampling age
            const ty = typeOf.get(ev.node)!;
            const psi = psiSky[intervalOf(ev.age, changeTimesAsc)];   // ψ at the tip's interval
            const v = new Array<number>(K).fill(0);
            v[ty] = psi[ty];
            g.set(ev.node, v); gAge.set(ev.node, ev.age); extant.add(ev.node);
        } else {                                    // coalescence: flow both children up to this age, then merge
            const kids = Children(ev.node, tree, root);
            // Non-binary coalescence ⇒ out-of-support clean −∞ reject (Layer-2 backstop; the
            // `requiresBinaryTree` descriptor flag normalises the warm-start so this never fires
            // on a well-formed run — it guards a stray proposal instead of crashing the chain).
            if (kids.length !== 2) return -Infinity;
            const [c1, c2] = kids;
            const flowed: number[][] = [];
            for (const c of [c1, c2]) {
                const gc = g.get(c);
                const ac = gAge.get(c);
                if (gc === undefined || ac === undefined) throw new Error(`bdmm: child ${c} of node ${ev.node} not yet extant`);
                const fl = flowBranchSky(gc, ac, ev.age, grid, K, lambdaSky, muSky, psiSky, migOutSky, GSky, changeTimesAsc);
                if (fl === null) return -Infinity;
                logD += rescale(fl);                // carry each child's rescale offset into logD
                flowed.push(fl);
                extant.delete(c);
            }
            const lambda = lambdaSky[intervalOf(ev.age, changeTimesAsc)];   // λ at the coalescence interval
            const merged = new Array<number>(K);
            for (let i = 0; i < K; i++) merged[i] = lambda[i] * flowed[0][i] * flowed[1][i];   // same-type birth
            if (clampType !== undefined) {          // clamp-and-marginalise reference (default: no-op)
                const ct = clampType.get(ev.node);
                if (ct !== undefined) for (let i = 0; i < K; i++) if (i !== ct) merged[i] = 0;
            }
            logD += rescale(merged);                // rescale after the merge too
            g.set(ev.node, merged); gAge.set(ev.node, ev.age); extant.add(ev.node);
        }
    }

    // --- Origin: flow the root lineage from rootAge to the origin (= rootAge here) -----------
    // v1 uses origin = root age (the oldest internal node); the root lineage's g is already at
    // rootAge, so no extra flow is needed — the density is read straight off the root vector.
    if (extant.size !== 1) return -Infinity;
    const rootG = g.get(root)!;
    const pi = originPrior ?? new Array<number>(K).fill(1 / K);
    if (pi.length !== K) return -Infinity;

    // log P = logSumExp_i (log π_i + log g_root,i) + logD (the accumulated rescale offsets).
    const terms: number[] = [];
    for (let i = 0; i < K; i++) {
        if (!(pi[i] >= 0) || !Number.isFinite(pi[i])) return -Infinity;
        if (rootG[i] > 0 && pi[i] > 0) terms.push(Util.log(pi[i]) + Util.log(rootG[i]));
    }
    if (terms.length === 0) return -Infinity;
    let lp = logD + logSumExp(terms);

    // --- Condition on sampling ≥1 lineage: subtract log(1 − Σ_i π_i E_i(τ_origin)) ----------
    if (conditionOnSampling) {
        const Eorigin = eAt(grid, rootAge);
        let sumPiE = 0;
        for (let i = 0; i < K; i++) sumPiE += pi[i] * Eorigin[i];
        const oneMinus = 1 - sumPiE;
        if (!(oneMinus > 0) || !Number.isFinite(oneMinus)) return -Infinity;
        lp -= Util.log(oneMinus);
    }
    if (!Number.isFinite(lp)) return -Infinity;
    return lp;
}

// ---------------------------------------------------------------------------
// (3) Deterministic per-type prevalence / incidence trajectory (a READOUT — NOT
//     part of the density; the BDMM-Prime incidence/prevalence sibling of the
//     BDSIR / PhyDyn / growth-coalescent I(t) trajectory rendering)
// ---------------------------------------------------------------------------

/** One time-slice of the multi-type trajectory: the age (back from the most-recent tip, so
 *  age 0 = present) and the per-type prevalence + incidence vectors. */
export interface BdmmTrajectoryPoint {
    age: number;             // age back from the present (0 = present, originAge = origin)
    prevalence: number[];    // I_i(age): expected number infected of type i (length K)
    incidence: number[];     // λ_i·I_i(age): expected new-infection rate of type i (length K)
}

/**
 * The deterministic per-type PREVALENCE (and INCIDENCE) trajectory — the BDMM-Prime
 * incidence/prevalence readout, the multi-type sibling of the BDSIR / PhyDyn / growth-coalescent
 * I(t) rendering.  It is a pure READOUT of the already-sampled BDMM parameters (R_e→λ, δ→μ+ψ,
 * migration) — the density / sampler are UNCHANGED (DB-neutral).
 *
 * MODELLING CHOICE (deterministic expected-trajectory, matching the sibling I(t) renderers and
 * BDMM-Prime's "prevalence" convention).  The prevalence `I_i(t)` is the mean-field EXPECTED number
 * of infecteds of type i under the linear multi-type birth-death-migration process.  Forward in
 * time τ (τ=0 at the origin, τ=originAge at the present) it obeys
 *
 *     dI_i/dτ = (λ_i − μ_i − ψ_i)·I_i  +  Σ_{j≠i} (m_ji·I_j − m_ij·I_i)   =   [ diag(λ−μ−ψ) + Gᵀ ]·I,
 *
 * i.e. a per-type net birth-death rate `λ_i−μ_i−ψ_i = δ(R_e_i − 1)` (a lineage leaves the infected
 * pool at the becoming-uninfectious rate δ=μ+ψ, whether by recovery μ or sampling+removal ψ) PLUS
 * the migration flux.  The migration inflow into type i is `Σ_{j≠i} m_ji I_j` (rate FROM j INTO i)
 * — this uses the TRANSPOSE of the forward generator G (`(GᵀI)_i = Σ_j G[j][i] I_j`, G[i][j]=m_ij),
 * distinct from the density's g-system which flows the conditional likelihood with G directly.
 * Seed: at the origin one lineage exists, its type drawn from the origin type-prior π (v1 uniform
 * 1/K), so the EXPECTED seed is `I_i(0)=π_i`.  INCIDENCE (new infections per unit time) is the
 * birth flux `λ_i·I_i(t)`.  The age axis reports age = originAge − τ (present = 0).
 *
 * At K=1 (no migration) this reduces to the scalar birth-death exponential prevalence
 * `I(age) = exp(δ(R_e−1)·(originAge − age))` — the reduction gate.
 *
 * @param originAge  the origin age (v1: the root age — the oldest internal node).
 * @param originPrior  π (length K); v1 default uniform 1/K.
 * @param nPoints  number of age slices returned (ascending age; default 64).
 * @param subSteps  RK4 substeps for the forward solve (default max(400, 8·nPoints)).
 * @returns the ascending-age trajectory, or null on any non-finite / invalid input.
 */
export function bdmmPrevalenceTrajectory(
    K: number, lambda: number[], mu: number[], psi: number[], migOffdiag: number[],
    originAge: number, originPrior?: number[], nPoints = 64, subSteps?: number,
): BdmmTrajectoryPoint[] | null {
    if (K < 1 || !(originAge > 0) || !Number.isFinite(originAge) || nPoints < 2) return null;
    for (let i = 0; i < K; i++) {
        if (!Number.isFinite(lambda[i]) || !Number.isFinite(mu[i]) || !Number.isFinite(psi[i])) return null;
    }
    for (const m of migOffdiag) if (!(m >= 0) || !Number.isFinite(m)) return null;
    const pi = originPrior ?? new Array<number>(K).fill(1 / K);
    if (pi.length !== K) return null;
    for (const p of pi) if (!(p >= 0) || !Number.isFinite(p)) return null;

    const G = migrationGenerator(migOffdiag, K);
    const net = new Array<number>(K);
    for (let i = 0; i < K; i++) net[i] = lambda[i] - mu[i] - psi[i];   // δ(R_e_i − 1)

    // dI_i/dτ = net_i·I_i + (Gᵀ I)_i  (the migration inflow is the TRANSPOSE of G).
    const rhs = (I: number[], out: number[]): void => {
        for (let i = 0; i < K; i++) {
            let mig = 0;
            for (let j = 0; j < K; j++) mig += G[j][i] * I[j];        // (Gᵀ I)_i, includes G[i][i]·I_i (outflow)
            out[i] = net[i] * I[i] + mig;
        }
    };

    const M = subSteps ?? Math.max(400, 8 * nPoints);
    const h = originAge / M;
    const grid: number[][] = new Array<number[]>(M + 1);              // grid[k] = I(τ = k·h)
    let cur = pi.slice();
    grid[0] = cur.slice();
    const k1 = new Array<number>(K), k2 = new Array<number>(K), k3 = new Array<number>(K), k4 = new Array<number>(K);
    const tmp = new Array<number>(K);
    for (let k = 0; k < M; k++) {
        rhs(cur, k1);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + (h / 2) * k1[i];
        rhs(tmp, k2);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + (h / 2) * k2[i];
        rhs(tmp, k3);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + h * k3[i];
        rhs(tmp, k4);
        const next = new Array<number>(K);
        for (let i = 0; i < K; i++) {
            const v = cur[i] + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
            if (!Number.isFinite(v)) return null;
            next[i] = Math.max(0, v);                                 // prevalence stays non-negative
        }
        cur = next;
        grid[k + 1] = cur.slice();
    }

    // Sample nPoints ages ascending (age 0 = present = τ=originAge; age originAge = origin = τ=0).
    const out: BdmmTrajectoryPoint[] = [];
    for (let p = 0; p < nPoints; p++) {
        const age = (originAge * p) / (nPoints - 1);
        const tau = originAge - age;
        const x = tau / h;
        let lo = Math.floor(x); if (lo < 0) lo = 0; if (lo > M) lo = M;
        const hiIdx = Math.min(M, lo + 1);
        const frac = Math.min(1, Math.max(0, x - lo));
        const prevalence = new Array<number>(K), incidence = new Array<number>(K);
        for (let i = 0; i < K; i++) {
            const v = grid[lo][i] * (1 - frac) + grid[hiIdx][i] * frac;
            prevalence[i] = v;
            incidence[i] = lambda[i] * v;
        }
        out.push({ age, prevalence, incidence });
    }
    return out;
}

// ---------------------------------------------------------------------------
// (4) The OUTSIDE (rootward) pass — ancestral-type reconstruction (node-label)
// ---------------------------------------------------------------------------
//
// The INSIDE pass carries, up each extant branch, the K-vector conditional likelihood g_i(node)
// = density of the SUBTREE below `node` given the lineage there is type i.  The OUTSIDE pass carries
// the complementary K-vector h_i(node) = density of the REST of the tree (everything OUTSIDE node's
// clade) given the lineage at node is type i, and the per-node type posterior is the inside×outside
// product P(type=i | tree) ∝ g_i(node)·h_i(node), normalised over i (Felsenstein inside-outside on
// the BD-migration process — the BDMM analog of MASCOT/Lemey ancestral-state reconstruction).
//
// Derivation of the h-flow.  Along a branch the inside vector evolves as dg/dage = A(age) g with
//   A_ii = 2λ_i E_i(age) − (λ_i+μ_i+ψ_i+migOut_i),   A_ij = m_ij = G[i][j]  (i≠j),
// i.e. exactly `gRHS`.  The total density Z = Σ_i h_i(age)·ĝ_i(age) must be CONSTANT along the branch
// (it is the whole-tree density however we cut the branch), where ĝ(age)=Φ(age,ageₙ)g(node) is g
// flowed up to `age`.  d/dage[hᵀĝ]=0 with dĝ/dage=Aĝ forces dh/dage = −Aᵀh, integrated DOWNWARD in
// age (from parent age to child age).  The transpose swaps the migration direction (m_ji, the
// MASCOT-style backward propagation): (Aᵀh)_i = A_ii h_i + Σ_{j≠i} G[j][i] h_j.
//
// Messages at a branching node p (children n,s; branching type k shared, same-type birth):
//   g_k(p) = λ_k·Ĝ_{n,k}·Ĝ_{s,k}   (Ĝ = child g flowed up to age_p);  the outside message entering
//   n's branch at age_p is  m^n_k = h_k(p)·λ_k·Ĝ_{s,k}  (outside-of-p × birth × the SIBLING subtree),
// which flowed down to age_n gives h(n).  Rescaling any vector by a positive scalar cancels in the
// per-node normalisation, so no cross-node offset bookkeeping is needed (unlike the density itself).

/** Flow the outside vector `h` DOWN a branch from `ageHi` to `ageLo` (ageLo < ageHi) with RK4 on the
 *  transpose flow `dh/dage = −Aᵀ(age) h` (age decreasing).  Uses the same E-grid + step resolution as
 *  `flowBranch`.  Returns null on non-finite. */
function flowBranchDown(
    h: number[], ageHi: number, ageLo: number, grid: BdmmEGrid,
    K: number, lambda: number[], mu: number[], psi: number[], migOut: number[], G: number[][],
): number[] | null {
    const w = ageHi - ageLo;
    if (w <= 0) return h.slice();
    const steps = Math.max(1, Math.ceil(w / grid.h));
    const hstep = w / steps;
    // dh_i/dage = −[ (2λ_iE_i − (λ_i+μ_i+ψ_i+migOut_i))·h_i + Σ_{j≠i} G[j][i]·h_j ]   (Aᵀ, transpose)
    const rhs = (hv: number[], out: number[], Eage: number[]): void => {
        for (let i = 0; i < K; i++) {
            const diag = 2 * lambda[i] * Eage[i] - (lambda[i] + mu[i] + psi[i] + migOut[i]);
            let migInT = 0;
            for (let j = 0; j < K; j++) if (j !== i) migInT += G[j][i] * hv[j];   // TRANSPOSE: m_ji = G[j][i]
            out[i] = -(diag * hv[i] + migInT);
        }
    };
    let cur = h.slice();
    const k1 = new Array<number>(K), k2 = new Array<number>(K), k3 = new Array<number>(K), k4 = new Array<number>(K);
    const tmp = new Array<number>(K);
    for (let s = 0; s < steps; s++) {
        const a0 = ageHi - s * hstep;             // decreasing age
        const E0 = eAt(grid, a0);
        const Ehalf = eAt(grid, a0 - hstep / 2);
        const E1 = eAt(grid, a0 - hstep);
        const d = -hstep;                          // Δage per RK4 step (negative)
        rhs(cur, k1, E0);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + (d / 2) * k1[i];
        rhs(tmp, k2, Ehalf);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + (d / 2) * k2[i];
        rhs(tmp, k3, Ehalf);
        for (let i = 0; i < K; i++) tmp[i] = cur[i] + d * k3[i];
        rhs(tmp, k4, E1);
        const next = new Array<number>(K);
        for (let i = 0; i < K; i++) {
            const v = cur[i] + (d / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
            if (!Number.isFinite(v)) return null;
            next[i] = v;
        }
        cur = next;
    }
    return cur;
}

/** Normalise a non-negative vector to sum 1 (uniform fallback on a degenerate ≤0 sum). */
function normaliseVec(v: number[]): number[] {
    let sum = 0;
    for (const x of v) sum += x > 0 ? x : 0;
    const K = v.length;
    if (!(sum > 0) || !Number.isFinite(sum)) return new Array<number>(K).fill(1 / K);
    return v.map((x) => (x > 0 ? x / sum : 0));
}

/** The result of {@link bdmmNodeTypePosteriors}: a per-INTERNAL-node type posterior (length-K,
 *  summing to 1), the child→parent map (for keying a branch report), and the root node id. */
export interface BdmmNodePosteriors {
    posteriors: Map<Node, number[]>;   // internal node → P(type=i | tree, params), length K, Σ=1
    parentOf: Map<Node, Node>;         // internal node → its parent internal node (root absent)
    root: Node;                        // -1 when the tree has no coalescence / invalid
}

/**
 * The BDMM ancestral-type reconstruction: run the INSIDE g-pass (reusing `bdmmEsystem`/`flowBranch`
 * verbatim, storing per-node g + per-child flowed-up ĝ), then the OUTSIDE h-pass, and read off the
 * per-internal-node type posterior `P(type=i)∝ g_i·h_i`.  DENSITY-NEUTRAL: a pure readout that does
 * not touch `bdmmLogDensity` (whose numbers the DB gate pins).  Leaf types are OBSERVED (a leaf
 * posterior is a trivial one-hot), so only internal nodes are reported.  Params/args mirror
 * `bdmmLogDensity` (build λ,μ,ψ from R_e/δ/s upstream). */
export function bdmmNodeTypePosteriors(
    tree: Tree, nodeTimes: Map<Node, Real>, typeOf: Map<Node, number>,
    K: number, lambda: number[], mu: number[], psi: number[], migOffdiag: number[], rho: number[],
    originPrior?: number[], subSteps?: number,
): BdmmNodePosteriors {
    const empty: BdmmNodePosteriors = { posteriors: new Map(), parentOf: new Map(), root: -1 };
    if (K < 1) return empty;

    // --- Event timeline + root (mirrors bdmmLogDensity) ------------------------------------------
    const events: BdmmEvent[] = [];
    let root: Node | undefined; let rootAge = -Infinity; let nLeaf = 0, nInternal = 0;
    for (const n of GetTreeNodes(tree)) {
        const t = nodeTimes.get(n);
        if (t === undefined) return empty;
        if (degree(n, tree) <= 1) {
            nLeaf += 1;
            const ty = typeOf.get(n);
            if (ty === undefined || ty < 0 || ty >= K) return empty;
            events.push({ node: n, age: t, sample: true });
        } else {
            nInternal += 1;
            events.push({ node: n, age: t, sample: false });
            if (t > rootAge) { rootAge = t; root = n; }
        }
    }
    if (root === undefined || nInternal !== nLeaf - 1 || !(rootAge > 0) || !Number.isFinite(rootAge)) return empty;

    const grid = bdmmEsystem(K, lambda, mu, psi, migOffdiag, rho, rootAge, events.length, subSteps);
    if (grid === null) return empty;
    const G = migrationGenerator(migOffdiag, K);
    const migOut = new Array<number>(K);
    for (let i = 0; i < K; i++) migOut[i] = -G[i][i];

    events.sort((a, b) => (a.age - b.age) || (a.sample === b.sample ? 0 : a.sample ? -1 : 1));

    // --- INSIDE pass (young→old), storing g(node) + per-child ĝ flowed up to the parent age -------
    const g = new Map<Node, number[]>();          // node → g-vector at its own age
    const gAge = new Map<Node, number>();
    const gUp = new Map<Node, number[]>();          // child → its g flowed up to the parent's age
    const parentOf = new Map<Node, Node>();
    const extant = new Set<Node>();
    for (const ev of events) {
        if (ev.sample) {
            const ty = typeOf.get(ev.node)!;
            const v = new Array<number>(K).fill(0); v[ty] = psi[ty];
            g.set(ev.node, v); gAge.set(ev.node, ev.age); extant.add(ev.node);
        } else {
            const kids = Children(ev.node, tree, root);
            if (kids.length !== 2) return empty;
            const flowed: number[][] = [];
            for (const c of kids) {
                const gc = g.get(c), ac = gAge.get(c);
                if (gc === undefined || ac === undefined) return empty;
                const fl = flowBranch(gc, ac, ev.age, grid, K, lambda, mu, psi, migOut, G);
                if (fl === null) return empty;
                rescale(fl);                        // uniform scale (cancels in the per-node posterior)
                gUp.set(c, fl); parentOf.set(c, ev.node);
                flowed.push(fl); extant.delete(c);
            }
            const merged = new Array<number>(K);
            for (let i = 0; i < K; i++) merged[i] = lambda[i] * flowed[0][i] * flowed[1][i];
            rescale(merged);
            g.set(ev.node, merged); gAge.set(ev.node, ev.age); extant.add(ev.node);
        }
    }

    // --- OUTSIDE pass (old→young): h(root)=π, then push messages down to the children -------------
    const pi = originPrior ?? new Array<number>(K).fill(1 / K);
    const h = new Map<Node, number[]>();
    h.set(root, pi.slice());
    const posteriors = new Map<Node, number[]>();
    const internalDesc = events.filter((e) => !e.sample).sort((a, b) => b.age - a.age);   // oldest first
    for (const ev of internalDesc) {
        const p = ev.node;
        const hp = h.get(p);
        if (hp === undefined) continue;             // unreachable (parent processed first)
        const gp = g.get(p)!;
        const post = new Array<number>(K);
        for (let i = 0; i < K; i++) post[i] = gp[i] * hp[i];
        posteriors.set(p, normaliseVec(post));

        const kids = Children(p, tree, root);
        if (kids.length !== 2) continue;
        const [c0, c1] = kids;
        const gUp0 = gUp.get(c0)!, gUp1 = gUp.get(c1)!;   // each child's ĝ flowed up to age_p
        const childInfo: [Node, number[]][] = [[c0, gUp1], [c1, gUp0]];   // child, SIBLING's ĝ
        for (const [child, sibUp] of childInfo) {
            if (degree(child, tree) <= 1) continue;  // leaf child: type observed, no h needed
            const msg = new Array<number>(K);
            for (let i = 0; i < K; i++) msg[i] = hp[i] * lambda[i] * sibUp[i];
            rescale(msg);
            const hc = flowBranchDown(msg, ev.age, gAge.get(child)!, grid, K, lambda, mu, psi, migOut, G);
            if (hc === null) continue;
            rescale(hc);
            h.set(child, hc);
        }
    }
    return { posteriors, parentOf, root };
}

/**
 * State-level BDMM ancestral-type reconstruction: read the `bdmm.*` slots + node times off a
 * `{history, extra}` sample, build λ,μ,ψ from R_e/δ/s, and return the per-BRANCH type posterior
 * (branch = parent→child, keyed by `BranchKey`).  The ROOT (no parent branch) is keyed by its
 * SELF-branch `makeBranchKey(root,root)`.  The value is the length-K posterior vector; the report
 * layer slices one component per type.  Empty map when the state is not a valid Mode-2 BDMM state. */
export function bdmmAncestralTypePosteriorsFromState(
    history: History, extra: Map<string, StateSlot>, types: string[],
    opts: { annotationKind?: string; samplingFraction?: number[]; originPrior?: number[]; subSteps?: number } = {},
): Map<BranchKey, number[]> {
    const K = types.length;
    const out = new Map<BranchKey, number[]>();
    if (K < 1) return out;
    const nodeTimes = nodeTimesFromState(extra);
    if (nodeTimes === undefined) return out;
    const rd = (slot: string): Real[] | undefined => { const sl = extra.get(slot); return sl ? (sl.value as Real[]) : undefined; };
    const reArr = rd(RE_SLOT), deltaArr = rd(DELTA_SLOT), sArr = rd(S_SLOT);
    if (reArr === undefined || deltaArr === undefined || sArr === undefined) return out;
    // Ancestral reconstruction is L=1 only: a length-L·K skyline Re (L>1) self-guards to empty here
    // (skyline ancestral is a named deferred increment); the constant-Re (length K) path is unchanged.
    if (reArr.length !== K) return out;
    const nOff = K * (K - 1);
    const mig = nOff > 0 ? (rd(MIG_SLOT) ?? new Array<number>(nOff).fill(0)) : [];
    if (mig.length !== nOff) return out;
    const delta = deltaArr[0], s = sArr[0];
    if (!(delta > 0) || !(s > 0) || !(s < 1)) return out;
    const lambda: number[] = [], mu: number[] = [], psi: number[] = [];
    for (let i = 0; i < K; i++) {
        if (!(reArr[i] > 0) || !Number.isFinite(reArr[i])) return out;
        const q = lambdaMuPsiFromReDeltaS(reArr[i], delta, s);
        lambda.push(q.lambda); mu.push(q.mu); psi.push(q.psi);
    }
    const rho = opts.samplingFraction ?? new Array<number>(K).fill(0);
    let typeOf: Map<Node, number>;
    try { typeOf = readTypes(history, opts.annotationKind ?? 'phylogeography.deme', types); } catch { return out; }
    const { posteriors, parentOf, root } = bdmmNodeTypePosteriors(
        history.tree, nodeTimes, typeOf, K, lambda, mu, psi, mig, rho, opts.originPrior, opts.subSteps);
    if (root < 0) return out;
    for (const [node, post] of posteriors) {
        const p = parentOf.get(node);
        const bk = p === undefined ? makeBranchKey(node, node) : makeBranchKey(p, node);
        out.set(bk, post);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Tree stats (rootAge + extant/serial split) — reuses the BDSKY convention
// ---------------------------------------------------------------------------

/** Number of tree events (samplings + coalescences) and the root age, for the E-grid
 *  resolution.  Tips are degree ≤ 1; the root is the oldest internal node. */
function bdmmEventCount(tree: Tree, nodeTimes: Map<Node, Real>): { nEvents: number; rootAge: Real } {
    let nEvents = 0, rootAge = 0;
    for (const n of GetTreeNodes(tree)) {
        nEvents += 1;
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`bdmm: missing age for node ${n}`);
        if (degree(n, tree) > 1 && t > rootAge) rootAge = t;
    }
    return { nEvents, rootAge };
}

// ---------------------------------------------------------------------------
// Parameter Metropolis slides (Re-vector, δ, s) — cloned from BDSKY's slide shapes
// ---------------------------------------------------------------------------

function readArray(state: ChainState, slot: string): Real[] | undefined {
    const s = state.extra.get(slot);
    return s ? (s.value as Real[]) : undefined;
}

/** Standard normal from two uniforms (Box–Muller). */
function stdNormal(rng: RandomNumberGenerator): Real {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** Per-(interval,type) multiplicative (log-space) RW MH on the skyline `R_e`: picks a
 *  uniform-random element of the length-L·K vector each proposal and slides it.  Returns the
 *  multiplicative Hastings ratio.  (Clone of `bdsky.ReSlideOperator` pointed at `bdmm.Re`; at
 *  L=1 it is the per-type slide.) */
class ReSlideOperator implements Move {
    readonly name = 'bdmm.ReSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(private readonly len: number, private readonly initial: Real, weight: Real, initialSigma: Real) {
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: `Per-(interval,type) multiplicative log-space random-walk Metropolis slide on the '${RE_SLOT}' skyline vector.`,
            owner: 'bdmm', specRef: '\\secref{bdmmskyline}',
        });
    }
    /** Explicit adaptation state (the `logSigma` step size) — checkpoint-serializable, not buried in a closure. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const arr = readArray(state, RE_SLOT) ?? new Array<Real>(this.len).fill(this.initial);
        const i = Math.min(arr.length - 1, Math.floor(rng() * arr.length));
        const re = arr[i];
        const reNew = re * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        const next = arr.slice(); next[i] = reNew;
        const patched = new Map(state.extra);
        patched.set(RE_SLOT, { kind: 'RealArray', value: next });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(reNew) - Util.log(re) };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/** Multiplicative log-space RW MH on the becoming-uninfectious rate `δ` (>0).  `len` is the number
 *  of skyline intervals: at `len===1` (the default, shared δ) a single scalar is slid and NO extra
 *  rng is drawn — byte-identical to the pre-skyline operator; at `len>1` (--bdmm-skyline-delta) it
 *  picks a uniform-random interval to slide. */
class DeltaSlideOperator implements Move {
    readonly name = 'bdmm.deltaSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(private readonly initial: Real, weight: Real, initialSigma: Real, private readonly len: number = 1) {
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: `Multiplicative log-space random-walk Metropolis slide on the '${DELTA_SLOT}' rate (one skyline interval per proposal when --bdmm-skyline-delta).`,
            owner: 'bdmm', specRef: '\\secref{bdmm}',
        });
    }
    /** Explicit adaptation state (the `logSigma` step size) — checkpoint-serializable, not buried in a closure. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const arr = readArray(state, DELTA_SLOT) ?? new Array<Real>(this.len).fill(this.initial);
        const i = this.len === 1 ? 0 : Math.min(arr.length - 1, Math.floor(rng() * arr.length));   // len 1 ⇒ no extra rng
        const d = arr[i];
        const dNew = d * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        const next = arr.slice(); next[i] = dNew;
        const patched = new Map(state.extra);
        patched.set(DELTA_SLOT, { kind: 'RealArray', value: next });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(dNew) - Util.log(d) };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/** Logit-space RW MH on the sampling proportion `s ∈ (0,1)`.  `len` is the number of skyline
 *  intervals: at `len===1` (default, shared s) a single scalar is slid with NO extra rng —
 *  byte-identical to the pre-skyline operator; at `len>1` (--bdmm-skyline-s) it picks a
 *  uniform-random interval. */
class SamplingProportionSlideOperator implements Move {
    readonly name = 'bdmm.sSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(private readonly initial: Real, weight: Real, initialSigma: Real, private readonly len: number = 1) {
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: `Logit-space random-walk Metropolis slide on the '${S_SLOT}' sampling proportion (one skyline interval per proposal when --bdmm-skyline-s).`,
            owner: 'bdmm', specRef: '\\secref{bdmm}',
        });
    }
    /** Explicit adaptation state (the `logSigma` step size) — checkpoint-serializable, not buried in a closure. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const arr = readArray(state, S_SLOT) ?? new Array<Real>(this.len).fill(this.initial);
        const i = this.len === 1 ? 0 : Math.min(arr.length - 1, Math.floor(rng() * arr.length));   // len 1 ⇒ no extra rng
        const s = arr[i];
        if (!(s > 0) || !(s < 1)) return { proposed: { history: state.history, extra: state.extra }, logHR: -Infinity };
        const y = Util.log(s / (1 - s));
        const yNew = y + Util.exp(this.logSigma) * stdNormal(rng);
        const sNew = 1 / (1 + Util.exp(-yNew));
        const next = arr.slice(); next[i] = sNew;
        const patched = new Map(state.extra);
        patched.set(S_SLOT, { kind: 'RealArray', value: next });
        const logHR = Util.log(sNew * (1 - sNew)) - Util.log(s * (1 - s));
        return { proposed: { history: state.history, extra: patched }, logHR };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/** Dirichlet random-walk Metropolis slide on the origin type-frequency simplex `π` (`bdmm.originFreq`,
 *  length K, opt-in `--bdmm-origin-freq`).  Proposes `π' ~ Dir(conc·π)`; the Hastings ratio is the
 *  Dirichlet-proposal ratio `q(π|π')/q(π'|π)` (the `cat.profileSlide` pattern).  `conc` is adapted
 *  during burn-in (raised when acceptance is too low ⇒ smaller steps). */
class OriginFreqDirichletSlide implements Move {
    readonly name = 'bdmm.originFreqSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private conc: Real;
    private readonly targetRate = 0.30;
    constructor(private readonly K: number, weight: Real, initialConc: Real) {
        this.weight = weight; this.conc = initialConc;
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: `Dirichlet random-walk Metropolis slide on the '${ORIGINFREQ_SLOT}' origin type-frequency simplex π.`,
            owner: 'bdmm', specRef: '\\secref{bdmm}',
        });
    }
    /** Explicit adaptation state (the proposal concentration) — checkpoint-serializable. */
    serializeState(): { conc: number } { return { conc: this.conc }; }
    restoreState(state: unknown): void { this.conc = (state as { conc: number }).conc; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const piOld = readArray(state, ORIGINFREQ_SLOT) ?? new Array<Real>(this.K).fill(1 / this.K);
        if (piOld.length !== this.K) return { proposed: state, logHR: -Infinity };
        const alphaFwd = piOld.map((p) => this.conc * p);
        const piNew = sampleDirichlet(alphaFwd, rng);
        const alphaRev = piNew.map((p) => this.conc * p);
        const logHR = logDirichletDensity(piOld, alphaRev) - logDirichletDensity(piNew, alphaFwd);
        if (!Number.isFinite(logHR)) return { proposed: state, logHR: -Infinity };   // near-degenerate ⇒ clean self-reject
        const patched = new Map(state.extra);
        patched.set(ORIGINFREQ_SLOT, { kind: 'RealArray', value: piNew });
        return { proposed: { history: state.history, extra: patched }, logHR };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        // Raise concentration (smaller steps) when acceptance is below target; lower it when above.
        this.conc = Math.min(1e6, Math.max(1, this.conc * Util.exp(this.targetRate - args.acceptanceRate)));
    }
}

// ---------------------------------------------------------------------------
// Priors
// ---------------------------------------------------------------------------

/** LogNormal(logMean, logSd) log-density at x>0. */
function logNormalLogPdf(x: Real, logMean: Real, logSd: Real): Real {
    if (!(x > 0)) return -Infinity;
    const lx = Util.log(x);
    return -Util.log(x) - Util.log(logSd) - 0.5 * Util.log(2 * Math.PI) - ((lx - logMean) * (lx - logMean)) / (2 * logSd * logSd);
}

/** log prior on the migration rates: `m_ij ~ Exp(migPriorRate)` iid. */
function migLogPrior(migOffdiag: number[], migPriorRate: number): Real {
    let lp = 0;
    for (const m of migOffdiag) { if (m < 0 || !Number.isFinite(m)) return -Infinity; lp += Util.log(migPriorRate) - migPriorRate * m; }
    return lp;
}

/** log prior on the origin type-frequency simplex: `π ~ Dirichlet(α·1_K)` (α=1 ⇒ flat over the
 *  simplex ⇒ a constant that cancels in every MH ratio; α>1 concentrates toward uniform). */
function originFreqLogPrior(pi: number[], alpha: number): Real {
    return logDirichletDensity(pi, new Array<number>(pi.length).fill(alpha));
}

// ---------------------------------------------------------------------------
// The terms
// ---------------------------------------------------------------------------

export interface BdmmOpts {
    /** The K type labels, in the order Re / migration index them.  Leaf types come from the
     *  leaf annotation `annotationKind` mapped through these labels. */
    types: string[];
    /** Leaf-annotation kind holding the type (default `'phylogeography.deme'`). */
    annotationKind?: string;
    /** Number of equidistant per-type R_e SKYLINE intervals L (default 1 ⇒ constant-in-time R_e,
     *  byte-identical to the pre-skyline BDMM).  Ignored if `changeTimes` given. */
    intervals?: number;
    /** Explicit absolute interior change-times (length L−1, ascending); overrides the equidistant
     *  scheme with FIXED boundaries (L = changeTimes.length + 1). */
    changeTimes?: number[];
    /** Per-type present-day sampling fraction ρ_i ∈ [0,1] (default 0 each — serial). */
    samplingFraction?: number[];
    /** Condition on sampling ≥1 lineage (default true). */
    conditionOnSampling?: boolean;
    /** LogNormal prior on each per-type `R_e`: log-mean (default 0 ⇒ median 1). */
    rePriorLogMean?: Real;
    /** LogNormal prior on each per-type `R_e`: log-sd (default 1). */
    rePriorLogSd?: Real;
    /** Rate of the Exponential prior on δ (default 1). */
    deltaPriorRate?: Real;
    /** Rate of the Exponential prior on each migration rate (default 1). */
    migPriorRate?: Real;
    /** Rate of the Exponential prior on the root age (default 1). */
    rootAgePriorRate?: Real;
    /** Skyline δ: make the becoming-uninfectious rate PIECEWISE-CONSTANT over the L intervals
     *  (`bdmm.delta` becomes length L).  Default false ⇒ one shared δ (byte-identical). */
    skylineDelta?: boolean;
    /** Skyline s: make the sampling proportion PIECEWISE-CONSTANT over the L intervals
     *  (`bdmm.s` becomes length L).  Default false ⇒ one shared s (byte-identical). */
    skylineS?: boolean;
    /** Skyline migration: make the forward migration matrix PIECEWISE-CONSTANT over the L intervals
     *  (`bdmm.migration` becomes length L·K(K−1), interval-major).  Default false ⇒ shared (byte-identical). */
    skylineMig?: boolean;
    /** Sample the origin type-frequency vector `π` (`bdmm.originFreq`, a K-simplex, Dirichlet prior)
     *  instead of a fixed uniform π=1/K.  Default false ⇒ uniform (byte-identical).  Meaningful only K≥2. */
    sampleOriginFreq?: boolean;
    /** Concentration α of the `Dirichlet(α·1_K)` prior on the sampled origin-frequency vector (default 1 = flat). */
    originFreqPriorAlpha?: Real;
    /** Move weight of the origin-frequency Dirichlet slide (default 1). */
    originFreqWeight?: Real;
    /** Initial concentration of the origin-frequency Dirichlet-RW proposal (default 200; adapted). */
    originFreqConc?: Real;
    /** Initial `R_e` for all types (default 1). */
    initialRe?: Real;
    /** Initial δ (default 1). */
    initialDelta?: Real;
    /** Initial s (default 0.5). */
    initialS?: Real;
    /** Move weights (default 1 each). */
    reWeight?: Real; deltaWeight?: Real; sWeight?: Real; migWeight?: Real;
    /** Initial RW step σ for the scalar slides (default 0.3; adapted during burn-in). */
    initialSigma?: Real;
    /** Migration-slide step σ (default 0.4). */
    migSigma?: Real;
    /** RK4 substep override for the E-grid / g-flow (default = the `nEvents`-derived resolution;
     *  a coarser value speeds a DB test that uses the SAME override for its IS reference). */
    subSteps?: number;
}

/** Read the per-leaf type index (reuses MASCOT's `leafDemes`; throws on a missing annotation). */
function readTypes(history: History, kind: string, types: string[]): Map<Node, number> {
    return leafDemes(history, kind, types);
}

/** The number of R_e skyline intervals L (explicit `changeTimes` ⇒ L−1 boundaries; else
 *  `intervals`; DEFAULT 1 = constant-in-time R_e, byte-identical to the pre-skyline BDMM). */
function resolveIntervalCount(opts: BdmmOpts): number {
    if (opts.changeTimes && opts.changeTimes.length > 0) return opts.changeTimes.length + 1;
    return opts.intervals ?? 1;
}

/** Resolve the L−1 interior change-times: fixed explicit boundaries, or equidistant over the
 *  CURRENT root age (dynamic — RECOMPUTED every logProb, never memoised, so the grid always
 *  reflects the live root; a stale grid would break detailed balance under time moves).  `[]` at L=1. */
function resolveChangeTimes(opts: BdmmOpts, L: number, rootAge: Real): number[] {
    if (opts.changeTimes && opts.changeTimes.length > 0) return opts.changeTimes;
    return equidistantChangeTimes(rootAge, L);
}

/** BDMM with KNOWN (fixed) per-type `R_e`, shared `δ`, `s`, and off-diagonal migration — the
 *  clean fixed-parameter target for the reduction / DB tests (mirrors `bdskyTermFixed`). */
export function bdmmTermFixed(
    types: string[], Re: number[], delta: Real, s: Real, migOffdiag: number[],
    opts: { annotationKind?: string; samplingFraction?: number[]; conditionOnSampling?: boolean; rootAgePriorRate?: Real; originPrior?: number[]; subSteps?: number } = {},
): LogTargetTerm {
    const K = types.length;
    const kind = opts.annotationKind ?? 'phylogeography.deme';
    const rho = opts.samplingFraction ?? new Array<number>(K).fill(0);
    const cond = opts.conditionOnSampling ?? true;
    const rootRate = opts.rootAgePriorRate ?? 1;
    return {
        name: 'bdmmFixed',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('bdmmFixed requires Mode 2 (tree.nodeTimes)');
            const typeOf = readTypes(state.history, kind, types);
            const lambda: number[] = [], mu: number[] = [], psi: number[] = [];
            for (let i = 0; i < K; i++) {
                const q = lambdaMuPsiFromReDeltaS(Re[i], delta, s);
                lambda.push(q.lambda); mu.push(q.mu); psi.push(q.psi);
            }
            const { rootAge } = bdmmEventCount(state.history.tree, nodeTimes);
            return bdmmLogDensity(state.history.tree, nodeTimes, typeOf, K, lambda, mu, psi, migOffdiag, rho, cond, opts.originPrior, opts.subSteps)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The multi-type birth-death-migration tree-prior term (P2 BDMM). */
export function bdmmTerm(opts: BdmmOpts): LogTargetTerm {
    const types = opts.types;
    const K = types.length;
    if (!(K >= 1)) throw new Error(`bdmmTerm: need >= 1 type, got ${K}`);
    const kind = opts.annotationKind ?? 'phylogeography.deme';
    const nOff = K * (K - 1);
    const rho = opts.samplingFraction ?? new Array<number>(K).fill(0);
    if (rho.length !== K) throw new Error(`bdmmTerm: samplingFraction must have length K=${K}, got ${rho.length}`);
    for (const r of rho) if (!(r >= 0) || !(r <= 1)) throw new Error(`bdmmTerm: each samplingFraction must be in [0,1], got ${r}`);
    const cond = opts.conditionOnSampling ?? true;
    const reLogMean = opts.rePriorLogMean ?? 0;
    const reLogSd = opts.rePriorLogSd ?? 1;
    const deltaRate = opts.deltaPriorRate ?? 1;
    const migRate = opts.migPriorRate ?? 1;
    const rootRate = opts.rootAgePriorRate ?? 1;
    const initialRe = opts.initialRe ?? 1;
    const initialDelta = opts.initialDelta ?? 1;
    const initialS = opts.initialS ?? 0.5;
    const initialSigma = opts.initialSigma ?? 0.3;
    const migSigma = opts.migSigma ?? 0.4;
    const subSteps = opts.subSteps;
    const L = resolveIntervalCount(opts);                  // R_e skyline interval count (default 1)
    if (!(L >= 1)) throw new Error(`bdmmTerm: intervals must be >= 1, got ${L}`);
    if (!(reLogSd > 0)) throw new Error(`bdmmTerm: rePriorLogSd must be positive, got ${reLogSd}`);
    if (!(deltaRate > 0) || !Number.isFinite(deltaRate)) throw new Error(`bdmmTerm: deltaPriorRate must be positive finite, got ${deltaRate}`);
    if (!(migRate > 0) || !Number.isFinite(migRate)) throw new Error(`bdmmTerm: migPriorRate must be positive finite, got ${migRate}`);
    if (opts.changeTimes) {
        const ct = opts.changeTimes;
        for (let i = 1; i < ct.length; i++) if (!(ct[i] > ct[i - 1])) throw new Error('bdmmTerm: changeTimes must be strictly ascending positive');
        if (ct.length > 0 && !(ct[0] > 0)) throw new Error('bdmmTerm: changeTimes must be positive');
    }
    // Per-axis skyline switches (default OFF ⇒ one shared value ⇒ byte-identical to the pre-skyline term).
    const skylineDelta = !!opts.skylineDelta;
    const skylineS = !!opts.skylineS;
    const skylineMig = !!opts.skylineMig && nOff > 0;
    const reLen = L * K;                                    // the `bdmm.Re` slot is length L·K (interval-major)
    const deltaLen = skylineDelta ? L : 1;                 // `bdmm.delta` length (L when skyline)
    const sLen = skylineS ? L : 1;                         // `bdmm.s` length
    const migLen = skylineMig ? L * nOff : nOff;           // `bdmm.migration` length (L·K(K−1) when skyline)
    // Origin-frequency sampling: only meaningful with ≥2 types (K=1 ⇒ π≡[1]).
    const doOriginFreq = !!opts.sampleOriginFreq && K >= 2;
    const originFreqAlpha = opts.originFreqPriorAlpha ?? 1;
    const originFreqConc = opts.originFreqConc ?? 200;
    if (!(originFreqAlpha > 0) || !Number.isFinite(originFreqAlpha)) throw new Error(`bdmmTerm: originFreqPriorAlpha must be positive finite, got ${originFreqAlpha}`);

    const schema: { slotName: string; kind: 'RealArray' }[] = [
        { slotName: RE_SLOT, kind: 'RealArray' },
        { slotName: DELTA_SLOT, kind: 'RealArray' },
        { slotName: S_SLOT, kind: 'RealArray' },
    ];
    if (nOff > 0) schema.push({ slotName: MIG_SLOT, kind: 'RealArray' });
    if (doOriginFreq) schema.push({ slotName: ORIGINFREQ_SLOT, kind: 'RealArray' });

    const operators: Operator[] = [
        new ReSlideOperator(reLen, initialRe, opts.reWeight ?? 1, initialSigma),
        new DeltaSlideOperator(initialDelta, opts.deltaWeight ?? 1, initialSigma, deltaLen),
        new SamplingProportionSlideOperator(initialS, opts.sWeight ?? 1, initialSigma, sLen),
    ];
    if (nOff > 0) operators.push(new PositiveVectorSlide('bdmm.migSlide', MIG_SLOT, migSigma, opts.migWeight ?? 1));
    if (doOriginFreq) operators.push(new OriginFreqDirichletSlide(K, opts.originFreqWeight ?? 1, originFreqConc));

    return {
        name: `bdmm[${kind}]`,
        stateSchema: schema,
        requiredConstraints: {},
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const reArr = readArray(state, RE_SLOT);
            const deltaArr = readArray(state, DELTA_SLOT);
            const sArr = readArray(state, S_SLOT);
            if (reArr === undefined) throw new Error('bdmm: bdmm.Re slot absent');
            if (deltaArr === undefined) throw new Error('bdmm: bdmm.delta slot absent');
            if (sArr === undefined) throw new Error('bdmm: bdmm.s slot absent');
            const mig = nOff > 0 ? (readArray(state, MIG_SLOT) ?? new Array<number>(migLen).fill(0)) : [];
            if (reArr.length !== reLen) return -Infinity;   // length L·K (interval-major)
            if (mig.length !== migLen) return -Infinity;    // K(K−1), or L·K(K−1) when skyline
            if (deltaArr.length !== deltaLen || sArr.length !== sLen) return -Infinity;
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('bdmm requires Mode 2 (tree.nodeTimes)');
            // δ / s per interval (shared unless the axis is skyline): validate every entry, sum the δ prior.
            let deltaPrior = 0;
            for (const d of deltaArr) {
                if (!(d > 0) || !Number.isFinite(d)) return -Infinity;
                deltaPrior += Util.log(deltaRate) - deltaRate * d;     // δ ~ Exp(deltaRate) (per interval)
            }
            for (const sv of sArr) if (!(sv > 0) || !(sv < 1)) return -Infinity;   // s ~ Uniform(0,1)
            const deltaOf = (ell: number): number => (skylineDelta ? deltaArr[ell] : deltaArr[0]);
            const sOf = (ell: number): number => (skylineS ? sArr[ell] : sArr[0]);
            const migPrior = migLogPrior(mig, migRate);       // m_ij ~ Exp(migRate) iid (over all entries)
            if (migPrior === -Infinity) return -Infinity;
            // Per-interval migration (skyline): slice the interval-major vector; base = interval 0.
            const migSky: number[][] | undefined = skylineMig
                ? Array.from({ length: L }, (_, ell) => mig.slice(ell * nOff, (ell + 1) * nOff))
                : undefined;
            const migBase = skylineMig ? mig.slice(0, nOff) : mig;
            let rePrior = 0;
            // Build the per-interval per-type rate arrays: Re[ℓ·K+i] ⇒ lambdaSky[ℓ][i]=Re·δ_ℓ,
            // muSky[ℓ][i]=δ_ℓ(1−s_ℓ), psiSky[ℓ][i]=s_ℓ·δ_ℓ (δ,s per-interval only when skyline; else shared).
            const lambdaSky: number[][] = [], muSky: number[][] = [], psiSky: number[][] = [];
            for (let ell = 0; ell < L; ell++) {
                const lam: number[] = [], m: number[] = [], p: number[] = [];
                for (let i = 0; i < K; i++) {
                    const Re = reArr[ell * K + i];
                    if (!(Re > 0) || !Number.isFinite(Re)) return -Infinity;
                    rePrior += logNormalLogPdf(Re, reLogMean, reLogSd);
                    const q = lambdaMuPsiFromReDeltaS(Re, deltaOf(ell), sOf(ell));
                    lam.push(q.lambda); m.push(q.mu); p.push(q.psi);
                }
                lambdaSky.push(lam); muSky.push(m); psiSky.push(p);
            }
            // Origin type-frequency vector: sampled simplex (opt-in) or fixed uniform 1/K (undefined ⇒ default).
            let originPi: number[] | undefined;
            let originPrior = 0;
            if (doOriginFreq) {
                originPi = readArray(state, ORIGINFREQ_SLOT) ?? new Array<number>(K).fill(1 / K);
                if (originPi.length !== K) return -Infinity;
                for (const p of originPi) if (!(p >= 0) || !Number.isFinite(p)) return -Infinity;
                originPrior = originFreqLogPrior(originPi, originFreqAlpha);   // π ~ Dirichlet(α·1_K)
                if (!Number.isFinite(originPrior)) return -Infinity;
            }
            const typeOf = readTypes(state.history, kind, types);
            const { rootAge } = bdmmEventCount(state.history.tree, nodeTimes);
            const changeTimesAsc = resolveChangeTimes(opts, L, rootAge);   // [] at L=1
            return bdmmLogDensitySkyline(state.history.tree, nodeTimes, typeOf, K, changeTimesAsc, lambdaSky, muSky, psiSky, migBase, rho, cond, originPi, subSteps, undefined, migSky)
                + rePrior                                     // R_e ~ LogNormal (per interval × type)
                + deltaPrior                                   // δ ~ Exp(deltaRate) (summed over intervals)
                + 0                                            // s ~ Uniform(0,1) ⇒ log density 0
                + migPrior                                     // m_ij ~ Exp(migRate)
                + originPrior                                  // π ~ Dirichlet(α) when sampled (0 otherwise)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators,
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            const Re: number[] = [];
            for (let i = 0; i < reLen; i++) Re.push(Util.exp(reLogMean + reLogSd * stdNormal(rng)));   // R_e ~ LogNormal (L·K)
            const deltaVec: number[] = [];
            for (let i = 0; i < deltaLen; i++) { let u = rng(); while (u <= 0) u = rng(); deltaVec.push(-Util.log(u) / deltaRate); }   // δ ~ Exp (per interval)
            const sVec: number[] = [];
            for (let i = 0; i < sLen; i++) { let s = rng(); while (s <= 0 || s >= 1) s = rng(); sVec.push(s); }   // s ~ Uniform(0,1) open
            const m = new Map<string, StateSlot>([
                [RE_SLOT, { kind: 'RealArray', value: Re }],
                [DELTA_SLOT, { kind: 'RealArray', value: deltaVec }],
                [S_SLOT, { kind: 'RealArray', value: sVec }],
            ]);
            if (nOff > 0) {
                const mig: number[] = [];
                for (let i = 0; i < migLen; i++) { let um = rng(); while (um <= 0) um = rng(); mig.push(-Util.log(um) / migRate); }   // m_ij ~ Exp (interval-major)
                m.set(MIG_SLOT, { kind: 'RealArray', value: mig });
            }
            if (doOriginFreq) m.set(ORIGINFREQ_SLOT, { kind: 'RealArray', value: sampleDirichlet(new Array<number>(K).fill(originFreqAlpha), rng) });   // π ~ Dirichlet(α·1_K)
            return m;
        },
    };
}

export { RE_SLOT as BDMM_RE_SLOT, DELTA_SLOT as BDMM_DELTA_SLOT, S_SLOT as BDMM_S_SLOT, MIG_SLOT as BDMM_MIG_SLOT, ORIGINFREQ_SLOT as BDMM_ORIGINFREQ_SLOT, EXTANT_AGE_TOL as BDMM_EXTANT_AGE_TOL };
