/**
 * Shared harness for the generative simulation-based-calibration (SBC) of the Mode-2
 * diversification tree priors — the Yule (`\secref{yuleprior}`) and the constant-rate
 * birth-death (`\secref{bdpriors}`).  NOT a test suite (lives under `__test_helpers__`,
 * which the runner ignores); imported by `_stat_yule_sbc` / `_stat_bd_sbc`.
 *
 * ## Why importance-resampling and not a forward simulator
 *
 * A valid SBC draws the truth (θ⁰, tree⁰) from EXACTLY the joint the term defines,
 * `T(θ, tree) ∝ exp(term.logProb)`, then checks that the sampler's posterior ranks of
 * θ⁰ are uniform.  For these priors the joint's parameter-marginal is NOT the clean
 * hyperprior: the crown-conditioned density's times-integral `Z_times(θ)` is
 * θ-dependent (`∝ 1/λ` for the Yule; a non-trivial function of (d,ε) for the crBD —
 * verified numerically).  So a naive "θ⁰ ~ hyperprior, tree⁰ ~ forward process" recipe
 * would target the wrong joint.  Instead we draw (θ⁰, tree⁰) by self-normalised
 * importance resampling of `T` directly — guaranteed consistent with whatever density
 * the term computes, with no bespoke (and error-prone) reconstructed-process simulator.
 *
 * The proposal draws θ from its hyperprior and the N-1 ranked-tree interval widths
 * `w_k` (k=2..N, the duration with exactly k lineages) from a UNIFORM MIXTURE of
 * `Exp(λ_j·k + rootRate)` over the caller's birth rates `{λ_j}`.  A single rate `{λ}`
 * is the EXACT Yule times-conditional (weights are the smooth `λ^{N-2}/Π(λk+r)`, ess≈K);
 * the crBD needs a 2-component mixture `{d, λ=d/(1−ε)}` because its peak time-scale runs
 * from ~1/d (low turnover, Yule-like) to ~1/λ (high turnover, the `(λ−μe^{−rt})²`
 * denominator) — neither single rate covers both, and a mismatched one collapses the ess
 * to ~10, but the mixture keeps the worst-case ess in the hundreds.  The weight is
 * `exp(logTimesDensity − logEnvelope)`, where `logTimesDensity` is the term's tree-prior
 * density + root-age prior (the hyperprior part cancels against the proposal).
 *
 * The K importance proposals evaluate the density DIRECTLY from the interval widths (the
 * Yule/crBD densities are functions of the node ages only — {@link intervalTreeLen} /
 * {@link intervalAgesAsc}); a full `History` tree is materialised ONLY for the single
 * resampled winner (the one the posterior chain then runs against).
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../../tree';
import { RandomNumberGenerator } from '../../mathutil';

/** Build a ranked caterpillar N-tip tree from interval widths `w[k]` (k=2..N).  Leaves
 *  0..N-1 at age 0; internal nodes N..2N-2 at cumulative ages (youngest first).  The
 *  Yule/crBD density depends only on the node ages (a topology-independent identity), so
 *  any valid ranked topology carries the same density — a caterpillar is the simplest. */
export function caterpillarTree(w: number[], N: number): { tree: Tree; nodeTimes: Map<Node, number>; root: Node } {
    const ages: number[] = [];
    let acc = 0;
    for (let k = N; k >= 2; k--) { acc += w[k]; ages.push(acc); }   // ages[0]=w_N ... ages[N-2]=Σw (root)
    const tree = new Set<BranchKey>();
    const nodeTimes = new Map<Node, number>();
    for (let l = 0; l < N; l++) nodeTimes.set(l, 0);
    let prevInternal = -1, root = N;
    for (let j = 0; j < N - 1; j++) {
        const internal = N + j;
        nodeTimes.set(internal, ages[j]);
        if (j === 0) { tree.add(makeBranchKey(0, internal)); tree.add(makeBranchKey(1, internal)); }
        else { tree.add(makeBranchKey(prevInternal, internal)); tree.add(makeBranchKey(j + 1, internal)); }
        prevInternal = internal; root = internal;
    }
    return { tree, nodeTimes, root };
}

/** Total tree time-length `L = Σ_{k=2}^N k·w_k` from interval widths `w[2..N]` (the
 *  `\secref{yuleprior}` accountancy, topology-independent). */
export function intervalTreeLen(w: number[], N: number): number {
    let L = 0; for (let k = 2; k <= N; k++) L += k * w[k]; return L;
}

/** Ascending internal-node ages from interval widths `w[2..N]` (cumulative sums,
 *  youngest first; the last entry is the root age). */
export function intervalAgesAsc(w: number[], N: number): number[] {
    const ages: number[] = []; let acc = 0;
    for (let k = N; k >= 2; k--) { acc += w[k]; ages.push(acc); }
    return ages;
}

export interface TreePriorTruth<T> {
    theta: T;
    tree: Tree;
    nodeTimes: Map<Node, number>;
    root: Node;
    ess: number;                 // importance-sampling effective sample size (trust gauge)
}

/**
 * Draw one truth (θ⁰, tree⁰) from the tree-prior joint `T ∝ exp(term.logProb)` by
 * self-normalised importance resampling.
 *
 * @param N                number of tips.
 * @param rng              RNG.
 * @param K                number of importance proposals (resample one).
 * @param rootAgePriorRate rate of the `Exp` root-age prior (matches the term).
 * @param sampleTheta      draw θ from its hyperprior.
 * @param envelopeLambdas  the birth rate(s) `{λ_j}` shaping the interval-envelope mixture
 *                         (Yule: `[λ]`; crBD: `[d, d/(1−ε)]`).
 * @param logTimesDensity  the term's tree-prior density + root-age prior, evaluated
 *                         DIRECTLY from the interval widths `w[2..N]` — i.e. `term.logProb`
 *                         MINUS the θ-hyperprior (which cancels).  Use {@link intervalTreeLen}
 *                         / {@link intervalAgesAsc} to read the ages off `w`.
 */
export function drawTreePriorTruthSNIS<T>(opts: {
    N: number;
    rng: RandomNumberGenerator;
    K: number;
    rootAgePriorRate: number;
    sampleTheta: (rng: RandomNumberGenerator) => T;
    envelopeLambdas: (theta: T) => number[];
    logTimesDensity: (theta: T, w: number[], N: number) => number;
}): TreePriorTruth<T> {
    const { N, rng, K, rootAgePriorRate, sampleTheta, envelopeLambdas, logTimesDensity } = opts;
    const thetas: T[] = [];
    const widths: number[][] = [];
    const logW: number[] = [];
    let mx = -Infinity;
    const w = new Array(N + 1).fill(0);   // reused scratch; the winner's copy is kept
    const logMix = (rates: number[], wk: number): number => {
        // log of the uniform mixture density (1/J) Σ_j Exp(wk; rate_j).
        let m = -Infinity;
        const terms = rates.map((r) => Math.log(r) - r * wk);
        for (const t of terms) if (t > m) m = t;
        let s = 0; for (const t of terms) s += Math.exp(t - m);
        return -Math.log(rates.length) + m + Math.log(s);
    };
    for (let i = 0; i < K; i++) {
        const theta = sampleTheta(rng);
        const lams = envelopeLambdas(theta);
        const J = lams.length;
        let logEnv = 0;
        for (let k = 2; k <= N; k++) {
            const j = Math.min(J - 1, Math.floor(rng() * J));     // pick a mixture component
            const rate = lams[j] * k + rootAgePriorRate;
            let u = rng(); while (u <= 0) u = rng();
            const wk = -Math.log(u) / rate;
            w[k] = wk;
            logEnv += logMix(lams.map((l) => l * k + rootAgePriorRate), wk);
        }
        const ld = logTimesDensity(theta, w, N);
        const lw = Number.isFinite(ld) ? ld - logEnv : -Infinity;
        thetas.push(theta); widths.push(w.slice()); logW.push(lw);
        if (lw > mx) mx = lw;
    }
    // Normalised weights + effective sample size.
    let sw = 0, sw2 = 0;
    const wts = logW.map((lw) => { const x = Math.exp(lw - mx); sw += x; sw2 += x * x; return x; });
    const ess = sw > 0 ? (sw * sw) / sw2 : 0;
    // Multinomial resample of a single index; materialise a tree only for the winner.
    let u = rng() * sw, idx = 0;
    for (; idx < wts.length; idx++) { u -= wts[idx]; if (u <= 0) break; }
    if (idx >= wts.length) idx = wts.length - 1;
    const built = caterpillarTree(widths[idx], N);
    return { theta: thetas[idx], ...built, ess };
}

/** Normalised rank of `x` among `xs` (fraction strictly below); 0.5 if `xs` empty. */
export function normalisedRank(x: number, xs: number[]): number {
    return xs.length ? xs.filter((s) => s < x).length / xs.length : 0.5;
}

/**
 * Self-normalised importance-resampling of a SINGLE index from an array of
 * (unnormalised) log-weights, plus the effective sample size (an IS-health gauge).
 *
 * `drawTreePriorTruthSNIS` inlines this for the Yule/crBD joint draw; the FBD
 * sampled-ancestor SBC (`_stat_fbd_sa_sbc`) uses it standalone to draw its
 * `(θ, SA-status, t_p)` truth.  The SA case is CLEANER than the Yule/crBD joint
 * draw: the FBD dated tips (sampling times) are held as DATA, so θ and the latent
 * SA structure are drawn from the *conditional* posterior
 * `p(θ, structure | sampling times) ∝ prior(θ)·q(structure)·exp(fbdLogDensitySA)`.
 * At fixed sampling times `fbdLogDensitySA` is a proper likelihood in θ, so there is
 * NO θ-dependent times-normaliser to fight (the subtlety that forced the Yule/crBD
 * truth to be drawn from the full joint — see the module header) — the importance
 * weight is simply `density − proposalLogDensity`.
 */
export function snisResample(
    logWeights: number[], rng: RandomNumberGenerator,
): { idx: number; ess: number } {
    let mx = -Infinity;
    for (const lw of logWeights) if (lw > mx) mx = lw;
    if (!Number.isFinite(mx)) return { idx: 0, ess: 0 };
    let sw = 0, sw2 = 0;
    const w = logWeights.map((lw) => { const x = Math.exp(lw - mx); sw += x; sw2 += x * x; return x; });
    const ess = sw > 0 ? (sw * sw) / sw2 : 0;
    let u = rng() * sw, idx = 0;
    for (; idx < w.length; idx++) { u -= w[idx]; if (u <= 0) break; }
    if (idx >= w.length) idx = w.length - 1;
    return { idx, ess };
}
