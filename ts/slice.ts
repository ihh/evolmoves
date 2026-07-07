/**
 * Slice sampling — univariate (SliceSample) and multi-sheet (SliceSampleMulti).
 *
 * Spec: `doc/tex/main.tex` \secref{slicesample}, \secref{slicesamplemulti}.
 * Method: Neal 2003.  The multi-sheet form (StepOut / Search / climbing-shrink)
 * is transcribed from the implementation B. D. Redelings ships in BAli-Phy
 * (Suchard & Redelings, Bioinformatics 2006; Redelings, Bioinformatics 2021) —
 * `~/baliphy/src/mcmc/slice-sampling.cc`, `slice_sample` / `slice_sample_multi`.
 * These are auxiliary-variable Gibbs
 * moves that accept with probability one — tuning-free, scale-adaptive, exactly
 * invariant.  The SlideNode family (`mcmc-runner.ts`, \secref{slidenode}) builds
 * its sliced variants on `sliceSampleMulti`.
 *
 * Pure numerics: every function takes scalar log-density callbacks and an rng;
 * no History / likelihood here.  The callers (`sliceBranchMove`, the sliced
 * SlideNode kernels) supply the Jacobian-folded densities.
 */
import { RandomNumberGenerator , Util } from './mathutil';

/** Unnormalised log-density over a sheet's scalar coordinate. */
export type SliceLogDensity = (x: number) => number;

/** One sheet of a multi-sheet slice: a log-density over a scalar coordinate,
 *  with optional inclusive coordinate bounds (default unbounded).  The
 *  branch-offset coordinate of the SlideNode sheets is bounded to `(0, ℓ_e)`. */
export interface SliceSheet {
    logDensity: SliceLogDensity;
    lower?: number;
    upper?: number;
}

/** Exp(1) draw = −log U, with U pinned off 0 so the level is finite. */
function exponential1(rng: RandomNumberGenerator): number {
    const u = rng();
    return -Util.log(u > 0 ? u : Number.MIN_VALUE);
}

/**
 * Neal stepping-out: expand a random initial width-`w` interval around `x0`
 * until both ends fall below the slice level `logy`, capped at `m` total steps
 * split randomly between the two sides (Neal's J/K budget; `m ≤ 1` ⇒ unbounded).
 * `g` is the (counting) log-density; `[lower, upper]` clamp the expansion.
 */
function stepOut(
    g: SliceLogDensity, x0: number, logy: number, w: number, m: number,
    lower: number, upper: number, rng: RandomNumberGenerator,
): [number, number] {
    let L = x0 - rng() * w;
    let R = L + w;
    if (L < lower) L = lower;
    if (R > upper) R = upper;
    const expandL = (): void => { L -= w; if (L < lower) L = lower; };
    const expandR = (): void => { R += w; if (R > upper) R = upper; };
    if (m > 1) {
        let J = Math.floor(rng() * (m + 1));   // uniform_int(0, m)
        let K = m - J;
        while (J > 0 && L > lower && g(L) > logy) { expandL(); J--; }
        while (K > 0 && R < upper && g(R) > logy) { expandR(); K--; }
    } else {
        while (L > lower && g(L) > logy) expandL();
        while (R < upper && g(R) > logy) expandR();
    }
    return [L, R];
}

/**
 * Univariate slice sample (\secref{slicesample}, Alg `\slicesample`).  Draws a
 * new value of `x` ~ exp(`sheet.logDensity`) by one auxiliary-height Gibbs sweep:
 * level `y = g(x0) − Exp(1)`, step out to an interval, then sample-and-shrink
 * toward `x0` until inside the slice.  Gibbs — the caller adopts the result with
 * no Hastings ratio.  `w` = initial width, `m` = step-out cap.
 */
export function sliceSample(
    sheet: SliceSheet, x0: number, w: number, m: number, rng: RandomNumberGenerator,
): number {
    const g = sheet.logDensity;
    const lower = sheet.lower ?? -Infinity;
    const upper = sheet.upper ?? Infinity;
    const logy = g(x0) - exponential1(rng);
    let [L, R] = stepOut(g, x0, logy, w, m, lower, upper, rng);
    for (let iter = 0; iter < 200; iter++) {
        const x1 = L + rng() * (R - L);
        if (g(x1) >= logy) return x1;
        if (x1 < x0) L = x1; else R = x1;
    }
    return x0;   // degenerate fallback (a proper density reaches the slice fast)
}

/**
 * Unimodal bracket search for a non-home sheet (BAli-Phy
 * `find_slice_boundaries_search`): from a seed `x0` (not necessarily in-slice),
 * walk a width-`w` bracket uphill to enclose the sheet's slice component near the
 * mode, relocating `x0` to the highest point seen until it is in-slice.  Returns
 * the bracket `[L, R]` and the (possibly updated) in-range reference `x0`.  If
 * the slice is empty on this sheet the bracket still brackets the mode; the
 * shrink loop then never accepts there (its width competes but every draw misses).
 */
function searchBoundaries(
    g: SliceLogDensity, x0Seed: number, logy: number, w: number,
    lower: number, upper: number,
): { L: number; R: number; x0: number } {
    let x0 = x0Seed;
    let gx0 = g(x0);
    let L = x0;
    let R = x0;
    let hitLower = false, hitUpper = false;
    const inc = (): void => { R += w; if (R >= upper) { R = upper; hitUpper = true; } };
    const dec = (): void => { L -= w; if (L <= lower) { L = lower; hitLower = true; } };
    inc();   // initial R = x0 + w
    let state = -1;
    for (let guard = 0; guard < 10000; guard++) {
        const gL = g(L);
        const gR = g(R);
        if (gx0 < logy && gL > gx0) { x0 = L; gx0 = gL; }
        if (gx0 < logy && gR > gx0) { x0 = R; gx0 = gR; }
        if (gR < logy && gL < gR) {
            // below level, slopes up to the right → walk right
            if (state === 2) break;
            else if (state === 1) { inc(); break; }
            state = 0; hitLower = false; L = R; inc();
        } else if (gL < logy && gR < gL) {
            // below level, slopes up to the left → walk left
            if (state === 2) break;
            if (state === 1) { dec(); break; }
            state = 1; hitUpper = false; R = L; dec();
        } else {
            // straddling the level → expand both in-slice ends
            state = 2;
            let moved = false;
            if (gL >= logy && !hitLower) { moved = true; dec(); }
            if (gR >= logy && !hitUpper) { moved = true; inc(); }
            if (!moved) break;
        }
    }
    return { L, R, x0 };
}

/** Choose an index with probability ∝ `weights[i]` (zero-weight skipped). */
function chooseByWeight(weights: number[], total: number, rng: RandomNumberGenerator): number {
    let u = rng() * total;
    let c = 0;
    for (; c < weights.length - 1; c++) {
        if (u < weights[c]) break;
        u -= weights[c];
    }
    return c;
}

/** Result of a multi-sheet slice draw. */
export interface SliceMultiResult {
    /** Index of the chosen sheet. */
    sheet: number;
    /** Sampled coordinate on the chosen sheet. */
    x: number;
    /** Number of log-density evaluations consumed (each is one Forward for the
     *  realign scorer). */
    evals: number;
}

/**
 * Multi-sheet slice sample (\secref{slicesamplemulti}, Alg `\sliceSampleMulti`;
 * BAli-Phy `slice_sample_multi`).  Jointly samples a discrete sheet and a
 * continuous coordinate `(k, x) ~ exp(g_k(x))` with a single shared height drawn
 * from the home sheet — no normaliser, because the geometric slice width of each
 * sheet at that height IS its selection weight.
 *
 *   1. height `y = g_home(X0[home]) − Exp(1)` (home value is in-slice by
 *      construction);
 *   2. step out the home bracket; search each other sheet's bracket (adaptive,
 *      uphill), charging evaluations against `maxEvals` — sheets reached after
 *      the budget is spent get an empty bracket (a "stay" candidate, unbiased);
 *   3. shrink-and-sample: choose a sheet ∝ its current bracket width, draw a
 *      point, accept if in-slice, else shrink that bracket toward its in-range
 *      reference (climbing the reference toward higher-density misses, exactly as
 *      BAli-Phy's `search_multi_intervals`).
 *
 * Detailed balance: the auxiliary-height argument + reversible ∝-width selection
 * leave `G(k,x)=g_k(x)` invariant.  The budget bounds only the bracket search;
 * the shrink loop runs to completion (the home bracket is always non-empty, so it
 * converges), so capping never biases — at worst it misses a far sheet (a stay).
 *
 * @param sheets    the `g_k` (with optional bounds); `homeIdx` is the current sheet.
 * @param X0        current coordinate per sheet (`X0[homeIdx]` is the live value;
 *                  others are search seeds `\check x_k`).
 * @param w         initial bracket width.
 * @param m         step-out cap (Neal J/K).
 * @param maxEvals  evaluation budget for the bracket-search phase.
 */
export function sliceSampleMulti(
    sheets: SliceSheet[], homeIdx: number, X0: number[], w: number, m: number,
    maxEvals: number, rng: RandomNumberGenerator,
): SliceMultiResult {
    const N = sheets.length;
    let evals = 0;
    const G = (k: number, x: number): number => { evals++; return sheets[k].logDensity(x); };
    const lo = (k: number): number => sheets[k].lower ?? -Infinity;
    const hi = (k: number): number => sheets[k].upper ?? Infinity;

    const x0 = X0.slice();
    const gHome0 = G(homeIdx, x0[homeIdx]);
    const logy = gHome0 - exponential1(rng);

    const L = new Array<number>(N);
    const R = new Array<number>(N);
    const gx0: Array<number | undefined> = new Array(N).fill(undefined);

    // Home sheet: step out around its (in-slice) current value.
    [L[homeIdx], R[homeIdx]] = stepOut(
        (xx) => G(homeIdx, xx), x0[homeIdx], logy, w, m, lo(homeIdx), hi(homeIdx), rng,
    );
    gx0[homeIdx] = gHome0;

    // Other sheets: bounded adaptive bracket search (charged against the budget).
    for (let k = 0; k < N; k++) {
        if (k === homeIdx) continue;
        if (evals >= maxEvals) { L[k] = x0[k]; R[k] = x0[k]; continue; }  // empty bracket
        const res = searchBoundaries((xx) => G(k, xx), x0[k], logy, w, lo(k), hi(k));
        L[k] = res.L; R[k] = res.R; x0[k] = res.x0;
    }

    // Shrink-and-sample (BAli-Phy search_multi_intervals).  Runs to completion —
    // the home bracket is non-empty, so a draw near home eventually accepts.
    const widths = new Array<number>(N);
    for (let guard = 0; guard < 100000; guard++) {
        let total = 0;
        for (let k = 0; k < N; k++) { widths[k] = Math.max(0, R[k] - L[k]); total += widths[k]; }
        if (!(total > 0)) break;   // every bracket collapsed → stay
        const C = chooseByWeight(widths, total, rng);
        const x1 = L[C] + rng() * (R[C] - L[C]);
        const gx1 = G(C, x1);
        if (gx1 >= logy) return { sheet: C, x: x1, evals };
        if (gx0[C] === undefined) gx0[C] = G(C, x0[C]);
        // shrink toward x0[C], climbing x0[C] toward the higher-density miss.
        if (x1 > x0[C]) {
            if (gx1 > (gx0[C] as number)) { L[C] = x0[C]; x0[C] = x1; gx0[C] = gx1; }
            else R[C] = x1;
        } else {
            if (gx1 > (gx0[C] as number)) { R[C] = x0[C]; x0[C] = x1; gx0[C] = gx1; }
            else L[C] = x1;
        }
    }
    return { sheet: homeIdx, x: X0[homeIdx], evals };   // fallback stay
}
