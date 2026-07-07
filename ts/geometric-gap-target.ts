/**
 * #157 reference plugin: a mixture-of-geometrics gap-length INDEL target that
 * OWNS its parameters (slots + operators + prior).
 *
 * This is the worked example behind the generalised {@link PluggableFinalTarget}
 * (ts/mcmc.ts): it overrides ONLY the indel half (the substitution half stays
 * base TKF92 — the case the old `substitutionOnly` flag could not express), and
 * it carries its own state (the mixture parameters), the operators that resample
 * them, and the prior over them.  The runner threads the live `ChainState.extra`
 * into the override (via `TargetConfig.boundExtra`), so `indelLogL` reads the
 * current mixture parameters; the same operators move them under detailed balance.
 *
 * Gap-length model (à la ProbCons / MUSCLE5's affine-mixture gaps).  Each gap run
 * of length ℓ ≥ 1 (a maximal insertion or deletion block, read off the history's
 * pairwise alignments) is scored under a `C`-component mixture of geometrics:
 *
 *     P(ℓ) = Σ_c  w_c · q_c · (1 − q_c)^{ℓ − 1},   Σ_c w_c = 1.
 *
 * `C = 1` is a single geometric, whose conjugate posterior (Beta) makes an EXACT
 * detailed-balance check possible; `C = 2` is the ProbCons/MUSCLE5-style mixture
 * (the named motivating example).  NOTE this scores ONLY gap lengths — it is a
 * deliberately simple demonstration of the override mechanism, not a full,
 * tree-consistent indel process (a production indel plugin would supply its own
 * normalised pair-HMM here; see the `indelLogL` contract in mcmc.ts).
 *
 * The single owned slot `geomgap.params` is a length-`(2C−1)` `RealArray`: for
 * `C = 1` it is `[q]`; for `C = 2` it is `[w, q1, q2]` (the mixing weight on the
 * first component, then the two success probabilities).  It is a PRIVATE slot
 * (read directly by the override, never folded into `TKF92Params`).
 */
import { Real, RandomNumberGenerator, logSumExp , Util } from './mathutil';
import { History } from './history';
import { parseBranch } from './tree';
import { ChainState, StateSlot, Operator } from './priors';
import type { PluggableFinalTarget } from './mcmc';
import { logGamma } from './substmodels/gamma';

const SLOT = 'geomgap.params';

export interface GeometricGapTargetOpts {
    /** Number of geometric components.  1 ⇒ single geometric (Beta-conjugate, for
     *  exact DB checks); 2 ⇒ the ProbCons/MUSCLE5-style mixture.  Default 2. */
    components?: 1 | 2;
    /** Fixed starting parameters (length 2C−1: `[q]` or `[w,q1,q2]`).  When
     *  omitted, `sampleInitial` draws from the prior. */
    init?: Real[];
    /** Beta(a,b) prior on each success probability `q_c`.  Default Beta(1,1). */
    betaA?: Real;
    betaB?: Real;
    /** Logit-RW step sizes (adapted during burn-in).  Default 0.4. */
    qSigma?: Real;
    wSigma?: Real;
    /** Per-operator selection weights (default 1). */
    qWeight?: Real;
    wWeight?: Real;
}

const logit = (x: Real): Real => Util.log(x / (1 - x));
const expit = (y: Real): Real => 1 / (1 + Util.exp(-y));
const clampSigma = (s: Real): Real => Math.min(5, Math.max(1e-3, s));

function sampleNormal(rng: RandomNumberGenerator): Real {
    const u1 = Math.max(1e-300, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** log Beta(x; a, b) density, `-Infinity` on the boundary. */
function logBeta(x: Real, a: Real, b: Real): Real {
    if (!(x > 0) || !(x < 1)) return -Infinity;
    return (a - 1) * Util.log(x) + (b - 1) * Util.log(1 - x)
        - (logGamma(a) + logGamma(b) - logGamma(a + b));
}

function sampleGammaShape1(shape: Real, rng: RandomNumberGenerator): Real {
    if (shape < 1) return sampleGammaShape1(shape + 1, rng) * Util.pow(Math.max(1e-300, rng()), 1 / shape);
    const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
        let x: Real, v: Real;
        do { x = sampleNormal(rng); v = 1 + c * x; } while (v <= 0);
        v = v * v * v;
        const u = rng();
        if (u < 1 - 0.0331 * x * x * x * x) return d * v;
        if (Util.log(u) < 0.5 * x * x + d * (1 - v + Util.log(v))) return d * v;
    }
}
function sampleBeta(a: Real, b: Real, rng: RandomNumberGenerator): Real {
    const X = sampleGammaShape1(a, rng), Y = sampleGammaShape1(b, rng);
    return X / (X + Y);
}

/** The multiset of gap-run lengths (each maximal insertion/deletion block) across
 *  every branch's pairwise alignment — the same gap structure `logPairAlignGapProb`
 *  walks (ts/hmm.ts), reduced to its run lengths.  Exported for tests. */
export function historyGapLengths(history: History): number[] {
    const lengths: number[] = [];
    for (const [branch, alignment] of history.pairwise) {
        const [m, n] = parseBranch(branch);
        const lenX = history.seqLen.get(m)!;
        const lenY = history.seqLen.get(n)!;
        let prevX = -1, prevY = -1;
        for (const [x, y] of alignment.getPairs()) {
            const gapX = x - (prevX + 1);   // deletion run (ancestor-only)
            const gapY = y - (prevY + 1);   // insertion run (descendant-only)
            if (gapX > 0) lengths.push(gapX);
            if (gapY > 0) lengths.push(gapY);
            prevX = x; prevY = y;
        }
        const fX = lenX - (prevX + 1), fY = lenY - (prevY + 1);
        if (fX > 0) lengths.push(fX);
        if (fY > 0) lengths.push(fY);
    }
    return lengths;
}

/** Σ_g log P(ℓ_g) under a C-component geometric mixture.  Exported for tests. */
export function gapMixtureLogL(lengths: number[], params: Real[], components: 1 | 2): Real {
    if (components === 1) {
        // Single geometric — closed form in sufficient stats: G·log q + (S−G)·log(1−q).
        const q = params[0];
        if (!(q > 0 && q < 1)) return -Infinity;
        const G = lengths.length;
        let S = 0;
        for (const l of lengths) S += l;
        return G * Util.log(q) + (S - G) * Util.log(1 - q);
    }
    const [w, q1, q2] = params;
    if (!(w > 0 && w < 1 && q1 > 0 && q1 < 1 && q2 > 0 && q2 < 1)) return -Infinity;
    const lw1 = Util.log(w) + Util.log(q1), c1 = Util.log(1 - q1);
    const lw2 = Util.log(1 - w) + Util.log(q2), c2 = Util.log(1 - q2);
    let total = 0;
    for (const l of lengths) {
        total += logSumExp([lw1 + (l - 1) * c1, lw2 + (l - 1) * c2]);
    }
    return total;
}

const readParams = (state: ChainState, init: Real[]): Real[] => {
    const slot = state.extra.get(SLOT);
    return slot ? (slot.value as Real[]) : init;
};

/** A logit-space random-walk operator on entry `idx` of the `geomgap.params`
 *  slot.  Standard logit Jacobian Hastings ratio `p'(1−p')/[p(1−p)]`. */
function makeLogitSlideOp(name: string, idx: number, sigma0: Real, weight: Real): Operator {
    let sigma = sigma0;
    return {
        name,
        constraints: { preserves: [] },
        effectClass: ['param'],
        weight,
        propose: (state: ChainState, rng: RandomNumberGenerator) => {
            const cur = (state.extra.get(SLOT)!.value as Real[]).slice();
            const c = cur[idx];
            const nv = expit(logit(c) + sigma * sampleNormal(rng));
            cur[idx] = nv;
            const extra = new Map(state.extra);
            extra.set(SLOT, { kind: 'RealArray', value: cur });
            return {
                proposed: { history: state.history, extra },
                logHR: Util.log((nv * (1 - nv)) / (c * (1 - c))),
            };
        },
        adapt: (a) => { sigma = clampSigma(sigma * Util.exp(a.acceptanceRate - 0.44)); },
    };
}

/**
 * Build a mixture-of-geometrics gap-length indel target that owns its mixture
 * parameters.  Overrides ONLY the indel factor; the substitution factor stays
 * base TKF92.  See the file header for the model and the slot layout.
 */
export function makeGeometricGapTarget(opts: GeometricGapTargetOpts = {}): PluggableFinalTarget {
    const C: 1 | 2 = opts.components ?? 2;
    const a = opts.betaA ?? 1;
    const b = opts.betaB ?? 1;
    const qSigma = opts.qSigma ?? 0.4;
    const wSigma = opts.wSigma ?? 0.4;
    const qWeight = opts.qWeight ?? 1;
    const wWeight = opts.wWeight ?? 1;
    const dim = 2 * C - 1;
    if (opts.init && opts.init.length !== dim) {
        throw new Error(`makeGeometricGapTarget: init must have length ${dim} for ${C} component(s), got ${opts.init.length}`);
    }
    const init: Real[] = opts.init ?? (C === 1 ? [0.5] : [0.5, 0.5, 0.5]);

    // Operators: a logit-RW per parameter.  For C=2 the mixing weight w (idx 0)
    // uses `wSigma`/`wWeight`; the success probabilities use `qSigma`/`qWeight`.
    const operators: Operator[] = C === 1
        ? [makeLogitSlideOp('geomGapQSlide', 0, qSigma, qWeight)]
        : [
            makeLogitSlideOp('geomGapWSlide', 0, wSigma, wWeight),
            makeLogitSlideOp('geomGapQ1Slide', 1, qSigma, qWeight),
            makeLogitSlideOp('geomGapQ2Slide', 2, qSigma, qWeight),
        ];

    return {
        name: `geomgap:C${C}`,
        // --- indel-only override; reads the owned mixture params from `extra` ---
        indelLogL: async (history: History, _params, extra: Map<string, unknown>) => {
            const slot = extra.get(SLOT) as StateSlot | undefined;
            const p = slot ? (slot.value as Real[]) : init;
            return gapMixtureLogL(historyGapLengths(history), p, C);
        },
        // --- owned state + operators + prior ---
        stateSchema: [{ slotName: SLOT, kind: 'RealArray' }],
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            const m = new Map<string, StateSlot>();
            const v = opts.init
                ? opts.init.slice()
                : (C === 1 ? [sampleBeta(a, b, rng)]
                    : [rng(), sampleBeta(a, b, rng), sampleBeta(a, b, rng)]);   // w ~ U(0,1); q_c ~ Beta(a,b)
            m.set(SLOT, { kind: 'RealArray', value: v });
            return m;
        },
        logProb: (state: ChainState): Real => {
            const p = readParams(state, init);
            if (C === 1) return logBeta(p[0], a, b);
            // w ~ U(0,1) (log-density 0 on (0,1)); q1,q2 ~ Beta(a,b).
            const [w, q1, q2] = p;
            if (!(w > 0 && w < 1)) return -Infinity;
            return logBeta(q1, a, b) + logBeta(q2, a, b);
        },
        requiredConstraints: {},
        operators,
    };
}
