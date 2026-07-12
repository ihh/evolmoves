/**
 * Axis-A move-type policy — a small MLP over the 63 alphabet-independent state features (`state-features.ts`),
 * the cheap/interpretable alternative to the Mamba MSA-embedding.  Hand-coded forward + closed-form backward
 * (Ian, 2026-07-11: the net is trivial — a Rust/burn/wasm crate would be overkill), pure-TS f64, deterministic.
 *
 * `logits = W3·relu(W2·relu(W1·z + b1) + b2) + b3`, where `z = (features − μ) / σ` (feature standardization from a
 * frozen sample — the 63 inputs live on wildly different scales).  Trained by the SAME REINFORCE gradient the
 * runner supplies (`∂L/∂logits`), backpropagated into all weights; zero-init head ⇒ starts at the uniform baseline.
 */

import type { History } from '../../history';
import type { TKF92Params } from '../../tkf';
import type { MoveClass } from '../../moves/move-descriptor';
import type { MoveTypePolicy } from './policy';
import { extractStateFeatures } from './state-features';

export interface MlpDims { in: number; h1: number; h2: number; out: number; }
export const MLP_DIMS: MlpDims = { in: 63, h1: 32, h2: 16, out: 3 };

export interface MlpParams { W1: Float64Array; b1: Float64Array; W2: Float64Array; b2: Float64Array; W3: Float64Array; b3: Float64Array; }

/** Deterministic LCG in [-1,1) for seeded init (no external RNG dep). */
function lcg(seed: number): () => number {
    let s = (seed >>> 0) || 1;
    return () => { s = (1664525 * s + 1013904223) >>> 0; return s / 2147483648 - 1; };
}

/** He-ish init scaled by 1/√fan_in; `zeroHead` ⇒ W3=b3=0 so the policy starts EXACTLY at uniform (g_θ≡0). */
export function mlpInit(dims: MlpDims, seed: number, zeroHead: boolean): MlpParams {
    const r = lcg(seed);
    const mk = (rows: number, cols: number, zero: boolean): Float64Array => {
        const a = new Float64Array(rows * cols);
        if (!zero) { const sc = Math.sqrt(2 / cols); for (let i = 0; i < a.length; i++) a[i] = r() * sc; }
        return a;
    };
    return {
        W1: mk(dims.h1, dims.in, false), b1: new Float64Array(dims.h1),
        W2: mk(dims.h2, dims.h1, false), b2: new Float64Array(dims.h2),
        W3: mk(dims.out, dims.h2, zeroHead), b3: new Float64Array(dims.out),
    };
}

export interface MlpForward { logits: Float64Array; z1: Float64Array; h1: Float64Array; z2: Float64Array; h2: Float64Array; }

/** Forward pass on a standardized input `z` (length `dims.in`).  Retains pre-activations for the backward. */
export function mlpForward(p: MlpParams, dims: MlpDims, z: Float64Array): MlpForward {
    const z1 = new Float64Array(dims.h1), h1 = new Float64Array(dims.h1);
    for (let j = 0; j < dims.h1; j++) { let s = p.b1[j]; const o = j * dims.in; for (let i = 0; i < dims.in; i++) s += p.W1[o + i] * z[i]; z1[j] = s; h1[j] = s > 0 ? s : 0; }
    const z2 = new Float64Array(dims.h2), h2 = new Float64Array(dims.h2);
    for (let k = 0; k < dims.h2; k++) { let s = p.b2[k]; const o = k * dims.h1; for (let j = 0; j < dims.h1; j++) s += p.W2[o + j] * h1[j]; z2[k] = s; h2[k] = s > 0 ? s : 0; }
    const logits = new Float64Array(dims.out);
    for (let l = 0; l < dims.out; l++) { let s = p.b3[l]; const o = l * dims.h2; for (let k = 0; k < dims.h2; k++) s += p.W3[o + k] * h2[k]; logits[l] = s; }
    return { logits, z1, h1, z2, h2 };
}

/** Closed-form backward: given `dLogits` (∂L/∂logits), returns ∂L/∂params (same shape as `p`). */
export function mlpBackward(p: MlpParams, dims: MlpDims, z: Float64Array, fw: MlpForward, dLogits: ArrayLike<number>): MlpParams {
    const g: MlpParams = {
        W1: new Float64Array(p.W1.length), b1: new Float64Array(p.b1.length),
        W2: new Float64Array(p.W2.length), b2: new Float64Array(p.b2.length),
        W3: new Float64Array(p.W3.length), b3: new Float64Array(p.b3.length),
    };
    // head
    const dh2 = new Float64Array(dims.h2);
    for (let l = 0; l < dims.out; l++) {
        g.b3[l] = dLogits[l]; const o = l * dims.h2;
        for (let k = 0; k < dims.h2; k++) { g.W3[o + k] = dLogits[l] * fw.h2[k]; dh2[k] += dLogits[l] * p.W3[o + k]; }
    }
    // layer 2
    const dh1 = new Float64Array(dims.h1);
    for (let k = 0; k < dims.h2; k++) {
        const dz2 = fw.z2[k] > 0 ? dh2[k] : 0; g.b2[k] = dz2; const o = k * dims.h1;
        for (let j = 0; j < dims.h1; j++) { g.W2[o + j] = dz2 * fw.h1[j]; dh1[j] += dz2 * p.W2[o + j]; }
    }
    // layer 1
    for (let j = 0; j < dims.h1; j++) {
        const dz1 = fw.z1[j] > 0 ? dh1[j] : 0; g.b1[j] = dz1; const o = j * dims.in;
        for (let i = 0; i < dims.in; i++) g.W1[o + i] = dz1 * z[i];
    }
    return g;
}

/** In-place accumulate `g` into `acc` (for pooling gradients over a minibatch). */
export function mlpAccum(acc: MlpParams, g: MlpParams): void {
    for (const k of ['W1', 'b1', 'W2', 'b2', 'W3', 'b3'] as const) { const a = acc[k], b = g[k]; for (let i = 0; i < a.length; i++) a[i] += b[i]; }
}

export interface AdamState { m: MlpParams; v: MlpParams; }
export function mlpAdamInit(dims: MlpDims): AdamState {
    const z = (): MlpParams => mlpInit(dims, 1, true) as MlpParams; // shapes only; will be zeroed
    const mk = (): MlpParams => { const p = z(); for (const k of ['W1', 'b1', 'W2', 'b2', 'W3', 'b3'] as const) p[k].fill(0); return p; };
    return { m: mk(), v: mk() };
}

/** One Adam step: scale `g` by `1/used`, clip global norm, update `p`.  Returns the pre-clip grad norm. */
export function mlpAdamStep(p: MlpParams, adam: AdamState, g: MlpParams, used: number, t: number, lr = 0.01, clip = 1.0): number {
    const keys = ['W1', 'b1', 'W2', 'b2', 'W3', 'b3'] as const;
    if (used > 0) for (const k of keys) { const a = g[k]; for (let i = 0; i < a.length; i++) a[i] /= used; }
    let gn = 0; for (const k of keys) { const a = g[k]; for (let i = 0; i < a.length; i++) gn += a[i] * a[i]; } gn = Math.sqrt(gn);
    const scale = gn > clip ? clip / gn : 1;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (const k of keys) {
        const pk = p[k], gk = g[k], mk = adam.m[k], vk = adam.v[k];
        for (let i = 0; i < pk.length; i++) {
            const gi = gk[i] * scale;
            mk[i] = b1 * mk[i] + (1 - b1) * gi; vk[i] = b2 * vk[i] + (1 - b2) * gi * gi;
            pk[i] -= lr * (mk[i] / (1 - b1 ** t)) / (Math.sqrt(vk[i] / (1 - b2 ** t)) + eps);
        }
    }
    return gn;
}

// ---- flat serialization (for worker transfer) + deploy as a MoveTypePolicy ----

const MLP_KEYS = ['W1', 'b1', 'W2', 'b2', 'W3', 'b3'] as const;

/** Flatten the params to one Float64Array (W1,b1,W2,b2,W3,b3 concatenated) for structured-clone transfer. */
export function flattenMlp(p: MlpParams): Float64Array {
    let n = 0; for (const k of MLP_KEYS) n += p[k].length;
    const out = new Float64Array(n); let o = 0;
    for (const k of MLP_KEYS) { out.set(p[k], o); o += p[k].length; }
    return out;
}
/** Inverse of {@link flattenMlp} for the given dims. */
export function unflattenMlp(flat: ArrayLike<number>, dims: MlpDims): MlpParams {
    const p = mlpInit(dims, 1, true); for (const k of MLP_KEYS) p[k].fill(0);
    let o = 0; for (const k of MLP_KEYS) { for (let i = 0; i < p[k].length; i++) p[k][i] = flat[o + i]; o += p[k].length; }
    return p;
}

/** Feature standardization: per-feature mean/std, frozen from a sample.  `std` floored to avoid /0 on constants. */
export interface FeatureStandardizer { mean: Float64Array; std: Float64Array; }
export function fitStandardizer(samples: Float32Array[]): FeatureStandardizer {
    const d = samples[0].length; const mean = new Float64Array(d), std = new Float64Array(d);
    for (const s of samples) for (let i = 0; i < d; i++) mean[i] += s[i];
    for (let i = 0; i < d; i++) mean[i] /= samples.length;
    for (const s of samples) for (let i = 0; i < d; i++) { const dd = s[i] - mean[i]; std[i] += dd * dd; }
    for (let i = 0; i < d; i++) std[i] = Math.max(Math.sqrt(std[i] / samples.length), 1e-6);
    return { mean, std };
}
/** Standardize a raw feature vector in place-returning form. */
export function standardize(feat: Float32Array, sc: FeatureStandardizer): Float64Array {
    const z = new Float64Array(feat.length);
    for (let i = 0; i < feat.length; i++) z[i] = (feat[i] - sc.mean[i]) / sc.std[i];
    return z;
}

/** Deploy the MLP as a {@link MoveTypePolicy}: `g_θ(class; x)` = the class's MLP logit on the standardized state
 *  features of `x`.  State-dependent ⇒ the `Δsel` acceptance correction IS required (unlike the fixed head); the
 *  runner composes it.  2-slot memo (the featurizer is ~250 ms; current & proposed alternate each iteration). */
export function makeMlpClassHead(opts: {
    params: MlpParams; standardizer: FeatureStandardizer; tkfParams: TKF92Params; classOrder: MoveClass[];
}): MoveTypePolicy {
    const dims = MLP_DIMS;
    const idxOf = new Map<MoveClass, number>(opts.classOrder.map((c, i) => [c, i]));
    const cacheH: (History | undefined)[] = [undefined, undefined];
    const cacheL: (Float64Array | undefined)[] = [undefined, undefined];
    let mru = 0;
    const logits = (h: History): Float64Array => {
        if (h === cacheH[0]) { mru = 0; return cacheL[0]!; }
        if (h === cacheH[1]) { mru = 1; return cacheL[1]!; }
        const feat = extractStateFeatures(h, opts.tkfParams);
        const z = standardize(feat, opts.standardizer);
        const out = mlpForward(opts.params, dims, z).logits;
        const slot = mru ^ 1; cacheH[slot] = h; cacheL[slot] = out; mru = slot;
        return out;
    };
    return { classResidual: (cls, ctx) => { const i = idxOf.get(cls); return i === undefined ? 0 : logits(ctx.history)[i]; } };
}
