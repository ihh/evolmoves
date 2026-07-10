/**
 * Axis-A CLASS-HEAD REINFORCE trainer (`doc/plans/nn-movetype-policy.md`, M-A3) — offline policy-gradient for
 * the linear class head `g_θ(class;x) = w_class·features(x)`.
 *
 * The class policy is `π_w(class|x) = softmax_class( baseLogit_class + w_class·features(x) )`, where `baseLogit`
 * is the LOGGED `classLogProbs` (`log p(class|x)` under the behaviour policy).  Because `softmax(log p) = p`
 * exactly, `w=0` reproduces the logged policy — so a SINGLE gradient step from freshly-logged data is
 * ON-POLICY (unbiased).  Each class has its OWN weight vector; the features are shared across classes, so the
 * softmax score function is the clean per-class form
 *
 *     ∂ log π(chosen)/∂ w_c  =  features · ( 1[c == chosen] − π_w(c) ).
 *
 * ⚠ OFF-POLICY TRAP (axis-C lesson, [[nn-kernel-status]]): full-batch REINFORCE that ascends a FIXED logged
 * batch for many epochs is biased weighted-imitation of the logged choices, NOT `E_{π_w}[R]`.  The correct use
 * is the ON-POLICY re-log loop (train one step → deploy → re-log under `π_w` → retrain); `importanceClip`
 * bounds the variance of a few reused steps but does not fix the state-distribution shift.
 */
import { Util, logSumExp, type Real } from '../../mathutil';
import type { MoveClass } from '../../moves/move-descriptor';
import { makeLinearClassHead, type ClassHeadWeights } from './class-head';
import { MOVETYPE_STATE_FEATURE_DIM } from './features';
import type { MoveTypeRow } from './trajectory-logger';
import type { MoveTypePolicy } from './policy';

/** One class-head training example (one logged move-type row + its joined reward). */
export interface ClassTrainingExample {
    features: Float32Array;
    /** The chosen move's class (examples with a `null`/unclassified class are dropped upstream). */
    chosenClass: MoveClass;
    /** `log p(class|x)` under the behaviour policy (the logged `classLogProbs`) — the softmax base logits. */
    baseLogits: Map<MoveClass, number>;
    reward: number;
}

/** Per-class logit `baseLogit_c + w_c·features` (an infinite base logit — a never-selectable class — is kept). */
export function classLogits(
    features: Float32Array, baseLogits: Map<MoveClass, number>, weights: Map<MoveClass, ArrayLike<number>>,
): Map<MoveClass, number> {
    const out = new Map<MoveClass, number>();
    for (const [c, b] of baseLogits) {
        if (!Number.isFinite(b)) { out.set(c, b); continue; }
        const w = weights.get(c);
        let r = b;
        if (w !== undefined) { const n = Math.min(w.length, features.length); for (let d = 0; d < n; d++) r += w[d] * features[d]; }
        out.set(c, r);
    }
    return out;
}

/** Numerically-stable softmax over a class→logit map (shares `logSumExp`). */
export function classSoftmax(logits: Map<MoveClass, number>): Map<MoveClass, number> {
    const cs = [...logits.keys()];
    const z = logSumExp(cs.map(c => logits.get(c)!) as Real[]);
    const out = new Map<MoveClass, number>();
    for (const c of cs) out.set(c, Util.exp(logits.get(c)! - z));
    return out;
}

/** Mean-0 / unit-variance advantages (constant series ⇒ all-zero ⇒ no update). */
export function standardizeAdvantages(rewards: number[]): number[] {
    const n = rewards.length;
    if (n === 0) return [];
    let mean = 0; for (const r of rewards) mean += r; mean /= n;
    let v = 0; for (const r of rewards) v += (r - mean) * (r - mean); v /= n;
    const sd = Math.sqrt(v);
    return sd === 0 ? rewards.map(() => 0) : rewards.map(r => (r - mean) / sd);
}

/**
 * REINFORCE gradient `∇_w Σ A·log π_w(chosen)` per class, exact softmax score function.  Returns a
 * class→gradient map (each a length-`dim` Float64Array).  `importanceClip` reweights by the clipped ratio
 * `π_w(chosen)/π_base(chosen)` for reused (off-policy) batches.
 */
export function classPolicyGradient(
    examples: ClassTrainingExample[], advantages: number[], weights: Map<MoveClass, ArrayLike<number>>, dim: number,
    opts: { importanceClip?: number } = {},
): Map<MoveClass, Float64Array> {
    const grad = new Map<MoveClass, Float64Array>();
    const gradOf = (c: MoveClass): Float64Array => { let g = grad.get(c); if (!g) { g = new Float64Array(dim); grad.set(c, g); } return g; };
    for (let e = 0; e < examples.length; e++) {
        const ex = examples[e];
        const logits = classLogits(ex.features, ex.baseLogits, weights);
        const p = classSoftmax(logits);
        let adv = advantages[e];
        if (opts.importanceClip !== undefined) {
            const pBase = classSoftmax(ex.baseLogits);
            const pb = pBase.get(ex.chosenClass) ?? 0;
            const ratio = pb > 0 ? (p.get(ex.chosenClass) ?? 0) / pb : 0;
            adv *= Math.min(ratio, opts.importanceClip);
        }
        if (adv === 0) continue;
        const D = Math.min(dim, ex.features.length);
        for (const [c, pc] of p) {
            const g = gradOf(c);
            const indicator = c === ex.chosenClass ? 1 : 0;
            const coef = adv * (indicator - pc);
            if (coef === 0) continue;
            for (let d = 0; d < D; d++) g[d] += coef * ex.features[d];
        }
    }
    return grad;
}

export interface ClassTrainOpts {
    /** Learning rate (default 0.05). */
    lr?: number;
    /** Number of gradient steps over the (fixed) batch (default 1 — ON-POLICY-honest; >1 is off-policy). */
    epochs?: number;
    /** L2 shrinkage per step (default 0). */
    l2?: number;
    /** Off-policy importance clip for `epochs>1` (default undefined ⇒ no reweighting). */
    importanceClip?: number;
    /** Warm-start weights (default all-zero ⇒ start from the fixed-weight baseline). */
    init?: Map<MoveClass, ArrayLike<number>>;
}

export interface ClassTrainResult {
    weights: Map<MoveClass, Float64Array>;
    /** `Σ A·log π_w(chosen)` (the surrogate objective) per epoch — should ASCEND. */
    surrogate: number[];
}

/** Offline REINFORCE for the class head.  Default `epochs=1` is the on-policy-honest single step. */
export function trainClassHeadReinforce(examples: ClassTrainingExample[], opts: ClassTrainOpts = {}): ClassTrainResult {
    const lr = opts.lr ?? 0.05;
    const epochs = Math.max(1, Math.floor(opts.epochs ?? 1));
    const l2 = opts.l2 ?? 0;
    // The weight dim MATCHES the logged feature vector (scalars only, or scalars ++ seq embedding) — train==deploy.
    const dim = examples.length > 0 ? examples[0].features.length : MOVETYPE_STATE_FEATURE_DIM;
    const classes = new Set<MoveClass>();
    for (const ex of examples) for (const c of ex.baseLogits.keys()) classes.add(c);
    const weights: Map<MoveClass, Float64Array> = new Map();
    for (const c of classes) weights.set(c, Float64ArrayFrom(opts.init?.get(c), dim));
    const advantages = standardizeAdvantages(examples.map(e => e.reward));
    const surrogate: number[] = [];
    for (let epoch = 0; epoch < epochs; epoch++) {
        // Surrogate BEFORE the step (epoch 0 = at the warm-start / baseline).
        let s = 0;
        for (let e = 0; e < examples.length; e++) {
            const p = classSoftmax(classLogits(examples[e].features, examples[e].baseLogits, weights));
            s += advantages[e] * Util.log(Math.max(p.get(examples[e].chosenClass) ?? 1e-300, 1e-300));
        }
        surrogate.push(s);
        const grad = classPolicyGradient(examples, advantages, weights, dim, { importanceClip: epochs > 1 ? opts.importanceClip : undefined });
        for (const [c, w] of weights) {
            const g = grad.get(c);
            for (let d = 0; d < w.length; d++) w[d] = w[d] + lr * (g ? g[d] : 0) - lr * l2 * w[d];
        }
    }
    return { weights, surrogate };
}

function Float64ArrayFrom(src: ArrayLike<number> | undefined, dim: number): Float64Array {
    const a = new Float64Array(dim);
    if (src) for (let i = 0; i < Math.min(dim, src.length); i++) a[i] = src[i];
    return a;
}

/** Join logged rows with per-row rewards into class-head training examples (dropping unclassified rows). */
export function examplesFromMoveTypeRows(rows: MoveTypeRow[], rowRewards: number[]): ClassTrainingExample[] {
    const out: ClassTrainingExample[] = [];
    for (let i = 0; i < rows.length; i++) {
        const r = rows[i];
        if (r.chosenClass === null) continue;
        const baseLogits = new Map<MoveClass, number>();
        for (const [c, lp] of Object.entries(r.classLogProbs)) baseLogits.set(c as MoveClass, lp);
        out.push({ features: Float32Array.from(r.features), chosenClass: r.chosenClass as MoveClass, baseLogits, reward: rowRewards[i] });
    }
    return out;
}

/** Deploy trained weights as a live {@link MoveTypePolicy} (Float64 → Float32; the class head's deploy form). */
export function deployClassHead(weights: Map<MoveClass, Float64Array>): MoveTypePolicy {
    const f32: ClassHeadWeights = new Map();
    for (const [c, w] of weights) f32.set(c, Float32Array.from(w));
    return makeLinearClassHead(f32);
}
