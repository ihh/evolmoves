/**
 * Attention-based candidate scorer for the neural attachment proposal (v-next, Ian 2026-07-04).
 *
 * Replaces the linear residual `Σ_d w_d f_c[d]` with a single cross-attention layer:
 *
 *     residual_c = (q · k_c) / √d ,   q = W_Q · g ,   k_c = W_K · f_c
 *
 * where `g` is a per-PRUNE context vector (from the detachment point) and `f_c` the per-CANDIDATE feature
 * vector.  The residual is ADDED to the base selection logit `β·sSubst_c` — so it rides the MTM selection,
 * never the acceptance, and is DB-safe for any parameters by the Extension-I firewall.  At `W_K = 0` (or
 * `W_Q = 0`) the residual is 0 ⇒ bit-identical to the base likelihood-weighted policy.
 *
 * Training is the SAME REINFORCE objective as the linear model — `∇_θ Σ A·log π_θ(chosen)` — with the
 * softmax score function generalised through the bilinear form.  The per-batch gradient is analytic and
 * finite-difference-checkable (the sole correctness gate, `nn-attention.test.ts`):
 *
 *     ∂ residual_c / ∂ W_K[a][b] = q[a]·f_c[b]/√d ,   ∂ residual_c / ∂ W_Q[a][b] = k_c[a]·g[b]/√d
 *  ⇒  gW_K[a][b] = Σ_e A_e·q_e[a]/√d·(f_chosen[b] − E_π[f_·[b]])
 *     gW_Q[a][b] = Σ_e A_e·g_e[b]/√d·(k_chosen[a] − E_π[k_·[a]])
 *
 * Pure + offline: no rng, no sampler contact (mirrors nn-train.ts).  NOT a correctness gate for the chain
 * (that is the firewall + featurizer invariance); this only fits selection weights.
 */
import { Real, logSumExp, Util } from '../../mathutil';
import { seededRNG } from '../../rng';

/** Attention parameters.  `WQ` is `d×Dctx`, `WK` is `d×Dcand`, both ROW-MAJOR Float64Array.  Zero ⇒ the
 *  residual is identically 0 (the base policy). */
export interface AttentionParams {
    WQ: Float64Array; WK: Float64Array;
    d: number; Dctx: number; Dcand: number;
}

/** Zero-initialised params (⇒ residual 0 ⇒ base policy exactly). */
export function initAttentionParams(d: number, Dctx: number, Dcand: number): AttentionParams {
    return { WQ: new Float64Array(d * Dctx), WK: new Float64Array(d * Dcand), d, Dctx, Dcand };
}

/** query `q = W_Q·g`  (length d). */
function query(g: number[], p: AttentionParams): Float64Array {
    const q = new Float64Array(p.d);
    for (let a = 0; a < p.d; a++) { let s = 0; for (let b = 0; b < p.Dctx; b++) s += p.WQ[a * p.Dctx + b] * g[b]; q[a] = s; }
    return q;
}
/** key `k_c = W_K·f_c` (length d). */
function key(f: number[], p: AttentionParams): Float64Array {
    const k = new Float64Array(p.d);
    // skip non-finite feature entries (an unscorable candidate carries −Infinity in feature 0) — else
    // `WK·(−∞)` poisons the key with NaN (the −Infinity class the audit flagged for the linear path).
    for (let a = 0; a < p.d; a++) { let s = 0; for (let b = 0; b < p.Dcand; b++) { const fb = f[b]; if (Number.isFinite(fb)) s += p.WK[a * p.Dcand + b] * fb; } k[a] = s; }
    return k;
}

/** Per-candidate additive residual logits `(q·k_c)/√d`.  `candFeatures[c]` length `Dcand`; `context` length
 *  `Dctx`.  Non-finite feature entries (an unscorable candidate) are skipped in the dot products. */
export function attentionResidualLogits(candFeatures: number[][], context: number[], p: AttentionParams): number[] {
    const inv = 1 / Math.sqrt(p.d);
    const q = query(context, p);
    return candFeatures.map((f) => {
        const k = key(f, p);
        let dot = 0;
        for (let a = 0; a < p.d; a++) dot += q[a] * k[a];
        return Number.isFinite(dot) ? dot * inv : 0;
    });
}

/** Numerically-stable softmax (shared with nn-train). */
function softmax(logits: number[]): number[] {
    if (logits.length === 0) return [];
    const z = logSumExp(logits as Real[]);
    return logits.map((l) => Util.exp(l - z));
}

/** One training example for the attention model: candidate features, the prune context, the logged base
 *  logits (behaviour-policy selection logits), the chosen index, and the (already-computed) advantage. */
export interface AttnExample {
    candFeatures: number[][]; context: number[]; baseLogits: number[]; chosenIdx: number;
}

/** REINFORCE policy gradient of `Σ_e A_e·log π_θ(chosen_e)` w.r.t. (WQ, WK).  `π_θ = softmax(baseLogits +
 *  attentionResidual)`.  Analytic bilinear score function (FD-checkable).  A move with <2 candidates
 *  contributes nothing. */
export function attentionPolicyGradient(examples: AttnExample[], advantages: number[], p: AttentionParams): { gWQ: Float64Array; gWK: Float64Array } {
    const inv = 1 / Math.sqrt(p.d);
    const gWQ = new Float64Array(p.WQ.length), gWK = new Float64Array(p.WK.length);
    for (let e = 0; e < examples.length; e++) {
        const ex = examples[e];
        const K = ex.candFeatures.length;
        if (K < 2) continue;
        const adv = advantages[e];
        if (adv === 0) continue;
        const g = ex.context;
        const q = query(g, p);
        const keys = ex.candFeatures.map((f) => key(f, p));
        const resid = keys.map((k) => { let dot = 0; for (let a = 0; a < p.d; a++) dot += q[a] * k[a]; return Number.isFinite(dot) ? dot * inv : 0; });
        const logits = ex.baseLogits.map((bl, c) => Number.isFinite(bl) ? bl + resid[c] : bl);
        const prob = softmax(logits);
        const ci = ex.chosenIdx;
        // E_π[f_·[b]] and E_π[k_·[a]]
        const Ef = new Float64Array(p.Dcand), Ek = new Float64Array(p.d);
        for (let c = 0; c < K; c++) {
            const pc = prob[c]; if (pc === 0) continue;
            const fc = ex.candFeatures[c];
            for (let b = 0; b < p.Dcand; b++) if (Number.isFinite(fc[b])) Ef[b] += pc * fc[b];
            for (let a = 0; a < p.d; a++) Ek[a] += pc * keys[c][a];
        }
        const fchosen = ex.candFeatures[ci], kchosen = keys[ci];
        // gWK[a][b] = A·q[a]·inv·(fchosen[b] − Ef[b]) ; gWQ[a][b] = A·g[b]·inv·(kchosen[a] − Ek[a])
        for (let a = 0; a < p.d; a++) {
            const dkA = adv * inv * (kchosen[a] - Ek[a]);
            for (let b = 0; b < p.Dctx; b++) gWQ[a * p.Dctx + b] += dkA * g[b];
            const qAinv = adv * inv * q[a];
            for (let b = 0; b < p.Dcand; b++) { const fb = Number.isFinite(fchosen[b]) ? fchosen[b] : 0; gWK[a * p.Dcand + b] += qAinv * (fb - Ef[b]); }
        }
    }
    return { gWQ, gWK };
}

/** Fit the attention params by full-batch REINFORCE gradient ASCENT with L2.  Params start at ZERO ⇒ the
 *  base policy; a no-signal batch leaves them ~0.  `advantages` are pre-standardised (as in the linear path). */
export function trainAttention(
    examples: AttnExample[], advantages: number[],
    opts: { d: number; Dctx: number; Dcand: number; lr?: number; epochs?: number; l2?: number; seed?: number; initScale?: number },
): AttentionParams {
    const lr = opts.lr ?? 0.05, epochs = Math.max(0, Math.floor(opts.epochs ?? 200)), l2 = opts.l2 ?? 0;
    // SMALL-RANDOM init breaks the bilinear SADDLE at 0: there both gradients vanish (∂/∂WK ∝ q = 0 when
    // WQ=0; ∂/∂WQ ∝ k = 0 when WK=0), so a zero-init model can never leave the base policy.  Standard NN
    // symmetry-breaking; the residual is DB-safe for ANY params (firewall), and "off" = no residual supplied.
    const rng = seededRNG(opts.seed ?? 12345);
    const scale = opts.initScale ?? 0.1;
    const p = initAttentionParams(opts.d, opts.Dctx, opts.Dcand);
    for (let i = 0; i < p.WQ.length; i++) p.WQ[i] = (rng() - 0.5) * scale;
    for (let i = 0; i < p.WK.length; i++) p.WK[i] = (rng() - 0.5) * scale;
    for (let ep = 0; ep < epochs; ep++) {
        const { gWQ, gWK } = attentionPolicyGradient(examples, advantages, p);
        for (let i = 0; i < p.WQ.length; i++) p.WQ[i] += lr * (gWQ[i] - l2 * p.WQ[i]);
        for (let i = 0; i < p.WK.length; i++) p.WK[i] += lr * (gWK[i] - l2 * p.WK[i]);
    }
    return p;
}

/** The advantage-weighted log-prob of the chosen actions under `p` — the ascent diagnostic (matches the FD
 *  reference in the test). */
export function attentionObjective(examples: AttnExample[], advantages: number[], p: AttentionParams): number {
    let obj = 0;
    for (let e = 0; e < examples.length; e++) {
        const ex = examples[e]; if (ex.candFeatures.length < 2) continue;
        const resid = attentionResidualLogits(ex.candFeatures, ex.context, p);
        const logits = ex.baseLogits.map((bl, c) => Number.isFinite(bl) ? bl + resid[c] : bl);
        const prob = softmax(logits);
        obj += advantages[e] * Util.log(Math.max(prob[ex.chosenIdx], 1e-300));
    }
    return obj;
}
