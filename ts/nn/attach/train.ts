/**
 * EvolBrew 0D / P2 — offline REINFORCE trainer for the learned attachment residual.
 *
 * The correctness-neutral, OFFLINE half of the neural-proposal kernel (`\secref{nnkernel}` /
 * `\secref{nnreward}`): given self-sufficient trajectory rows (the v2 JSONL — per-candidate
 * `features` + the behaviour-policy `logWs` + the `chosenIdx`) and a per-move reward, fit the
 * residual `f_θ` by policy gradient so the chain mixes faster.  Nothing here ever touches the
 * sampler or its acceptance — training is entirely offline; the fitted weights are only later
 * deployed as an `attachmentPolicy.candidateScorer` residual (P1), behind the MH firewall.
 *
 * The v1 residual is LINEAR: `f_θ(features_i) = Σ_d w_d · features_i[d]` (an MLP is a drop-in
 * refinement — same score-function gradient through backprop; named deferral).  The policy is
 *   π_θ(i | move) = softmax_i( baseLogits_i + f_θ(features_i) ),
 * where `baseLogits` = the logged `logWs` (the behaviour policy that generated the data — the
 * likelihood-weighted `β·sSubst` at f_θ≡0).  At `w = 0` the policy is EXACTLY the base policy,
 * so training starts from the hand-designed proposal ("at worst recovers current proposal").
 *
 * REINFORCE (`\eqref{eq:nnreinforce}`): ascend `J = E[ Σ_t A_t · log π_θ(a_t|s_t) ]` with the
 * advantage `A_t` a per-batch-standardised windowed-MSD reward (the sibling-LOO/RLOO baseline of
 * decision (10) is a variance-reduction refinement over this batch-mean floor — named deferral).
 * The softmax score-function makes the per-move gradient exact and finite-difference-checkable:
 *   ∇_w log π_θ(chosen) = features_chosen − Σ_i π_i · features_i .
 */
import { Real, logSumExp, Util } from '../../mathutil';
import type { TrajectoryRow } from '../shared/trajectory-logger';
import type { AttachScorerCtx } from '../../priors';
import { extractCandidateFeatures } from './features';

/** One offline training example = one logged reattach move + its assembled reward. */
export interface TrainingExample {
    /** Per-candidate feature vectors (K × D), from a v2 trajectory row's `features`. */
    features: number[][];
    /** Per-candidate behaviour-policy logits (K) — the logged `logWs` (= `β·sSubst` at f_θ≡0). */
    baseLogits: number[];
    /** Index of the candidate the behaviour policy actually selected. */
    chosenIdx: number;
    /** Scalar return for this move (the assembled windowed-MSD reward). */
    reward: number;
}

/** Residual selection logits `baseLogits_i + w·features_i` for one move (K entries). */
export function residualLogits(features: number[][], baseLogits: number[], w: Float64Array): number[] {
    return features.map((f, i) => {
        // Unscorable / probability-zero candidate (baseLogit −Infinity, or a null restored to non-finite):
        // keep it AS-IS.  Adding a residual to a zero-probability candidate is meaningless, and `w·(−∞)`
        // poisons the run with NaN — the sSubst=−Infinity class the audit flagged (2026-07-04).
        if (!Number.isFinite(baseLogits[i])) return baseLogits[i];
        let r = baseLogits[i];
        for (let d = 0; d < w.length; d++) { const fd = f[d]; if (Number.isFinite(fd)) r += w[d] * fd; }
        return r;
    });
}

/** Numerically-stable softmax (shares `mathutil.logSumExp`). */
export function softmax(logits: number[]): number[] {
    if (logits.length === 0) return [];
    const z = logSumExp(logits as Real[]);
    return logits.map((l) => Util.exp(l - z));
}

/** Standardise a reward series to mean-0 / unit-variance advantages (the per-batch advantage
 *  normalisation of the design; a constant series ⇒ all-zero advantages ⇒ no update). */
export function standardizeAdvantages(rewards: number[]): number[] {
    const n = rewards.length;
    if (n === 0) return [];
    let mean = 0;
    for (const r of rewards) mean += r;
    mean /= n;
    let v = 0;
    for (const r of rewards) v += (r - mean) * (r - mean);
    v /= n;
    const sd = Math.sqrt(v);
    if (sd === 0) return rewards.map(() => 0);
    return rewards.map((r) => (r - mean) / sd);
}

/**
 * The REINFORCE policy gradient `∇_w Σ_examples A · log π_θ(chosen)` for the linear residual,
 * with pre-computed per-example advantages `A` (index-aligned with `examples`).  Uses the exact
 * softmax score-function `features_chosen − E_π[features]`, so it matches a finite-difference of
 * `Σ A·log π_θ(chosen)` (the gate in `nn-train.test.ts`).  A move with < 2 candidates contributes
 * nothing (no selection freedom).
 */
export function policyGradient(
    examples: TrainingExample[], advantages: number[], w: Float64Array,
    opts: { importanceClip?: number } = {},
): Float64Array {
    const D = w.length;
    const grad = new Float64Array(D);
    for (let e = 0; e < examples.length; e++) {
        const ex = examples[e];
        const K = ex.features.length;
        if (K < 2) continue;
        const p = softmax(residualLogits(ex.features, ex.baseLogits, w));   // π_w
        let adv = advantages[e];
        // Off-policy correction: the actions were drawn under π_base (the logged behaviour policy), so
        // reusing them at w≠0 needs the per-action importance ratio π_w(chosen)/π_base(chosen) — else the
        // estimator is a biased weighted-imitation of the base policy's own choices.  Clip to bound variance.
        if (opts.importanceClip !== undefined) {
            const pBase = softmax(ex.baseLogits);
            const ratio = pBase[ex.chosenIdx] > 0 ? p[ex.chosenIdx] / pBase[ex.chosenIdx] : 0;
            adv *= Math.min(ratio, opts.importanceClip);
        }
        if (adv === 0) continue;
        for (let d = 0; d < D; d++) {
            let ef = 0;
            // E_π[features]: skip zero-probability candidates (an unscorable −Inf-logit candidate has p=0 but
            // may carry a non-finite feature — `0·(−∞)=NaN` would poison the gradient; audit 2026-07-04).
            for (let i = 0; i < K; i++) { if (p[i] !== 0 && Number.isFinite(ex.features[i][d])) ef += p[i] * ex.features[i][d]; }
            grad[d] += adv * (ex.features[ex.chosenIdx][d] - ef);
        }
    }
    return grad;
}

/** {@link trainReinforce} options. */
export interface TrainOpts {
    /** Learning rate (gradient-ASCENT step). Default 0.05. */
    lr?: number;
    /** Number of full-batch passes. Default 200. */
    epochs?: number;
    /** L2 weight decay on the residual weights (keeps `f_θ` a gentle residual). Default 0. */
    l2?: number;
    /** Feature indices whose weight is FROZEN at 0 (never updated).  Use `[0]` to freeze the sSubst
     *  anchor so the residual can only ADD structural nudges on top of the fixed `β·sSubst` likelihood
     *  policy — it cannot re-weight or invert the anchor (findings 2026-07-03: an unfrozen sSubst weight
     *  learned to −67, flipping the likelihood signal). */
    freezeFeatureIndices?: number[];
    /** Off-policy correction (findings 2026-07-03): the data is logged ONCE under the base policy, but the
     *  score-function estimator is on-policy — so reusing it for many epochs at `w≠0` is BIASED.  When set,
     *  each logged action's advantage is multiplied by the CLIPPED per-action importance ratio
     *  `min(π_w(chosen)/π_base(chosen), importanceClip)` — restoring unbiasedness in the ACTION given the
     *  visited states (it does NOT correct the off-policy STATE distribution; that needs on-policy re-logging).
     *  At `w=0` the ratio is 1 (on-policy).  A typical clip is ~10.  Unset ⇒ the (biased) uncorrected form. */
    importanceClip?: number;
}

/** Result of a training run. */
export interface TrainResult {
    /** The fitted residual weights (length D = feature dim; zero-init reproduces the base policy). */
    w: Float64Array;
    /** Mean raw reward over the batch (the batch-mean baseline). */
    rewardMean: number;
    /** Per-epoch mean of `Σ_i π_i·(advantage)` proxy of expected advantage under the current policy. */
    objectiveTrace: number[];
}

/**
 * Fit the linear residual by full-batch REINFORCE with a per-batch-standardised advantage.  Weights
 * start at ZERO (⇒ the base likelihood-weighted policy), so a no-signal dataset leaves them ~0 and the
 * deployed residual stays ≈ the hand-designed proposal.  Offline + pure: no rng, no sampler contact.
 */
export function trainReinforce(examples: TrainingExample[], opts: TrainOpts = {}): TrainResult {
    const lr = opts.lr ?? 0.05;
    const epochs = Math.max(0, Math.floor(opts.epochs ?? 200));
    const l2 = opts.l2 ?? 0;
    const D = examples.find((e) => e.features.length > 0)?.features[0].length ?? 0;
    const w = new Float64Array(D);
    const rewards = examples.map((e) => e.reward);
    const advantages = standardizeAdvantages(rewards);
    let rewardMean = 0;
    for (const r of rewards) rewardMean += r;
    rewardMean = rewards.length ? rewardMean / rewards.length : 0;

    const frozen = new Set(opts.freezeFeatureIndices ?? []);
    const objectiveTrace: number[] = [];
    for (let ep = 0; ep < epochs; ep++) {
        const g = policyGradient(examples, advantages, w, { importanceClip: opts.importanceClip });
        for (let d = 0; d < D; d++) { if (frozen.has(d)) continue; w[d] += lr * (g[d] - l2 * w[d]); }  // frozen ⇒ stays 0
        // Diagnostic: the advantage-weighted log-prob of the chosen actions under the current policy.
        let obj = 0;
        for (let e = 0; e < examples.length; e++) {
            const ex = examples[e];
            if (ex.features.length < 2) continue;
            const p = softmax(residualLogits(ex.features, ex.baseLogits, w));
            obj += advantages[e] * Util.log(Math.max(p[ex.chosenIdx], 1e-300));
        }
        objectiveTrace.push(obj);
    }
    return { w, rewardMean, objectiveTrace };
}

// ---------------------------------------------------------------------------
// Reward join — assemble per-move rewards + training examples from logged rows.
// ---------------------------------------------------------------------------

/**
 * Build the DEPLOYABLE residual `f_θ(ctx) = w · features(ctx)` from fitted weights — an
 * `attachmentPolicy.candidateScorer` (`\secref{nnresidual}`) the reattachment kernel adds to each
 * candidate's selection logit.  It featurises the candidate with the SAME
 * `nn-features.extractCandidateFeatures` used in training, so training and deployment see identical
 * inputs (no train/deploy drift).  The featurizer is a deterministic function of the CANONICAL history,
 * so the residual rides the forward and reverse selection normalisers symmetrically ⇒ detailed balance
 * is preserved for ANY `w` (the Extension-I firewall; correctness is MH-owned).  At `w = 0` (or all-zero)
 * it returns `0` for every candidate ⇒ the chain is BIT-IDENTICAL to the base likelihood-weighted policy.
 * Weights shorter/longer than the feature dim are truncated to the overlap (extra features ⇒ weight 0).
 */
export function makeLinearResidualScorer(w: Float64Array | number[]): (ctx: AttachScorerCtx) => Real {
    // PARKED (Ian, 2026-07-10): axis-C (neural reattachment) must migrate to the selectssm Mamba (single-source
    // burn, as axis-A now is — ~/selectssm, ihh/selectssm; see the nn-kernel-status memory) before use; its
    // ts/nn/shared/ssm.ts featurizer is the deprecated hand-rolled toy.  Complain LOUDLY if deployed.  The
    // pre-park impl below is preserved for the migration — remove this throw once the scorer is rebuilt on the
    // selectssm composite.
    throw new Error(
        'Axis-C neural reattachment residual is PARKED — it must be rebuilt on the selectssm Mamba (single-source '
        + 'burn, like axis-A) before deployment; see the nn-kernel-status memory. Remove the guard in '
        + 'ts/nn/attach/train.ts:makeLinearResidualScorer once migrated.',
    );
    const ww = w instanceof Float64Array ? w : Float64Array.from(w);
    return (ctx: AttachScorerCtx): Real => {
        const f = extractCandidateFeatures({
            history: ctx.history, j: ctx.j, x: ctx.x, l: ctx.edge.l, n: ctx.edge.n, sSubst: ctx.sSubst, setSSubst: ctx.setSSubst,
        });
        const D = Math.min(ww.length, f.length);
        let r = 0;
        for (let d = 0; d < D; d++) r += ww[d] * f[d];
        return r;
    };
}

/** Adapt v2 trajectory rows + a per-row reward into {@link TrainingExample}s (index-aligned). */
export function examplesFromRows(rows: TrajectoryRow[], rowRewards: number[]): TrainingExample[] {
    return rows.map((r, k) => ({
        features: r.features,
        baseLogits: r.logWs,
        chosenIdx: r.chosenIdx,
        reward: rowRewards[k],
    }));
}

/**
 * Map each logged move to a per-move reward from the per-SAMPLE windowed-MSD rewards.  The
 * trajectory logs EVERY reattach move (per iteration); the reward is defined per THINNED sample
 * (`nn-reward.computeWindowedMSD`).  v1 rule: a move at iteration `i` is credited the reward of the
 * FIRST sample whose iteration is `>= i` (the sample the move contributes to); a move past the last
 * sample takes the last sample's reward; a move before the first sample takes the first sample's
 * reward.  `sampleIters` must be sorted ascending and index-aligned with `sampleRewards`.
 *
 * (A finer per-move credit assignment — discounted reward-to-go over the sample window — is a named
 * P2 refinement; this window-constant credit is the honest v1 that matches the per-window reward.)
 */
export function perMoveRewards(moveIters: number[], sampleRewards: number[], sampleIters: number[]): number[] {
    if (sampleRewards.length === 0) return moveIters.map(() => 0);
    return moveIters.map((it) => {
        // First sample with iter >= it (binary search; sampleIters sorted ascending).
        let lo = 0, hi = sampleIters.length;
        while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (sampleIters[mid] < it) lo = mid + 1; else hi = mid;
        }
        // Credit the move with the return that INCLUDES its OWN induced displacement: samples[lo] is the
        // post-move state, so the sample-step INTO it (r_{lo-1}) brackets the move ⇒ the return is G_{lo-1},
        // NOT G_lo (which starts at the NEXT block's displacement and omits the move's own jump — audit
        // 2026-07-04 item 2b).  Clamp: a move before the first sample ⇒ G_0; after the last ⇒ the terminal.
        return sampleRewards[Math.max(0, Math.min(lo, sampleRewards.length) - 1)];
    });
}
