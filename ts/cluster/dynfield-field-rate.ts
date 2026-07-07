/**
 * Dynfield Increment B — per-CLUSTER field-flip rate Γ+I (`\secref{tkfdp-dynfield}`).
 *
 * The single scalar field-flip rate `ρ_chain` is lifted to a discretised-Γ+invariant MIXTURE: each
 * coupled block independently draws a field-rate multiplier `m_b`, either
 *   - `m_0 = 0` (the INVARIANT / field-frozen atom, prior probability `p_inv`), or
 *   - `m_b = ` one of the `K_r` equal-mass quantile-MEANS of Γ(α_γ, 1/α_γ) (mean 1), each with prior
 *     probability `(1 − p_inv)/K_r`.
 * The effective field rate is `ρ_chain·m_b`, and the block likelihood MARGINALISES over `b`:
 *   `logSumExp_b [ logW_b + blockLogLikAtRate(ρ_chain·m_b) ]`
 * (the OUTER log-sum — B wraps the already-log block scorer; contrast Increment C which is an INNER
 * linear matrix mixture inside the per-column `branchP`).  At `m_0 = 0` the field never jumps ⇒ the
 * per-class-GTR-singleton limit (`ρ_chain → 0`, the existing LaTeX reduction), which the MM scorer
 * scores EXACTLY (β = 1, pfRow = identity, jump = 0).
 *
 * MASTER REDUCTION (bit-identical-when-off): `K_r = 1, p_inv = 0` ⇒ a single bin at `m_1 = 1`
 * ({@link yangGammaBinMeans}`(1, ·) = [1.0]` EXACTLY), so the outer `logSumExp` collapses to the ONE
 * Increment-A term at `ρ_chain·1`.
 */
import { Real , Util } from '../mathutil';
import { yangGammaBinMeans } from '../substmodels/gamma';

/** A discretised-Γ+invariant rate mixture: parallel `rates[b]` (multipliers `m_b ≥ 0`) and
 *  `logW[b]` (log prior weights, `Σ_b exp(logW_b) = 1`).  The `m = 0` bin (present iff `p_inv > 0`)
 *  is FIRST; the `K_r` Γ quantile-mean bins follow. */
export interface RateBins {
  /** Rate multipliers `m_b` (the invariant atom, if present, is `0`). */
  rates: Real[];
  /** Log prior weights (normalised: `logSumExp(logW) = 0`). */
  logW: Real[];
}

/** The single-bin `[{m:1, w:1}]` mixture (no rate variation) — the Increment-A default for BOTH the
 *  field-rate (B) and site-rate (C) axes. */
export const SINGLE_RATE_BIN: RateBins = { rates: [1], logW: [0] };

/**
 * The shared discretised-Γ+I rate-bin builder (used by BOTH the field-rate (B) and site-rate (C)
 * axes — the ONLY difference between the axes is how a `m = 0` bin is INTERPRETED downstream, not
 * the bin structure).  `K_r` equal-mass Γ(α, 1/α) quantile-means with weight `(1 − p_inv)/K_r`
 * each, plus (iff `p_inv > 0`) a single `m = 0` invariant atom with weight `p_inv`.
 *
 * `p_inv = 0` ⇒ no invariant atom (the mixture is the plain `K_r`-bin Γ).  `p_inv = 1` ⇒ ONLY the
 * `m = 0` atom (the Γ bins get weight 0 = `logW −∞`, dropped).  `K_r = 1, p_inv = 0` ⇒ the single
 * `[m = 1, logW = 0]` bin (the master-reduction bit-check).
 */
export function discretisedGammaInvBins(Kr: number, alphaGamma: Real, pInv: Real): RateBins {
  if (!(Kr >= 1) || !Number.isInteger(Kr)) throw new Error(`discretisedGammaInvBins: Kr must be an integer ≥ 1, got ${Kr}`);
  if (!(pInv >= 0 && pInv <= 1)) throw new Error(`discretisedGammaInvBins: pInv must be in [0,1], got ${pInv}`);
  const means = yangGammaBinMeans(Kr, alphaGamma);        // K_r quantile-MEANS, mean 1 (K_r=1 → [1.0])
  const rates: Real[] = [];
  const logW: Real[] = [];
  if (pInv > 0) { rates.push(0); logW.push(Util.log(pInv)); }
  const wGamma = (1 - pInv) / Kr;
  if (wGamma > 0) {
    const lwGamma = Util.log(wGamma);
    for (const m of means) { rates.push(m); logW.push(lwGamma); }
  }
  return { rates, logW };
}

/**
 * Increment B field-flip rate bins.  `pInv` = prior mass on the field-FROZEN atom (`m = 0 ⇒
 * ρ_chain·m = 0`, no field jumps); the remaining `1 − pInv` is split over `Kr` Γ(α_γ) quantile-mean
 * multipliers.  Defaults: `Kr = 1, pInv = 0 ⇒ [{rate:1, logW:0}]` (bit-identical to Increment A).
 */
export function fieldRateBins(Kr: number, alphaGamma: Real, pInv: Real): RateBins {
  return discretisedGammaInvBins(Kr, alphaGamma, pInv);
}
