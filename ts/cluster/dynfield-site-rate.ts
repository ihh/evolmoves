/**
 * Dynfield Increment C — per-SITE substitution rate Γ+I (`\secref{tkfdp-dynfield}`).
 *
 * Each column independently draws a substitution-rate multiplier `m^site_b` scaling its per-(class,
 * field) generator `Q^{(k,s)} = m^site_b · Q^{(k)}` (an eigenvalue scaling `ξ → m^site·ξ` reusing
 * the archetype eigendecomposition — no re-diagonalisation), either
 *   - `m^site_0 = 0` (the WITNESS-SITE invariant atom, prior probability `p_inv^site`), or
 *   - `m^site_b = ` one of `K_r_site` equal-mass Γ(α_γ^site) quantile-MEANS (mean 1), weight
 *     `(1 − p_inv^site)/K_r_site`.
 * The mixture is folded INSIDE the per-column `branchP` (a LINEAR matrix sum `Σ_b w_b·exp(Q·t·η·m_b)`
 * — contrast Increment B's OUTER log-sum), so the CLV logs the mass ONCE at the root.
 *
 * WITNESS-SITE atom (`m^site_0 = 0`, NOT Yang's "no evolution"): at `m = 0` the substitution operator
 * is `exp(0) = I` on the NO-JUMP field path, so a residue is frozen WHILE the shared field holds; but
 * the ≥1-JUMP field path resets the residue to `π^{(k(c,θ_Y))}` regardless of rate.  Folding the bin
 * sum into the per-column `branchP` (which multiplies the no-jump β-path, leaving the jump reset-to-π
 * path rate-independent) realises exactly this: no-jump ⇒ `Σ_b w_b·exp(Q·t·m_b)` (incl. `w_0·I`),
 * jump ⇒ reset-to-π.  Placing the sum OUTSIDE (a block/root-level log-sum) would instead give the
 * unconditional `𝟙[X=Y]` of Yang's +I — the witness atom would degenerate.  (The bin STRUCTURE here
 * is identical to Increment B's {@link discretisedGammaInvBins}; only the emission-fold locus differs.)
 *
 * MASTER REDUCTION (bit-identical-when-off): `K_r_site = 1, p_inv^site = 0` ⇒ a single bin at
 * `m_1 = 1`, so the per-column `branchP` mixture is exactly `exp(Q·t·η·1)` — Increment A's `branchP`.
 */
import * as math from 'mathjs';
import { Real , Util } from '../mathutil';
import { RateBins, SINGLE_RATE_BIN, discretisedGammaInvBins } from './dynfield-field-rate';

export type { RateBins };

/** The default single-bin site-rate mixture `[{m:1, w:1}]` — the Increment-A branchP (no mixing).
 *  Alias of the axis-neutral {@link SINGLE_RATE_BIN}. */
export const SINGLE_SITE_RATE_BIN: RateBins = SINGLE_RATE_BIN;

/** A stable cache-key signature for a site-rate-bin mixture (folded into the per-(class,field,len)
 *  `branchP` expm cache key so Increment C does not collide the Increment-A cache).  The single-bin
 *  default returns `''` so the K=1 cache key is BYTE-IDENTICAL to Increment A (`${c}|${th}|${t}`). */
export function siteRateBinSig(bins: RateBins): string {
  if (bins.rates.length === 1 && bins.rates[0] === 1 && bins.logW[0] === 0) return '';
  // rate multipliers + weights fully determine the mixture matrix; join both.
  return `|sr:${bins.rates.map((m) => m.toPrecision(15)).join(',')};${bins.logW.map((w) => w.toPrecision(15)).join(',')}`;
}

/**
 * Build the LINEAR mixed branch-transition matrix `Σ_b w_b · exp(Q · t · η · m_b)` for one
 * (class, field) at branch length `t` — Increment C's per-column `branchP`.  `expmScaled(m)` returns
 * `exp(Q · t · η · m)` for a rate multiplier `m` (so the `m = 0` witness atom contributes `w_0 · I`).
 *
 * A single `[m=1, w=1]` bin returns exactly `expmScaled(1)` (bit-identical to Increment A — the
 * caller short-circuits so the mathjs matrix identity is preserved).
 */
export function mixedBranchP(bins: RateBins, expmScaled: (m: Real) => number[][]): number[][] {
  if (bins.rates.length === 1 && bins.rates[0] === 1 && bins.logW[0] === 0) return expmScaled(1);
  const w = bins.logW.map((lw) => Util.exp(lw));
  let out: number[][] | null = null;
  for (let b = 0; b < bins.rates.length; b++) {
    const P = expmScaled(bins.rates[b]);
    if (out === null) out = P.map((row) => row.map((v) => w[b] * v));
    else for (let i = 0; i < out.length; i++) for (let j = 0; j < out.length; j++) out[i][j] += w[b] * P[i][j];
  }
  return out!;
}

/** `exp(Q·t·η·m)` from the m=1 scaled generator `Qbase = Q·t·η`.  Scaling by `m` is a pure
 *  TIME-RESCALE of the whole compound generator, so it preserves reversibility w.r.t. π (unlike a
 *  per-state exit multiplier) — the LaTeX reversibility-note qualification.  Cost note: this calls
 *  mathjs `expm` per rate bin (K_r_site+1 dense expms per unique (class,field,length)); the RESULT is
 *  cached under the site-rate-bin signature (`siteRateBinSig`) so the expm blow-up at protein A=20 is
 *  paid once per distinct branch/mixture, not per scorer call.  (A literal eigendecomposition-reuse
 *  `ξ→m·ξ` — the design's cost refinement — would avoid re-diagonalising per bin; deferred, this is a
 *  perf-only change that does not affect the value.) */
export function expmScaledFromQ(Qbase: Real[][]): (m: Real) => number[][] {
  return (m: Real) => (math.expm(math.matrix(Qbase.map((row) => row.map((q) => q * m)))).toArray() as number[][]);
}

/**
 * Increment C per-site substitution rate bins.  `pInv` = prior mass on the witness-site invariant
 * atom (`m = 0`); the remaining `1 − pInv` is split over `Kr` Γ(α_γ^site) quantile-mean multipliers.
 * Structurally identical to {@link import('./dynfield-field-rate').fieldRateBins} — the difference is
 * the emission-fold locus (this axis folds `Σ_b w_b·exp(Q·t·η·m_b)` into per-column `branchP`).
 * Defaults: `Kr = 1, pInv = 0 ⇒ [{rate:1, logW:0}]` (bit-identical to Increment A).
 */
export function siteRateBins(Kr: number, alphaGamma: Real, pInv: Real): RateBins {
  return discretisedGammaInvBins(Kr, alphaGamma, pInv);
}
