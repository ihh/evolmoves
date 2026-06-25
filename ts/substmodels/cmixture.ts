/**
 * Data-informed block-Gibbs sampler for an immutable site-class substitution
 * mixture (LaTeX `\secref{subparamgibbsmix}`) — the second consumer of the
 * block-Gibbs conditional engine (`./block-gibbs.ts`), after the GTR sampler.
 *
 * The substitution model is a {@link BlockyRateMatrix} of `C` classes sharing
 * one exchangeability matrix `ρ` and differing only in their equilibria — the
 * empirical profile-mixture (LG+C / CAT) form `Q_c = ρ_ij π^{(c)}_j`.  Three
 * parameter groups are resampled from the data-informed conditionals built from
 * the mixture Holmes–Rubin E-step ({@link holmesRubinMixtureEStep}):
 *
 *   - mixing weights  `w ~ Dirichlet(α_w + n_c)`            (full simplex);
 *   - per-class profiles `π^{(c)}` — the uniformization-Dirichlet sub-simplex
 *     block move of `\secref{subparamgibbs}`, run on ONE class per move;
 *   - shared exchangeabilities `ρ` — the Gamma-block move, pooling the dwell
 *     times and counts over classes (default weight 0; weakly identified).
 *
 * Each is Metropolis–Hastings (the conditional uses the E-step at the current
 * state; the reverse density recomputes it at the proposed state), so all are
 * detailed-balance-exact for the mixture target.  State lives in the canonical
 * `mix.*` slots, folded into `params.sub` by {@link tkf92ParamsFromState} via
 * {@link mixtureRateMatrixFromSlots} (the SAME builder the operators use to run
 * the E-step, so the model is identical on both paths).
 */
import { BlockyRateMatrix } from '../submat';
import { Real } from '../mathutil';
import { gtrParamsFromRateMatrix } from './gtr';

/**
 * Decompose a {@link BlockyRateMatrix} site-class mixture into the canonical
 * `mix.*` slot form for SEEDING a C-mixture chain (so a chain starts at the
 * supplied model, e.g. LG+C10, not a uniform draw).  Returns the mixing
 * `weights` (`w_c = ` class weight), the flattened per-class `frequencies`
 * (`C·k`, class `c` at `[c·k, c·k+k)`), and the SHARED `exchangeabilities`
 * (taken from class 0 — in a profile mixture every class carries the same `ρ`;
 * `gtrParamsFromRateMatrix` returns it simplex-normalised, the scale being
 * absorbed by the per-class unit-rate fold exactly as in the GTR seed).
 */
export function mixtureParamsFromRateMatrix(
    blocky: BlockyRateMatrix,
): { weights: Real[]; frequencies: Real[]; exchangeabilities: Real[] } {
    const C = blocky.getNumClasses();
    const weights: Real[] = [];
    const frequencies: Real[] = [];
    let exchangeabilities: Real[] | null = null;
    for (let c = 0; c < C; c++) {
        weights.push(blocky.getClassWeight(c));
        const { exchangeabilities: exchC, frequencies: piC } = gtrParamsFromRateMatrix(blocky.getClassDense(c));
        if (c === 0) exchangeabilities = exchC;     // shared ρ — class 0 is canonical
        for (const p of piC) frequencies.push(p);
    }
    return { weights, frequencies, exchangeabilities: exchangeabilities! };
}
