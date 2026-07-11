/**
 * Electric Monk — the "take-the-alignment-on-faith" fixed-alignment profile (F1.7; formerly
 * "BEAST fast mode").  The Electric Monk (Douglas Adams, *Dirk Gently's Holistic Detective
 * Agency*) is a labour-saving device that believes things so you don't have to; here it believes
 * the input alignment so the sampler doesn't have to co-sample it.
 *
 * This module supplies ONE of the four composable pieces of the profile — the **indel → constant**
 * piece: an `ownsIndel` likelihood-factor plugin whose `'indel-pairhmm'` override returns a
 * CONSTANT `logIndel = 0`.  Because it OWNS the indel factor (a real `factorOverrideTerm`), it:
 *   - REPLACES the base TKF92 indel block, so the per-branch `TKF92JointPairHMM` + gap block is
 *     never even BUILT (the per-iteration speed win — see `makeTargetLogLikelihood`, `ts/mcmc.ts`,
 *     which takes the override branch and skips the pair-HMM construction entirely);
 *   - is AUTO mutually-exclusive with the other indel-factor owners (`--mixfrag`, `--sample-indel`,
 *     `--summed-out-msa`, MixDom) via `checkFactorExclusivity` (`ts/factor-registry.ts`) and
 *     `validateLikelihoodOverrideOwnership` (`ts/mcmc-runner.ts`), for free;
 *   - COMPOSES with any substitution-factor owner (GTR / CAT / +Γ / +I / codon models …), since
 *     it touches only the indel factor.
 *
 * The remaining three pieces are declarative descriptor fields consumed elsewhere, NOT code paths:
 *   - `PluginDescriptor.ingestGapsAsMissing` (gaps → fully-ambiguous wildcard leaves; `ts/iupac.ts`
 *     `decodeResidue(...,gapsAsMissing)`, applied in `ts/evolbrew/build-run.ts`);
 *   - the rectangular-alignment precondition (`validateComposition`, `ts/evolbrew/manifest-builder.ts`);
 *   - `PluginDescriptor.disablesMoves` (zero the re-aligning + realigning-topology moves; applied in
 *     `ts/run-analysis.ts`, effect-derived canonical set `ELECTRIC_MONK_DISABLED_MOVES` in
 *     `ts/mcmc-runner.ts`).
 *
 * On a fixed alignment with gaps ingested as missing data, the resulting target is exactly the
 * BEAST / RevBayes / RAxML / IQ-TREE fixed-alignment likelihood `Σ_columns ColumnLogProb` — pure
 * Felsenstein substitution over the fixed columns.
 */
import { LogTargetTerm, LikelihoodFactorOverride, factorOverrideTerm } from '../priors';

/** The constant `logIndel = 0` override — the Electric Monk believes the alignment, so the indel
 *  factor contributes nothing (and the base TKF92 pair-HMM is never built).  Untempered by contract
 *  (`0` is temperature-invariant); the runner applies `(1/T_indel)·0 = 0` result-level. */
const constantZeroIndel: LikelihoodFactorOverride = async () => 0;

/**
 * The Electric Monk indel-off term (the F1.7 "indel → constant" plugin piece).  A pure-scoring
 * `factorOverrideTerm` with no own sampled state: it registers ONLY the `'indel-pairhmm'` override
 * returning `0`, so it owns the indel factor and drops the whole indel likelihood block.
 */
export function electricMonkIndelTarget(): LogTargetTerm {
  return factorOverrideTerm({
    name: 'electric-monk-indel',
    overrides: new Map<string, LikelihoodFactorOverride>([['indel-pairhmm', constantZeroIndel]]),
  });
}
