/**
 * Term spec + builder registry — Phase 0 of the worker-term-serialization
 * refactor (doc/plans/worker-term-serialization.md).
 *
 * A `LogTargetTerm` is function-valued (live `logProb`, `operators[].propose`,
 * an E-step cache, ...), so it cannot cross a `worker_threads` boundary (the
 * structured-clone algorithm rejects functions/closures).  That is why the
 * concurrent replica path rejects `priorTerms` and falls back to serial rungs.
 *
 * This module breaks the term into (a) a PLAIN-DATA spec — a discriminated union
 * carrying only the factory's `opts` (numbers, arrays, tagged-union prior specs;
 * structured-clone-safe) — and (b) `buildTerm`, which reconstructs the live term
 * by calling the EXISTING factory.  The factory bodies (and their detailed-balance
 * validation) are unchanged: this is a pure additive serialization layer, the same
 * idiom as `tkf-params-codec.ts` for `TKF92Params`.
 *
 * A worker receives the spec (clonable), rebuilds the params from the TKF92 codec,
 * and calls `buildTerm(spec, { base })` to get a live term identical to the one the
 * main thread would have built.  See Phase 1 for the worker `extra` lifecycle that
 * makes this end-to-end.
 */
import { LogTargetTerm, exponentialBranchLengthPrior } from './priors';
import { TKF92Params } from './tkf';
import { gtrBlockGibbsPrior, GtrBlockGibbsOpts } from './substmodels/gtr-blockgibbs';
import { indelRatesPrior, IndelRatesPriorOpts } from './substmodels/indel-rates';
import { gammaIidRateMixture, GammaIidRateMixtureOpts } from './substmodels/gamma';
import { invariableSitesPrior, InvariableSitesPriorOpts } from './substmodels/invariable';
import { tabulatedLikelihoodApproximator, TabulatedLikelihoodOpts } from './substmodels/tabulated-likelihood';
import { constantCoalescentTerm, constantCoalescentTermFixedNe } from './timetree/coalescent';
import { strictClockTerm, uclnClockTerm } from './timetree/clocks';
import { timeTreeMovesTerm, timeTreeRateMovesTerm } from './timetree/moves';
import { mixfragIndelTarget, MixfragIndelOpts } from './substmodels/mixfrag';

/**
 * Plain-data, structured-clone-safe description of a `LogTargetTerm`.  One variant
 * per registrable factory; the payload is exactly the factory's `opts` (all fields
 * are primitives / arrays / tagged-union literals — no functions, no class
 * instances).  `gtrBlockGibbs` additionally needs the model params at build time
 * (its factory takes `base` separately), supplied via {@link BuildTermContext}.
 *
 * The `time*`/`*Clock`/`*Coalescent` variants are included for completeness, but
 * Mode-2 (time-tree) chains are single-chain only (replica + time-tree is rejected
 * upstream), so in practice only the substitution/indel/branch variants ever cross
 * a worker boundary today.
 */
export type LogTargetTermSpec =
  | { type: 'gtrBlockGibbs'; opts: GtrBlockGibbsOpts }
  | { type: 'indelRates'; opts: IndelRatesPriorOpts }
  | { type: 'mixfrag'; opts: MixfragIndelOpts }
  | { type: 'gammaIidRateMixture'; opts: GammaIidRateMixtureOpts }
  | { type: 'invariableSites'; opts: InvariableSitesPriorOpts }
  | { type: 'exponentialBranchLength'; rate: number }
  | { type: 'tabulatedLikelihood'; opts: TabulatedLikelihoodOpts }
  | { type: 'constantCoalescentFixedNe'; ne: number }
  | { type: 'constantCoalescent'; opts: { neHyperRate?: number } }
  | { type: 'strictClock'; opts: { logMean?: number; logSd?: number } }
  | { type: 'uclnClock'; opts: { logMean?: number; logSd?: number } }
  | { type: 'timeTreeMoves'; opts: { logScaleBound?: number } }
  | { type: 'timeTreeRateMoves'; opts: { logScaleBound?: number } };

/** The discriminator strings, handy for tests/assertions. */
export type LogTargetTermSpecType = LogTargetTermSpec['type'];

export interface BuildTermContext {
  /** Base model params — required by terms whose factory needs the substitution
   *  matrix / indel config (currently only `gtrBlockGibbs`, whose data-informed
   *  E-step reads the folded `Q`).  In a worker this is the params reconstructed
   *  from the TKF92 codec. */
  base?: TKF92Params;
}

/**
 * Reconstruct a live {@link LogTargetTerm} from a plain {@link LogTargetTermSpec}
 * by calling the existing factory.  Deterministic and side-effect-free; safe to
 * call in any thread.  Throws if a variant needs `ctx.base` and it is absent.
 */
export function buildTerm(spec: LogTargetTermSpec, ctx: BuildTermContext = {}): LogTargetTerm {
  switch (spec.type) {
    case 'gtrBlockGibbs': {
      if (!ctx.base) {
        throw new Error('buildTerm: the gtrBlockGibbs term requires ctx.base (the model params)');
      }
      return gtrBlockGibbsPrior(ctx.base, spec.opts);
    }
    case 'indelRates': return indelRatesPrior(spec.opts);
    case 'mixfrag': return mixfragIndelTarget(spec.opts);
    case 'gammaIidRateMixture': return gammaIidRateMixture(spec.opts);
    case 'invariableSites': return invariableSitesPrior(spec.opts);
    case 'exponentialBranchLength': return exponentialBranchLengthPrior(spec.rate);
    case 'tabulatedLikelihood': return tabulatedLikelihoodApproximator(spec.opts);
    case 'constantCoalescentFixedNe': return constantCoalescentTermFixedNe(spec.ne);
    case 'constantCoalescent': return constantCoalescentTerm(spec.opts);
    case 'strictClock': return strictClockTerm(spec.opts);
    case 'uclnClock': return uclnClockTerm(spec.opts);
    case 'timeTreeMoves': return timeTreeMovesTerm(spec.opts);
    case 'timeTreeRateMoves': return timeTreeRateMovesTerm(spec.opts);
    default: {
      const exhaustive: never = spec;
      throw new Error(`buildTerm: unknown term spec ${JSON.stringify(exhaustive)}`);
    }
  }
}

/**
 * Assert a spec is structured-clone-safe (no functions / class instances leaked
 * into the payload) — the property the worker boundary requires.  Throws with the
 * offending term type if `structuredClone` fails.  Cheap; intended for the CLI
 * spec-emission path and tests, not the hot loop.
 */
export function assertCloneableTermSpec(spec: LogTargetTermSpec): LogTargetTermSpec {
  try {
    structuredClone(spec);
  } catch (e) {
    throw new Error(`assertCloneableTermSpec: '${spec.type}' spec is not structured-clone-safe: ${(e as Error).message}`);
  }
  return spec;
}
