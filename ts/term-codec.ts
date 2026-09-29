/**
 * Term spec + builder registry — Phase 0 of the worker-term-serialization
 * refactor (doc/archive/worker-term-serialization.md).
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
import { cMixtureBlockGibbsPrior, CMixtureBlockGibbsOpts } from './substmodels/cmixture';
import { goldmanYangKaKsPrior, GoldmanYangOpts } from './substmodels/goldman-yang';
import { codonSiteOmegaPrior, CodonSiteOmegaOpts } from './substmodels/codon-site-omega';
import { raserPrior, RaserOpts } from './substmodels/raser';
import { raserPerSitePrior, RaserPerSiteOpts } from './substmodels/raser-persite';
import { partitionRatePrior, PartitionRateOpts } from './substmodels/partition-rate';
import { branchOmegaPrior, BranchOmegaOpts } from './substmodels/branch-omega';
import { branchSiteOmegaPrior, BranchSiteOmegaOpts } from './substmodels/branch-site-omega';
import { mutSelPrior, MutSelOpts } from './substmodels/mutsel';
import { mutSelSitesPrior, MutSelSitesOpts } from './substmodels/mutsel-sites';
import { catPoissonPrior, CatPoissonOpts } from './cluster/cat';
import { indelRatesPrior, IndelRatesPriorOpts } from './substmodels/indel-rates';
import { gammaIidRateMixture, GammaIidRateMixtureOpts } from './substmodels/gamma';
import { invariableSitesPrior, InvariableSitesPriorOpts } from './substmodels/invariable';
import { tabulatedLikelihoodApproximator, TabulatedLikelihoodOpts } from './substmodels/tabulated-likelihood';
import { constantCoalescentTerm, constantCoalescentTermFixedNe } from './timetree/coalescent';
import { yuleTerm } from './timetree/yule';
import { birthDeathTerm } from './timetree/birth-death';
import { strictClockTerm, uclnClockTerm } from './timetree/clocks';
import { timeTreeMovesTerm, timeTreeRateMovesTerm } from './timetree/moves';
import { tipDatePriorTerm, type TipDateSpec } from './timetree/tip-dates';
import { growthCoalescentExpTerm, GrowthCoalescentExpOpts, growthCoalescentLogisticTerm, GrowthCoalescentLogisticOpts } from './timetree/growth-coalescent';
import { fbdTerm, FbdOpts } from './timetree/fbd';
import { bdskyTerm, BdskyOpts } from './timetree/bdsky';
import { bdsirTerm, BdsirOpts } from './timetree/bdsir';
import { phydynTerm, PhydynOpts } from './timetree/phydyn';
import { epiinfTerm, EpiinfOpts } from './timetree/epiinf';
import { nodeAgeCalibrationTerm, NodeAgeCalibrationOpts } from './timetree/calibration';
import { monophylyConstraintTerm, CladeConstraint } from './timetree/monophyly';
import { bdmmTerm, BdmmOpts } from './timetree/bdmm';
import { seirPhydynTerm, SeirPhydynOpts } from './timetree/seir-phydyn';
import { mascotTerm, MascotOpts } from './phylogeo/mascot';
import { mixfragIndelTarget, MixfragIndelOpts, mixfragSamplingTarget, MixfragSampleOpts } from './substmodels/mixfrag';
import { electricMonkIndelTarget } from './substmodels/electric-monk';
import { columnCRPCap2Prior, ColumnCRPCap2Opts } from './cluster/column-crp';
import { columnDynfieldPrior, ColumnDynfieldOpts } from './cluster/column-dynfield';
import { DynfieldParams } from './cluster/dynfield-moves';
import { mixdomOrderedTarget, MixDomTermOpts } from './substmodels/mixdom';
import { mixdomTrainTarget, MixDomTrainOpts } from './substmodels/mixdom-train';
import { loadMixDomD3f1 } from './io/mixdom-d3f1';
import { traitCTMCTerm, TraitCTMCOpts } from './phylogeo/trait-ctmc';

/**
 * Plain-data, structured-clone-safe description of a `LogTargetTerm`.  One variant
 * per registrable factory; the payload is exactly the factory's `opts` (all fields
 * are primitives / arrays / tagged-union literals — no functions, no class
 * instances).  `gtrBlockGibbs` additionally needs the model params at build time
 * (its factory takes `base` separately), supplied via {@link BuildTermContext}.
 *
 * The `time*`/`*Clock`/`*Coalescent`/tree-prior variants (yule … epiinf, nodeAgeCalibration,
 * monophylyConstraint) let Mode-2 (dated time-tree) chains cross the worker boundary for
 * `--time-tree --replica --rung-concurrency > 1` (the PARALLEL rung path): the worker rebuilds each
 * tree-prior term via {@link buildTerm}, and the Mode-2 tree state (nodeTimes/clockRates/root) is
 * pre-seeded into the worker's `extra` (the `initialExtra` channel).  Two Mode-2 exceptions still stay
 * on the SERIAL rung path: the STRUCTURED priors (BDMM / MASCO / SEIR-PhyDyn) — they read per-leaf
 * demes from `history.leafAnnotations`, which the cigar boundary drops (a named follow-up: name-keyed
 * annotation transport) — and the opt-in Heled-Drummond calibration correction (a function-valued opt).
 */
export type LogTargetTermSpec =
  | { type: 'gtrBlockGibbs'; opts: GtrBlockGibbsOpts }
  | { type: 'cMixtureBlockGibbs'; opts: CMixtureBlockGibbsOpts }
  | { type: 'goldmanYangKaKs'; opts: GoldmanYangOpts }
  | { type: 'codonSiteOmega'; opts: CodonSiteOmegaOpts }
  | { type: 'raser'; opts: RaserOpts }
  | { type: 'raserPerSite'; opts: RaserPerSiteOpts }
  | { type: 'branchOmega'; opts: BranchOmegaOpts }
  | { type: 'branchSiteOmega'; opts: BranchSiteOmegaOpts }
  | { type: 'mutSel'; opts: MutSelOpts }
  | { type: 'mutSelSites'; opts: MutSelSitesOpts }
  | { type: 'catPoisson'; opts: CatPoissonOpts }
  | { type: 'partitionRate'; opts: PartitionRateOpts }
  | { type: 'indelRates'; opts: IndelRatesPriorOpts }
  | { type: 'electricMonk'; opts?: Record<string, never> }
  | { type: 'mixfrag'; opts: MixfragIndelOpts }
  | { type: 'mixfragSampling'; opts: MixfragSampleOpts }
  | { type: 'mixdom'; opts: MixDomTermOpts }
  | { type: 'mixdomTrain'; opts: MixDomTermOpts & MixDomTrainOpts }
  | { type: 'columnCRPCap2'; opts: ColumnCRPCap2Opts }
  | { type: 'columnDynfield'; params: DynfieldParams; opts: ColumnDynfieldOpts }
  | { type: 'traitCTMC'; opts: TraitCTMCOpts }
  | { type: 'gammaIidRateMixture'; opts: GammaIidRateMixtureOpts }
  | { type: 'invariableSites'; opts: InvariableSitesPriorOpts }
  | { type: 'exponentialBranchLength'; rate: number }
  | { type: 'tabulatedLikelihood'; opts: TabulatedLikelihoodOpts }
  | { type: 'constantCoalescentFixedNe'; ne: number }
  | { type: 'constantCoalescent'; opts: { neHyperRate?: number } }
  | { type: 'yule'; opts: { lambdaPriorRate?: number; rootAgePriorRate?: number; lambdaWeight?: number } }
  | { type: 'birthDeath'; opts: { diversificationPriorRate?: number; samplingFraction?: number; conditionOnSurvival?: boolean; rootAgePriorRate?: number; initialDiversification?: number; initialTurnover?: number; diversificationWeight?: number; turnoverWeight?: number; initialSigma?: number } }
  | { type: 'strictClock'; opts: { logMean?: number; logSd?: number } }
  | { type: 'uclnClock'; opts: { logMean?: number; logSd?: number } }
  | { type: 'timeTreeMoves'; opts: { logScaleBound?: number } }
  // `strict` selects the STRICT-clock move set (only the shared-rate upDown; drops per-branch
  // clockRateSlide/swap).  MUST be carried — a strict-clock chain rebuilt without it would enable the
  // per-branch moves and diverge.
  | { type: 'timeTreeRateMoves'; opts: { logScaleBound?: number; strict?: boolean } }
  | { type: 'tipDatePrior'; specs: TipDateSpec[]; windowScale?: number; weight?: number }
  // Mode-2 dated tree priors (all opts are plain-data ⇒ structured-clone-safe).  Used to cross the
  // worker boundary for `--time-tree --replica --rung-concurrency > 1` (the parallel rung path).
  | { type: 'growthCoalescentExp'; opts: GrowthCoalescentExpOpts }
  | { type: 'growthCoalescentLogistic'; opts: GrowthCoalescentLogisticOpts }
  | { type: 'fbd'; opts: FbdOpts }
  | { type: 'bdsky'; opts: BdskyOpts }
  | { type: 'bdsir'; opts: BdsirOpts }
  | { type: 'phydyn'; opts: PhydynOpts }
  | { type: 'epiinf'; opts: EpiinfOpts }
  // The Heled-Drummond `treePriorMarginalLogDensity` callback is function-valued ⇒ OMITTED from the
  // spec: the parallel path carries only the NAIVE multiplicative calibration (bit-identical); the
  // opt-in HD correction is a named parallel-path deferral (use --rung-concurrency 1 for it).
  | { type: 'nodeAgeCalibration'; opts: Omit<NodeAgeCalibrationOpts, 'treePriorMarginalLogDensity'> }
  | { type: 'monophylyConstraint'; opts: { clades: CladeConstraint[] } }
  // STRUCTURED phylogeographic priors: their opts embed the RESOLVED demes/types (string[]) — the worker
  // has no TreePriorContext, so the CLI folds the resolved deme list into the spec.  They read per-leaf demes
  // from history.leafAnnotations, transported name-keyed across the worker boundary (leafAnnotationsByName).
  | { type: 'bdmm'; opts: BdmmOpts }
  | { type: 'mascot'; opts: MascotOpts }
  | { type: 'seirPhydyn'; opts: SeirPhydynOpts };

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
 * Term-build registry (R4): one entry per {@link LogTargetTermSpec} variant,
 * co-locating each term's codec tag with the factory call that reconstructs it.
 * The `satisfies` mapped type makes this table EXHAUSTIVE at compile time — you
 * cannot add a spec variant without adding its builder here (the old switch's
 * `never` guard, now enforced as "every union member is a key of this record"),
 * and each builder receives its spec already narrowed to that variant (no casts
 * inside the builders).  This is the one place a plugin's factory is wired to its
 * serialization tag, so a CLI `pushTerm(spec)` (build the live term via
 * {@link buildTerm}) cannot drift from the spec it stores.
 */
const TERM_BUILDERS = {
  gtrBlockGibbs: (spec, ctx) => {
    if (!ctx.base) {
      throw new Error('buildTerm: the gtrBlockGibbs term requires ctx.base (the model params)');
    }
    return gtrBlockGibbsPrior(ctx.base, spec.opts);
  },
  cMixtureBlockGibbs: (spec, ctx) => {
    if (!ctx.base) {
      throw new Error('buildTerm: the cMixtureBlockGibbs term requires ctx.base (the model params)');
    }
    return cMixtureBlockGibbsPrior(ctx.base, spec.opts);
  },
  // Goldman–Yang M0 codon Ka/Ks: self-contained (codon frequencies carried in
  // spec.opts), so no ctx.base needed — round-trips through the worker codec.
  goldmanYangKaKs: (spec) => goldmanYangKaKsPrior(spec.opts),
  codonSiteOmega: (spec) => codonSiteOmegaPrior(spec.opts),
  // RASER covarion / SSRV: needs ctx.base for the base substitution generator (any
  // alphabet — DNA / protein / codon) that the compound rate-class×residue Q is built from.
  raser: (spec, ctx) => {
    if (!ctx.base) throw new Error('buildTerm: the raser term requires ctx.base (the base substitution model params)');
    return raserPrior(ctx.base, spec.opts);
  },
  // RASER per-site ν (increment 2): needs ctx.base for the base generator the compound ν-grid is built from.
  raserPerSite: (spec, ctx) => {
    if (!ctx.base) throw new Error('buildTerm: the raserPerSite term requires ctx.base (the base substitution model params)');
    return raserPerSitePrior(ctx.base, spec.opts);
  },
  // Branch-site ω: self-contained (codonFreqs + foreground clade names in spec.opts), no ctx.base.
  branchOmega: (spec) => branchOmegaPrior(spec.opts),
  // Branch-SITE ω (Yang-Nielsen model A, 4-class site×branch mixture): self-contained
  // (codonFreqs + foreground clade names in spec.opts), no ctx.base — EXCEPT when moving-alignment
  // is requested (\secref{branchsite-moving-align}), which needs ctx.base for the decoupled realign's
  // base Felsenstein in the born-only column repair.
  branchSiteOmega: (spec, ctx) => {
    if (spec.opts.moving) {
      if (!ctx.base) throw new Error('buildTerm: the branchSiteOmega term with moving-alignment requires ctx.base (the base substitution model params)');
      return branchSiteOmegaPrior({ ...spec.opts, base: ctx.base });
    }
    return branchSiteOmegaPrior(spec.opts);
  },
  // MutSel codon model: self-contained (nucleotide freqs carried in spec.opts), no ctx.base.
  mutSel: (spec) => mutSelPrior(spec.opts),
  // Site-heterogeneous MutSel (MutSel-CAT): self-contained (nucleotide freqs + K in spec.opts), no ctx.base.
  mutSelSites: (spec) => mutSelSitesPrior(spec.opts),
  // CAT-Poisson DP site-profile mixture: needs ctx.base for the alphabet + the
  // single-class-start base equilibrium.
  catPoisson: (spec, ctx) => {
    if (!ctx.base) throw new Error('buildTerm: the catPoisson term requires ctx.base (the model params)');
    return catPoissonPrior(ctx.base, spec.opts);
  },
  // F2.6 given-label partition relative rates: needs ctx.base for the shared base generator that
  // each category scales.  The per-column labels are baked in spec.opts (codec-round-trippable).
  partitionRate: (spec, ctx) => {
    if (!ctx.base) throw new Error('buildTerm: the partitionRate term requires ctx.base (the base substitution model params)');
    return partitionRatePrior(ctx.base, spec.opts);
  },
  indelRates: (spec) => indelRatesPrior(spec.opts),
  electricMonk: () => electricMonkIndelTarget(),
  mixfrag: (spec) => mixfragIndelTarget(spec.opts),
  mixfragSampling: (spec) => mixfragSamplingTarget(spec.opts),
  mixdom: (spec, ctx) => {
    if (!ctx.base) {
      throw new Error('buildTerm: the mixdom term requires ctx.base (the base TKF92 params for the ψ proposal / decoupled realign)');
    }
    const model = spec.opts.model ?? 'd3f1';
    if (model !== 'd3f1') throw new Error(`buildTerm: unknown mixdom model '${model}' (only 'd3f1' is bundled)`);
    return mixdomOrderedTarget(loadMixDomD3f1(), ctx.base);
  },
  mixdomTrain: (spec, ctx) => {
    if (!ctx.base) {
      throw new Error('buildTerm: the mixdomTrain term requires ctx.base (the base TKF92 params for the ψ proposal / decoupled realign)');
    }
    const model = spec.opts.model ?? 'd3f1';
    if (model !== 'd3f1') throw new Error(`buildTerm: unknown mixdomTrain model '${model}' (only 'd3f1' is bundled)`);
    return mixdomTrainTarget(loadMixDomD3f1(), ctx.base, spec.opts);
  },
  columnCRPCap2: (spec, ctx) => {
    if (!ctx.base) {
      throw new Error('buildTerm: the columnCRPCap2 (TKF-DP) term requires ctx.base (the model params)');
    }
    return columnCRPCap2Prior(ctx.base, spec.opts);
  },
  columnDynfield: (spec, ctx) => {
    if (!ctx.base) {
      throw new Error('buildTerm: the columnDynfield (cap>2 latent-field) term requires ctx.base (the model params)');
    }
    return columnDynfieldPrior(ctx.base, spec.params, spec.opts);
  },
  traitCTMC: (spec) => traitCTMCTerm(spec.opts),
  gammaIidRateMixture: (spec) => gammaIidRateMixture(spec.opts),
  invariableSites: (spec) => invariableSitesPrior(spec.opts),
  exponentialBranchLength: (spec) => exponentialBranchLengthPrior(spec.rate),
  tabulatedLikelihood: (spec) => tabulatedLikelihoodApproximator(spec.opts),
  constantCoalescentFixedNe: (spec) => constantCoalescentTermFixedNe(spec.ne),
  constantCoalescent: (spec) => constantCoalescentTerm(spec.opts),
  yule: (spec) => yuleTerm(spec.opts),
  birthDeath: (spec) => birthDeathTerm(spec.opts),
  strictClock: (spec) => strictClockTerm(spec.opts),
  uclnClock: (spec) => uclnClockTerm(spec.opts),
  timeTreeMoves: (spec) => timeTreeMovesTerm(spec.opts),
  timeTreeRateMoves: (spec) => timeTreeRateMovesTerm(spec.opts),
  tipDatePrior: (spec) => tipDatePriorTerm({ specs: spec.specs, windowScale: spec.windowScale, weight: spec.weight }),
  growthCoalescentExp: (spec) => growthCoalescentExpTerm(spec.opts),
  growthCoalescentLogistic: (spec) => growthCoalescentLogisticTerm(spec.opts),
  fbd: (spec) => fbdTerm(spec.opts),
  bdsky: (spec) => bdskyTerm(spec.opts),
  bdsir: (spec) => bdsirTerm(spec.opts),
  phydyn: (spec) => phydynTerm(spec.opts),
  epiinf: (spec) => epiinfTerm(spec.opts),
  nodeAgeCalibration: (spec) => nodeAgeCalibrationTerm(spec.opts),
  monophylyConstraint: (spec) => monophylyConstraintTerm(spec.opts),
  bdmm: (spec) => bdmmTerm(spec.opts),
  mascot: (spec) => mascotTerm(spec.opts),
  seirPhydyn: (spec) => seirPhydynTerm(spec.opts),
} satisfies {
  [T in LogTargetTermSpecType]: (spec: Extract<LogTargetTermSpec, { type: T }>, ctx: BuildTermContext) => LogTargetTerm;
};

/**
 * Reconstruct a live {@link LogTargetTerm} from a plain {@link LogTargetTermSpec}
 * by calling its registered factory ({@link TERM_BUILDERS}).  Deterministic and
 * side-effect-free; safe to call in any thread.  Throws if a variant needs
 * `ctx.base` and it is absent.
 */
export function buildTerm(spec: LogTargetTermSpec, ctx: BuildTermContext = {}): LogTargetTerm {
  // The record correlates `spec.type` ↔ builder by construction; TS can't track
  // that through the index, hence the single cast here (each builder above is
  // fully typed against its own variant).
  const build = TERM_BUILDERS[spec.type] as ((s: LogTargetTermSpec, c: BuildTermContext) => LogTargetTerm) | undefined;
  if (!build) throw new Error(`buildTerm: unknown term spec ${JSON.stringify(spec)}`);
  return build(spec, ctx);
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
