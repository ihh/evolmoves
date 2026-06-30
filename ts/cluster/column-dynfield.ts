/**
 * Dynfield (cap>2 dynamic-latent-field coevolution) `LogTargetTerm` — the sibling of
 * {@link columnCRPCap2Prior} for the latent-field variant (`\secref{tkfdp-dynfield}`).
 *
 * It owns the same column PARTITION machinery (n-ary CRP blocks, reseat, born-only
 * repair — all model-agnostic in `reassign.ts`) but swaps the cap-2 Potts
 * {@link makePottsCap2Model} for the {@link makeLatentFieldModel} (the moment-matching
 * ELBO scorer, UNCAPPED), and adds the per-column SITE-CLASS as a sampled discrete
 * latent (the site-class Gibbs sweep, since the class can't be marginalised through the
 * field-coupled ELBO — decided 2026-06-30).
 *
 * Slots (PRIVATE to this term):
 *   - `column.partition`  (StringMap): coord-key → n-ary block cluster-id.
 *   - `column.siteClass`  (StringMap): coord-key → site-class index (default 0).
 *   - `cluster.alphaZ`    (RealArray): CRP concentration α_z.
 *
 * v1 scope: the field PARAMETERS (ρ, π_field, S, π_class, ρ_chain) are captured at
 * construction (fixed during sampling); the partition, site-classes, and field
 * TRAJECTORY (the last marginalised by the ELBO) are sampled.  The field-parameter
 * moves (Dirichlet/TSB-Beta on π_field/ρ, ρ_chain MH) land next (benchmark-then-LaTeX),
 * as does column-changing-move support (the repair's site-class threading).
 */
import { Real, RandomNumberGenerator } from './../mathutil';
import { TKF92Params } from '../tkf';
import { LogTargetTerm, ChainState, StateSlot, LikelihoodFactorOverride } from '../priors';
import { crpLogDensity } from './cap2-crp';
import { buildClusterContext, blockSizesFromSlot, clusterAwareSubstitutionLogL } from './cluster-likelihood';
import { reassignColumnsOperator, reassignBookkeeping } from './reassign';
import { makeLatentFieldModel } from './covariation-model';
import { alphaZSliceOperator } from './cluster-moves';
import { BoundedPairLikelihoodCache } from './pair-marginal';
import { siteClassGibbsOperator, readSiteClass, SITE_CLASS_SLOT, DynfieldParams } from './dynfield-moves';

/** Options for {@link columnDynfieldPrior}. */
export interface ColumnDynfieldOpts {
  /** CRP concentration α_z (initial `cluster.alphaZ`).  Default 1. */
  alphaZ?: Real;
  /** `Gamma(shape, rate)` prior on α_z (defaults 1,1 ⇒ Exp(1)); only active if alphaZWeight>0. */
  alphaZPriorShape?: Real;
  alphaZPriorRate?: Real;
  alphaZSliceWidth?: Real;
  /** Move-selection weight of the α_z slice (default 0 ⇒ α_z fixed). */
  alphaZWeight?: Real;
  /** Reassign (partition) sweep subsample fraction (default 0.01) + weight (default 1). */
  reassignSubsample?: Real;
  reassignWeight?: Real;
  /** Site-class Gibbs subsample fraction (default 0.01) + weight (default 1). */
  siteClassSubsample?: Real;
  siteClassWeight?: Real;
}

/**
 * The dynfield column-clustering term.  `params` supplies the (v1-fixed) field
 * parameters; `base` the TKF92 substitution base (for the reassign operator's
 * alphabet size / params channel — the latent-field scorer reads its OWN field
 * params, not `base.sub`).
 */
export function columnDynfieldPrior(base: TKF92Params, params: DynfieldParams, opts: ColumnDynfieldOpts = {}): LogTargetTerm {
  const alphaZ0 = opts.alphaZ ?? 1;
  if (!(alphaZ0 > 0) || !Number.isFinite(alphaZ0)) throw new Error(`columnDynfieldPrior: alphaZ must be positive finite, got ${alphaZ0}`);
  const alphaZWeight = opts.alphaZWeight ?? 0;
  const alphaZShape = opts.alphaZPriorShape ?? 1, alphaZRate = opts.alphaZPriorRate ?? 1;

  // The covariation LIKELIHOOD: the moment-matching latent-field model (uncapped).
  const model = makeLatentFieldModel(params);
  // Required by reassignColumnsOperator/repair; the latent-field scorer does not use it
  // (no per-class-pair pPmarg cache), so a small bound is fine.
  const pairCache = new BoundedPairLikelihoodCache(1);
  const getParams = (): DynfieldParams => params;

  const readPartition = (extra: Map<string, StateSlot>): Map<string, string> =>
    (extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map();
  const readAlphaZ = (extra: Map<string, StateSlot>): Real =>
    (extra.get('cluster.alphaZ')?.value as number[] | undefined)?.[0] ?? alphaZ0;

  // 'substitution-felsenstein' override: Σ_singletons p_smarg + Σ_blocks block ℓ, CONDITIONED on the
  // sampled site-classes; H is unused by the latent-field model.
  const overrides = new Map<string, LikelihoodFactorOverride>([
    ['substitution-felsenstein', async (history, _params, extra) => {
      const ctx = buildClusterContext(history);
      return clusterAwareSubstitutionLogL(history, readPartition(extra), model, base.sub, [], ctx, undefined, readSiteClass(extra));
    }],
  ]);

  // logProb: the n-ary CRP partition prior + the iid site-class prior Σ_s log π_class(c_s).
  const crpDensity = (state: ChainState): Real => {
    const ctx = buildClusterContext(state.history);
    return crpLogDensity(blockSizesFromSlot(readPartition(state.extra), ctx), readAlphaZ(state.extra));
  };
  const siteClassPrior = (state: ChainState): Real => {
    const sc = readSiteClass(state.extra);
    const ctx = buildClusterContext(state.history);
    let lp = 0;
    for (const col of ctx.msa) { const c = sc.get(ctx.colHash.get(col)!) ?? 0; lp += Math.log(params.piClass[c]); }
    return lp;
  };

  return {
    name: 'columnDynfieldPrior',
    stateSchema: [
      { slotName: 'column.partition', kind: 'StringMap' },
      { slotName: SITE_CLASS_SLOT, kind: 'StringMap' },
      { slotName: 'cluster.alphaZ', kind: 'RealArray' },
    ],
    requiredConstraints: {},
    logProb: (state: ChainState): Real => crpDensity(state) + siteClassPrior(state),
    logProbDecomposed: (state: ChainState) => new Map<string, Real>([['default', crpDensity(state) + siteClassPrior(state)]]),
    operators: [
      reassignColumnsOperator(base, pairCache, model, { subsampleFraction: opts.reassignSubsample, weight: opts.reassignWeight }),
      siteClassGibbsOperator(getParams, { subsampleFraction: opts.siteClassSubsample ?? 0.01, weight: opts.siteClassWeight }),
      alphaZSliceOperator(alphaZShape, alphaZRate, opts.alphaZSliceWidth ?? 1, alphaZWeight),
    ],
    // v1 = fixed alignment: a history change is a key-preserving relabel (logHR 0).  Column-changing
    // (alignment) moves + the n-ary born-only repair's site-class threading land next.
    onHistoryProposed: (oldState, proposedHistory) => reassignBookkeeping(oldState, proposedHistory),
    realignDecoupledFactors: ['substitution-felsenstein'],
    sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => {
      const m = new Map<string, StateSlot>();
      m.set('column.partition', { kind: 'StringMap', value: new Map<string, string>() });   // all singletons
      m.set(SITE_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() });       // all class 0
      m.set('cluster.alphaZ', { kind: 'RealArray', value: [alphaZ0] });
      return m;
    },
    likelihoodFactorOverrides: overrides,
  };
}
