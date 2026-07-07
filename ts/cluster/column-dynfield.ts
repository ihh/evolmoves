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
 *   - `dynfield.piClass / .piField / .rhoBetas / .rhoChain / .S / .eta` (RealArray): the
 *     latent-field PARAMETERS, seeded from the construction `params` at `sampleInitial` and
 *     resampled by the field-parameter moves (`dynfield-field-moves.ts`, on by default).
 *
 * Sampled: the partition, the per-column site-classes, the field TRAJECTORY (marginalised by the
 * ELBO), and the field parameters `piClass` (conjugate Dirichlet-Gibbs), `piField` / `rho` (MH),
 * and `rhoChain` (MH) — the latter on by default since the LaTeX amendment landed
 * (\secref{tkfdp-dynfield} "Sampling in the MCMC kernel"); set their weights to 0 to hold fixed.
 * Column-changing (alignment) moves are supported via the born-only repair with site-class
 * threading (`dynfield-repair.ts`, the latent-field analogue of the cap-2 DP-6a repair).
 */
import { Real, RandomNumberGenerator , Util } from './../mathutil';
import { TKF92Params, getTempCoup, getTempSub } from '../tkf';
import { LogTargetTerm, ChainState, StateSlot, LikelihoodFactorOverride } from '../priors';
import { crpLogDensity } from './cap2-crp';
import { buildClusterContext, blockSizesFromSlot, clusterAwareSubstitutionLogL } from './cluster-likelihood';
import { reassignColumnsOperator } from './reassign';
import { dynfieldRepairBookkeeping } from './dynfield-repair';
import { makeLatentFieldModel } from './covariation-model';
import { alphaZSliceOperator } from './cluster-moves';
import { BoundedPairLikelihoodCache } from './pair-marginal';
import { siteClassGibbsOperator, readSiteClass, SITE_CLASS_SLOT, DynfieldParams,
         readDynfieldParams, writeDynfieldParamSlots, latentFieldParamsOf } from './dynfield-moves';
import { identityArchState } from './dynfield-archetype';
import { piClassGibbsOperator, RhoChainSlideOperator, RhoBetaSlideOperator, PiArchBlockGibbsOperator,
         rhoChainGibbsOperator, archReassignGibbsOperator, rhoArchTsbGibbsOperator,
         dynfieldFieldParamLogPrior, DynfieldFieldPriors,
         fieldRateAlphaSlideOperator, fieldRatePinvSlideOperator,
         siteRateAlphaSlideOperator, siteRatePinvSlideOperator } from './dynfield-field-moves';
import { ArchSplitMergeOperator } from './dynfield-split-merge';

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
  /** Field-PARAMETER move weights (all default 1 — on).  See `dynfield-field-moves.ts`.  Set to 0
   *  to hold a parameter fixed. */
  piClassWeight?: Real;       // conjugate Dirichlet-Gibbs on piClass
  /** DB-exact tempered block HR-Gibbs on the ARCHETYPE simplices π^(k) (Increment A).  The former
   *  `piFieldWeight` name is kept as an alias (CLI compat): it drives `piArchBlockGibbs`. */
  piArchWeight?: Real;
  piFieldWeight?: Real;       // alias of piArchWeight (legacy CLI name)
  rhoWeight?: Real;           // MH (logit RW) on the field stick-breaking betas (→ rho)
  /** ρ_chain: the metropolized data-informed Gamma proposal is the DEFAULT move (`rhoChainWeight`
   *  drives it); the blind multiplicative slide is opt-in (`rhoChainSlideWeight`, default 0). */
  rhoChainWeight?: Real;       // metropolized Gamma proposal (the good ρ_chain move; default 1)
  rhoChainGibbsWeight?: Real;  // explicit override of the Gamma-proposal weight (default = rhoChainWeight)
  rhoChainSlideWeight?: Real;  // the blind log-scale RW slide (default 0; opt-in)
  /** Archetype-DP moves (Increment A): the arch-assignment reassign sweep + ρ_arch TSB Gibbs. */
  archReassignWeight?: Real;  // default 1
  /** Archetype split-merge (full Jain-Neal MH, `\secref{tkfdp-dynfield}`): default 0 (off). When > 0
   *  it forces archReassignWeight to 0 (the single-cell reassignment is F81-exact only; the DB-exact
   *  split-merge subsumes it) — throws if BOTH are explicitly > 0. */
  splitMergeWeight?: Real;
  /** Split-merge child-row proposal tempering τ (default 1 = exact Dir(α+N); any τ is DB-exact). */
  splitMergeRowTemper?: Real;
  /** Split-merge targeted pair-selection ε-floor (default 1 = uniform selection, bit-identical; set
   *  < 1, e.g. 0.1, to bias toward overloaded-split / similar-merge pairs — a protein-scale mixing
   *  lever, DB-exact at any ε > 0). */
  splitMergeSelectEps?: Real;
  /** Split-merge targeting sharpness β (default 1); only active when splitMergeSelectEps < 1. */
  splitMergeSelectBeta?: Real;
  rhoArchWeight?: Real;       // default 1
  /** Archetype-DP hyperparameters (used when the archetype state is synthesised at construction). */
  numArchetypes?: Real;       // K_a default ≈ 8 (only when a fresh archetype state is built)
  alphaArch?: Real;           // DP concentration (default 1)
  alphaPrior?: Real;          // Dirichlet base-measure concentration on each π^(k) (default 0.5 = SPARSE: keeps archetypes distinct; α+count is clamped, not floored at 1)
  /** Initial MH step sizes for the field-parameter moves. */
  rhoChainSigma?: Real;       // default 0.3
  rhoBetaSigma?: Real;        // default 0.3
  /** Tempered block move: initial K-subset size + fixed concentration S (default 4 / 80). */
  piArchBlockSize?: Real;
  piArchConc?: Real;
  piFieldKappa?: Real;        // legacy (unused; the block move replaces the Dirichlet slide)
  /** Prior hyperparameters for the field parameters (folded into `logProb`). */
  fieldPriors?: DynfieldFieldPriors;

  // ── Increment B (per-cluster field-flip-rate Γ+I) + C (per-site substitution-rate Γ+I). ──────────
  /** Increment B — number of field-flip-rate Γ bins `K_r` (FIXED; default 1 ⇒ axis off = Increment
   *  A).  4 is the standard choice; higher multiplies the block-scorer cost by K_r+1. */
  fieldRateBinsK?: Real;
  /** Increment B — initial Γ shape `α_γ` (default 1) + initial invariant-atom mass `p_inv` (default
   *  0 = no field-frozen atom).  Both sampled by their RW moves when their weights > 0. */
  fieldRateAlpha?: Real;
  fieldRatePinv?: Real;
  /** Increment C — number of site-rate Γ bins `K_r_site` (FIXED; default 1 ⇒ axis off).  Multiplies
   *  the per-column expm cost by K_r_site+1 and grows the expm cache at protein A=20 — keep modest. */
  siteRateBinsK?: Real;
  /** Increment C — initial site-rate Γ shape `α_γ^site` (default 1) + initial witness-site
   *  invariant-atom mass `p_inv^site` (default 0). */
  siteRateAlpha?: Real;
  siteRatePinv?: Real;
  /** RW-MH weights for the four rate-hyperparameter moves (all default 0 ⇒ fixed).  Set > 0 to sample
   *  α_γ / p_inv on the corresponding axis. */
  fieldRateAlphaWeight?: Real;
  fieldRatePinvWeight?: Real;
  siteRateAlphaWeight?: Real;
  siteRatePinvWeight?: Real;
  /** Initial RW step sizes for the four rate-hyperparameter moves (default 0.3). */
  fieldRateAlphaSigma?: Real;
  fieldRatePinvSigma?: Real;
  siteRateAlphaSigma?: Real;
  siteRatePinvSigma?: Real;
}

/**
 * The dynfield column-clustering term.  `params` supplies the (v1-fixed) field
 * parameters; `base` the TKF92 substitution base (for the reassign operator's
 * alphabet size / params channel — the latent-field scorer reads its OWN field
 * params, not `base.sub`).
 */
export function columnDynfieldPrior(base: TKF92Params, params0: DynfieldParams, opts: ColumnDynfieldOpts = {}): LogTargetTerm {
  const alphaZ0 = opts.alphaZ ?? 1;
  if (!(alphaZ0 > 0) || !Number.isFinite(alphaZ0)) throw new Error(`columnDynfieldPrior: alphaZ must be positive finite, got ${alphaZ0}`);
  const alphaZWeight = opts.alphaZWeight ?? 0;
  const alphaZShape = opts.alphaZPriorShape ?? 1, alphaZRate = opts.alphaZPriorRate ?? 1;

  // Increment A: seed the IDENTITY archetype state (K_a = K_c·L, arch = identity) from the free
  // `piField` when the caller did not supply one — the master-reduction seed (materialised piField
  // is bit-identical).  The configured α_arch / α_prior go into the seed so the prior scores them.
  const archParams: DynfieldParams = params0.arch
    ? params0
    : { ...params0, arch: identityArchState(params0.piField, opts.alphaArch ?? 1, opts.alphaPrior ?? (opts.fieldPriors?.piArchConc ?? opts.fieldPriors?.piFieldConc ?? 0.5)) };
  // Increment B/C: fold the rate-mixture hyperparameters into `params` (opts override params0; the
  // defaults K=1 / p_inv=0 keep the axes OFF ⇒ bit-identical to Increment A).  These seed the
  // `dynfield.fieldRate` / `dynfield.siteRate` slots + drive the marginaliser's bin sets.
  const params: DynfieldParams = {
    ...archParams,
    fieldRateK: Math.round(opts.fieldRateBinsK ?? archParams.fieldRateK ?? 1),
    fieldRateAlpha: opts.fieldRateAlpha ?? archParams.fieldRateAlpha ?? 1,
    fieldRatePinv: opts.fieldRatePinv ?? archParams.fieldRatePinv ?? 0,
    siteRateK: Math.round(opts.siteRateBinsK ?? archParams.siteRateK ?? 1),
    siteRateAlpha: opts.siteRateAlpha ?? archParams.siteRateAlpha ?? 1,
    siteRatePinv: opts.siteRatePinv ?? archParams.siteRatePinv ?? 0,
  };

  // The covariation LIKELIHOOD: the moment-matching latent-field model (uncapped).
  const model = makeLatentFieldModel(params);
  const k = base.sub.getRepresentativeDense().getSize();   // alphabet size (for the repair's reduceToCred)
  // Required by reassignColumnsOperator/repair; the latent-field scorer does not use it
  // (no per-class-pair pPmarg cache), so a small bound is fine.
  const pairCache = new BoundedPairLikelihoodCache(1);
  // Live params: read the field-parameter slots (seeded from `params` at `sampleInitial`); fall
  // back to the construction `params` when they are absent (a partial / hand-built state).
  const getParams = (extra: Map<string, StateSlot>): DynfieldParams => readDynfieldParams(extra) ?? params;
  const fieldPriors = opts.fieldPriors;

  const readPartition = (extra: Map<string, StateSlot>): Map<string, string> =>
    (extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map();
  const readAlphaZ = (extra: Map<string, StateSlot>): Real =>
    (extra.get('cluster.alphaZ')?.value as number[] | undefined)?.[0] ?? alphaZ0;

  // 'substitution-felsenstein' override: Σ_singletons p_smarg + Σ_blocks block ℓ, CONDITIONED on the
  // sampled site-classes + the LIVE field params; H is unused by the latent-field model.
  const overrides = new Map<string, LikelihoodFactorOverride>([
    ['substitution-felsenstein', async (history, _params, extra) => {
      const ctx = buildClusterContext(history);
      const fieldParams = latentFieldParamsOf(getParams(extra));
      return clusterAwareSubstitutionLogL(history, readPartition(extra), model, base.sub, [], ctx, undefined, readSiteClass(extra), fieldParams);
    }],
  ]);

  // logProb: the n-ary CRP partition prior + the iid site-class prior Σ_s log π_class(c_s) (under the
  // LIVE piClass) + the field-parameter prior (so the field-parameter moves' Δprior sees it).
  const crpDensity = (state: ChainState): Real => {
    const ctx = buildClusterContext(state.history);
    return crpLogDensity(blockSizesFromSlot(readPartition(state.extra), ctx), readAlphaZ(state.extra));
  };
  const siteClassPrior = (state: ChainState): Real => {
    const sc = readSiteClass(state.extra);
    const piClass = getParams(state.extra).piClass;
    const ctx = buildClusterContext(state.history);
    let lp = 0;
    for (const col of ctx.msa) { const c = sc.get(ctx.colHash.get(col)!) ?? 0; lp += Util.log(piClass[c]); }
    return lp;
  };

  const logProbAll = (state: ChainState): Real =>
    crpDensity(state) + siteClassPrior(state) + dynfieldFieldParamLogPrior(state.extra, fieldPriors);

  // Archetype-assignment kernel selection. The DB-exact split-merge (kind:'mh') subsumes the
  // single-cell reassignment (F81-exact only); running both biases the composite off-F81, so
  // split-merge forces reassignment off. Throw loudly if the caller explicitly set BOTH > 0.
  const splitMergeWeight = opts.splitMergeWeight ?? 0;
  if (splitMergeWeight > 0 && opts.archReassignWeight !== undefined && opts.archReassignWeight > 0) {
    throw new Error('columnDynfieldPrior: splitMergeWeight and archReassignWeight are both > 0 — the F81-only single-cell archetype reassignment must be OFF when the DB-exact split-merge runs. Set archReassignWeight to 0 (the CLI does this automatically with --weight-dynfield-split-merge).');
  }
  const effArchReassignWeight = splitMergeWeight > 0 ? 0 : (opts.archReassignWeight ?? 1);

  return {
    name: 'columnDynfieldPrior',
    stateSchema: [
      { slotName: 'column.partition', kind: 'StringMap' },
      { slotName: SITE_CLASS_SLOT, kind: 'StringMap' },
      { slotName: 'cluster.alphaZ', kind: 'RealArray' },
      { slotName: 'dynfield.piClass', kind: 'RealArray' },
      { slotName: 'dynfield.piArch', kind: 'RealArray' },
      { slotName: 'dynfield.archAssign', kind: 'RealArray' },
      { slotName: 'dynfield.rhoArch', kind: 'RealArray' },
      { slotName: 'dynfield.alphaArch', kind: 'RealArray' },
      { slotName: 'dynfield.rhoBetas', kind: 'RealArray' },
      { slotName: 'dynfield.rhoChain', kind: 'RealArray' },
      { slotName: 'dynfield.S', kind: 'RealArray' },
      { slotName: 'dynfield.eta', kind: 'RealArray' },
      { slotName: 'dynfield.fieldRate', kind: 'RealArray' },   // Increment B: [K_r, α_γ, p_inv]
      { slotName: 'dynfield.siteRate', kind: 'RealArray' },    // Increment C: [K_r_site, α_γ^site, p_inv^site]
    ],
    requiredConstraints: {},
    logProb: logProbAll,
    logProbDecomposed: (state: ChainState) => new Map<string, Real>([['default', logProbAll(state)]]),
    operators: [
      reassignColumnsOperator(base, pairCache, model, { subsampleFraction: opts.reassignSubsample, weight: opts.reassignWeight }),
      siteClassGibbsOperator(getParams, { subsampleFraction: opts.siteClassSubsample ?? 0.01, weight: opts.siteClassWeight }),
      alphaZSliceOperator(alphaZShape, alphaZRate, opts.alphaZSliceWidth ?? 1, alphaZWeight),
      // Field-parameter moves — ON by default; 0 to hold a parameter fixed.
      piClassGibbsOperator({ weight: opts.piClassWeight ?? 1, priors: fieldPriors }),
      // The DB-exact tempered block HR-Gibbs on the archetype simplices (Increment A).
      new PiArchBlockGibbsOperator(k, opts.alphaPrior ?? (fieldPriors?.piArchConc ?? fieldPriors?.piFieldConc ?? 0.5),
        opts.piArchBlockSize ?? 4, opts.piArchConc ?? 80, opts.piArchWeight ?? opts.piFieldWeight ?? 1),
      new RhoBetaSlideOperator(opts.rhoBetaSigma ?? 0.3, opts.rhoWeight ?? 1),
      // ρ_chain: the metropolized Gamma proposal (default on) + the blind slide (opt-in, default 0).
      rhoChainGibbsOperator({ weight: opts.rhoChainGibbsWeight ?? opts.rhoChainWeight ?? 1,
        priorShape: fieldPriors?.rhoChainShape, priorRate: fieldPriors?.rhoChainRate }),
      new RhoChainSlideOperator(opts.rhoChainSigma ?? 0.3, opts.rhoChainSlideWeight ?? 0),
      // Archetype-DP moves. The single-cell reassignment is F81-EXACT ONLY; when the DB-exact
      // split-merge runs it MUST be off (it subsumes single-cell moves as a degenerate scan) — else
      // the composite archAssign kernel is biased off-F81. Loud throw if the caller set both > 0.
      archReassignGibbsOperator({ weight: effArchReassignWeight }),
      rhoArchTsbGibbsOperator({ weight: opts.rhoArchWeight ?? 1 }),
      // Archetype split-merge (full Jain-Neal MH; default OFF). Reads A/α_prior from the live slots.
      new ArchSplitMergeOperator(k, opts.alphaPrior ?? (fieldPriors?.piArchConc ?? fieldPriors?.piFieldConc ?? 0.5),
        splitMergeWeight, { rowTemper: opts.splitMergeRowTemper ?? 1,
          selectEps: opts.splitMergeSelectEps ?? 1, selectBeta: opts.splitMergeSelectBeta ?? 1 }),
      // Increment B/C rate-mixture hyperparameter RW-MH moves (α_γ, p_inv per axis; default OFF).
      fieldRateAlphaSlideOperator(opts.fieldRateAlphaSigma ?? 0.3, opts.fieldRateAlphaWeight ?? 0),
      fieldRatePinvSlideOperator(opts.fieldRatePinvSigma ?? 0.3, opts.fieldRatePinvWeight ?? 0),
      siteRateAlphaSlideOperator(opts.siteRateAlphaSigma ?? 0.3, opts.siteRateAlphaWeight ?? 0),
      siteRatePinvSlideOperator(opts.siteRatePinvSigma ?? 0.3, opts.siteRatePinvWeight ?? 0),
    ],
    // Column-changing (alignment) moves: the born-only repair re-seats created columns (partition +
    // site-class) under the decoupled realign and returns the substitution-restore + repair Hastings
    // (`dynfield-repair.ts`).  A column-PRESERVING history change reduces to a key-preserving relabel
    // (logHR 0).  The realign is scored decoupled (`realignDecoupledFactors` below strips the whole
    // latent-field factor → base TKF92), so the repair restores `(fSub_LF + fCoupExcess_LF − base)`.
    onHistoryProposed: (oldState, proposedHistory, rng, region, params) =>
      dynfieldRepairBookkeeping(oldState, proposedHistory, rng, {
        base: base.sub, model, pairCache, k, alphaZ: readAlphaZ(oldState.extra),
        tCoup: params ? getTempCoup(params) : 1, tSub: params ? getTempSub(params) : 1,
      }, region),
    realignDecoupledFactors: ['substitution-felsenstein'],
    sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => {
      const m = writeDynfieldParamSlots(params);                                              // dynfield.* field params
      m.set('column.partition', { kind: 'StringMap', value: new Map<string, string>() });     // all singletons
      m.set(SITE_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() });        // all class 0
      m.set('cluster.alphaZ', { kind: 'RealArray', value: [alphaZ0] });
      return m;
    },
    likelihoodFactorOverrides: overrides,
  };
}
