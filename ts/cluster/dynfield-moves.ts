/**
 * Dynfield (cap>2 latent-field coevolution) MCMC moves that are SPECIFIC to the
 * dynamic-latent-field variant — the per-column site-class Gibbs sweep and the
 * deterministic field-selector (`\secref{tkfdp-dynfield}`).  The partition moves
 * (n-ary reseat + born-only repair) are model-agnostic and live in `reassign.ts`;
 * this file holds what the latent-field model adds on top.
 *
 * SITE-CLASS sampling (not marginalisation): the per-column site-class `c_s` is a
 * SAMPLED discrete latent (decided 2026-06-30 — the linear ELBO conditions on a
 * fixed class assignment; marginalising `K_c^m` is intractable through the
 * field-coupled ELBO, the cap-2 sibling already samples its coupling latent, and
 * `c_s` is the scientific per-site coevolution call).  `resampleSiteClass` is the
 * EXACT Gibbs full conditional `P(c_i | C^{-i}, partition, field, data) ∝
 * π_class(c_i)·exp(blockLogLik(block_i | c_i))`.
 */
import { Real, RandomNumberGenerator, logSumExp , Util } from './../mathutil';
import { History } from '../history';
import { MSAColumn } from '../msa';
import { Node } from '../tree';
import { ChainState, StateSlot, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { ClusterContext, buildClusterContext, blockMembersOf } from './cluster-likelihood';
import { dynfieldHistoryBlockLogLikMMWired as dynfieldHistoryBlockLogLikMM } from './dynfield-kernel';
import { ArchetypeState, identityArchState, materialisePiField } from './dynfield-archetype';
import { RateBins, fieldRateBins } from './dynfield-field-rate';
import { siteRateBins } from './dynfield-site-rate';

/** The per-column site-class assignment: a `StringMap` slot (coord-key → class index
 *  as a decimal string).  A column absent from the slot defaults to class 0. */
export const SITE_CLASS_SLOT = 'column.siteClass';

export function readSiteClass(extra: Map<string, StateSlot>): Map<string, number> {
  const slot = extra.get(SITE_CLASS_SLOT)?.value as Map<string, string> | undefined;
  const out = new Map<string, number>();
  if (slot) for (const [h, c] of slot) out.set(h, parseInt(c, 10));
  return out;
}
export function writeSiteClass(siteClass: Map<string, number>): StateSlot {
  const m = new Map<string, string>();
  for (const [h, c] of siteClass) if (c !== 0) m.set(h, String(c));   // class 0 is the implicit default
  return { kind: 'StringMap', value: m };
}

/** The field-selector prior ρ_θ from `L−1` stick-breaking sticks (reference
 *  `dp_field.stick_breaking_to_rho`): ρ_θ = β_θ ∏_{k<θ}(1−β_k), with the last
 *  ρ taking the remaining mass.  `betas` has length `L−1`; returns length `L`. */
export function stickBreakingToRho(betas: Real[]): Real[] {
  const L = betas.length + 1;
  const rho = new Array<Real>(L).fill(0);
  let remaining = 1;
  for (let i = 0; i < L - 1; i++) { rho[i] = betas[i] * remaining; remaining *= (1 - betas[i]); }
  rho[L - 1] = remaining;
  return rho;
}

/** Draw an index from unnormalised log-weights (subtractive cumulative). */
function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
  const Z = logSumExp(logW);
  let u = rng();
  for (let i = 0; i < logW.length; i++) { u -= Util.exp(logW[i] - Z); if (u <= 0) return i; }
  return logW.length - 1;
}

/** Captured dynfield field parameters the moves + override read.  The `piField` tensor is now
 *  a DERIVED view materialised from the archetype indirection (`\secref{tkfdp-dynfield}`,
 *  Increment A): `piField[c][θ] = piArch[archAssign[c][θ]]` ({@link import('./dynfield-archetype').materialisePiField}).
 *  Construction from a free `piField` (drivers / fixed-param tests) seeds the IDENTITY archetype
 *  state (`K_a = K_c·L`, `archAssign` = identity), so the materialised `piField` is bit-identical.
 *  The field-parameter moves resample `piClass`, the ARCHETYPE simplices `piArch`, `arch(c,θ)`,
 *  `ρ_arch`, `rho` (via TSB betas) and `rhoChain`; `S`/`eta` stay at their construction values. */
export interface DynfieldParams {
  rho: Real[];           // (L,) field-selector prior
  piField: Real[][][];   // (K_c, L, A) — MATERIALISED view of (piArch, archAssign)
  S: Real[][];           // (A, A) exchangeabilities
  piClass: Real[];       // (K_c,)
  eta?: Real;
  rhoChain?: Real;
  /** Archetype indirection state.  Absent on a hand-built `DynfieldParams` ⇒ the IDENTITY
   *  archetype state is synthesised from `piField` when slotting ({@link writeDynfieldParamSlots}). */
  arch?: ArchetypeState;
  /** Increment B — per-CLUSTER field-flip-rate Γ+I mixture hyperparameters (marginalised, NOT
   *  sampled per-block).  `fieldRateK` bins (default 1 ⇒ off), Γ shape `α_γ` (`fieldRateAlpha`),
   *  invariant-atom mass `p_inv` (`fieldRatePinv`, default 0).  K=1, p_inv=0 ⇒ Increment A. */
  fieldRateK?: number;
  fieldRateAlpha?: Real;
  fieldRatePinv?: Real;
  /** Increment C — per-SITE substitution-rate Γ+I mixture hyperparameters (marginalised inside the
   *  per-column branchP).  `siteRateK` bins, Γ shape `α_γ^site` (`siteRateAlpha`), witness-site
   *  invariant-atom mass `p_inv^site` (`siteRatePinv`).  K=1, p_inv=0 ⇒ Increment A. */
  siteRateK?: number;
  siteRateAlpha?: Real;
  siteRatePinv?: Real;
}

/** The field params the latent-field LIKELIHOOD reads (the `piClass`-free subset — the per-column
 *  site-class is conditioned on, not part of the ELBO).  Mirrors `LatentFieldParams`.  Carries the
 *  Increment B/C rate-bin MIXTURES (marginalised in the block likelihood): the field-rate bins (B,
 *  an OUTER logSumExp over the block scorer) and the site-rate bins (C, an INNER per-column branchP
 *  mixture).  Both default to the single `[m=1,w=1]` bin ⇒ Increment A. */
export function latentFieldParamsOf(p: DynfieldParams): { rho: Real[]; piField: Real[][][]; S: Real[][]; eta?: Real; rhoChain?: Real; fieldRateBins: RateBins; siteRateBins: RateBins } {
  return { rho: p.rho, piField: p.piField, S: p.S, eta: p.eta, rhoChain: p.rhoChain, ...dynfieldRateBinsOf(p) };
}

/** Build the Increment B (field-rate) + C (site-rate) discretised-Γ+I bin mixtures from the params'
 *  hyperparameters.  Both default to the single-bin `[m=1,w=1]` (K=1, p_inv=0 ⇒ Increment A). */
export function dynfieldRateBinsOf(p: DynfieldParams): { fieldRateBins: RateBins; siteRateBins: RateBins } {
  return {
    fieldRateBins: fieldRateBins(p.fieldRateK ?? 1, p.fieldRateAlpha ?? 1, p.fieldRatePinv ?? 0),
    siteRateBins: siteRateBins(p.siteRateK ?? 1, p.siteRateAlpha ?? 1, p.siteRatePinv ?? 0),
  };
}

// ── Field-parameter state slots (owned by `columnDynfieldPrior`; threaded to the scorer so the
//    field-parameter moves move the likelihood).  All `RealArray`; flattened arrays carry their
//    shape implicitly (K_c = |piClass|, L = |rhoBetas|+1, A = √|S|). ──────────────────────────
export const DYNFIELD_PICLASS_SLOT = 'dynfield.piClass';     // (K_c,) site-class probabilities
// Increment A: the free (K_c·L·A) piField tensor is REPLACED by the archetype indirection.
// A stale direct `dynfield.piField` read is a bug (the tensor no longer exists as a slot) — it
// resolves to `undefined` and the consumer's `!` throws, per the footgun rule (L8).
export const DYNFIELD_PIARCH_SLOT = 'dynfield.piArch';       // (K_a·A,) flattened archetype simplices
export const DYNFIELD_ARCHASSIGN_SLOT = 'dynfield.archAssign'; // (K_c·L,) integer arch index per (c,θ)
export const DYNFIELD_RHOARCH_SLOT = 'dynfield.rhoArch';     // (K_a,) TSB archetype-selector weights
export const DYNFIELD_ALPHAARCH_SLOT = 'dynfield.alphaArch'; // [α_arch, α_prior]
export const DYNFIELD_RHOBETAS_SLOT = 'dynfield.rhoBetas';   // (L−1,) stick-breaking betas → ρ
export const DYNFIELD_RHOCHAIN_SLOT = 'dynfield.rhoChain';   // [ρ_chain]
export const DYNFIELD_S_SLOT = 'dynfield.S';                 // (A·A,) flattened exchangeabilities
export const DYNFIELD_ETA_SLOT = 'dynfield.eta';             // [η]
// Increment B/C: the per-cluster field-flip-rate + per-site substitution-rate Γ+I hyperparameters.
// `dynfield.fieldRate`/`dynfield.siteRate` each carry `[K, α_γ, p_inv]` (K fixed; α_γ / p_inv sampled
// by the α/p_inv RW moves).  Absent ⇒ K=1, α_γ=1, p_inv=0 ⇒ Increment A (bit-identical).
export const DYNFIELD_FIELDRATE_SLOT = 'dynfield.fieldRate'; // [K_r, α_γ, p_inv]
export const DYNFIELD_SITERATE_SLOT = 'dynfield.siteRate';   // [K_r_site, α_γ^site, p_inv^site]

/** Invert {@link stickBreakingToRho}: ρ (length L, Σ=1) → the L−1 sticks β.  `β_i = ρ_i / remaining`,
 *  `remaining −= ρ_i`.  Clamps each β into (0,1) to stay in the open simplex interior. */
export function rhoToStickBreaking(rho: Real[]): Real[] {
  const L = rho.length;
  const betas = new Array<Real>(L - 1).fill(0);
  let remaining = 1;
  for (let i = 0; i < L - 1; i++) {
    const b = remaining > 1e-300 ? rho[i] / remaining : 0.5;
    betas[i] = Math.min(1 - 1e-12, Math.max(1e-12, b));
    remaining -= rho[i];
  }
  return betas;
}

/** Seed the field-parameter slots from a {@link DynfieldParams} (used by `sampleInitial`).  The
 *  archetype slots are written from `p.arch` if present, else synthesised as the IDENTITY archetype
 *  state from the free `p.piField` (bit-identical materialisation — the master-reduction seed). */
export function writeDynfieldParamSlots(p: DynfieldParams): Map<string, StateSlot> {
  const A = p.S.length;
  const arch: ArchetypeState = p.arch ?? identityArchState(p.piField);
  const Sflat: number[] = [];
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) Sflat.push(p.S[i][j]);
  const m = new Map<string, StateSlot>();
  m.set(DYNFIELD_PICLASS_SLOT, { kind: 'RealArray', value: [...p.piClass] });
  m.set(DYNFIELD_PIARCH_SLOT, { kind: 'RealArray', value: [...arch.piArchFlat] });
  m.set(DYNFIELD_ARCHASSIGN_SLOT, { kind: 'RealArray', value: [...arch.archAssignFlat] });
  m.set(DYNFIELD_RHOARCH_SLOT, { kind: 'RealArray', value: [...arch.rhoArch] });
  m.set(DYNFIELD_ALPHAARCH_SLOT, { kind: 'RealArray', value: [arch.alphaArch, arch.alphaPrior] });
  m.set(DYNFIELD_RHOBETAS_SLOT, { kind: 'RealArray', value: rhoToStickBreaking(p.rho) });
  m.set(DYNFIELD_RHOCHAIN_SLOT, { kind: 'RealArray', value: [p.rhoChain ?? 1] });
  m.set(DYNFIELD_S_SLOT, { kind: 'RealArray', value: Sflat });
  m.set(DYNFIELD_ETA_SLOT, { kind: 'RealArray', value: [p.eta ?? 1] });
  // Increment B/C rate-mixture hyperparameters (K fixed; α_γ / p_inv sampled).
  m.set(DYNFIELD_FIELDRATE_SLOT, { kind: 'RealArray', value: [p.fieldRateK ?? 1, p.fieldRateAlpha ?? 1, p.fieldRatePinv ?? 0] });
  m.set(DYNFIELD_SITERATE_SLOT, { kind: 'RealArray', value: [p.siteRateK ?? 1, p.siteRateAlpha ?? 1, p.siteRatePinv ?? 0] });
  return m;
}

/** Reconstruct the archetype state alone from the `dynfield.*` slots (or `undefined` if absent). */
export function readArchState(extra: Map<string, StateSlot>): ArchetypeState | undefined {
  const piArchFlat = extra.get(DYNFIELD_PIARCH_SLOT)?.value as number[] | undefined;
  if (piArchFlat === undefined) return undefined;
  const archAssignFlat = extra.get(DYNFIELD_ARCHASSIGN_SLOT)!.value as number[];
  const rhoArch = extra.get(DYNFIELD_RHOARCH_SLOT)!.value as number[];
  const aa = extra.get(DYNFIELD_ALPHAARCH_SLOT)!.value as number[];
  return { piArchFlat: [...piArchFlat], archAssignFlat: [...archAssignFlat], rhoArch: [...rhoArch], alphaArch: aa[0], alphaPrior: aa[1] };
}

/** Reconstruct the {@link DynfieldParams} from the `dynfield.*` slots, or `undefined` if they are
 *  absent (a non-dynfield / pre-slotting state — the scorer then uses its construction params).
 *  Self-contained: the array shapes are recovered from the slot lengths.  `piField` is the
 *  MATERIALISED view of the archetype indirection (`materialisePiField`). */
export function readDynfieldParams(extra: Map<string, StateSlot>): DynfieldParams | undefined {
  const pc = extra.get(DYNFIELD_PICLASS_SLOT)?.value as number[] | undefined;
  if (pc === undefined) return undefined;
  const piClass = [...pc];
  const Kc = piClass.length;
  const betas = (extra.get(DYNFIELD_RHOBETAS_SLOT)!.value as number[]);
  const rho = stickBreakingToRho(betas);
  const L = rho.length;
  const Sflat = extra.get(DYNFIELD_S_SLOT)!.value as number[];
  const A = Math.round(Math.sqrt(Sflat.length));
  const S: Real[][] = Array.from({ length: A }, (_u, i) => Sflat.slice(i * A, i * A + A));
  const arch = readArchState(extra)!;
  const piField = materialisePiField(arch, Kc, L, A);
  const rhoChain = (extra.get(DYNFIELD_RHOCHAIN_SLOT)!.value as number[])[0];
  const eta = (extra.get(DYNFIELD_ETA_SLOT)!.value as number[])[0];
  // Increment B/C rate-mixture hyperparameters (absent ⇒ K=1, α_γ=1, p_inv=0 ⇒ Increment A).
  const fr = extra.get(DYNFIELD_FIELDRATE_SLOT)?.value as number[] | undefined;
  const sr = extra.get(DYNFIELD_SITERATE_SLOT)?.value as number[] | undefined;
  return {
    rho, piField, S, piClass, eta, rhoChain, arch,
    fieldRateK: fr ? Math.round(fr[0]) : 1, fieldRateAlpha: fr ? fr[1] : 1, fieldRatePinv: fr ? fr[2] : 0,
    siteRateK: sr ? Math.round(sr[0]) : 1, siteRateAlpha: sr ? sr[1] : 1, siteRatePinv: sr ? sr[2] : 0,
  };
}

/**
 * Increment B — the field-rate MARGINALISED block log-likelihood.  Wraps the wired MM scorer with
 * the OUTER field-rate log-sum `logSumExp_b [ logW_b + blockLogLikAtRate(ρ_chain·m_b) ]` (each block
 * independently mixes over the field-flip-rate bins; the K_r+1 scorer calls share nothing but are
 * cheap for the small blocks this model uses).  Increment C is TRANSPARENT here — the site-rate bins
 * are threaded into the scorer's per-column `branchP` under the same scalar-eta signature (a LINEAR
 * matrix mixture inside, NOT an outer log-sum — B and C must never swap).
 *
 * The single-bin field-rate default (K_r=1, p_inv=0) collapses the outer log-sum to the ONE
 * Increment-A term at `ρ_chain·1` — bit-identical.
 */
export function dynfieldBlockLogLikMarginalised(
  history: History, root: Node, cols: MSAColumn[], classes: number[],
  rho: Real[], piField: Real[][][], S: Real[][], eta: Real, rhoChain: Real,
  fieldRate: RateBins, siteRate: RateBins,
): Real {
  // Increment A / single-bin fast path: exactly one field-rate bin at m=1 ⇒ the plain scorer.
  if (fieldRate.rates.length === 1 && fieldRate.rates[0] === 1 && fieldRate.logW[0] === 0) {
    return dynfieldHistoryBlockLogLikMM(history, root, cols, classes, rho, piField, S, eta, rhoChain, siteRate);
  }
  const terms: Real[] = [];
  for (let b = 0; b < fieldRate.rates.length; b++) {
    // m=0 ⇒ ρ_chain·m=0 (field frozen): the MM scorer is EXACT there (β=1, pfRow=identity, jump=0),
    // the per-class-GTR-singleton limit.  Site-rate mixing (C) stays inside branchP.
    terms.push(fieldRate.logW[b] + dynfieldHistoryBlockLogLikMM(history, root, cols, classes, rho, piField, S, eta, rhoChain * fieldRate.rates[b], siteRate));
  }
  return logSumExp(terms);
}

/**
 * Resample column `colI`'s site-class from its EXACT Gibbs full conditional, in place
 * in `siteClass` (MUTATES it).  `block` is the member coord-keys of `colI`'s block
 * (singleton ⇒ `[hI]`); the conditional re-scores the whole block once per candidate
 * class with `colI`'s class varied and the other members' classes held fixed.  The
 * unnormalised log-weights `log π_class(c) + blockLogLik(block | c_i=c)` are
 * normalised + drawn (a single-coordinate Gibbs update, hence π-invariant). */
/** The unnormalised log full-conditional `log π_class(c) + blockLogLik(block_i | c_i=c)`
 *  over the candidate classes of `colI` (others held fixed) — the exact Gibbs weights.  Scores under
 *  the Increment-B field-rate marginaliser + Increment-C site-rate mixture (both from `params`). */
export function siteClassLogWeights(
  siteClass: Map<string, number>, colI: MSAColumn, blockHashes: string[],
  history: History, root: Node, hashToCol: Map<string, MSAColumn>, colHash: Map<MSAColumn, string>,
  params: DynfieldParams,
): Real[] {
  const { rho, piField, S, piClass, eta = 1, rhoChain = 1 } = params;
  const { fieldRateBins: fr, siteRateBins: sr } = dynfieldRateBinsOf(params);
  const Kc = piClass.length;
  const hI = colHash.get(colI)!;
  const blockCols = blockHashes.map((h) => hashToCol.get(h)!);
  const iIdx = blockHashes.indexOf(hI);
  const logW: Real[] = [];
  for (let c = 0; c < Kc; c++) {
    const classes = blockHashes.map((h, k) => (k === iIdx ? c : (siteClass.get(h) ?? 0)));
    logW.push(Util.log(piClass[c]) + dynfieldBlockLogLikMarginalised(history, root, blockCols, classes, rho, piField, S, eta, rhoChain, fr, sr));
  }
  return logW;
}

export function resampleSiteClass(
  siteClass: Map<string, number>, colI: MSAColumn, blockHashes: string[],
  history: History, root: Node, hashToCol: Map<string, MSAColumn>, colHash: Map<MSAColumn, string>,
  params: DynfieldParams, rng: RandomNumberGenerator,
): void {
  const logW = siteClassLogWeights(siteClass, colI, blockHashes, history, root, hashToCol, colHash, params);
  siteClass.set(colHash.get(colI)!, drawCategoricalLog(logW, rng));
}

/** Options for {@link siteClassGibbsOperator}. */
export interface SiteClassGibbsConfig {
  /** Fraction of columns swept per call (default 1.0 — a full systematic Gibbs scan,
   *  exactly π-invariant; lower for cheaper per-call cost under a static partition). */
  subsampleFraction?: number;
  /** Move-selection weight (default 1). */
  weight?: Real;
}

/**
 * The `dynfield.siteClassGibbs` sweep (`Move`, `kind:'gibbs'`): resample each swept
 * column's site-class from its exact full conditional ({@link resampleSiteClass}).
 * Reads the partition (`column.partition`) to find each column's block; mutates a
 * working copy of `column.siteClass`.
 *
 * A CLASS (was a factory closure) so the captured config (`getParams`, `subsample`,
 * `weight`) is explicit and the {@link Move} descriptor rides on the object.  This is a
 * pure-Gibbs sweep with NO adaptation state — hence no serializeState/restoreState
 * (nothing mutable to checkpoint; the cluster context is rebuilt per `propose`). */
export class SiteClassGibbsOperator implements Move {
  readonly name = 'dynfield.siteClassGibbs';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'gibbs' as const;
  readonly weight: Real;
  readonly descriptor: MoveDescriptor = {
    name: 'dynfield.siteClassGibbs', cliFlag: '--weight-dynfield-siteclass', weightKey: 'weightDynfieldSiteclass',
    label: 'dynfield per-column site-class Gibbs', tier: 'plugin', owner: 'sampleDynfield',
    summary: 'Exact Gibbs sweep of the per-column latent site-class from its full conditional under the latent-field likelihood.',
    samples: ['param'], preserves: [], kind: 'gibbs',
    policy: 'per-column exact Gibbs full-conditional sweep',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
    gpuKernel: false, batchable: false,
    db: 'gibbs-exact', typicalAccept: 1, adapts: false, specRef: '\\secref{tkfdp-dynfield}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'], compat: [],
    whenToEnable: 'auto-enabled with --sample-dynfield',
    fixes: 'resamples the per-column coevolution site-class',
    defaultOn: true, defaultWeight: 1,
  };

  constructor(
    private readonly getParams: (extra: Map<string, StateSlot>) => DynfieldParams,
    cfg: SiteClassGibbsConfig = {},
  ) {
    this.subsample = cfg.subsampleFraction ?? 1.0;
    this.weight = cfg.weight ?? 1;
  }
  private readonly subsample: number;

  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const subsample = this.subsample;
    const ctx: ClusterContext = buildClusterContext(state.history);
    const params = this.getParams(state.extra);
    const partition = (state.extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map<string, string>();
    const siteClass = readSiteClass(state.extra);
    const root = ctx.root;

    // Sweep set drawn first (the only rng() before the per-column resamples).
    const sweep: MSAColumn[] = [];
    for (const col of ctx.msa) { if (subsample >= 1 || rng() < subsample) sweep.push(col); }
    for (const colI of sweep) {
      const hI = ctx.colHash.get(colI)!;
      const members = blockMembersOf(partition.get(hI) ?? hI);
      resampleSiteClass(siteClass, colI, members, state.history, root, ctx.hashToCol, ctx.colHash, params, rng);
    }

    const newExtra = new Map(state.extra);
    newExtra.set(SITE_CLASS_SLOT, writeSiteClass(siteClass));
    return { proposed: { history: state.history, extra: newExtra }, logHR: 0 };
  }
}

/** Backwards-compatible factory for {@link SiteClassGibbsOperator} (constructs the class). */
export function siteClassGibbsOperator(getParams: (extra: Map<string, StateSlot>) => DynfieldParams, cfg: SiteClassGibbsConfig = {}): SiteClassGibbsOperator {
  return new SiteClassGibbsOperator(getParams, cfg);
}
