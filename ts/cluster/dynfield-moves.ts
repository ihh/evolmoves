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
import { Real, RandomNumberGenerator, logSumExp } from './../mathutil';
import { History } from '../history';
import { MSAColumn } from '../msa';
import { Node } from '../tree';
import { ChainState, StateSlot, Operator, EffectClass } from '../priors';
import { ClusterContext, buildClusterContext, blockMembersOf } from './cluster-likelihood';
import { dynfieldHistoryBlockLogLikMMWired as dynfieldHistoryBlockLogLikMM } from './dynfield-kernel';
import { ArchetypeState, identityArchState, materialisePiField } from './dynfield-archetype';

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
  for (let i = 0; i < logW.length; i++) { u -= Math.exp(logW[i] - Z); if (u <= 0) return i; }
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
}

/** The field params the latent-field LIKELIHOOD reads (the `piClass`-free subset — the per-column
 *  site-class is conditioned on, not part of the ELBO).  Mirrors `LatentFieldParams`. */
export function latentFieldParamsOf(p: DynfieldParams): { rho: Real[]; piField: Real[][][]; S: Real[][]; eta?: Real; rhoChain?: Real } {
  return { rho: p.rho, piField: p.piField, S: p.S, eta: p.eta, rhoChain: p.rhoChain };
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
  return { rho, piField, S, piClass, eta, rhoChain, arch };
}

/**
 * Resample column `colI`'s site-class from its EXACT Gibbs full conditional, in place
 * in `siteClass` (MUTATES it).  `block` is the member coord-keys of `colI`'s block
 * (singleton ⇒ `[hI]`); the conditional re-scores the whole block once per candidate
 * class with `colI`'s class varied and the other members' classes held fixed.  The
 * unnormalised log-weights `log π_class(c) + blockLogLik(block | c_i=c)` are
 * normalised + drawn (a single-coordinate Gibbs update, hence π-invariant). */
/** The unnormalised log full-conditional `log π_class(c) + blockLogLik(block_i | c_i=c)`
 *  over the candidate classes of `colI` (others held fixed) — the exact Gibbs weights. */
export function siteClassLogWeights(
  siteClass: Map<string, number>, colI: MSAColumn, blockHashes: string[],
  history: History, root: Node, hashToCol: Map<string, MSAColumn>, colHash: Map<MSAColumn, string>,
  params: DynfieldParams,
): Real[] {
  const { rho, piField, S, piClass, eta = 1, rhoChain = 1 } = params;
  const Kc = piClass.length;
  const hI = colHash.get(colI)!;
  const blockCols = blockHashes.map((h) => hashToCol.get(h)!);
  const iIdx = blockHashes.indexOf(hI);
  const logW: Real[] = [];
  for (let c = 0; c < Kc; c++) {
    const classes = blockHashes.map((h, k) => (k === iIdx ? c : (siteClass.get(h) ?? 0)));
    logW.push(Math.log(piClass[c]) + dynfieldHistoryBlockLogLikMM(history, root, blockCols, classes, rho, piField, S, eta, rhoChain));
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
 * The `dynfield.siteClassGibbs` sweep (`Operator.kind:'gibbs'`): resample each swept
 * column's site-class from its exact full conditional ({@link resampleSiteClass}).
 * Reads the partition (`column.partition`) to find each column's block; mutates a
 * working copy of `column.siteClass`. */
export function siteClassGibbsOperator(getParams: (extra: Map<string, StateSlot>) => DynfieldParams, cfg: SiteClassGibbsConfig = {}): Operator {
  const subsample = cfg.subsampleFraction ?? 1.0;
  return {
    name: 'dynfield.siteClassGibbs',
    constraints: { preserves: [] },
    effectClass: ['param'] as EffectClass[],
    kind: 'gibbs',
    weight: cfg.weight ?? 1,
    propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
      const ctx: ClusterContext = buildClusterContext(state.history);
      const params = getParams(state.extra);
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
    },
  };
}
