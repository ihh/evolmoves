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
import { dynfieldHistoryBlockLogLikMM } from './dynfield-emission';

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

/** Captured dynfield field parameters the moves + override read (v1: fixed at term
 *  construction; the param moves that resample these land later). */
export interface DynfieldParams {
  rho: Real[];           // (L,) field-selector prior
  piField: Real[][][];   // (K_c, L, A)
  S: Real[][];           // (A, A) exchangeabilities
  piClass: Real[];       // (K_c,)
  eta?: Real;
  rhoChain?: Real;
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
export function siteClassGibbsOperator(getParams: () => DynfieldParams, cfg: SiteClassGibbsConfig = {}): Operator {
  const subsample = cfg.subsampleFraction ?? 1.0;
  return {
    name: 'dynfield.siteClassGibbs',
    constraints: { preserves: [] },
    effectClass: ['param'] as EffectClass[],
    kind: 'gibbs',
    weight: cfg.weight ?? 1,
    propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
      const ctx: ClusterContext = buildClusterContext(state.history);
      const params = getParams();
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
