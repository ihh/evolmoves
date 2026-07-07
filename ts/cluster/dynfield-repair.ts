/**
 * Dynfield COLUMN-CHANGING repair (`\secref{tkfdp-column-changing}`, the latent-field analogue of
 * the cap-2 DP-6a born-only repair in `reassign.ts`): the `onHistoryProposed` hook that re-seats the
 * columns an alignment move (AlignSubtree / AlignNode / PruneGraftAlign) created, and returns the
 * move's repair Hastings term, so dynfield is no longer fixed-alignment.
 *
 * It reuses the model-agnostic born-only machinery ({@link reduceToCred} / {@link apexCredDraw}) for
 * the PARTITION, and adds the two things the latent field needs that cap-2 does not:
 *
 *   1. **A site-class draw for every born column** (the per-column site-class is part of the
 *      dynfield state).  Drawn from the `piClass` PRIOR, so its proposal density cancels the
 *      runner's `siteClassPrior` delta exactly — the same projectivity cancellation the CRP
 *      `repairRatio` performs for the partition.  Persisting columns carry their class by coord-key;
 *      destroyed columns' classes drop.  The site-class Gibbs sweep equilibrates the born classes
 *      post-accept.
 *
 *   2. **A SINGLETON-difference correction.**  cap-2's singleton `p_smarg` equals the base TKF92
 *      column likelihood, so its repair only restores the COUPLING (`coupNew − coupOld`).  The
 *      latent-field singleton is covarion-like (the field evolves even for an `m=1` block) and
 *      DIFFERS from base, so when the decoupled realign reverts `substitution-felsenstein` to base
 *      (`Σ columnLogProb`), the repair must restore `(fSub_LF − base)` for the changed columns too.
 *
 * Derivation (matching the runner's `logAccept = realignQ + Δ decoupledTarget + priorDelta +
 * hookLogHR`, `acceptAlignProposal` mcmc-runner.ts:1504-1514): with the FULL target's substitution
 * = `fSub_LF + fCoupExcess_LF` and the decoupled = base `Σ columnLogProb`, and the auxiliary
 * (partition, site-class) drawn from their priors,
 *
 *   hookLogHR = Δ[(fSub_LF + fCoupExcess_LF) − base]                       (the substitution restore)
 *             + [crp(rawC) − crp(cPrime)]                                  (partition proposal ratio)
 *             + [Σ_destroyed log π_class(c) − Σ_born log π_class(c')]      (site-class proposal ratio)
 *
 * reduces EXACTLY to {@link repairBookkeeping}'s `coupNew − coupOld + repairRatio` for cap-2
 * (`fSub_LF ≡ base`, no site-classes).
 *
 * SCOPE (v1): the cold rung (T_sub = 1).  The coupling correction is tempered by `1/T_coup` (as
 * cap-2); the singleton-difference's `1/T_sub` tempering on a hot replica rung is unimplemented, so
 * the repair THROWS if `T_sub ≠ 1` (loud, not silently wrong).  Annealed (Neal) repair is cap-2-only
 * (`annealedRepairBookkeeping` throws for `maxBlockSize > 2`), so dynfield uses only this DP-6a path.
 */
import { Real, RandomNumberGenerator , Util } from './../mathutil';
import { History, BuildMSA } from '../history';
import { GetTreeNodes, Node } from '../tree';
import { ColumnResidues } from '../msa';
import { RateMatrix } from '../submat';
import { ChainState, StateSlot } from '../priors';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { reduceToCred, apexCredDraw, reassignBookkeeping, treesEqual, REASSIGN_SLOT, setToReassign } from './reassign';
import { clusterFactorDecomposition, blockSizesFromSlot } from './cluster-likelihood';
import { crpLogDensity } from './cap2-crp';
import { CovariationModel } from './covariation-model';
import { PairLikelihoodCache } from './pair-marginal';
import { readSiteClass, writeSiteClass, readDynfieldParams, latentFieldParamsOf } from './dynfield-moves';

/** The base TKF92 substitution log-likelihood `Σ columnLogProb` — bit-identical to the decoupled
 *  realign's stripped `substitution-felsenstein` factor (mcmc.ts:922-925) and to
 *  `makeTKFLogLikelihoodComponents(...).logSub` (mcmc.ts:1220-1230): same root (last `GetTreeNodes`),
 *  same per-column `ColumnLogProb`.  Inlined here to avoid importing the kernel (`mcmc.ts`). */
function baseLogSub(history: History, sub: RateMatrix): Real {
  const msa = BuildMSA(history);
  const nodes = Array.from(GetTreeNodes(history.tree));
  const root = nodes[nodes.length - 1];
  const prefels = precomputeFelsensteinParams(sub, history.branchLength, history.tree, root);
  let s = 0;
  for (const col of msa) s += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, root);
  return s;
}

/** Draw an index `∝ piClass` (a normalised simplex). */
function drawClass(piClass: Real[], rng: RandomNumberGenerator): number {
  let u = rng();
  for (let c = 0; c < piClass.length; c++) { u -= piClass[c]; if (u <= 0) return c; }
  return piClass.length - 1;
}

export interface DynfieldRepairOpts {
  base: RateMatrix;
  model: CovariationModel;
  pairCache?: PairLikelihoodCache;
  k: number;
  alphaZ: Real;
  /** Coupling temperature `T_coup` (default 1); the coupling correction is tempered by `1/T_coup`. */
  tCoup?: Real;
  /** Substitution temperature `T_sub` (default 1); MUST be 1 — see SCOPE. */
  tSub?: Real;
}

/**
 * The dynfield `onHistoryProposed` hook.  `region` is the realigned node set (absent / empty ⇒ a
 * key-preserving relabel, {@link reassignBookkeeping}).
 */
export function dynfieldRepairBookkeeping(
  oldState: ChainState, proposedHistory: History, rng: RandomNumberGenerator,
  opts: DynfieldRepairOpts, region?: Set<Node>,
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
  if (!region || region.size === 0) return reassignBookkeeping(oldState, proposedHistory);
  const { base, model, pairCache, k, alphaZ } = opts;
  const tSub = opts.tSub ?? 1;
  if (Math.abs(tSub - 1) > 1e-12) throw new Error(`dynfieldRepairBookkeeping: T_sub=${tSub} ≠ 1 — the singleton-difference 1/T_sub tempering is unimplemented (hot-rung dynfield column-changing).`);
  const invTc = opts.tCoup && opts.tCoup > 0 ? 1 / opts.tCoup : 1;

  const red = reduceToCred(oldState, proposedHistory, k);
  // Born-only no-op guard: no columns changed AND the tree is unchanged ⇒ exact key carry-over.
  if (red.wHashes.length === 0 && red.destroyedHashes.length === 0 && treesEqual(oldState.history.tree, proposedHistory.tree))
    return reassignBookkeeping(oldState, proposedHistory);

  const dyn = readDynfieldParams(oldState.extra);
  if (!dyn) throw new Error('dynfieldRepairBookkeeping: dynfield.* slots absent — the latent-field params must be seeded (sampleInitial).');
  const fieldParams = latentFieldParamsOf(dyn);
  const piClass = dyn.piClass;
  const oldSC = readSiteClass(oldState.extra);

  const { cPrime, declined } = apexCredDraw(red, alphaZ, model.maxBlockSize, rng);

  // Site-class draws for the born columns (from the piClass PRIOR), and the reverse proposal density
  // of the destroyed columns' classes (drawn from the prior in the reverse move).
  const classDraw = new Map<string, number>();
  let logQfwd = 0;
  for (const h of red.wHashes) { const c = drawClass(piClass, rng); classDraw.set(h, c); logQfwd += Util.log(piClass[c]); }
  let logQrev = 0;
  for (const h of red.destroyedHashes) { const c = oldSC.get(h) ?? 0; logQrev += Util.log(piClass[c]); }
  const classProposalRatio = logQrev - logQfwd;

  // New site-class map: persisting carried by coord-key (destroyed dropped), born from the draw.
  const clsNew = new Map<string, number>();
  for (const [h, c] of oldSC) if (red.ctxNew.hashToCol.has(h)) clsNew.set(h, c);
  for (const [h, c] of classDraw) clsNew.set(h, c);

  if (declined) {
    const patch = new Map<string, StateSlot>();
    patch.set('column.partition', { kind: 'StringMap', value: cPrime });
    patch.set('column.siteClass', writeSiteClass(clsNew));
    patch.set(REASSIGN_SLOT, setToReassign([]));
    return { extraPatch: patch, logHR: -Infinity };
  }

  // The substitution restore: Δ[(fSub_LF + fCoupExcess_LF) − base], with the coupling tempered by
  // 1/T_coup and the singleton-difference at T_sub = 1 (guarded above).  Unchanged columns/blocks
  // cancel between (new, old).
  const decompNew = clusterFactorDecomposition(proposedHistory, cPrime, model, base, [], red.ctxNew, pairCache, clsNew, fieldParams);
  const decompOld = clusterFactorDecomposition(oldState.history, red.rawC, model, base, [], red.ctxOld, pairCache, oldSC, fieldParams);
  const baseNew = baseLogSub(proposedHistory, base);
  const baseOld = baseLogSub(oldState.history, base);
  // DIAGNOSTIC ONLY (env-gated): the design-agent's INCOMPLETE form — coupling-only correction
  // (no singleton-difference) + forward-class-only proposal ratio.  Used by the DB-gate driver to
  // confirm those two corrections are load-bearing (its TV is much worse).  NEVER set in production.
  const broken = process.env.DYNFIELD_REPAIR_AGENT_VERSION === '1';
  const correction = broken
    ? invTc * (decompNew.fCoupExcess - decompOld.fCoupExcess)
    : invTc * (decompNew.fCoupExcess - decompOld.fCoupExcess) + (decompNew.fSub - baseNew) - (decompOld.fSub - baseOld);
  const classRatio = broken ? -logQfwd : classProposalRatio;

  const repairRatio = crpLogDensity(blockSizesFromSlot(red.rawC, red.ctxOld), alphaZ)
                    - crpLogDensity(blockSizesFromSlot(cPrime, red.ctxNew), alphaZ);

  const extraPatch = new Map<string, StateSlot>();
  extraPatch.set('column.partition', { kind: 'StringMap', value: cPrime });
  extraPatch.set('column.siteClass', writeSiteClass(clsNew));
  extraPatch.set(REASSIGN_SLOT, setToReassign([]));
  return { extraPatch, logHR: correction + repairRatio + classRatio };
}
