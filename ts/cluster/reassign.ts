/**
 * DP-3 — the cap-2 column-reassignment Gibbs sweep (`\algoref{tkfdp-reassign}`)
 * + the post-move partition bookkeeping (`\secref{tkfdp}` §4.1).
 *
 * ## The sweep (`reassignColumnsOperator`)
 *
 * A Gibbs move (`Operator.kind:'gibbs'`, Extension E — deterministic accept).
 * For each column `i` in the sweep set it resamples `i`'s cap-2 block membership
 * from the EXACT class-marginal conditional `P(c_i | C^{-i}, history, params)`:
 * free `i` (re-singleton its partner), then over `i` singleton (⊥) and each open
 * singleton `j` of the SAME present-node set draw from
 *
 *   W_single = α_z · p_smarg(c_i)                          (⊥, in log: log α_z + pSmarg(i))
 *   W_pair(j) = p_pmarg(c_i, c_j) / p_smarg(c_j)           (in log: pPmarg(i,j) − pSmarg(j))
 *
 * (`\algoref{tkfdp-reassign}`).  At H ≡ 0 the factorable null gives
 * pPmarg(i,j) = pSmarg(i)+pSmarg(j) so W_pair(j) = pSmarg(i) and the ratio
 * single:each-pair = α_z : 1 — the bare CRP seating conditional, coupling off.
 *
 * ## DP-7 three-axis tempering (`\secref{tkfdp-tempering}`)
 *
 * Under a rung temperature `(T_sub, T_coup)` (read from the live params at
 * `propose` time; defaults 1/1 when none is passed) the weights exponent per the
 * spec's reassignment paragraph (lines 6354–6373).  Writing
 * Δ_coup(i,j) = pPmarg(i,j) − pSmarg(i) − pSmarg(j) (\eqref{eq:tkfdp-coupling-excess}):
 *
 *   log W_single  = (1/T_coup)·log α_z + (1/T_sub)·pSmarg(i)
 *   log W_pair(j) = (1/T_sub)·pSmarg(i) + (1/T_coup)·Δ_coup(i,j)
 *
 * At T_sub = T_coup = 1 this is BIT-IDENTICAL to the untempered form above:
 * log W_pair(j) = pSmarg(i) + (pPmarg(i,j) − pSmarg(i) − pSmarg(j)) = pPmarg(i,j) − pSmarg(j).
 * As T_coup → ∞ the coupling pressure vanishes (W_pair → exp((1/T_sub)·pSmarg(i)),
 * the singleton-Felsenstein-only weighting; α_z^{1/T_coup} → 1).
 *
 * The sweep set = the flagged `cluster.toReassign` columns (new + orphaned, set by
 * the bookkeeping) ∪ a random subsample of the rest (`subsampleFraction`, default
 * 1% per the plan; the DB gate uses 1.0 = a full systematic-scan Gibbs sweep,
 * which is irreducible over cap-2 matchings and exactly π-invariant).
 *
 * ## Presence-agnostic pairing, per-branch coupling (`\secref{tkfdp-pair-ctmc}`)
 *
 * A column may pair with ANY open singleton — same OR different present-node set
 * (the cap-2 partition prior imposes no presence restriction).  The pair likelihood
 * `pPmarg` (→ `pairColumnLogProbPartial`) gates the coupling per branch: the joint
 * pair CTMC applies only on branches where both columns are matched, and a column
 * inserted/deleted on a branch evolves as a singleton there.  Same-presence pairs are
 * the special case where every shared branch is doubly matched (and take the WASM fast
 * path); cross-presence pairs route to the TS partial kernel.
 *
 * ## The bookkeeping (`reassignBookkeeping`, the term's `onHistoryProposed`)
 *
 * After an accepted history change: drop dead columns, re-singleton orphaned
 * partners, add new columns as singletons, and flag new+orphaned into
 * `cluster.toReassign` for the next sweep (`\secref{tkfdp}` §4.1).  For
 * column-PRESERVING moves (fixed alignment; Regime-2 singleton churn) this is a
 * deterministic relabel of the auxiliary partition (logHR 0) and the subsequent
 * sweep is exact.  It is NOT a strict sampler for column-CHANGING (pair-
 * invalidating) moves — those re-instantiate B via AIS (Tier-2, DP-6/7); see
 * `doc/archive/ais-partition-reinstantiation.md`.
 */
import { Real, RandomNumberGenerator, logSumExp , Util } from './../mathutil';
import { History } from '../history';
import { MSAColumn } from '../msa';
import { Node } from '../tree';
import { RateMatrix } from '../submat';
import { ChainState, StateSlot, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { TKF92Params, getTempSub, getTempCoup } from '../tkf';
import { PairLikelihoodCache } from './pair-marginal';
import { ClusterContext, buildClusterContext, pairClusterId, partnerOf, slotToPotts,
         blockClusterId, blockMembersOf, blockSizesFromSlot,
         clusterFactorDecomposition } from './cluster-likelihood';
import { sampleCRPCap2Conditional, sampleCRPConditional, crpLogDensity } from './cap2-crp';
import { CovariationModel, BlockScorer } from './covariation-model';
import { readDynfieldParams, latentFieldParamsOf } from './dynfield-moves';

// --- Opt-in repair-decline instrumentation (diagnostics only; off by default). ---
// The cap-2 / n-ary predictive can honestly DECLINE a reassignment (the reverse of a
// create-into-block move).  A diagnostic harness can count declines by calling
// `enableDeclineCounter()`; production leaves the counter null ⇒ zero cost, no ambient
// state (this replaced the former `TKFDP_DECLINE_COUNT` env gate + `globalThis.__decline`).
let _declineCounter: { n: number } | null = null;
/** Turn on (and zero) the repair-decline counter for a diagnostic run. */
export function enableDeclineCounter(): void { _declineCounter = { n: 0 }; }
/** Turn the counter back off (production default). */
export function disableDeclineCounter(): void { _declineCounter = null; }
/** Reset the counter to zero without disabling it. */
export function resetDeclineCount(): void { if (_declineCounter) _declineCounter.n = 0; }
/** The number of declines counted since the counter was enabled/reset (0 if disabled). */
export function getDeclineCount(): number { return _declineCounter?.n ?? 0; }

/** The flagged-for-reassignment coord-hashes are stored as a `StringMap`
 *  set-as-map (each hash → itself); reuse the StringMap codec (no new codec). */
export const REASSIGN_SLOT = 'cluster.toReassign';

export function readPartition(extra: Map<string, StateSlot>): Map<string, string> {
  return (extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map();
}
function readToReassign(extra: Map<string, StateSlot>): Set<string> {
  const slot = extra.get(REASSIGN_SLOT)?.value as Map<string, string> | undefined;
  return slot ? new Set(slot.keys()) : new Set();
}
export function setToReassign(hashes: Iterable<string>): StateSlot {
  const m = new Map<string, string>();
  for (const h of hashes) m.set(h, h);
  return { kind: 'StringMap', value: m };
}

/** Draw an index from log-weights `logW` (unnormalised).  Subtractive cumulative. */
function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
  const Z = logSumExp(logW);
  let u = rng();
  for (let i = 0; i < logW.length; i++) { u -= Util.exp(logW[i] - Z); if (u <= 0) return i; }
  return logW.length - 1;
}

/**
 * The `f_β`-conditional seating weights for a single column `colI` given the rest of the partition
 * (`\algoref{tkfdp-reassign}` per-column body, extracted so the DP-3 sweep and the DP-6b annealed
 * repair share ONE weight formula).  LF-5 — generalised to n-ary blocks (cap>2 dynamic-latent-field;
 * cap-2 is `maxBlockSize=2`, BIT-IDENTICAL).  FREES `colI` first (MUTATES `partition`): removes it
 * from its block, leaving the remaining members as a (re-keyed) block of size `n−1` (or a singleton),
 * and `colI` a singleton.  The candidate set is then `⊥ ∪ {every existing block of size < maxBlockSize}`
 * over `candidateCols` (one entry per distinct block, in first-encounter MSA order).
 *
 * The CRP×likelihood seating weight of joining a block `B` (current size `|B|`, after freeing `colI`):
 *   cold:      log|B| + blockLogLik(B ∪ {colI}) − blockLogLik(B)
 *   tempered:  log|B| + invTSub·p_smarg(i) + invTCoup·(blockLogLik(B∪{i}) − blockLogLik(B) − p_smarg(i))
 * (the CRP predictive size weight `|B|`, times the incremental coupling excess of adding `i` to `B`).
 * At `|B|=1` this is `pPij − pSj` (cold) / `invTSub·pSi + invTCoup·Δ_coup(i,j)` (tempered) — EXACTLY
 * the cap-2 pair weight (`log 1 = 0`, `blockLogLik([j]) = p_smarg(j)`).  ⊥ (open a new block) keeps
 * the cap-2 weight `logα_z + invTSub·p_smarg(i)`.
 *
 * Returns the unnormalised log-weights and the parallel candidate list: `null` ⇒ ⊥/singleton, else
 * the member coord-keys of the block to JOIN; the caller draws + commits via {@link seatColumn}.
 */
export function freeAndWeighColumn(
  partition: Map<string, string>, colI: MSAColumn, candidateCols: Iterable<MSAColumn>,
  scorer: BlockScorer,
  colHash: Map<MSAColumn, string>, hashToCol: Map<string, MSAColumn>,
  logAlphaZ: number, invTSub: number, invTCoup: number, maxBlockSize: number,
): { logW: Real[]; cand: (string[] | null)[] } {
  const hI = colHash.get(colI)!;
  const cidI = partition.get(hI) ?? hI;
  // Free colI: the block's OTHER members stay a block of size n−1 (or a singleton); colI ⇒ singleton.
  if (cidI !== hI) {
    const remaining = blockMembersOf(cidI).filter((h) => h !== hI);
    if (remaining.length === 1) partition.set(remaining[0], remaining[0]);
    else { const nc = blockClusterId(remaining); for (const h of remaining) partition.set(h, nc); }
    partition.set(hI, hI);
  }
  const cold = invTSub === 1 && invTCoup === 1;
  const pSi = scorer.singletonLogLik(colI);
  const logW: Real[] = [cold ? logAlphaZ + pSi : logAlphaZ + invTSub * pSi];   // ⊥ = open a new block
  const cand: (string[] | null)[] = [null];
  const seenBlocks = new Set<string>();
  for (const colJ of candidateCols) {
    if (colJ === colI) continue;
    const hJ = colHash.get(colJ)!;
    const cidJ = partition.get(hJ) ?? hJ;
    if (seenBlocks.has(cidJ)) continue;          // one weight per distinct block (first-encounter order)
    seenBlocks.add(cidJ);
    const members = blockMembersOf(cidJ);
    if (members.length >= maxBlockSize) continue;   // block already at cap ⇒ cannot grow
    const memberCols = members.map((h) => { const c = hashToCol.get(h); if (!c) throw new Error(`freeAndWeighColumn: block member ${h} absent from MSA`); return c; });
    const blkB = scorer.blockLogLik(memberCols);                 // blockLogLik(B); |B|=1 ⇒ p_smarg(j)
    const blkBi = scorer.blockLogLik([colI, ...memberCols]);     // blockLogLik(B ∪ {i}); |B|=1 ⇒ p_pmarg(i,j)
    const logSize = Util.log(members.length);                    // CRP predictive size weight (log 1 = 0 at cap-2)
    if (cold) logW.push(logSize + blkBi - blkB);
    else logW.push(logSize + invTSub * pSi + invTCoup * (blkBi - blkB - pSi));
    cand.push(members);
  }
  return { logW, cand };
}

/**
 * One single-site reseat of `colI` from its exact `f_β`-conditional ({@link freeAndWeighColumn} +
 * draw + commit) — the shared kernel of the DP-3 sweep and the DP-6b annealed repair.  A
 * single-coordinate Gibbs update, hence reversible w.r.t. `f_β`, which lets the annealed up/down
 * per-rung densities cancel by detailed balance (eq tkfdp-annealed-R).  LF-5: n-ary (cap-2 is
 * `maxBlockSize=2`, BIT-IDENTICAL — a size-1 join via `blockClusterId([hJ,hI]) === pairClusterId`).
 * MUTATES `partition`; returns the JOINED block's member coord-keys (`null` ⇒ left a singleton).
 */
export function seatColumn(
  partition: Map<string, string>, colI: MSAColumn, candidateCols: Iterable<MSAColumn>,
  scorer: BlockScorer,
  colHash: Map<MSAColumn, string>, hashToCol: Map<string, MSAColumn>,
  logAlphaZ: number, invTSub: number, invTCoup: number, maxBlockSize: number,
  rng: RandomNumberGenerator,
): string[] | null {
  const { logW, cand } = freeAndWeighColumn(partition, colI, candidateCols, scorer, colHash, hashToCol, logAlphaZ, invTSub, invTCoup, maxBlockSize);
  const chosen = cand[drawCategoricalLog(logW, rng)];
  if (chosen !== null) {
    const hI = colHash.get(colI)!;
    const newMembers = [...chosen, hI];
    const nc = blockClusterId(newMembers);                  // re-key EVERY member of the grown block
    for (const mh of newMembers) partition.set(mh, nc);
  }
  return chosen;
}

/** Options for {@link reassignColumnsOperator}. */
export interface ReassignConfig {
  /** Fraction of UNFLAGGED columns swept per call, for mixing under a static
   *  alignment (the flagged `cluster.toReassign` columns are ALWAYS swept).
   *  Default 0.01 (1%, per the plan); a DB/ergodicity test sets 1.0. */
  subsampleFraction?: number;
  /** Move-selection weight (default 1). */
  weight?: Real;
}

/**
 * The `cluster.reassignColumns` Gibbs sweep operator (`\algoref{tkfdp-reassign}`).
 * Reads the live partition + Potts H + α_z from `extra`; resamples each swept
 * column's cap-2 membership from the exact conditional; clears the flagged set.
 * `pairCache` is shared with the term's likelihood override (DP-1 pPmarg cache).
 */
/**
 * The `cluster.reassignColumns` Gibbs sweep (`Move`, `kind:'gibbs'`, `\algoref{tkfdp-reassign}`).
 * A CLASS (was a factory closure) so the captured config (`sub`/`k` derived from `base`, `pairCache`,
 * `model`, `subsampleFraction`, `weight`) is explicit and the {@link Move} descriptor rides on the
 * object.  Shared by the cap-2 Potts (`--sample-tkfdp`) and the n-ary latent-field (`--sample-dynfield`)
 * factors.  A pure-Gibbs partition sweep with NO adaptation state — hence no serializeState/restoreState
 * (nothing mutable to checkpoint; the `sub`/`k` fields are deterministic functions of `base`).
 */
export class ReassignColumnsOperator implements Move {
  readonly name = 'cluster.reassignColumns';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['partition'];
  readonly kind = 'gibbs' as const;
  readonly weight: Real;
  readonly descriptor: MoveDescriptor = {
    name: 'cluster.reassignColumns', cliFlag: '--weight-tkfdp-reassign', weightKey: 'weightTkfdpReassign',
    label: 'column-reassignment Gibbs sweep', tier: 'plugin', owner: 'sampleTkfdp',
    summary: 'Exact Gibbs reseat of each swept column\'s block membership from its class-marginal full conditional (shared by --sample-tkfdp cap-2 Potts and --sample-dynfield n-ary latent field).',
    samples: ['partition'], preserves: [], kind: 'gibbs',
    policy: 'per-column exact Gibbs reseat (CRP predictive × block likelihood)',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'expensive' },
    gpuKernel: false, batchable: false,
    db: 'gibbs-exact', typicalAccept: 1, adapts: false, specRef: '\\secref{tkfdp}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'], compat: [],
    whenToEnable: 'auto-enabled with --sample-tkfdp / --sample-dynfield',
    fixes: 'resamples the auxiliary column-coevolution partition',
    defaultOn: true, defaultWeight: 1,
  };

  // Any RateMatrix works (the model marginalises its classes); `k` (alphabet size) sizes the Potts
  // slot.  The covariation LIKELIHOOD (p_smarg/p_pmarg + the (n1,n2)-outer batched precompute + the
  // cross-sweep p_smarg memo) lives in the {@link CovariationModel}; this operator is the
  // SAMPLER (cap-2 seating + bookkeeping) and queries the model's {@link BlockScorer}.
  private readonly sub: RateMatrix;
  private readonly k: number;
  private readonly subsampleFraction: number;
  constructor(
    base: TKF92Params,
    private readonly pairCache: PairLikelihoodCache,
    private readonly model: CovariationModel,
    cfg: ReassignConfig = {},
  ) {
    this.sub = base.sub;
    this.k = this.sub.getRepresentativeDense().getSize();
    this.subsampleFraction = cfg.subsampleFraction ?? 0.01;
    this.weight = cfg.weight ?? 1;
  }

  propose(state: ChainState, rng: RandomNumberGenerator, params?: TKF92Params): { proposed: ChainState; logHR: Real } {
    const { sub, k, subsampleFraction, pairCache, model } = this;
    // DP-7: per-rung tempering of the coupling factor (`\secref{tkfdp-tempering}`).
    // `params` carries the chain's `temperatureSub`/`temperatureCoup` (the runner
    // passes its live `iterParams`; absent ⇒ T=1, the untempered cold-chain form).
    const invTSub = params ? 1 / getTempSub(params) : 1;
    const invTCoup = params ? 1 / getTempCoup(params) : 1;
    const H = (() => {
      const slot = state.extra.get('cluster.pottsMatrix')?.value as number[] | undefined;
      return slot ? slotToPotts(slot, k) : Array.from({ length: k }, () => new Array<number>(k).fill(0));
    })();
    const alphaZ = (state.extra.get('cluster.alphaZ')?.value as number[] | undefined)?.[0] ?? 1;
    const logAlphaZ = Util.log(alphaZ);
    const ctx: ClusterContext = buildClusterContext(state.history);

    const partition = new Map(readPartition(state.extra));   // working copy
    const flagged = readToReassign(state.extra);

    // Sweep set: flagged (still present) ∪ subsample of the rest.  Drawn FIRST (the only rng()
    // before the seating loop) so the model's precompute below — which consumes no rng — leaves
    // the draw sequence bit-identical to the inlined form.
    const sweepCols: MSAColumn[] = [];
    for (const col of ctx.msa) {
      const h = ctx.colHash.get(col)!;
      if (flagged.has(h) || subsampleFraction >= 1 || rng() < subsampleFraction) sweepCols.push(col);
    }

    // The covariation likelihood is the MODEL's: prepare a BlockScorer with the sweep set as the
    // batched-precompute hint (the (n1,n2)-outer Qpair reuse — the protein-scale path — now lives
    // in the model).  Then per swept column: one single-site reseat from the exact (DP-7-tempered)
    // f_β conditional (`\algoref{tkfdp-reassign}`); candidates ⊥ ∪ open singletons over the whole
    // MSA; α_z is UNTEMPERED (Amendment 3 tempers only Δ_coup).  Shared with the DP-6b annealed
    // repair via {@link seatColumn}.
    // Latent-field model conditions on the sampled per-column site-class ('column.siteClass');
    // cap-2 Potts ignores it.  Read it so the reseat scores blocks under the current classes.
    const scSlot = state.extra.get('column.siteClass')?.value as Map<string, string> | undefined;
    const siteClass = scSlot ? new Map([...scSlot].map(([h, c]) => [h, parseInt(c, 10)] as [string, number])) : undefined;
    // Latent-field model: thread the LIVE field params (the term's `dynfield.*` slots) so the
    // reseat Gibbs scores under the SAME likelihood the target's override uses — once the
    // field-parameter moves have resampled them away from construction, a stale fallback would
    // make this Gibbs sweep target the wrong conditional (DB violation).  Absent ⇒ undefined
    // (cap-2 Potts ignores it; the latent-field scorer then uses its construction params).
    const dynParams = readDynfieldParams(state.extra);
    const fieldParams = dynParams ? latentFieldParamsOf(dynParams) : undefined;
    const scorer = model.prepare(state.history, ctx, { sub, H, pairCache, swept: sweepCols, siteClass, fieldParams });
    for (const colI of sweepCols) {
      // LF-5: n-ary reseat capped at the model's max block size (cap-2 Potts ⇒ 2 ⇒ bit-identical;
      // latent-field ⇒ allows blocks of size > 2).
      seatColumn(partition, colI, ctx.msa, scorer, ctx.colHash, ctx.hashToCol, logAlphaZ, invTSub, invTCoup, model.maxBlockSize, rng);
    }

    const newExtra = new Map(state.extra);
    newExtra.set('column.partition', { kind: 'StringMap', value: partition });
    if (state.extra.has(REASSIGN_SLOT)) newExtra.set(REASSIGN_SLOT, setToReassign([]));   // clear the flagged set
    return { proposed: { history: state.history, extra: newExtra }, logHR: 0 };
  }
}

/** Backwards-compatible factory for {@link ReassignColumnsOperator} (constructs the class). */
export function reassignColumnsOperator(base: TKF92Params, pairCache: PairLikelihoodCache, model: CovariationModel, cfg: ReassignConfig = {}): ReassignColumnsOperator {
  return new ReassignColumnsOperator(base, pairCache, model, cfg);
}

/**
 * Post-move partition bookkeeping (`\secref{tkfdp}` §4.1) — the term's
 * `onHistoryProposed`.  Re-keys the auxiliary partition to the proposed history's
 * columns: (a) drop entries for dead columns; (b) re-singleton an orphaned pair
 * partner; (c) add new columns as singletons.  New + orphaned are flagged into
 * `cluster.toReassign` for the next sweep.  Returns `logHR 0` — for column-
 * preserving moves this is a deterministic relabel of the auxiliary state; for
 * column-changing moves the strict re-instantiation is the Tier-2 AIS job.
 */
/** Same branch-key set ⇒ same tree (alignment-only move).  A topology move (NNI) changes the set,
 *  so even a column-preserving realign shifts every coupled pair's `pPmarg` and the coupling
 *  correction must be recomputed — the born-only "no columns changed" early-return is valid ONLY
 *  when this holds. */
export function treesEqual(a: History['tree'], b: History['tree']): boolean {
  if (a.size !== b.size) return false;
  for (const k of a) if (!b.has(k)) return false;
  return true;
}

export function reassignBookkeeping(
  oldState: ChainState, proposedHistory: History,
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
  const ctx = buildClusterContext(proposedHistory);
  const hashesNow = new Set(ctx.hashToCol.keys());
  const partition = new Map(readPartition(oldState.extra));
  const toReassign = new Set<string>();

  // Snapshot each block's members from the ORIGINAL partition (before re-keying).
  const origBlocks = new Map<string, string[]>();
  for (const [h, cid] of partition) { if (cid !== h && !origBlocks.has(cid)) origBlocks.set(cid, blockMembersOf(cid)); }

  // (a) drop dead columns.
  for (const h of [...partition.keys()]) if (!hashesNow.has(h)) partition.delete(h);
  // (b) SHRINK each block to its surviving members (LF-5, n-ary): ≥2 survivors stay a re-keyed
  // block; exactly 1 survivor becomes a flagged orphan singleton (cap-2: a pair losing a member ⇒
  // a re-singletoned orphan — BIT-IDENTICAL).  An intact block is left untouched.
  for (const [cid, members] of origBlocks) {
    const survivors = members.filter((m) => hashesNow.has(m) && (partition.get(m) ?? m) === cid);
    if (survivors.length === members.length) continue;             // block intact
    if (survivors.length >= 2) { const nc = blockClusterId(survivors); for (const m of survivors) partition.set(m, nc); }
    else if (survivors.length === 1) { partition.set(survivors[0], survivors[0]); toReassign.add(survivors[0]); }
    // 0 survivors ⇒ whole block destroyed (all members already dropped in (a)).
  }
  // (c) new columns → singletons, flagged.
  for (const h of hashesNow) {
    if (!partition.has(h)) { partition.set(h, h); toReassign.add(h); }
  }

  const extraPatch = new Map<string, StateSlot>();
  extraPatch.set('column.partition', { kind: 'StringMap', value: partition });
  extraPatch.set(REASSIGN_SLOT, setToReassign(toReassign));
  return { extraPatch, logHR: 0 };
}

/** The born-only C_red reduction shared by the DP-6a prior-draw repair and the DP-6b annealed
 *  repair (`\secref{tkfdp-column-changing}`, "Unpair by column identity").  A column's
 *  coevolution key is i.i.d. of the alignment and persists for the column's lifetime, so the
 *  unpairing is by column IDENTITY, not by region: classify the columns as
 *    - `created`   = present in H' but not H (`wHashes`; the apex/down re-draw set),
 *    - `destroyed` = present in H but not H' (`destroyedHashes`; the up-pass melt set),
 *    - persisting  = present in both (keys carried over unchanged).
 *  `C_red` (the reduced partition) keeps every persisting column's key: a coupling edge survives
 *  iff BOTH its columns persist (`survivingPairs`, count `nClosed`); an edge with a destroyed
 *  endpoint re-singletons its persisting endpoint (an "orphan", folded into `openHashes` with the
 *  persisting singletons — the open tables a created column may join).  The persisting partition
 *  `C_red` is identical whether read off H or H' (created/destroyed are the only difference, both
 *  excluded from it), so the cancellation in the accept ratio is exact.
 *
 *  ## Collision-safety (Ian's constraint: "column diffs must not break on hash collisions")
 *  The diff keys on `ctx.colHash` = {@link columnCoordsKey}, the LOSSLESS injective encoding of a
 *  column's `(canonicalId, seqPos)` content under which the partition slot is stored (see
 *  {@link buildClusterContext}, which `throw`s if two distinct columns ever share one).  Two
 *  columns with identical RESIDUE content but different homology have DIFFERENT coord keys, so
 *  they are never conflated — created/destroyed/persisting are exact.  Diffing instead by
 *  {@link columnDataHash} (the fixed-width FNV residue digest used only for the pPmarg cache)
 *  WOULD collide duplicate-content columns and misclassify the diff; we deliberately key on the
 *  lossless coord key.  (Caveat for #230 topology: across a tree change the canonical ids must be
 *  computed consistently for H and H' or a persisting column reads as created+destroyed; that is
 *  a topology-move concern, not a hash collision — alignment moves keep the tree fixed.) */
export interface CredReduction {
  ctxOld: ClusterContext; ctxNew: ClusterContext;
  rawC: Map<string, string>; potts: number[][];
  /** Created columns (in H', not H) — the apex/down-pass re-draw set, sorted. */
  wHashes: string[];
  /** Destroyed columns (in H, not H') — the DP-6b up-pass melt set, sorted. */
  destroyedHashes: string[];
  /** Persisting open singletons + persisting columns orphaned (block shrank to 1), sorted. */
  openHashes: string[];
  /** Surviving blocks: the persisting members of each block whose survivors number ≥ 2 (LF-5: any
   *  size; cap-2 ⇒ all size 2).  Each is the member coord-key list, sorted (a canonical block). */
  survivingBlocks: string[][];
}
export function reduceToCred(oldState: ChainState, proposedHistory: History, k: number): CredReduction {
  const pottsSlot = oldState.extra.get('cluster.pottsMatrix')?.value as number[] | undefined;
  const potts = pottsSlot ? slotToPotts(pottsSlot, k) : Array.from({ length: k }, () => new Array<number>(k).fill(0));
  const ctxNew = buildClusterContext(proposedHistory);
  const ctxOld = buildClusterContext(oldState.history);
  const rawC = readPartition(oldState.extra);

  // Born-only column diff over the lossless partition coord-key (collision-safe; see the doc above).
  // `hashToCol.keys()` is injective per history, so plain set membership is exact — no multiset.
  const oldKeys = ctxOld.hashToCol;
  const newKeys = ctxNew.hashToCol;
  const persisting = new Set<string>();
  const wHashes: string[] = [];            // created: in H', not H
  const destroyedHashes: string[] = [];    // destroyed: in H, not H'
  for (const h of newKeys.keys()) { if (oldKeys.has(h)) persisting.add(h); else wHashes.push(h); }
  for (const h of oldKeys.keys()) { if (!newKeys.has(h)) destroyedHashes.push(h); }
  wHashes.sort();
  destroyedHashes.sort();

  // C_red = the persisting partition (LF-5, n-ary): a block SURVIVES as the subset of its members
  // that persist — ≥2 survivors stay a (re-keyed) block, exactly 1 survivor becomes an open singleton
  // (the block SHRANK; the orphan keeps its key, it is NOT re-drawn).  Identical forward/reverse
  // (created/destroyed excluded), which makes the accept-ratio cancellation exact.
  const openHashes: string[] = [];
  const survivingBlocks: string[][] = [];
  const seenCid = new Set<string>();
  for (const h of persisting) {
    const cid = rawC.get(h) ?? h;
    if (cid === h) { openHashes.push(h); continue; }               // persisting singleton
    if (seenCid.has(cid)) continue;
    seenCid.add(cid);
    const survivors = blockMembersOf(cid).filter((m) => persisting.has(m));
    if (survivors.length >= 2) survivingBlocks.push(survivors);    // surviving block (any size ≥ 2)
    else openHashes.push(survivors[0]);                            // shrank to 1 ⇒ orphan singleton
  }
  openHashes.sort();
  // CANONICAL block order (ledger reproducibility): `survivingBlocks` is built from `persisting`-Set
  // iteration order (build-history-dependent), and its order feeds `existing` ⇒ the CRP-conditional size
  // array + the rng→group seating.  Sort by each block's lexicographically-smallest member (a unique key
  // per block).  `reduceBlocks` is shared by the forward AND reverse pass, so both sort identically ⇒ the
  // forward/reverse cancellation the shrink-block construction relies on is preserved.
  survivingBlocks.sort((a, b) => {
    const ka = a.reduce((m, h) => (h < m ? h : m), a[0]);
    const kb = b.reduce((m, h) => (h < m ? h : m), b[0]);
    return ka < kb ? -1 : ka > kb ? 1 : 0;
  });
  return { ctxOld, ctxNew, rawC, potts, wHashes, destroyedHashes, openHashes, survivingBlocks };
}

/** The apex CRP-prior draw of the CREATED columns' couplings (the DP-6a repair proposal, and the
 *  DP-6b apex bridge `β=0`).  Returns `C' = surviving blocks ⊕ the created-column key re-draw`, with
 *  `declined` set when a draw fell outside cap support (a created column landed in an at-cap block) —
 *  the composite move then rejects.  LF-5 dispatches on `maxBlockSize`: cap-2 uses the unchanged
 *  {@link sampleCRPCap2Conditional} (BIT-IDENTICAL); cap>2 uses the n-ary {@link sampleCRPConditional}. */
export function apexCredDraw(red: CredReduction, alphaZ: number, maxBlockSize: number, rng: RandomNumberGenerator): { cPrime: Map<string, string>; declined: boolean } {
  const { wHashes, openHashes, survivingBlocks } = red;
  // Seed C' with the surviving blocks (re-keyed over their persisting members) — in BOTH the cap-2
  // and n-ary paths, and even when nW=0 (the reverse of a create-into-block move: cPrime must reflect
  // the SHRUNKEN sizes).
  const cPrime = new Map<string, string>();
  for (const blk of survivingBlocks) { const cid = blockClusterId(blk); for (const m of blk) cPrime.set(m, cid); }

  if (maxBlockSize === 2) {
    // cap-2 (Potts): the validated, bit-identical predictive.  All surviving blocks are size-2.
    const { partner, declined } = sampleCRPCap2Conditional(wHashes.length, openHashes.length, survivingBlocks.length, alphaZ, rng);
    if (declined) {
      if (_declineCounter) _declineCounter.n++;
      return { cPrime, declined: true };
    }
    const nW = wHashes.length;
    for (let i = 0; i < nW; i++) {
      const p = partner[i];
      if (p === -1) continue;
      if (p < nW) { if (p < i) continue; const cid = pairClusterId(wHashes[i], wHashes[p]); cPrime.set(wHashes[i], cid); cPrime.set(wHashes[p], cid); }
      else { const oh = openHashes[p - nW]; const cid = pairClusterId(wHashes[i], oh); cPrime.set(wHashes[i], cid); cPrime.set(oh, cid); }
    }
    return { cPrime, declined: false };
  }

  // n-ary (latent-field): seat the created columns onto C_red = surviving blocks + open singletons.
  const existing: string[][] = [...survivingBlocks, ...openHashes.map((h) => [h])];
  const { groups, declined } = sampleCRPConditional(wHashes.length, existing.map((b) => b.length), alphaZ, maxBlockSize, rng);
  if (declined) {
    if (_declineCounter) _declineCounter.n++;
    return { cPrime, declined: true };
  }
  // Materialise each final group's members (existing members + the created columns seated into it).
  for (const g of groups) {
    const members = [...(g.existingIdx !== null ? existing[g.existingIdx] : []), ...g.createdMembers.map((w) => wHashes[w])];
    if (members.length < 2) continue;                              // singletons stay absent (map to self)
    const cid = blockClusterId(members);
    for (const m of members) cPrime.set(m, cid);
  }
  return { cPrime, declined: false };
}

/**
 * DP-6a — the column-changing **repair** (`\secref{tkfdp-column-changing}`,
 * eq tkfdp-column-changing-accept), BORN-ONLY variant (the approved amendment,
 * `doc/archive/proposals/dp6-born-only-amendment.md`).  The term's `onHistoryProposed` for a chain whose
 * alignment/topology moves are LIVE.  In the stick-breaking key-matching view of the DP (Large &
 * Holmes, `~/tkf-dp` `appendix-infinite-phmm.tex`) a pairing is just two columns that
 * independently drew the same coevolution key, drawn i.i.d. at the column's BIRTH and persisting
 * for its lifetime.  So when a move changes the column set, the repair re-draws ONLY the keys of
 * the columns the move CREATED (present in H', not H) from the cap-2 CRP predictive conditional on
 * the PERSISTING partition `C_red`; columns that persist keep their keys; a column orphaned by a
 * destroyed partner just becomes a singleton — it is NOT re-drawn (see {@link reduceToCred}).
 *
 * The persisting partition `C_red` is the same whether read off `C` or `C'` (created/destroyed are
 * the only differences, both excluded from it), which makes the cancellation exact:
 *
 *   `logHR = [fCoupExcess(H',C') − fCoupExcess(H,C)]   (coupling-excess correction:
 *                                                        ℓ_sing ⟶ cluster-aware ℓ)
 *          + [P_CRP(C) − P_CRP(C')]                    (= the reverse/forward key-redraw
 *                                                        ratio in disguise).`
 *
 * The caller's patched-extra `priorDelta = P_CRP(C')−P_CRP(C)` cancels the second term to ZERO;
 * this is valid PRECISELY because the persisting marginal `P_CRP(C_red)` is identical forward and
 * reverse (CRP projectivity).  (DB holds for ANY re-draw set chosen symmetrically with a held-fixed
 * complement; born-only takes the complement = persisting columns and the re-draw set = created
 * forward / destroyed reverse.  The old region-based variant re-drew EVERY in-region column — DB-
 * correct but gratuitously dissolving unchanged columns' couplings, and re-drawing the whole
 * partition for a topology move; born-only re-draws only what the move actually changed.  An
 * EARLIER hash-diff attempt broke with a ~1.56× skew because it RE-SEATED orphaned partners — the
 * step born-only omits: an orphan keeps its key and becomes an open table.)
 *
 * A created column drawing a persisting column's key is a legal open pair (the keys merely
 * coincide); a draw onto a persisting size-2 table is OUTSIDE cap-2 support and DECLINES
 * (`logHR −∞`, the composite move rejects; the honest predictive carries that mass on the decline
 * outcome — `\secref{tkfdp-crp-prior}`).  The realign that fires this hook is scored DECOUPLED
 * (cluster overrides stripped → singleton Felsenstein `ℓ_sing`), and this hook supplies the
 * coupling-excess correction.  `region` is now only a REPAIR-vs-RELABEL presence gate (its node
 * contents are unused under born-only — the diff recovers the changed columns from the histories):
 * absent/empty ⇒ a key-preserving relabel only ({@link reassignBookkeeping}, `logHR 0`), the
 * path the S-1 pinned realign and reattachMTM use; present ⇒ the born-only repair.  When present
 * but the move changed no columns (created ∪ destroyed empty), the partition is preserved exactly
 * (relabel, `logHR 0`) — the born-only win the region-based variant lacked.
 *
 * Caller contract: the realign kernel is run with the cluster factor overrides removed, the hook
 * is fired on the proposed history, and `priorDelta` is taken on the PATCHED extra (so its CRP
 * part is `P_CRP(C')−P_CRP(C)`).  See `mcmc-runner.ts`.
 */
export function repairBookkeeping(
  oldState: ChainState, proposedHistory: History, rng: RandomNumberGenerator,
  opts: { base: RateMatrix; model: CovariationModel; pairCache?: PairLikelihoodCache; k: number; alphaZ: number; tCoup?: number },
  region?: Set<Node>,
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
  // No realignment region ⇒ key-preserving relabel only (drop dead, re-singleton orphans,
  // add new as singletons): logHR 0.  This is the relabel path (S-1 pinned, reattachMTM).
  if (!region || region.size === 0) return reassignBookkeeping(oldState, proposedHistory);

  const { base, model, pairCache, k, alphaZ } = opts;
  // DP-7 Amendment 3 (`\secref{tkfdp-tempering}`): the coupling-excess factor is tempered
  // result-level by 1/T_coup, exactly as the reassign sweep tempers Δ_coup.  On the cold
  // rung (T_coup=1, or no params threaded) invTc=1 and this is bit-identical to the
  // pre-tempering form.  Without this, a HOT replica rung's column-changing accept would
  // use the untempered coupling correction and over-/under-visit relative to its target.
  const invTc = opts.tCoup && opts.tCoup > 0 ? 1 / opts.tCoup : 1;

  const red = reduceToCred(oldState, proposedHistory, k);
  // Born-only: the realignment changed no columns AND the tree is unchanged ⇒ the partition is
  // preserved exactly (keys carried over), no key re-draw, logHR 0.  The tree-equality guard is
  // essential for TOPOLOGY moves: an NNI that happens to reproduce the same columns still shifts
  // every coupled pair's pPmarg (the tree changed), so the coupling correction (coupNew − coupOld
  // below, over the FULL partition incl persisting pairs) must still be applied — falling through
  // with empty W is correct (apexCredDraw(nW=0) keeps the partition, repairRatio 0, correction ≠ 0).
  if (red.wHashes.length === 0 && red.destroyedHashes.length === 0 && treesEqual(oldState.history.tree, proposedHistory.tree))
    return reassignBookkeeping(oldState, proposedHistory);
  const { cPrime, declined } = apexCredDraw(red, alphaZ, model.maxBlockSize, rng);
  // On decline the move rejects (logHR −∞); the patch is discarded by `acceptAlignProposal`,
  // so we still return a structurally-valid (outside-only) partition.
  if (declined) {
    const patch = new Map<string, StateSlot>();
    patch.set('column.partition', { kind: 'StringMap', value: cPrime });
    patch.set(REASSIGN_SLOT, setToReassign([]));
    return { extraPatch: patch, logHR: -Infinity };
  }

  const coupNew = clusterFactorDecomposition(proposedHistory, cPrime, model, base, red.potts, red.ctxNew, pairCache).fCoupExcess;
  const coupOld = clusterFactorDecomposition(oldState.history, red.rawC, model, base, red.potts, red.ctxOld, pairCache).fCoupExcess;
  const correction = invTc * (coupNew - coupOld);
  const repairRatio = crpLogDensity(blockSizesFromSlot(red.rawC, red.ctxOld), alphaZ)
                    - crpLogDensity(blockSizesFromSlot(cPrime, red.ctxNew), alphaZ);

  const extraPatch = new Map<string, StateSlot>();
  extraPatch.set('column.partition', { kind: 'StringMap', value: cPrime });
  extraPatch.set(REASSIGN_SLOT, setToReassign([]));          // repaired ⇒ nothing pending for the sweep
  return { extraPatch, logHR: correction + repairRatio };
}

/** DP-6b coupling-axis annealing ladder: `β[0]=1/T_coup` (foot, the rung's target) down to
 *  `β[n]=0` (apex, bare CRP prior), linear in β.  `n=0` ⇒ the single point `[1/T_coup]`. */
export function couplingBetaLadder(tCoup: number, n: number): number[] {
  const foot = tCoup > 0 ? 1 / tCoup : 1;
  if (n <= 0) return [foot];
  const beta: number[] = [];
  for (let i = 0; i <= n; i++) beta.push(foot * (1 - i / n));
  return beta;
}

/** Per-pass reseat scorer for the DP-6b annealed kernel: the {@link CovariationModel}'s lazy
 *  {@link BlockScorer} under a given alignment (no `swept` hint ⇒ lazy `p_pmarg`, the SAME quantities
 *  the DP-3 sweep weights with, so the annealed kernel targets the same `f_β`). */
function buildReseatContext(
  history: History, ctx: ClusterContext, model: CovariationModel, sub: RateMatrix, potts: number[][], pairCache?: PairLikelihoodCache,
): BlockScorer {
  return model.prepare(history, ctx, { sub, H: potts, pairCache });
}

/** `ΣΔ_coup` over the `\W`-pairs of `partition` (the ladder energy, \eqref{eq:tkfdp-coupling-excess}):
 *  `Σ_{pairs touching \W} [p_pmarg(i,j) − p_smarg(i) − p_smarg(j)]` = `Σ scorer.couplingExcess`, where
 *  `\W` is the changed-column set (destroyed on the up-pass, created on the down-pass).
 *  Persisting↔persisting (`C_red`) pairs are β-independent and excluded (they cancel in the
 *  telescoped logR anyway). */
function sigmaDeltaW(
  partition: Map<string, string>, wSet: Set<string>, ctx: ClusterContext, scorer: BlockScorer,
): Real {
  let s = 0;
  const seen = new Set<string>();
  for (const [h, cid] of partition) {
    if (cid === h || seen.has(cid)) continue;            // singleton, or pair already counted
    seen.add(cid);
    const partnerH = partnerOf(cid, h);
    if (!wSet.has(h) && !wSet.has(partnerH)) continue;   // C_red outside–outside pair
    const colA = ctx.hashToCol.get(h), colB = ctx.hashToCol.get(partnerH);
    if (!colA || !colB) continue;                        // defensive: a key not in this context
    s += scorer.couplingExcess([colA, colB]);            // = p_pmarg(a,b) − p_smarg(a) − p_smarg(b)
  }
  return s;
}

/**
 * DB-VALIDATED (exact-oracle 8×360k matched gate, potts-on: TV 0.012 ≈ the n=0 baseline floor
 * 0.0138, max|z| DROPPING as samples grow = convergence, not a fixed bias) after fixing two impl
 * bugs the first gate exposed: (1) a DOUBLE-COUNT — `logR` already telescopes to the WHOLE coupling
 * ratio (1/T_coup)·ΔfCoupExcess (the DP/prior base cancels within each same-state `f_β` ratio), so
 * adding the closed-form `correction` on top double-applied it (over-paired high-coupling states);
 * fix = `couplingTerm = logR` for n>0 ELSE `correction` for n=0, never both; (2) the down-pass must
 * be the Neal-exact cooling (kernel at the hotter rung first, read after — see the loop below),
 * verified DB-clean for all n incl. the dimension switch in ts/experiments/diag-tempered-
 * transition-{db,switch-db}.ts.  EXPERIMENTAL only for perf (an extra pair-Felsenstein per rung)
 * and an undemonstrated acceptance lift on non-degenerate fixtures — off by default (`nRungs=0`
 * ≡ {@link repairBookkeeping}).
 *
 * DP-6b — the **annealed** column-changing repair (`\secref{tkfdp-column-changing}`,
 * "Annealed repair", eq:tkfdp-annealed-R): a Neal tempered transition along the coupling axis
 * β.  Up-pass MELTS `rawC`'s `\W` couplings under the OLD alignment (β: 1/T_coup → 0); the apex
 * (β=0) realigns (already in `proposedHistory`) and draws fresh `\W'` couplings from the CRP
 * prior ({@link apexCredDraw}); the down-pass RE-FREEZES under the NEW alignment (β: 0 →
 * 1/T_coup) to the candidate `C'`.  Each rung is ONE self-reversible single-site {@link
 * seatColumn} (a uniform-random `\W` column), so the per-rung kernel densities cancel by
 * detailed balance and only the coupling-excess increments survive in `logR`
 * (\eqref{eq:tkfdp-annealed-R}); the fresh apex draw's proposal density is carried SEPARATELY
 * as the DP-6a `repairRatio` (it cancels the runner's CRP `priorDelta`).  `nRungs=0` ⇒ empty
 * passes ⇒ exactly {@link repairBookkeeping} (same single apex rng draw) — the
 * `n=0`-equivalence the unit test pins.  Exact for any `nRungs` (\secref{tkfdp-column-changing});
 * larger `nRungs` trades cost for acceptance, not bias.
 */
export function annealedRepairBookkeeping(
  oldState: ChainState, proposedHistory: History, rng: RandomNumberGenerator,
  opts: { base: RateMatrix; model: CovariationModel; pairCache?: PairLikelihoodCache; k: number; alphaZ: number; tCoup?: number; nRungs: number },
  region?: Set<Node>,
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
  if (!region || region.size === 0) return reassignBookkeeping(oldState, proposedHistory);
  const { base, model, pairCache, k, alphaZ, nRungs } = opts;
  // LF-5b: the DP-6b annealed up/down passes (sigmaDeltaW ladder energy + per-rung seatColumn) are
  // still cap-2 only — the n-ary tempered-transition telescoping is a follow-on.  The apex draw IS
  // n-ary (apexCredDraw dispatches on maxBlockSize), so nRungs=0 (≡ DP-6a) works for n-ary; nRungs>0
  // with n-ary blocks throws loud rather than silently dropping their Δ_coup from the ladder energy.
  if (nRungs > 0 && model.maxBlockSize > 2) {
    throw new Error(`annealedRepairBookkeeping: DP-6b annealed repair (nRungs=${nRungs}) is cap-2 only; the n-ary ladder energy is not yet implemented (use nRungs=0 / the DP-6a born-only repair with the latent-field model).`);
  }
  const tCoup = opts.tCoup && opts.tCoup > 0 ? opts.tCoup : 1;
  const invTc = 1 / tCoup;
  const logAlphaZ = Util.log(alphaZ);
  const red = reduceToCred(oldState, proposedHistory, k);
  // Born-only: nothing created or destroyed AND the tree unchanged ⇒ partition preserved (logHR 0).
  // The tree-equality guard matters for topology moves — see repairBookkeeping for the rationale.
  if (red.wHashes.length === 0 && red.destroyedHashes.length === 0 && treesEqual(oldState.history.tree, proposedHistory.tree))
    return reassignBookkeeping(oldState, proposedHistory);
  const beta = couplingBetaLadder(tCoup, nRungs);          // β[0]=1/T_coup .. β[nRungs]=0
  const wSetNew = new Set(red.wHashes);                    // CREATED columns (apex + down-pass)
  let logR = 0;

  // UP-PASS — melt the DESTROYED columns' couplings under the OLD alignment, β: foot → 0.  x_0 =
  // live partition.  The persisting (and persisting↔persisting) couplings are never touched.
  if (nRungs > 0) {
    const up = buildReseatContext(oldState.history, red.ctxOld, model, base, red.potts, pairCache);
    const wSetOld = new Set(red.destroyedHashes);          // born-only: melt set = destroyed columns
    const wColsOld = red.ctxOld.msa.filter((c) => wSetOld.has(red.ctxOld.colHash.get(c)!));
    const x = new Map(red.rawC);
    for (let kk = 1; kk <= nRungs; kk++) {
      logR += (beta[kk] - beta[kk - 1]) * sigmaDeltaW(x, wSetOld, red.ctxOld, up);
      if (wColsOld.length > 0) {
        const colI = wColsOld[Math.min(wColsOld.length - 1, Math.floor(rng() * wColsOld.length))];
        // DP-6b stays cap-2 (maxBlockSize 2) until LF-5b generalises the column-changing repair.
        seatColumn(x, colI, red.ctxOld.msa, up, red.ctxOld.colHash, red.ctxOld.hashToCol, logAlphaZ, 1, beta[kk], 2, rng);
      }
    }
  }

  // APEX — realign (in proposedHistory) + fresh CRP-prior draw of the `\W'` couplings.
  const { cPrime, declined } = apexCredDraw(red, alphaZ, model.maxBlockSize, rng);
  if (declined) {
    const patch = new Map<string, StateSlot>();
    patch.set('column.partition', { kind: 'StringMap', value: cPrime });
    patch.set(REASSIGN_SLOT, setToReassign([]));
    return { extraPatch: patch, logHR: -Infinity };
  }

  // DOWN-PASS — re-freeze under the NEW alignment, β: 0 → foot.  y_0 = C_red ⊕ apex `\W'` draw.
  const y = cPrime;
  if (nRungs > 0) {
    const down = buildReseatContext(proposedHistory, red.ctxNew, model, base, red.potts, pairCache);
    const wColsNew = red.ctxNew.msa.filter((c) => wSetNew.has(red.ctxNew.colHash.get(c)!));
    for (let kk = 1; kk <= nRungs; kk++) {
      // Neal-exact cooling step (verified DB-clean in isolation, ts/experiments/diag-tempered-
      // transition-db.ts — variant "downKR"): apply the kernel at the CURRENT (hotter)
      // rung β[nRungs-kk+1] FIRST, THEN reweight to the cooler β[nRungs-kk], reading AFTER the
      // kernel.  (A read-first / kernel-at-the-cooler-β variant is DB-BROKEN — isolated TV 0.017
      // vs this variant's 0.0004.)  Kernels run β[n]…β[1]; the final β_0/β_1 reweight bridges to
      // the foot, exactly mirroring the up-pass's read-then-kernel-at-numerator structure.
      if (wColsNew.length > 0) {
        const colI = wColsNew[Math.min(wColsNew.length - 1, Math.floor(rng() * wColsNew.length))];
        // DP-6b stays cap-2 (maxBlockSize 2) until LF-5b generalises the column-changing repair.
        seatColumn(y, colI, red.ctxNew.msa, down, red.ctxNew.colHash, red.ctxNew.hashToCol, logAlphaZ, 1, beta[nRungs - kk + 1], 2, rng);
      }
      logR += (beta[nRungs - kk] - beta[nRungs - kk + 1]) * sigmaDeltaW(y, wSetNew, red.ctxNew, down);
    }
  }

  // The coupling target ratio (1/T_coup)·ΔfCoupExcess.  For n>0 the tempered-transition logR
  // ALREADY telescopes to EXACTLY this: in the no-move limit the up/down increments sum to
  // foot·(ΣΔ(C') − ΣΔ(C)) = (1/T_coup)·ΔfCoupExcess (the DP/prior base cancels WITHIN each
  // same-state f_β ratio, so R accumulates only the coupling, and telescopes to the whole
  // ratio); the per-rung reversible kernels add the path terms that make it reversible.  So
  // logR REPLACES the closed-form correction — adding BOTH double-counts the coupling (the
  // proven n>0 over-pairing bias: exact-oracle TV 0.044, high-coupling pair states 8/0
  // over-visited).  For n=0 (no ladder, logR=0) the closed-form correction supplies it,
  // bit-identical to {@link repairBookkeeping}.  In both, the apex draw's prior density
  // (repairRatio) cancels the runner's CRP priorDelta.
  let couplingTerm: Real;
  if (nRungs > 0) {
    couplingTerm = logR;
  } else {
    const coupNew = clusterFactorDecomposition(proposedHistory, y, model, base, red.potts, red.ctxNew, pairCache).fCoupExcess;
    const coupOld = clusterFactorDecomposition(oldState.history, red.rawC, model, base, red.potts, red.ctxOld, pairCache).fCoupExcess;
    couplingTerm = invTc * (coupNew - coupOld);
  }
  const repairRatio = crpLogDensity(blockSizesFromSlot(red.rawC, red.ctxOld), alphaZ)
                    - crpLogDensity(blockSizesFromSlot(y, red.ctxNew), alphaZ);

  const extraPatch = new Map<string, StateSlot>();
  extraPatch.set('column.partition', { kind: 'StringMap', value: y });
  extraPatch.set(REASSIGN_SLOT, setToReassign([]));
  return { extraPatch, logHR: couplingTerm + repairRatio };
}
