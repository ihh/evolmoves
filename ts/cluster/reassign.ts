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
 * `doc/plans/ais-partition-reinstantiation.md`.
 */
import { Real, RandomNumberGenerator, logSumExp } from './../mathutil';
import { History } from '../history';
import { MSAColumn, ColumnResidues, ColumnNodes } from '../msa';
import { Node } from '../tree';
import { RateMatrix } from '../submat';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ChainState, StateSlot, Operator } from '../priors';
import { TKF92Params, getTempSub, getTempCoup } from '../tkf';
import { PairLikelihoodCache, pottsHash, pSmarg, pPmarg } from './pair-marginal';
import { pairColumnLogProbPartial } from '../felsenstein-paired';
import { pairColumnLogProbWasm, pairWasmAvailable } from '../wasm/felsenstein-paired-wasm';
import { columnDataHash, treeHash } from '../cache/canonical-hash';
import { ClusterContext, buildClusterContext, pairClusterId, partnerOf, slotToPotts,
         clusterFactorDecomposition, partitionSummaryFromSlot } from './cluster-likelihood';
import { sampleCRPCap2Conditional, crpCap2LogDensity } from './cap2-crp';

/** The flagged-for-reassignment coord-hashes are stored as a `StringMap`
 *  set-as-map (each hash → itself); reuse the StringMap codec (no new codec). */
export const REASSIGN_SLOT = 'cluster.toReassign';

function readPartition(extra: Map<string, StateSlot>): Map<string, string> {
  return (extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map();
}
function readToReassign(extra: Map<string, StateSlot>): Set<string> {
  const slot = extra.get(REASSIGN_SLOT)?.value as Map<string, string> | undefined;
  return slot ? new Set(slot.keys()) : new Set();
}
function setToReassign(hashes: Iterable<string>): StateSlot {
  const m = new Map<string, string>();
  for (const h of hashes) m.set(h, h);
  return { kind: 'StringMap', value: m };
}

/** Draw an index from log-weights `logW` (unnormalised).  Subtractive cumulative. */
function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
  const Z = logSumExp(logW);
  let u = rng();
  for (let i = 0; i < logW.length; i++) { u -= Math.exp(logW[i] - Z); if (u <= 0) return i; }
  return logW.length - 1;
}

/**
 * The `f_β`-conditional seating weights for a single cap-2 column `colI` given the rest of the
 * partition (`\algoref{tkfdp-reassign}` per-column body, extracted so the DP-3 sweep and the
 * DP-6b annealed repair share ONE weight formula).  FREES `colI` first — re-singletons its
 * partner in the working `partition` (MUTATES it) — so the candidate set is `⊥ ∪ open singletons`
 * over `candidateCols`, exactly the columns `colI` may seat with.  Returns the unnormalised
 * log-weights and the parallel candidate list (`null` ⇒ ⊥/singleton); the caller draws + commits.
 * DP-7 Amendment 3 weighting: at `invTSub=invTCoup=1` the `cold` branch is the literal pre-DP-7
 * expression; otherwise the singleton Felsenstein is exponented by `invTSub` and the coupling
 * excess `Δ_coup` by `invTCoup`.  The DP-6b kernel passes `invTSub=1, invTCoup=β` (ladder β),
 * yielding the exact `f_β` conditional of `colI`.
 */
export function freeAndWeighColumn(
  partition: Map<string, string>, colI: MSAColumn, candidateCols: Iterable<MSAColumn>,
  pS: Map<MSAColumn, Real>, pPmargFast: (a: MSAColumn, b: MSAColumn) => Real,
  colHash: Map<MSAColumn, string>, logAlphaZ: number, invTSub: number, invTCoup: number,
): { logW: Real[]; cand: (MSAColumn | null)[] } {
  const hI = colHash.get(colI)!;
  const cidI = partition.get(hI) ?? hI;
  if (cidI !== hI) { partition.set(partnerOf(cidI, hI), partnerOf(cidI, hI)); partition.set(hI, hI); }
  const cold = invTSub === 1 && invTCoup === 1;
  const pSi = pS.get(colI)!;
  const logW: Real[] = [cold ? logAlphaZ + pSi : logAlphaZ + invTSub * pSi];
  const cand: (MSAColumn | null)[] = [null];
  for (const colJ of candidateCols) {
    if (colJ === colI) continue;
    const hJ = colHash.get(colJ)!;
    if ((partition.get(hJ) ?? hJ) !== hJ) continue;
    const pSj = pS.get(colJ)!;
    if (cold) logW.push(pPmargFast(colI, colJ) - pSj);
    else { const deltaCoup = pPmargFast(colI, colJ) - pSi - pSj; logW.push(invTSub * pSi + invTCoup * deltaCoup); }
    cand.push(colJ);
  }
  return { logW, cand };
}

/**
 * One single-site cap-2 reseat of `colI` from its exact `f_β`-conditional ({@link
 * freeAndWeighColumn} + draw + commit) — the shared kernel of the DP-3 sweep and the DP-6b
 * annealed repair.  A single-coordinate Gibbs update, hence reversible w.r.t. `f_β`, which is
 * what lets the annealed up/down per-rung transition densities cancel by detailed balance
 * (eq tkfdp-annealed-R; a fixed-order full sweep is invariant but NOT reversible).  MUTATES
 * `partition`; returns the seated partner column (`null` ⇒ left a singleton).
 */
export function seatColumn(
  partition: Map<string, string>, colI: MSAColumn, candidateCols: Iterable<MSAColumn>,
  pS: Map<MSAColumn, Real>, pPmargFast: (a: MSAColumn, b: MSAColumn) => Real,
  colHash: Map<MSAColumn, string>, logAlphaZ: number, invTSub: number, invTCoup: number,
  rng: RandomNumberGenerator,
): MSAColumn | null {
  const { logW, cand } = freeAndWeighColumn(partition, colI, candidateCols, pS, pPmargFast, colHash, logAlphaZ, invTSub, invTCoup);
  const colJ = cand[drawCategoricalLog(logW, rng)];
  if (colJ !== null) { const hI = colHash.get(colI)!, hJ = colHash.get(colJ)!; const cid = pairClusterId(hI, hJ); partition.set(hI, cid); partition.set(hJ, cid); }
  return colJ;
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
export function reassignColumnsOperator(base: TKF92Params, pairCache: PairLikelihoodCache, cfg: ReassignConfig = {}): Operator {
  // Any RateMatrix works: a multi-class mixture marginalises its classes; a plain dense
  // generator is the C=1 case (the coupling lives in the alphabet-dimensional Potts H, not
  // in the class count).  See the {@link RateMatrix} class-accessor contract.
  const sub = base.sub;
  const k = sub.getRepresentativeDense().getSize();
  const C = sub.getNumClasses();
  const logWc = Array.from({ length: C }, (_unused, c) => Math.log(sub.getClassWeight(c)));
  const subsampleFraction = cfg.subsampleFraction ?? 0.01;
  // Cross-sweep pSmarg memo, keyed `${columnContentHash}|${treeHash}` (so it
  // survives across calls while tree+sub are unchanged; a new tree re-keys it).
  const pSCache = new Map<string, Real>();

  return {
    name: 'cluster.reassignColumns',
    constraints: { preserves: [] },
    kind: 'gibbs',
    weight: cfg.weight ?? 1,
    propose: (state: ChainState, rng: RandomNumberGenerator, params?: TKF92Params): { proposed: ChainState; logHR: Real } => {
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
      const logAlphaZ = Math.log(alphaZ);
      const ctx: ClusterContext = buildClusterContext(state.history);
      const history = state.history;

      // Per-sweep constants: the tree + Potts hashes are computed ONCE (not per
      // pPmarg call), so pair-cache lookups are cheap string concats — what makes
      // the sweep tractable (`\secref{tkfdp}` §3.3, the F5.10 cache).
      const tHash = treeHash(history.tree, history.branchLength, ctx.canon);
      const hHash = pottsHash(H);
      const prefels = precomputeFelsensteinParams(sub, history.branchLength, history.tree, ctx.root);

      const cHash = new Map<MSAColumn, string>();   // per-column content hash
      const pS = new Map<MSAColumn, Real>();         // per-column pSmarg
      for (const col of ctx.msa) {
        const ch = columnDataHash(ColumnResidues(col, history.seqs), ctx.canon);
        cHash.set(col, ch);
        const pk = `${ch}|${tHash}`;
        let v = pSCache.get(pk);
        if (v === undefined) { v = ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, ctx.root); pSCache.set(pk, v); }
        pS.set(col, v);
      }

      const partition = new Map(readPartition(state.extra));   // working copy
      const flagged = readToReassign(state.extra);

      // Sweep set: flagged (still present) ∪ subsample of the rest.  Drawn FIRST
      // (the only rng() in this block) so the pPmarg precompute below — which
      // consumes no rng — leaves the draw sequence bit-identical to the old lazy form.
      const sweepCols: MSAColumn[] = [];
      for (const col of ctx.msa) {
        const h = ctx.colHash.get(col)!;
        if (flagged.has(h) || subsampleFraction >= 1 || rng() < subsampleFraction) sweepCols.push(col);
      }

      // pPmarg(colA,colB) is partition-INDEPENDENT, so precompute it ONCE for every
      // distinct same-presence pair the seating loop could query — {colI, colJ} with
      // colI swept (colJ any same-presence column).  Crucially, the precompute is
      // (n1,n2)-OUTER / column-pair-INNER: each class-pair's Qpair + its branch
      // exponentials (the dominant cost, a ~k²×k² eigendecomposition that depends only
      // on (n1,n2,H), NOT the columns) are built ONCE and reused across all candidate
      // pairs via a per-Qpair `branchExpCache`.  One Qpair/cache is alive at a time, so
      // memory stays O((2k)²) even at protein scale — vs the old lazy form which rebuilt
      // + re-exponentiated the same Qpair once per column pair (candPairs× redundant).
      // Values (and the (n1,n2)-ordered logSumExp) are identical ⇒ bit-identical seating.
      const ukeyOf = (colA: MSAColumn, colB: MSAColumn): string => {
        const a = cHash.get(colA)!, b = cHash.get(colB)!;
        return a < b ? `${a}#${b}` : `${b}#${a}`;
      };
      const candPairs = new Map<string, [MSAColumn, MSAColumn]>();   // ukey → canonical-ordered endpoints
      for (const colI of sweepCols) {
        for (const colJ of ctx.msa) {
          if (colJ === colI) continue;
          const uk = ukeyOf(colI, colJ);
          if (!candPairs.has(uk)) candPairs.set(uk, cHash.get(colI)! < cHash.get(colJ)! ? [colI, colJ] : [colJ, colI]);
        }
      }
      const pPmargTerms = new Map<string, Real[]>();
      for (const uk of candPairs.keys()) pPmargTerms.set(uk, []);
      // Protein-scale path: the Rust/WASM pair kernel (nalgebra reversible
      // eigendecomposition) replaces the mathjs 400×400 exp (~3.4 s each) when
      // available — validated to ~1e-9 against the TS reference
      // (felsenstein-paired-wasm-parity.test.ts).  TS stays the bit-identical
      // fallback (and the forced path under setPairWasmDisabled).
      const useWasm = pairWasmAvailable();
      for (let n1 = 0; n1 < C; n1++) for (let n2 = 0; n2 < C; n2++) {
        const dn1 = sub.getClassDense(n1), dn2 = sub.getClassDense(n2);
        for (const [uk, [ca, cb]] of candPairs) {
          const key = `${uk}|${tHash}|${n1}|${n2}|${hHash}`;
          let p = pairCache.get(key);
          if (p === undefined) {
            // WASM fast path for same-presence pairs; the TS partial-presence Felsenstein
            // (`\secref{tkfdp-pair-ctmc}`) for cross-presence pairs — where `pairColumnLogProbWasm`
            // returns null — and whenever WASM is unavailable.  The partial kernel reduces
            // exactly to the same-presence joint Felsenstein, so this is uniform.
            const w = useWasm ? pairColumnLogProbWasm(history, ctx.root, ca, cb, dn1, dn2, H, k) : null;
            p = w !== null ? w : pairColumnLogProbPartial(history, ctx.root, ca, cb, dn1, dn2, H);
            pairCache.set(key, p);
          }
          pPmargTerms.get(uk)!.push(logWc[n1] + logWc[n2] + p);
        }
      }
      const pPmargTable = new Map<string, Real>();
      for (const [uk, terms] of pPmargTerms) pPmargTable.set(uk, logSumExp(terms));
      const pPmargFast = (colA: MSAColumn, colB: MSAColumn): Real => pPmargTable.get(ukeyOf(colA, colB))!;

      // Per swept column: one single-site reseat from the exact (DP-7-tempered) f_β
      // conditional (`\algoref{tkfdp-reassign}`).  Candidates ⊥ ∪ open singletons over the
      // whole MSA (any presence — `pPmargFast` gates coupling per branch, not by presence);
      // α_z is UNTEMPERED (Amendment 3 tempers only Δ_coup).  Bit-identical to the inlined
      // body it replaced (same candidate order ⇒ same `drawCategoricalLog` draw); the kernel
      // is shared with the DP-6b annealed repair via {@link seatColumn}.
      for (const colI of sweepCols) {
        seatColumn(partition, colI, ctx.msa, pS, pPmargFast, ctx.colHash, logAlphaZ, invTSub, invTCoup, rng);
      }

      const newExtra = new Map(state.extra);
      newExtra.set('column.partition', { kind: 'StringMap', value: partition });
      if (state.extra.has(REASSIGN_SLOT)) newExtra.set(REASSIGN_SLOT, setToReassign([]));   // clear the flagged set
      return { proposed: { history, extra: newExtra }, logHR: 0 };
    },
  };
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
export function reassignBookkeeping(
  oldState: ChainState, proposedHistory: History,
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
  const ctx = buildClusterContext(proposedHistory);
  const hashesNow = new Set(ctx.hashToCol.keys());
  const partition = new Map(readPartition(oldState.extra));
  const toReassign = new Set<string>();

  // (a) drop dead columns; (b) re-singleton orphaned partners.
  for (const h of [...partition.keys()]) {
    if (!hashesNow.has(h)) { partition.delete(h); continue; }
    const cid = partition.get(h)!;
    if (cid !== h) {
      const ph = partnerOf(cid, h);
      if (!hashesNow.has(ph) || (partition.get(ph) ?? ph) !== cid) { partition.set(h, h); toReassign.add(h); }
    }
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

/** The region/C_red reduction shared by the DP-6a prior-draw repair and the DP-6b annealed
 *  repair (`\secref{tkfdp-column-changing}`, "Unpair by region").  `\W` = every H' column
 *  present at a realigned node; `C_red` = `rawC` with every both-in-`\W` edge removed (`\W`
 *  columns unseated).  The OUTSIDE is byte-identical in H and H'.  Returns the surviving
 *  outside–outside pairs, the open tables a `\W` column may join, the closed count, and both
 *  cluster contexts.  Deterministic; identical forward and reverse (region-symmetric). */
interface CredReduction {
  ctxOld: ClusterContext; ctxNew: ClusterContext;
  rawC: Map<string, string>; potts: number[][];
  wHashes: string[]; openHashes: string[]; nClosed: number;
  survivingPairs: Array<[string, string]>;
}
function reduceToCred(oldState: ChainState, proposedHistory: History, region: Set<Node>, k: number): CredReduction {
  const pottsSlot = oldState.extra.get('cluster.pottsMatrix')?.value as number[] | undefined;
  const potts = pottsSlot ? slotToPotts(pottsSlot, k) : Array.from({ length: k }, () => new Array<number>(k).fill(0));
  const ctxNew = buildClusterContext(proposedHistory);
  const ctxOld = buildClusterContext(oldState.history);
  const rawC = readPartition(oldState.extra);
  const inRegion = (col: MSAColumn): boolean => { for (const n of ColumnNodes(col)) if (region.has(n)) return true; return false; };
  const wHashes: string[] = [];
  const outsideHashes = new Set<string>();
  for (const col of ctxNew.msa) { const h = ctxNew.colHash.get(col)!; if (inRegion(col)) wHashes.push(h); else outsideHashes.add(h); }
  wHashes.sort();
  const openHashes: string[] = [];
  let nClosed = 0;
  const survivingPairs: Array<[string, string]> = [];
  const seenCid = new Set<string>();
  for (const h of outsideHashes) {
    const cid = rawC.get(h) ?? h;
    if (cid === h) { openHashes.push(h); continue; }
    const partnerH = partnerOf(cid, h);
    if (outsideHashes.has(partnerH)) { if (!seenCid.has(cid)) { seenCid.add(cid); nClosed++; survivingPairs.push([h, partnerH]); } }
    else { openHashes.push(h); }
  }
  openHashes.sort();
  return { ctxOld, ctxNew, rawC, potts, wHashes, openHashes, nClosed, survivingPairs };
}

/** The apex CRP-prior draw of the `\W` couplings (the DP-6a repair proposal, and the DP-6b
 *  apex bridge `β=0`).  Returns `C' = surviving outside pairs ⊕ the `\W` key re-draw`, with
 *  `declined` set when the draw fell outside cap-2 support (the composite move then rejects). */
function apexCredDraw(red: CredReduction, alphaZ: number, rng: RandomNumberGenerator): { cPrime: Map<string, string>; declined: boolean } {
  const { wHashes, openHashes, nClosed, survivingPairs } = red;
  const { partner, declined } = sampleCRPCap2Conditional(wHashes.length, openHashes.length, nClosed, alphaZ, rng);
  const cPrime = new Map<string, string>();
  for (const [a, b] of survivingPairs) { const cid = pairClusterId(a, b); cPrime.set(a, cid); cPrime.set(b, cid); }
  if (declined) {
    if (process.env.TKFDP_DECLINE_COUNT === '1') { (globalThis as Record<string, unknown>).__decline = (((globalThis as Record<string, unknown>).__decline as number) ?? 0) + 1; }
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

/**
 * DP-6a — the column-changing **repair** (`\secref{tkfdp-column-changing}`,
 * eq tkfdp-column-changing-accept).  The term's `onHistoryProposed` for a chain whose
 * alignment/topology moves are LIVE.  In the stick-breaking key-matching view of the DP
 * (Large & Holmes, `~/tkf-dp` `appendix-infinite-phmm.tex`) a pairing is just two columns
 * that independently drew the same coevolution key; a column's key is i.i.d. of the
 * alignment.  So when a move realigns a region `\W` (the NODE set its alignment kernel
 * resampled), the repair simply RE-DRAWS the key of EVERY column in that region — not just
 * the ones whose homology happened to change — from the cap-2 CRP predictive conditional on
 * the keys OUTSIDE `\W` (which are untouched).  `\W` is the realigned region passed by the
 * caller (`acceptAlignProposal` → `applyHistoryProposedHooks`), NOT a hash-diff: it must
 * include in-region columns the realignment left unchanged, since those still re-draw and
 * the same region is realigned in the reverse move, making the re-drawn SET symmetric.
 *
 * A column is "in `\W`" iff it has a residue at a realigned node (`{@link ColumnNodes} ∩
 * region ≠ ∅`).  Its complement — columns touching no realigned node — is byte-identical in
 * `H` and `H'` (the realignment never moves it), so the OUTSIDE partition is the same in
 * both directions.  That shared outside is exactly what makes the cancellation below exact:
 *
 *   `logHR = [fCoupExcess(H',C') − fCoupExcess(H,C)]   (coupling-excess correction:
 *                                                        ℓ_sing ⟶ cluster-aware ℓ)
 *          + [P_CRP(C) − P_CRP(C')]                    (= the reverse/forward key-redraw
 *                                                        ratio in disguise).`
 *
 * The caller's patched-extra `priorDelta = P_CRP(C')−P_CRP(C)` cancels the second term to
 * ZERO; this is valid PRECISELY because the outside marginal `P_CRP(C_{\setminus\W})` is
 * identical forward and reverse (region-symmetric `\W`).  (The earlier bug computed `\W`
 * from the changed columns ∪ an orphan-rule expansion that pulled OUTSIDE partners into
 * `\W` — making the outside differ by direction and leaking the residual: a persistent
 * cross-presence ~1.56× skew.  An outside partner of a re-drawn region column is NEVER put
 * in `\W`; it keeps its key and simply becomes an open table the region column may re-match
 * in either direction.)
 *
 * A `\W` column drawing an outside column's key is a legal W-open pair (the keys merely
 * coincide); a draw onto an outside size-2 table is OUTSIDE cap-2 support and DECLINES
 * (`logHR −∞`, the composite move rejects; the honest predictive carries that mass on the
 * decline outcome — `\secref{tkfdp-crp-prior}`).  The realign that fires this hook is scored
 * DECOUPLED (cluster overrides stripped → singleton Felsenstein `ℓ_sing`), and this hook
 * supplies the coupling-excess correction.  No realignment region (`region` absent/empty —
 * a topology-only NNI or a non-align move) ⇒ a key-preserving relabel only ({@link
 * reassignBookkeeping}, `logHR 0`).
 *
 * Caller contract: the realign kernel is run with the cluster factor overrides removed, the
 * hook is fired on the proposed history WITH the realigned node set, and `priorDelta` is
 * taken on the PATCHED extra (so its CRP part is `P_CRP(C')−P_CRP(C)`).  See `mcmc-runner.ts`.
 */
export function repairBookkeeping(
  oldState: ChainState, proposedHistory: History, rng: RandomNumberGenerator,
  opts: { base: RateMatrix; pairCache?: PairLikelihoodCache; k: number; alphaZ: number; tCoup?: number },
  region?: Set<Node>,
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
  // No realignment region ⇒ key-preserving relabel only (drop dead, re-singleton orphans,
  // add new as singletons): logHR 0.  This is the column-PRESERVING / non-align path.
  if (!region || region.size === 0) return reassignBookkeeping(oldState, proposedHistory);

  const { base, pairCache, k, alphaZ } = opts;
  // DP-7 Amendment 3 (`\secref{tkfdp-tempering}`): the coupling-excess factor is tempered
  // result-level by 1/T_coup, exactly as the reassign sweep tempers Δ_coup.  On the cold
  // rung (T_coup=1, or no params threaded) invTc=1 and this is bit-identical to the
  // pre-tempering form.  Without this, a HOT replica rung's column-changing accept would
  // use the untempered coupling correction and over-/under-visit relative to its target.
  const invTc = opts.tCoup && opts.tCoup > 0 ? 1 / opts.tCoup : 1;

  const red = reduceToCred(oldState, proposedHistory, region, k);
  const { cPrime, declined } = apexCredDraw(red, alphaZ, rng);
  // On decline the move rejects (logHR −∞); the patch is discarded by `acceptAlignProposal`,
  // so we still return a structurally-valid (outside-only) partition.
  if (declined) {
    const patch = new Map<string, StateSlot>();
    patch.set('column.partition', { kind: 'StringMap', value: cPrime });
    patch.set(REASSIGN_SLOT, setToReassign([]));
    return { extraPatch: patch, logHR: -Infinity };
  }

  const coupNew = clusterFactorDecomposition(proposedHistory, cPrime, base, red.potts, red.ctxNew, pairCache).fCoupExcess;
  const coupOld = clusterFactorDecomposition(oldState.history, red.rawC, base, red.potts, red.ctxOld, pairCache).fCoupExcess;
  const correction = invTc * (coupNew - coupOld);
  const repairRatio = crpCap2LogDensity(partitionSummaryFromSlot(red.rawC, red.ctxOld), alphaZ)
                    - crpCap2LogDensity(partitionSummaryFromSlot(cPrime, red.ctxNew), alphaZ);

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

/** Per-pass reseat context for the DP-6b annealed kernel: `p_smarg` for every column under a
 *  given alignment, and an `f_β`-consistent `p_pmarg` lookup (memoised per class-pair via the
 *  shared `pairCache`).  These are the SAME quantities the DP-3 sweep weights with, so the
 *  annealed kernel targets the same `f_β`. */
function buildReseatContext(
  history: History, ctx: ClusterContext, sub: RateMatrix, potts: number[][], pairCache?: PairLikelihoodCache,
): { pS: Map<MSAColumn, Real>; pPmargFast: (a: MSAColumn, b: MSAColumn) => Real } {
  const pS = new Map<MSAColumn, Real>();
  for (const col of ctx.msa) pS.set(col, pSmarg(history, ctx.root, col, sub));
  const pPmargFast = (a: MSAColumn, b: MSAColumn): Real => pPmarg(history, ctx.root, a, b, sub, potts, pairCache);
  return { pS, pPmargFast };
}

/** `ΣΔ_coup` over the `\W`-pairs of `partition` (the ladder energy, \eqref{eq:tkfdp-coupling-excess}):
 *  `Σ_{pairs touching \W} [p_pmarg(i,j) − p_smarg(i) − p_smarg(j)]`.  Outside–outside (`C_red`)
 *  pairs are β-independent and excluded (they cancel in the telescoped logR anyway). */
function sigmaDeltaW(
  partition: Map<string, string>, wSet: Set<string>, ctx: ClusterContext,
  pS: Map<MSAColumn, Real>, pPmargFast: (a: MSAColumn, b: MSAColumn) => Real,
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
    s += pPmargFast(colA, colB) - pS.get(colA)! - pS.get(colB)!;
  }
  return s;
}

/**
 * ⚠️ PROVEN DETAILED-BALANCE-BROKEN for `nRungs > 0` (do NOT use for inference; the CLI guards
 * it, the exact-oracle harness keeps it runnable for the fix).  The matched-protocol exact-oracle
 * gate (8 chains × 120k, potts-on, vs the n=0 baseline that gives TV 0.0138) returns TV ≈ 0.044
 * that does NOT shrink with more samples while `max|z|` grows ∝√N to 10.3 — the signature of a
 * FIXED bias, not under-convergence: high-coupling PAIR states are systematically over-visited
 * (z>0, 8/0 across chains), lower-mass states under-visited.  This is the cap-2-boundary residual
 * the derivation workflow could not certify (adversary #2 flaw-3): the single-draw truncated-apex
 * predictive ({@link apexCredDraw}, which can decline) does not compose reversibly with the cooling
 * kernels.  FIX DIRECTION (next): replace the apex with an exact `f_0`-over-cap-2 base (enumerate /
 * rejection-with-acceptance carried) — note {@link sampleCRPCap2Conditional} bans rejection-resample
 * for n=0, so n=0 and n>0 likely need different apex conventions; also re-audit the down-pass
 * β-index/sign against eq:tkfdp-annealed-R.  `nRungs=0` is unaffected (≡ {@link repairBookkeeping}).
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
  opts: { base: RateMatrix; pairCache?: PairLikelihoodCache; k: number; alphaZ: number; tCoup?: number; nRungs: number },
  region?: Set<Node>,
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
  if (!region || region.size === 0) return reassignBookkeeping(oldState, proposedHistory);
  const { base, pairCache, k, alphaZ, nRungs } = opts;
  const tCoup = opts.tCoup && opts.tCoup > 0 ? opts.tCoup : 1;
  const invTc = 1 / tCoup;
  const logAlphaZ = Math.log(alphaZ);
  const red = reduceToCred(oldState, proposedHistory, region, k);
  const beta = couplingBetaLadder(tCoup, nRungs);          // β[0]=1/T_coup .. β[nRungs]=0
  const wSetNew = new Set(red.wHashes);
  let logR = 0;

  // UP-PASS — melt rawC's `\W` couplings under the OLD alignment, β: foot → 0.  x_0 = live partition.
  if (nRungs > 0) {
    const up = buildReseatContext(oldState.history, red.ctxOld, base, red.potts, pairCache);
    const wColsOld = red.ctxOld.msa.filter((c) => { for (const n of ColumnNodes(c)) if (region.has(n)) return true; return false; });
    const wSetOld = new Set(wColsOld.map((c) => red.ctxOld.colHash.get(c)!));
    const x = new Map(red.rawC);
    for (let kk = 1; kk <= nRungs; kk++) {
      logR += (beta[kk] - beta[kk - 1]) * sigmaDeltaW(x, wSetOld, red.ctxOld, up.pS, up.pPmargFast);
      if (wColsOld.length > 0) {
        const colI = wColsOld[Math.min(wColsOld.length - 1, Math.floor(rng() * wColsOld.length))];
        seatColumn(x, colI, red.ctxOld.msa, up.pS, up.pPmargFast, red.ctxOld.colHash, logAlphaZ, 1, beta[kk], rng);
      }
    }
  }

  // APEX — realign (in proposedHistory) + fresh CRP-prior draw of the `\W'` couplings.
  const { cPrime, declined } = apexCredDraw(red, alphaZ, rng);
  if (declined) {
    const patch = new Map<string, StateSlot>();
    patch.set('column.partition', { kind: 'StringMap', value: cPrime });
    patch.set(REASSIGN_SLOT, setToReassign([]));
    return { extraPatch: patch, logHR: -Infinity };
  }

  // DOWN-PASS — re-freeze under the NEW alignment, β: 0 → foot.  y_0 = C_red ⊕ apex `\W'` draw.
  const y = cPrime;
  if (nRungs > 0) {
    const down = buildReseatContext(proposedHistory, red.ctxNew, base, red.potts, pairCache);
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
        seatColumn(y, colI, red.ctxNew.msa, down.pS, down.pPmargFast, red.ctxNew.colHash, logAlphaZ, 1, beta[nRungs - kk + 1], rng);
      }
      logR += (beta[nRungs - kk] - beta[nRungs - kk + 1]) * sigmaDeltaW(y, wSetNew, red.ctxNew, down.pS, down.pPmargFast);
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
    const coupNew = clusterFactorDecomposition(proposedHistory, y, base, red.potts, red.ctxNew, pairCache).fCoupExcess;
    const coupOld = clusterFactorDecomposition(oldState.history, red.rawC, base, red.potts, red.ctxOld, pairCache).fCoupExcess;
    couplingTerm = invTc * (coupNew - coupOld);
  }
  const repairRatio = crpCap2LogDensity(partitionSummaryFromSlot(red.rawC, red.ctxOld), alphaZ)
                    - crpCap2LogDensity(partitionSummaryFromSlot(y, red.ctxNew), alphaZ);

  const extraPatch = new Map<string, StateSlot>();
  extraPatch.set('column.partition', { kind: 'StringMap', value: y });
  extraPatch.set(REASSIGN_SLOT, setToReassign([]));
  return { extraPatch, logHR: couplingTerm + repairRatio };
}
