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
 * ## Identical-presence scope (DP-0/DP-1)
 *
 * `pPmarg` (→ `pairColumnLogProb`) only scores pairs sharing a present-node set;
 * marginalising an absent partner is a later refinement.  So a column may pair
 * only with an open singleton of the SAME presence; cross-presence pairs are
 * outside the model's current support (weight 0).  Gap-free MSAs (the gate) are a
 * single presence class, so every cap-2 partition is reachable there.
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
import { MSAColumn, ColumnNodes, ColumnResidues } from '../msa';
import { BlockyRateMatrix } from '../submat';
import { precomputeFelsensteinParams, ColumnLogProb, BranchExpCache } from '../felsenstein';
import { ChainState, StateSlot, Operator } from '../priors';
import { TKF92Params, getTempSub, getTempCoup } from '../tkf';
import { PairLikelihoodCache, pottsHash } from './pair-marginal';
import { buildPairRateMatrix, pairColumnLogProb } from '../felsenstein-paired';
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

/** Present-node-set signature of a column (the identical-presence pairing class). */
function presenceKey(col: MSAColumn): string {
  return Array.from(ColumnNodes(col)).sort((a, b) => a - b).join(',');
}

/** Draw an index from log-weights `logW` (unnormalised).  Subtractive cumulative. */
function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
  const Z = logSumExp(logW);
  let u = rng();
  for (let i = 0; i < logW.length; i++) { u -= Math.exp(logW[i] - Z); if (u <= 0) return i; }
  return logW.length - 1;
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
  if (!(base.sub instanceof BlockyRateMatrix)) {
    throw new Error('reassignColumnsOperator requires a BlockyRateMatrix substitution base');
  }
  const blocky = base.sub;
  const k = blocky.getRepresentativeDense().getSize();
  const C = blocky.getNumClasses();
  const logWc = Array.from({ length: C }, (_unused, c) => Math.log(blocky.getClassWeight(c)));
  const subsampleFraction = cfg.subsampleFraction ?? 0.01;
  // Cross-sweep pSmarg memo, keyed `${columnContentHash}|${treeHash}` (so it
  // survives across calls while tree+blocky are unchanged; a new tree re-keys it).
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
      const prefels = precomputeFelsensteinParams(blocky, history.branchLength, history.tree, ctx.root);

      const cHash = new Map<MSAColumn, string>();   // per-column content hash
      const pS = new Map<MSAColumn, Real>();         // per-column pSmarg
      const pres = new Map<MSAColumn, string>();     // per-column presence class
      for (const col of ctx.msa) {
        const ch = columnDataHash(ColumnResidues(col, history.seqs), ctx.canon);
        cHash.set(col, ch);
        pres.set(col, presenceKey(col));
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
          if (colJ === colI || pres.get(colJ) !== pres.get(colI)) continue;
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
        const dn1 = blocky.getClassDense(n1), dn2 = blocky.getClassDense(n2);
        let Qpair: ReturnType<typeof buildPairRateMatrix> | undefined;   // TS fallback: built lazily on the first cache miss
        let bec: BranchExpCache | undefined;                            // this Qpair's length-keyed exp cache
        for (const [uk, [ca, cb]] of candPairs) {
          const key = `${uk}|${tHash}|${n1}|${n2}|${hHash}`;
          let p = pairCache.get(key);
          if (p === undefined) {
            const w = useWasm ? pairColumnLogProbWasm(history, ctx.root, ca, cb, dn1, dn2, H, k) : null;
            if (w !== null) {
              p = w;
            } else {
              if (Qpair === undefined) { Qpair = buildPairRateMatrix(dn1, dn2, H); bec = new Map(); }
              p = pairColumnLogProb(history, ctx.root, ca, cb, Qpair, bec);
            }
            pairCache.set(key, p);
          }
          pPmargTerms.get(uk)!.push(logWc[n1] + logWc[n2] + p);
        }
      }
      const pPmargTable = new Map<string, Real>();
      for (const [uk, terms] of pPmargTerms) pPmargTable.set(uk, logSumExp(terms));
      const pPmargFast = (colA: MSAColumn, colB: MSAColumn): Real => pPmargTable.get(ukeyOf(colA, colB))!;

      for (const colI of sweepCols) {
        const hI = ctx.colHash.get(colI)!;
        // Free i: re-singleton its partner (build P^{-i}).
        const cidI = partition.get(hI) ?? hI;
        if (cidI !== hI) { partition.set(partnerOf(cidI, hI), partnerOf(cidI, hI)); partition.set(hI, hI); }

        // Candidates: ⊥ (singleton) and each open singleton j of the same presence.
        // DP-7 tempering (`\secref{tkfdp-tempering}`, Amendment 3): when
        // T_sub = T_coup = 1 the arithmetic below is BIT-IDENTICAL to the
        // untempered form (the `cold` branch is the literal pre-DP-7 expression);
        // the `else` branch exponents the singleton-Felsenstein by 1/T_sub and the
        // coupling excess Δ_coup by 1/T_coup.  α_z belongs to the CRP partition
        // prior, which Amendment 3 leaves UNTEMPERED (only Δ_coup carries T_coup),
        // so logAlphaZ is unscaled; both branches coincide at T=1.
        const cold = invTSub === 1 && invTCoup === 1;
        const pSi = pS.get(colI)!;
        const logW: Real[] = [cold ? logAlphaZ + pSi : logAlphaZ + invTSub * pSi];
        const cand: (MSAColumn | null)[] = [null];
        for (const colJ of ctx.msa) {
          if (colJ === colI) continue;
          const hJ = ctx.colHash.get(colJ)!;
          if ((partition.get(hJ) ?? hJ) !== hJ) continue;          // j not an open singleton
          if (pres.get(colJ) !== pres.get(colI)) continue;          // identical-presence scope
          const pSj = pS.get(colJ)!;
          if (cold) {
            logW.push(pPmargFast(colI, colJ) - pSj);
          } else {
            const deltaCoup = pPmargFast(colI, colJ) - pSi - pSj;   // Δ_coup(i,j)
            logW.push(invTSub * pSi + invTCoup * deltaCoup);
          }
          cand.push(colJ);
        }

        const pick = drawCategoricalLog(logW, rng);
        const colJ = cand[pick];
        if (colJ !== null) {
          const hJ = ctx.colHash.get(colJ)!;
          const cid = pairClusterId(hI, hJ);
          partition.set(hI, cid); partition.set(hJ, cid);
        }   // else i stays a singleton (already set above)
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

/**
 * DP-6a — the column-changing **repair** (`\secref{tkfdp-column-changing}`,
 * eq tkfdp-column-changing-accept).  The term's `onHistoryProposed` for a chain whose
 * alignment/topology moves are LIVE: after the deterministic relabel
 * ({@link reassignBookkeeping}: drop dead, re-singleton orphans, flag W = new∪orphaned)
 * it RE-SEATS the W region's couplings from the EXACT cap-2 CRP conditional `q`
 * ({@link sampleCRPCap2Conditional}) and returns the move's repair Hastings term.
 *
 * The realign that fires this hook is scored DECOUPLED (its kernel runs with the
 * cluster overrides stripped, so it sees ordinary singleton Felsenstein `ℓ_sing` and
 * never touches a coupled — possibly orphaned — partition, which would otherwise throw
 * in {@link clusterFactorDecomposition}).  This hook then supplies the two terms that
 * turn `ℓ_sing` + the (raw-`C`) prior delta into the exact joint acceptance:
 *
 *   `logHR = [fCoupExcess(H',C') − fCoupExcess(H,C)]   (coupling-excess correction:
 *                                                        ℓ_sing ⟶ cluster-aware ℓ)
 *          + [P_CRP(C) − P_CRP(C')]                    (repair proposal ratio = q(rev)/q(fwd),
 *                                                        which cancels the patched CRP prior delta).`
 *
 * Because the repair proposal IS `q` and `P_CRP(C')/P_CRP(C'_{\W}) = q(C'_W|C_{\W})`
 * by the CRP chain rule (with `C_{\W}` untouched, so it cancels fwd/rev), the caller's
 * patched-extra `priorDelta = P_CRP(C')−P_CRP(C)` is exactly cancelled by the repair
 * ratio, leaving `logHR_AS(decoupled) + correction = Q_align + ΔL_TKF92 + ℓ(H',C') −
 * ℓ(H,C)` — eq tkfdp-column-changing-accept.  `C` (= raw partition on `H`) and `C'`
 * (the repaired partition on `H'`) are both VALID (no orphans), so neither
 * `fCoupExcess` evaluation throws.  For a column-PRESERVING move (W empty) this is the
 * deterministic relabel with `logHR 0` — bit-identical to {@link reassignBookkeeping}.
 *
 * Caller contract: the realign kernel is run with the cluster factor overrides removed,
 * the hook is fired on the proposed history, and `priorDelta` is taken on the PATCHED
 * extra (so its CRP part is `P_CRP(C')−P_CRP(C)`).  See `mcmc-runner.ts`.
 */
export function repairBookkeeping(
  oldState: ChainState, proposedHistory: History, rng: RandomNumberGenerator,
  opts: { base: BlockyRateMatrix; pairCache?: PairLikelihoodCache; k: number; alphaZ: number },
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
  const relabel = reassignBookkeeping(oldState, proposedHistory);
  const cRed = relabel.extraPatch.get('column.partition')!.value as Map<string, string>;
  const wSet = relabel.extraPatch.get(REASSIGN_SLOT)!.value as Map<string, string>;
  if (wSet.size === 0) return relabel;                       // column-preserving ⇒ relabel only, logHR 0.

  const { base, pairCache, k, alphaZ } = opts;
  const pottsSlot = oldState.extra.get('cluster.pottsMatrix')?.value as number[] | undefined;
  const potts = pottsSlot ? slotToPotts(pottsSlot, k)
    : Array.from({ length: k }, () => new Array<number>(k).fill(0));

  const ctxNew = buildClusterContext(proposedHistory);
  const ctxOld = buildClusterContext(oldState.history);

  // Cap-2 pairs must be SAME-PRESENCE (DP-1 identical-presence scope); the CRP
  // conditional q ∝ α_z^K factorises across presence classes (K = Σ_class K_class), so
  // we seat each presence class independently.  Group the W columns and the outside
  // (open singletons a W column may pair with; closed-pair block count per class, which
  // only changes the sampler's rejection rate, not q) by present-node signature.
  const presOf = (h: string): string => presenceKey(ctxNew.hashToCol.get(h)!);
  const wByPres = new Map<string, string[]>();
  for (const h of wSet.keys()) { const p = presOf(h); (wByPres.get(p) ?? wByPres.set(p, []).get(p)!).push(h); }
  const openByPres = new Map<string, string[]>();
  const closedByPres = new Map<string, number>();
  const seenPairCid = new Set<string>();
  for (const h of ctxNew.hashToCol.keys()) {
    if (wSet.has(h)) continue;
    const cid = cRed.get(h) ?? h;
    const p = presOf(h);
    if (cid === h) (openByPres.get(p) ?? openByPres.set(p, []).get(p)!).push(h);
    else if (!seenPairCid.has(cid)) { seenPairCid.add(cid); closedByPres.set(p, (closedByPres.get(p) ?? 0) + 1); }
  }

  // Draw each class's W couplings from q and apply to C_red → C'.  Combined ids per
  // class: 0..nW-1 = that class's W cols, nW..nW+nOpen-1 = that class's outside opens.
  const cPrime = new Map(cRed);
  for (const [pkey, wHashes] of wByPres) {
    const wSorted = [...wHashes].sort();
    const opens = (openByPres.get(pkey) ?? []).slice().sort();
    const nW = wSorted.length;
    const { partner } = sampleCRPCap2Conditional(nW, opens.length, closedByPres.get(pkey) ?? 0, alphaZ, rng);
    for (let i = 0; i < nW; i++) {
      const p = partner[i];
      if (p === -1) continue;                                // singleton — already in C_red
      if (p < nW && p < i) continue;                         // W–W pair already set at the lower index
      const hi = wSorted[i];
      const hj = p < nW ? wSorted[p] : opens[p - nW];
      const cid = pairClusterId(hi, hj);
      cPrime.set(hi, cid); cPrime.set(hj, cid);
    }
  }

  const rawC = readPartition(oldState.extra);
  const coupNew = clusterFactorDecomposition(proposedHistory, cPrime, base, potts, ctxNew, pairCache).fCoupExcess;
  const coupOld = clusterFactorDecomposition(oldState.history, rawC, base, potts, ctxOld, pairCache).fCoupExcess;
  const correction = coupNew - coupOld;
  const repairRatio = crpCap2LogDensity(partitionSummaryFromSlot(rawC, ctxOld), alphaZ)
                    - crpCap2LogDensity(partitionSummaryFromSlot(cPrime, ctxNew), alphaZ);

  const extraPatch = new Map<string, StateSlot>();
  extraPatch.set('column.partition', { kind: 'StringMap', value: cPrime });
  extraPatch.set(REASSIGN_SLOT, setToReassign([]));          // repaired ⇒ nothing pending for the sweep
  return { extraPatch, logHR: correction + repairRatio };
}
