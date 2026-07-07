/**
 * F2.5b — the **CovariationModel** abstraction: the column-covariation LIKELIHOOD, separated from
 * the column-partition SAMPLER (the reassign Gibbs sweep + the born-only column-changing repair in
 * `reassign.ts`) and from the CRP partition PRIOR (`cap2-crp.ts`).
 *
 * The sampler manipulates a partition of MSA columns into coevolution blocks; it asks a
 * {@link BlockScorer} for the per-column / per-block log-likelihood and never mentions Potts, pairs,
 * or class mixtures.  A covariation variant is then exactly a {@link CovariationModel}: today the
 * cap-2 Potts model ({@link makePottsCap2Model}); in future the latent-dynamic-field variant (which
 * allows blocks of size > 2 — `doc/proposals/`).  This is the B-layer of the three-way factoring
 * (A = `PartitionPrior` in `cap2-crp.ts`, already the general Ewens; B = this; C = the generic
 * sampler) — see the design note.  B-only here: the prior + the partner/pair-id codec stay cap-2.
 *
 * The interface is deliberately BLOCK-shaped (`blockLogLik(cols[])`, `maxBlockSize`) even though the
 * only implementor today is size-2, so the latent-field model drops in without re-cutting the
 * contract.  The cap-2 Potts model asserts `cols.length ≤ 2` and routes a pair to `p_pmarg`.
 *
 * The MODEL owns its precompute + caches: `prepare` does the `(n1,n2)`-outer `Qpair` batched
 * precompute (relocated verbatim from the reassign sweep — one `Qpair` eigendecomposition reused
 * across all candidate pairs, the protein-scale-critical path) over the `swept` hint, and the
 * returned scorer falls back to the lazy per-pair `p_pmarg` for blocks outside the precomputed set
 * (the likelihood / repair path).  This keeps the cap-2 path BIT-IDENTICAL: the sweep hits the
 * batched (WASM) table exactly as before; the likelihood hits the lazy TS `p_pmarg` exactly as
 * before; the two never cross (the sweep precomputes every candidate pair it queries).
 */
import { Real, logSumExp , Util } from './../mathutil';
import { History } from '../history';
import { MSAColumn, ColumnResidues } from '../msa';
import { RateMatrix } from '../submat';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { columnDataHash, treeHash } from '../cache/canonical-hash';
import { pairColumnLogProbPartial } from '../felsenstein-paired';
import { pairColumnLogProbWasm, pairWasmAvailable } from '../wasm/felsenstein-paired-wasm';
import type { ClusterContext } from './cluster-likelihood';
import { PairLikelihoodCache, pottsHash, pPmarg } from './pair-marginal';
import { dynfieldBlockLogLikMarginalised } from './dynfield-moves';
import { RateBins, SINGLE_RATE_BIN } from './dynfield-field-rate';

/**
 * A history/params-bound scorer the partition sampler queries.  All three methods are over a block
 * of columns (a singleton is the size-1 block); `couplingExcess` is the f_coup contribution.
 */
export interface BlockScorer {
  /** `p_smarg(col)` — the class-marginal singleton log-likelihood (every column contributes one). */
  singletonLogLik(col: MSAColumn): Real;
  /** Joint log-likelihood of the block (size ≥ 1).  cap-2 Potts: size 1 → p_smarg, size 2 →
   *  p_pmarg; asserts size ≤ {@link CovariationModel.maxBlockSize}. */
  blockLogLik(cols: MSAColumn[]): Real;
  /** `blockLogLik(cols) − Σ_c singletonLogLik(c)` — the coupling excess Δ (≡ 0 for a singleton, and
   *  for any block under the factorable-null point).  Left-fold subtraction in the given column
   *  order (bit-identicality with the sampler's inline Δ_coup). */
  couplingExcess(cols: MSAColumn[]): Real;
}

/** Per-`prepare` scoring inputs.  `H` (the Potts coupling field) is the one Potts-specific input —
 *  the generalization point when a non-Potts model lands (it would instead read its own owned
 *  coupling state, e.g. from `extra`).  `swept` hints the hot candidate set so the model can batch
 *  its precompute; absent ⇒ a lazy scorer (the likelihood / repair path). */
export interface PrepareScoringOpts {
  sub: RateMatrix;
  H: number[][];
  pairCache?: PairLikelihoodCache;
  swept?: MSAColumn[];
  /** Per-column site-class assignment (coord-key → class index), for the latent-field model: the
   *  block likelihood CONDITIONS on these fixed classes rather than marginalising over `K_c^m`
   *  class tuples (a combinatorial explosion that the linear ELBO cannot collapse without losing
   *  the anti-/correlation the classes carry).  The per-column classes are themselves a SAMPLED
   *  latent (owned + resampled by a separate site-class plugin); absent ⇒ all columns class 0. */
  siteClass?: Map<string, number>;
  /** Live latent-field parameters (`rho`, `piField`, `S`, `eta`, `rhoChain`) for the latent-field
   *  model — read from the term's owned `dynfield.*` slots so the field-parameter moves (Dirichlet
   *  on π_field, TSB-Beta on ρ, MH on ρ_chain) actually move the likelihood.  Threaded the same way
   *  as {@link siteClass}.  Absent ⇒ the model falls back to its construction-time params (the
   *  pre-LF-7 behaviour, and the cap-2 Potts path, which ignores this field entirely). */
  fieldParams?: LatentFieldParams;
}

/** A covariation variant = a block likelihood + the max block size its likelihood supports. */
export interface CovariationModel {
  readonly name: string;
  /** The largest block the model's likelihood is defined for.  cap-2 Potts: 2.  A
   *  latent-dynamic-field model: Infinity.  The sampler caps at `min(prior cap, this)`. */
  readonly maxBlockSize: number;
  /** Build a {@link BlockScorer} bound to one (history, params, coupling field). */
  prepare(history: History, ctx: ClusterContext, opts: PrepareScoringOpts): BlockScorer;
}

/**
 * The cap-2 Potts covariation model (`\secref{tkfdp-pair-ctmc}`): a singleton scores under
 * `p_smarg`, a pair under `p_pmarg` (the K_c² class-marginal pair Felsenstein on `Q_pair^(n₁,n₂)`).
 * Holds the cross-`prepare` `p_smarg` memo (keyed `contentHash|treeHash`); the per-class-pair
 * `p_pmarg` memo is the caller's shared {@link PairLikelihoodCache} (passed per `prepare`).
 */
export function makePottsCap2Model(base: { sub: RateMatrix }): CovariationModel {
  const k = base.sub.getRepresentativeDense().getSize();
  const pSCache = new Map<string, Real>();   // cross-prepare p_smarg memo (contentHash|treeHash → value)

  return {
    name: 'potts-cap2',
    maxBlockSize: 2,
    prepare(history: History, ctx: ClusterContext, opts: PrepareScoringOpts): BlockScorer {
      const { sub, H, pairCache, swept } = opts;
      const C = sub.getNumClasses();
      const logWc = Array.from({ length: C }, (_unused, c) => Util.log(sub.getClassWeight(c)));
      const tHash = treeHash(history.tree, history.branchLength, ctx.canon);
      const hHash = pottsHash(H);
      const prefels = precomputeFelsensteinParams(sub, history.branchLength, history.tree, ctx.root);

      // p_smarg for every column (memoised cross-prepare).  Also the per-column content hash for the
      // pair-table key (`ukeyOf`), the SAME keying the sweep used (columnDataHash, sorted).
      const cHash = new Map<MSAColumn, string>();
      const pS = new Map<MSAColumn, Real>();
      for (const col of ctx.msa) {
        const ch = columnDataHash(ColumnResidues(col, history.seqs), ctx.canon);
        cHash.set(col, ch);
        const pk = `${ch}|${tHash}`;
        let v = pSCache.get(pk);
        if (v === undefined) { v = ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, ctx.root); pSCache.set(pk, v); }
        pS.set(col, v);
      }

      const ukeyOf = (colA: MSAColumn, colB: MSAColumn): string => {
        const a = cHash.get(colA)!, b = cHash.get(colB)!;
        return a < b ? `${a}#${b}` : `${b}#${a}`;
      };

      // Batched (n1,n2)-OUTER precompute over the swept × msa candidate pairs (the protein-scale
      // path: build each Qpair + its branch exponentials ONCE and reuse across all pairs).  Moved
      // verbatim from the reassign sweep; bit-identical values + (n1,n2)-ordered logSumExp.
      const pPmargTable = new Map<string, Real>();
      if (swept && swept.length > 0) {
        const candPairs = new Map<string, [MSAColumn, MSAColumn]>();
        for (const colI of swept) {
          for (const colJ of ctx.msa) {
            if (colJ === colI) continue;
            const uk = ukeyOf(colI, colJ);
            if (!candPairs.has(uk)) candPairs.set(uk, cHash.get(colI)! < cHash.get(colJ)! ? [colI, colJ] : [colJ, colI]);
          }
        }
        const pPmargTerms = new Map<string, Real[]>();
        for (const uk of candPairs.keys()) pPmargTerms.set(uk, []);
        const useWasm = pairWasmAvailable();
        for (let n1 = 0; n1 < C; n1++) for (let n2 = 0; n2 < C; n2++) {
          const dn1 = sub.getClassDense(n1), dn2 = sub.getClassDense(n2);
          for (const [uk, [ca, cb]] of candPairs) {
            const key = `${uk}|${tHash}|${n1}|${n2}|${hHash}`;
            let p = pairCache?.get(key);
            if (p === undefined) {
              const w = useWasm ? pairColumnLogProbWasm(history, ctx.root, ca, cb, dn1, dn2, H, k) : null;
              p = w !== null ? w : pairColumnLogProbPartial(history, ctx.root, ca, cb, dn1, dn2, H);
              pairCache?.set(key, p);
            }
            pPmargTerms.get(uk)!.push(logWc[n1] + logWc[n2] + p);
          }
        }
        for (const [uk, terms] of pPmargTerms) pPmargTable.set(uk, logSumExp(terms));
      }

      const singletonLogLik = (col: MSAColumn): Real => pS.get(col)!;
      // Pair likelihood: the batched table when precomputed (sweep), else the lazy TS p_pmarg (the
      // likelihood / repair path).  Both BIT-IDENTICAL to the pre-extraction call sites.
      const pairLogLik = (a: MSAColumn, b: MSAColumn): Real => {
        const t = pPmargTable.get(ukeyOf(a, b));
        return t !== undefined ? t : pPmarg(history, ctx.root, a, b, sub, H, pairCache);
      };
      const blockLogLik = (cols: MSAColumn[]): Real => {
        if (cols.length === 1) return singletonLogLik(cols[0]);
        if (cols.length === 2) return pairLogLik(cols[0], cols[1]);
        throw new Error(`potts-cap2 blockLogLik: block size ${cols.length} > maxBlockSize 2`);
      };
      const couplingExcess = (cols: MSAColumn[]): Real => {
        let e = blockLogLik(cols);                       // left-fold subtraction (bit-identical Δ_coup)
        for (const c of cols) e -= singletonLogLik(c);
        return e;
      };
      return { singletonLogLik, blockLogLik, couplingExcess };
    },
  };
}

/**
 * The dynamic-latent-field covariation model (`\secref{tkfdp-dynfield}`, cap>2):
 * a block of `m` coupled columns scores under the MOMENT-MATCHING variational
 * field pruning ({@link dynfieldHistoryBlockLogLikMM}, LINEAR in `m`), marginalised
 * over per-column site-class assignments `(c_1..c_m) ∈ K_c^m` with the empirical
 * class prior `piClass` — the dynfield analogue of the cap-2 Potts' `K_c²` pair
 * marginal.  Unlike the Potts model the columns couple only through the SHARED
 * latent field, not a direct residue–residue potential; so this is a genuine
 * UNCAPPED model (`maxBlockSize = Infinity`): the variational scorer is linear in
 * cluster size, so there is no cost reason to cap (the cap NEVER changes the model
 * — it would only restrict sampler visits, via rejection, never renormalisation).
 * Partial presence is the simple missing-data treatment (no Sinkhorn / conditional-
 * Boltzmann insertion — the field-marginal joint is marginal-consistent).  The
 * scorer is EXACT at cap-2 cherries (the training regime) + the ρ_chain→0/∞ limits,
 * a principled moment-matched approximation on deeper trees.
 *
 * The field parameters (`rho`, `piField`, `S`, `piClass`, `eta`, `rhoChain`) are
 * the model's OWN coupling state — it ignores `PrepareScoringOpts.H` (the Potts
 * field, satisfied as the required H-adapter), reading its own params instead.
 * (LF-7 will read these from owned `dynfield.*` slots in `history.extra`; for now
 * they are captured at construction.)
 */
export interface LatentFieldParams {
  /** (L_max,) DP stick-breaking field-selector prior ρ_θ. */
  rho: Real[];
  /** (K_c, L_max, A) per-(class, field) stationary π^{c,θ}. */
  piField: Real[][][];
  /** (A, A) symmetric exchangeabilities S (diagonal ignored). */
  S: Real[][];
  /** rate multiplier η (default 1). */
  eta?: Real;
  /** F81-on-DP field rate ρ_chain (default 1). */
  rhoChain?: Real;
  /** Increment B — per-cluster field-flip-rate Γ+I bins (OUTER log-sum marginalisation over the
   *  block scorer).  Default single `[m=1,w=1]` bin ⇒ Increment A. */
  fieldRateBins?: RateBins;
  /** Increment C — per-site substitution-rate Γ+I bins (INNER per-column branchP mixture).  Default
   *  single `[m=1,w=1]` bin ⇒ Increment A. */
  siteRateBins?: RateBins;
}

export function makeLatentFieldModel(params: LatentFieldParams): CovariationModel {
  // NB: there is no `piClass` here — the per-column site-class is a SAMPLED latent conditioned on
  // (PrepareScoringOpts.siteClass), not marginalised; its prior/sampler is a separate plugin.

  return {
    name: 'latent-field',
    // UNCAPPED: the moment-matching scorer is LINEAR in cluster size, so there is no
    // cost reason to cap.  A cap would only ever restrict which partitions the sampler
    // VISITS (via rejection) — never the model/likelihood (no cap-dependent normalisation).
    maxBlockSize: Infinity,
    prepare(history: History, ctx: ClusterContext, opts: PrepareScoringOpts): BlockScorer {
      // LF-7: read the LIVE field params (the term's owned `dynfield.*` slots, threaded via
      // `opts.fieldParams` exactly as `siteClass` is) so the field-parameter moves move the
      // likelihood; fall back to the construction-time params when the caller did not slot them
      // (the existing fixed-param tests + any non-sampling consumer).
      const { rho, piField, S, eta = 1, rhoChain = 1 } = opts.fieldParams ?? params;
      // Increment B (field-rate) + C (site-rate) mixtures.  B is the OUTER log-sum over the block
      // scorer (`dynfieldBlockLogLikMarginalised`); C is the INNER per-column branchP mixture (threaded
      // to the scorer).  Both default to the single `[m=1,w=1]` bin ⇒ Increment A.
      const fieldRate = (opts.fieldParams ?? params).fieldRateBins ?? SINGLE_RATE_BIN;
      const siteRate = (opts.fieldParams ?? params).siteRateBins ?? SINGLE_RATE_BIN;
      // Per-prepare memos (params + the sampled site-classes can change between prepares).
      const singleMemo = new Map<MSAColumn, Real>();
      // Per-column site-class: CONDITION on the sampled assignment (no K_c^m marginalisation — that
      // is a combinatorial explosion the linear ELBO cannot collapse without dropping the
      // correlations the classes carry; the classes are sampled by a separate plugin).  Absent ⇒ 0.
      const classOf = (col: MSAColumn): number => opts.siteClass?.get(ctx.colHash.get(col)!) ?? 0;

      const blockLogLikFixed = (cols: MSAColumn[]): Real =>
        dynfieldBlockLogLikMarginalised(history, ctx.root, cols, cols.map(classOf), rho, piField, S, eta, rhoChain, fieldRate, siteRate);

      const singletonLogLik = (col: MSAColumn): Real => {
        let v = singleMemo.get(col);
        if (v === undefined) { v = blockLogLikFixed([col]); singleMemo.set(col, v); }
        return v;
      };
      const blockLogLik = (cols: MSAColumn[]): Real => (cols.length === 1 ? singletonLogLik(cols[0]) : blockLogLikFixed(cols));
      const couplingExcess = (cols: MSAColumn[]): Real => {
        let e = blockLogLik(cols);
        for (const c of cols) e -= singletonLogLik(c);
        return e;
      };
      return { singletonLogLik, blockLogLik, couplingExcess };
    },
  };
}
