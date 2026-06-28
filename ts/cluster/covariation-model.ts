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
import { Real, logSumExp } from './../mathutil';
import { History } from '../history';
import { MSAColumn, ColumnResidues } from '../msa';
import { RateMatrix } from '../submat';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { columnDataHash, treeHash } from '../cache/canonical-hash';
import { pairColumnLogProbPartial } from '../felsenstein-paired';
import { pairColumnLogProbWasm, pairWasmAvailable } from '../wasm/felsenstein-paired-wasm';
import type { ClusterContext } from './cluster-likelihood';
import { PairLikelihoodCache, pottsHash, pPmarg } from './pair-marginal';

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
      const logWc = Array.from({ length: C }, (_unused, c) => Math.log(sub.getClassWeight(c)));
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
