/**
 * DP-1 — the class-marginal likelihood functions of the cap-2 TKF-DP model
 * (LaTeX `\secref{tkfdp-pair-ctmc}`, \eqref{tkfdp-psingle-marg}/\eqref{tkfdp-ppair-marg}).
 *
 * The chain marginalises out per-column site-class assignments (Rao-Blackwellised),
 * so a column scores under either:
 *   - `p_smarg(c) = Σ_n w_n · p_single(c; Q^(n))`   — a SINGLETON; and
 *   - `p_pmarg(c_i, c_j) = Σ_{n₁,n₂} w_{n₁} w_{n₂} · P_pair(c_i, c_j; Q_pair^(n₁,n₂))`
 *     — a coevolving PAIR.
 *
 * `p_smarg` is exactly the host site-class mixture's per-column Felsenstein on the
 * substitution generator: the block-diagonal pruning gives root state `(c,i)` the
 * per-class-c CLV, and the augmented equilibrium `w_c·π_c(i)` makes the root
 * `logSumExp` collapse to `logSumExp_c [log w_c + p_single(c; Q^(c))]`.  So no new
 * code is needed for `p_smarg` — it reuses `ColumnLogProb`.  Any {@link RateMatrix}
 * works: a multi-class `BlockyRateMatrix` marginalises its `C` classes; a plain
 * dense generator is the `C=1` case and `p_smarg` is just its single-class
 * Felsenstein (the coupling lives in the alphabet-dimensional Potts `H`, not in the
 * class count — so coevolution does NOT require a mixture base).
 *
 * `p_pmarg` is the new sum: K_c² pair-Felsensteins ({@link pairColumnLogProb} on
 * `Q_pair^(n₁,n₂)` = {@link buildPairRateMatrix}).  The per-class-pair values are
 * cached (key `pairHash|treeHash|n₁|n₂|H_hash`) so a cache miss is ONE
 * pair-Felsenstein, not a sum of K_c² — keeping amortisation high across sweeps
 * where tree/columns/H are unchanged.
 *
 * Factorable-null reduction (the DP-1 gate): at H ≡ 0 each `P_pair^(n₁,n₂)`
 * factorises (DP-0), so the K_c² sum factorises into two K_c sums and
 *   p_pmarg(c_i, c_j) = p_smarg(c_i) + p_smarg(c_j).
 */
import { Real, logSumExp , Util } from './../mathutil';
import { Node } from '../tree';
import { History } from '../history';
import { MSAColumn, ColumnResidues, ColumnNodes } from '../msa';
import { RateMatrix } from '../submat';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { canonicalizeTree, treeHash, columnPairDataHash, pottsHash } from '../cache/canonical-hash';
import { pairColumnLogProbPartial } from '../felsenstein-paired';

// Re-export the 64-bit `pottsHash` from the canonical-hash layer so `reassign.ts`'s existing
// `import { pottsHash } from './pair-marginal'` resolves to the WIDE hash (the old 32-bit local
// copy here was the live one in the pPmarg cache key — a real long-run collision risk).
export { pottsHash };

/** Minimal interface for the per-class-pair likelihood cache (a Map suffices). */
export interface PairLikelihoodCache {
  get(key: string): number | undefined;
  set(key: string, value: number): void;
}

/**
 * Memory-bounded {@link PairLikelihoodCache} for the pPmarg per-class-pair memo (DP-1).
 *
 * The cache memoises a DETERMINISTIC key→f64 — the value at `${uk}|${tHash}|${n1}|${n2}|${hHash}`
 * is exactly `pairColumnLogProbPartial(...)` and the key pins every input — so EVICTION IS
 * CORRECTNESS-NEUTRAL: a re-miss recomputes the identical value, leaving every accept/reject
 * decision bit-identical.  The unbounded `new Map` it replaces grows ~301 B/entry without
 * limit (reassign inserts `|candPairs|·C²` entries per sweep and `tHash`/`hHash` turn over every
 * iteration), so a long protein run OOMs.
 *
 * Eviction is GENERATIONAL, not delete-oldest.  A delete-oldest LRU over a churning `Map`
 * (e.g. `ColumnCache`, which evicts via `data.keys().next()`) degrades to O(holes) per eviction
 * once V8's tombstoned slots accumulate — measured 65–277× slower than a plain `Map` at 1e5–5e5
 * cap, i.e. tens-to-hundreds of µs PER insert, which would dominate the reassign sweep.  Instead
 * we keep two generations: a `hot` map filled to `cap`, then rotated (`cold = hot; hot = new Map`),
 * dropping the previous `cold` wholesale (one GC, no per-entry delete, no iterator scan).  A `get`
 * checks `hot` then `cold`, promoting a `cold` hit into `hot` so a still-used entry survives the
 * next rotation.  Live entries are bounded by `2·cap`; every op is O(1).
 *
 * `maxEntries` is the LIVE-entry ceiling (each generation holds `maxEntries/2`, so `hot`+`cold`
 * ≤ `maxEntries`).  `maxEntries = Infinity` ⇒ never rotates (an unbounded memo, bit-identical to
 * the old `new Map`); `maxEntries ≤ 0` ⇒ caching disabled (every `get` misses, `set` is a no-op —
 * the recompute-always path).
 */
export class BoundedPairLikelihoodCache implements PairLikelihoodCache {
  private hot = new Map<string, number>();
  private cold = new Map<string, number>();
  private readonly maxEntries: number;
  private readonly rotateAt: number;          // per-generation size = maxEntries/2
  private _hits = 0; private _misses = 0; private _evictions = 0; private _rotations = 0;
  constructor(maxEntries: number) {
    if (Number.isNaN(maxEntries)) throw new Error('BoundedPairLikelihoodCache: maxEntries must not be NaN');
    this.maxEntries = maxEntries;
    this.rotateAt = maxEntries / 2;           // Infinity/2 = Infinity (never rotates); ≤0 ⇒ disabled
  }
  get(key: string): number | undefined {
    if (this.maxEntries <= 0) { this._misses++; return undefined; }
    const h = this.hot.get(key);
    if (h !== undefined) { this._hits++; return h; }
    const c = this.cold.get(key);
    if (c !== undefined) { this._hits++; this.hot.set(key, c); this.maybeRotate(); return c; }
    this._misses++; return undefined;
  }
  set(key: string, value: number): void {
    if (this.maxEntries <= 0) return;
    this.hot.set(key, value);
    this.maybeRotate();
  }
  private maybeRotate(): void {
    if (this.hot.size >= this.rotateAt) {       // `rotateAt === Infinity` never trips
      this._evictions += this.cold.size; this._rotations++;
      this.cold = this.hot;
      this.hot = new Map<string, number>();
    }
  }
  /** Upper bound on live entries (`hot` + `cold`; a promoted key may be counted in both). */
  size(): number { return this.hot.size + this.cold.size; }
  stats(): { hits: number; misses: number; evictions: number; rotations: number; size: number; maxEntries: number } {
    return { hits: this._hits, misses: this._misses, evictions: this._evictions, rotations: this._rotations, size: this.size(), maxEntries: this.maxEntries };
  }
}

/**
 * `p_smarg(c)` — the class-marginal singleton log-likelihood (\eqref{tkfdp-psingle-marg}),
 * = the host site-class mixture's per-column Felsenstein on `blocky`.
 */
export function pSmarg(history: History, root: Node, col: MSAColumn, sub: RateMatrix): Real {
  const params = precomputeFelsensteinParams(sub, history.branchLength, history.tree, root);
  return ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, params, root);
}

/**
 * `p_pmarg(c_i, c_j)` — the class-marginal pair log-likelihood
 * (\eqref{tkfdp-ppair-marg}): `Σ_{n₁,n₂} w_{n₁} w_{n₂} P_pair(c_i,c_j; Q_pair^(n₁,n₂))`.
 * With a `cache`, each per-class-pair `P_pair` is memoised by
 * `pairHash|treeHash|n₁|n₂|H_hash` (a miss is one pair-Felsenstein).
 */
export function pPmarg(
  history: History, root: Node, colI: MSAColumn, colJ: MSAColumn,
  sub: RateMatrix, H: number[][], cache?: PairLikelihoodCache,
): Real {
  const C = sub.getNumClasses();
  const logW = Array.from({ length: C }, (_unused, c) => Util.log(sub.getClassWeight(c)));

  let pairHash = '', tHash = '', hHash = '';
  if (cache) {
    const canon = canonicalizeTree(history.tree, root, history.nodeName?.nodeToName);
    tHash = treeHash(history.tree, history.branchLength, canon);
    // The pair Felsenstein depends on each column's FULL present-node set (incl. internal
    // nodes) via the per-branch matched/inserted/deleted structure, not only its observed
    // (leaf) residues.  columnPairDataHash hashes residues only, so two pairs with identical
    // leaf residues but different internal presence would collide → a wrong cached pPmarg
    // (consistent within a process, but differing across processes → broken reversibility).
    // Append the canonical present-node signature of each column to make the key lossless.
    const presKey = (col: MSAColumn): string => [...ColumnNodes(col)].map((n) => canon.get(n) ?? -1).sort((x, y) => x - y).join(',');
    pairHash = columnPairDataHash(ColumnResidues(colI, history.seqs), ColumnResidues(colJ, history.seqs), canon)
             + '|P:' + presKey(colI) + '#' + presKey(colJ);
    hHash = pottsHash(H);
  }

  const terms: Real[] = [];
  for (let n1 = 0; n1 < C; n1++) for (let n2 = 0; n2 < C; n2++) {
    let p: number;
    if (cache) {
      const key = `${pairHash}|${tHash}|${n1}|${n2}|${hHash}`;
      const hit = cache.get(key);
      if (hit !== undefined) {
        p = hit;
      } else {
        p = pairColumnLogProbPartial(history, root, colI, colJ, sub.getClassDense(n1), sub.getClassDense(n2), H);
        cache.set(key, p);
      }
    } else {
      p = pairColumnLogProbPartial(history, root, colI, colJ, sub.getClassDense(n1), sub.getClassDense(n2), H);
    }
    terms.push(logW[n1] + logW[n2] + p);
  }
  return logSumExp(terms);
}
