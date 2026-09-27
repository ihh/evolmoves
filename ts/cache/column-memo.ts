/**
 * #35 — cross-evaluation per-column substitution-likelihood memo.
 *
 * Extends the within-eval column dedup (which collapses identical columns
 * inside ONE likelihood evaluation, see `ts/wasm/felsenstein-wasm.ts`) to a
 * CROSS-eval memo: a column's untempered `ColumnLogProb` is reused across
 * evaluations whenever `(substitution params, tree, branch lengths)` are
 * unchanged.  For an ALIGNMENT move (tree + branch lengths fixed), the proposed
 * history's evaluation reuses every column whose residue pattern already
 * appeared with the same representative node presence; other columns reach the
 * kernel.
 *
 * **Two-level, same shape as the branch-exp cache** (`felsenstein-cache.ts`):
 *   OUTER key = `contextHash = (memoParamsKey(params.sub), losslessRawTreeKey(tree,
 *               branchLengths), ordered edges, root)` — the substitution model + topology + ALL
 *               branch-length bits (bit-exact) + traversal order and root.  Resolved ONCE per eval.
 *               These are LOSSLESS content keys, NOT 64-bit digests: a digest could false-collide and
 *               make a proposed history reuse a WRONG column value.  ([[checkpoint-resume-safety-class]].)
 *   INNER key = length-prefixed `columnLeafKeyPacked` + representative node presence (lossless).
 *   VALUE     = UNTEMPERED `ColumnLogProb` (== the WASM kernel's per-rep `out`).
 *
 * **Why the value is temperature-free** (so the memo is replica-safe): the
 * `invT_sub` temperature factor is applied OUTSIDE the per-column loop (see
 * `ts/mcmc.ts`), so a cold rung and a hot rung at the same `(sub, tree)` share
 * entries — a free win, never a hazard.  The context key deliberately omits
 * temperature.
 *
 * Within-eval dedup scores the first representative of each leaf-pattern group.
 * Across evaluations that representative can have different ancestral node
 * presence, changing the pruning path and floating-point rounding even when
 * the mathematical leaf likelihood is equal. The inner key includes that
 * presence so memo hits preserve the exact value the current kernel would use.
 *
 * All bounded by an outer context LRU + a per-context entry cap; correctness
 * never depends on cache state.  `resetColumnMemo()` clears it.
 */
import { Tree, BranchLengthMap, Node } from '../tree';
import { RateMatrix } from '../submat';
import { memoParamsKey } from './felsenstein-cache';
import { losslessRawTreeKey } from './canonical-hash';
import { registerKernelCache } from './cache-registry';

/** representative column key → untempered ColumnLogProb, for one `(params.sub, tree)` context. */
export type ColumnValueMemo = Map<string, number>;

const _memoByCtx = new Map<string, ColumnValueMemo>();

// Distinct (sub, tree) contexts retained (outer LRU).  ≥ 2 so a REJECTED
// branch-length/topology/param proposal (which creates a transient second
// context) can't evict the current alignment context; 4 gives slack for
// interleaved move types.
const COL_MEMO_MAX_CTX = 4;

// Per-context entry cap.  The natural working set is one entry per distinct
// column pattern the chain visits at a fixed tree (≈ the alignment's unique
// column count, growing slowly as alignment moves explore patterns).  The cap
// is a generous backstop against unbounded accumulation over a very long run;
// eviction is performance-only (an evicted pattern simply recomputes).
const COL_MEMO_MAX_ENTRIES_PER_CTX = 200_000;

let _hits = 0;
let _misses = 0;
let _ctxMisses = 0;

/** Compose the outer context key from its lossless component keys + the traversal root. */
export function columnMemoContextHash(subHash: string, treeHash: string, root: Node): string {
    return subHash + '|' + treeHash + '|r' + root;
}

/**
 * Convenience: derive the context key from the live `(params.sub, tree,
 * branches, root)`.
 *
 * `root` is included deliberately.  The per-column value is read at
 * `SubtreeRoot(col, root, tree)` and the kernel's post-order is root-ORIENTED,
 * so a value computed under one root must not be reused under another.  The
 * chain's nominal root (`nodes[last]`) is not a stable function of the
 * topology alone (it depends on node-set iteration order — the same instability
 * that bit the prefels cache), so it is keyed explicitly rather than assumed
 * implied by `rawTreeHash`.
 */
export function columnMemoContextHashFor(
    rateMatrix: RateMatrix, tree: Tree, branchLengths: BranchLengthMap, root: Node,
): string {
    // LOSSLESS component keys — a 64-bit digest here could false-collide and make a proposed history
    // reuse a WRONG column ColumnLogProb.  ([[checkpoint-resume-safety-class]].)
    // Child traversal follows Tree insertion order. A degree-3 root sums three
    // child terms, so changing that order can change the final f64 bit. Keep
    // the ordered edge sequence as well as the lossless topology/length key.
    const orderedTreeKey = losslessRawTreeKey(tree, branchLengths) + '|order' + JSON.stringify([...tree]);
    return columnMemoContextHash(memoParamsKey(rateMatrix), orderedTreeKey, root);
}

/**
 * Inner `representative column key → value` memo for one context.  Resolve ONCE per eval, then
 * drive the per-column loop against it.  Outer LRU over distinct contexts so a
 * parameter-sampling / structural-move chain can't accumulate contexts without
 * bound.
 */
export function columnMemoInner(ctxHash: string): ColumnValueMemo {
    const hit = _memoByCtx.get(ctxHash);
    if (hit !== undefined) {
        _memoByCtx.delete(ctxHash);
        _memoByCtx.set(ctxHash, hit); // LRU touch
        return hit;
    }
    _ctxMisses += 1;
    const inner: ColumnValueMemo = new Map();
    _memoByCtx.set(ctxHash, inner);
    while (_memoByCtx.size > COL_MEMO_MAX_CTX) {
        const oldest = _memoByCtx.keys().next().value;
        if (oldest === undefined) break;
        _memoByCtx.delete(oldest);
    }
    return inner;
}

/** Evict oldest entries from a context's inner memo to keep it within cap. */
export function boundColumnMemo(inner: ColumnValueMemo): void {
    if (inner.size <= COL_MEMO_MAX_ENTRIES_PER_CTX) return;
    for (const k of inner.keys()) {
        if (inner.size <= COL_MEMO_MAX_ENTRIES_PER_CTX) break;
        inner.delete(k);
    }
}

/** Telemetry hooks (called by the consumer; used by tests/benchmarks). */
export function recordColumnMemoHit(n = 1): void { _hits += n; }
export function recordColumnMemoMiss(n = 1): void { _misses += n; }

/** Hit/miss/context counters since the last reset. */
export function columnMemoStats(): {
    hits: number; misses: number; ctxMisses: number; contexts: number;
} {
    return { hits: _hits, misses: _misses, ctxMisses: _ctxMisses, contexts: _memoByCtx.size };
}

/** Clear the memo + counters.  Correctness-neutral (benchmarks / test hygiene). */
export function resetColumnMemo(): void {
    _memoByCtx.clear();
    _hits = 0;
    _misses = 0;
    _ctxMisses = 0;
}

// Register with the central cache registry (flush + trace + no-hidden-global guard).
registerKernelCache({
    name: 'columnMemo.byCtx',
    reset: resetColumnMemo,
    size: () => _memoByCtx.size,
    stats: () => columnMemoStats(),
});
