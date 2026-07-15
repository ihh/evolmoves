/**
 * Persistent, `paramsHash`-keyed Felsenstein caches that survive the runner's
 * fresh-per-eval `makeTKFLogLikelihood` closures (see `mcmc-runner.ts` evalLL,
 * which rebuilds the likelihood with the live `params` on every call).
 *
 * **Two-level by design.**  The OUTER key is `paramsHash(Q)` — the
 * least-mutable thing, changing only when the substitution model changes — and
 * the INNER key is the per-item descriptor (branch length here; a canonical
 * column descriptor for the column-result cache).  A caller resolves the outer
 * key ONCE per evaluation (Q is fixed for an eval), then drives its hot loop
 * (over branches / columns) against the returned inner map, so the per-item
 * path never re-hashes the params.
 *
 * **Correctness comes from the keys, not from a closure scope.**  `exp(Q·ℓ)` is
 * a pure function of `(Q, ℓ)`, and `paramsHash(Q)` folds in the rate-matrix
 * entries AND the equilibrium frequencies π (see `canonical-hash.ts`), so
 * `(paramsHash, length)` is a complete, node-id-free, root-free key.  This
 * replaces the earlier per-closure cache whose correctness leaned on the
 * implicit "one closure = one fixed Q" invariant.
 *
 * `paramsHash` is memoised per RateMatrix *object identity* (`WeakMap`), which
 * is sound under the RateMatrix immutability contract (see `submat.ts`): a
 * matrix that has been used for scoring must not be mutated, so its hash is
 * stable.  Sampled-parameter chains build a fresh RateMatrix per move
 * (`tkf92ParamsFromState`), so they simply miss the memo and recompute — still
 * correct, and the cost (O(A²)) is negligible beside the exps (O(A³·nBranches)).
 *
 * All caches are LRU-bounded (outer: distinct Q; inner: memory-budgeted by
 * alphabet size).  `resetFelsensteinCaches()` clears them — for benchmarks and
 * test hygiene; correctness never depends on cache state.
 */
import { RateMatrix } from '../submat';
import { BranchExpCache } from '../felsenstein';
import { paramsHash, losslessParamsKey } from './canonical-hash';
import { registerKernelCache } from './cache-registry';

// ---------------------------------------------------------------------------
// paramsHash memo (RateMatrix object identity → hash)
// ---------------------------------------------------------------------------

const _paramsHashMemo = new WeakMap<RateMatrix, string>();

/** Memoised `paramsHash(q)`, keyed by object identity (immutability contract).  A 64-bit FNV digest —
 *  fine for a NAME / within-eval dedup, but NOT a cache key (see `memoParamsKey`). */
export function memoParamsHash(q: RateMatrix): string {
    let h = _paramsHashMemo.get(q);
    if (h === undefined) {
        h = paramsHash(q);
        _paramsHashMemo.set(q, h);
    }
    return h;
}

const _paramsKeyMemo = new WeakMap<RateMatrix, string>();

/** Memoised LOSSLESS content key for `q` (`losslessParamsKey`), keyed by object identity.  This — not
 *  `memoParamsHash` — is the correct key for the CACHES: a 64-bit digest can false-collide (≈2⁻⁶⁴),
 *  which for a `exp(Q·ℓ)` / column-logprob cache would silently return a WRONG value for a different Q.
 *  The lossless key can never false-share.  Computed once per Q object (params change slowly ⇒ this is
 *  amortised to nothing).  ([[checkpoint-resume-safety-class]].) */
export function memoParamsKey(q: RateMatrix): string {
    let k = _paramsKeyMemo.get(q);
    if (k === undefined) {
        k = losslessParamsKey(q);
        _paramsKeyMemo.set(q, k);
    }
    return k;
}

// ---------------------------------------------------------------------------
// Persistent branch-exponential cache: paramsHash → (length → log exp(Q·ℓ))
// ---------------------------------------------------------------------------

const _expByParams = new Map<string, BranchExpCache>();
const EXP_MAX_PARAMS = 8;                       // distinct Q sub-caches retained (LRU)
const EXP_MEM_BUDGET_BYTES = 256 * 1024 * 1024; // total branch-exp budget

/**
 * Inner `length → log exp(Q·ℓ)` cache for the substitution model `phash`.
 * Resolve once per eval, then pass to `precomputeFelsensteinParams`.  LRU over
 * distinct Q so a parameter-sampling chain can't accumulate sub-caches without
 * bound.
 */
export function branchExpInner(phash: string): BranchExpCache {
    const hit = _expByParams.get(phash);
    if (hit !== undefined) {
        _expByParams.delete(phash);
        _expByParams.set(phash, hit); // LRU touch
        return hit;
    }
    const inner: BranchExpCache = new Map();
    _expByParams.set(phash, inner);
    while (_expByParams.size > EXP_MAX_PARAMS) {
        const oldest = _expByParams.keys().next().value;
        if (oldest === undefined) break;
        _expByParams.delete(oldest);
    }
    return inner;
}

/**
 * Evict oldest lengths from a branch-exp inner cache so the whole module stays
 * within `EXP_MEM_BUDGET_BYTES`.  Each entry is the PER-BLOCK exp(Q·ℓ): for a
 * single-class model one A×A f64 matrix, for a C-class mixture C blocks of
 * bs×bs (bs = A/C of the augmented alphabet) = `C·bs² = alphabetSize·bs` f64 —
 * O(C·A²), NOT the augmented (C·A)².  Estimating the entry as `alphabetSize²`
 * (as if dense-augmented) would undersize the cache C-fold for mixtures, so the
 * cap uses the true per-block element count.  Eviction is performance-only — an
 * evicted length simply recomputes on its next use.
 */
export function boundBranchExp(inner: BranchExpCache, alphabetSize: number, numBlocks = 1): void {
    const blockSize = alphabetSize / numBlocks;
    const perEntryF64 = alphabetSize * blockSize; // = numBlocks · blockSize²
    const cap = Math.max(32, Math.floor(
        EXP_MEM_BUDGET_BYTES / (EXP_MAX_PARAMS * perEntryF64 * 8)));
    if (inner.size <= cap) return;
    for (const len of inner.keys()) {
        if (inner.size <= cap) break;
        inner.delete(len);
    }
}

// ---------------------------------------------------------------------------
// Reset (benchmarks / test hygiene)
// ---------------------------------------------------------------------------

/** Clear all persistent Felsenstein caches.  Correctness-neutral.  (The
 *  paramsHash WeakMap needs no clearing — entries GC with their matrices.) */
export function resetFelsensteinCaches(): void {
    _expByParams.clear();
}

// Register with the central cache registry (flush + trace + no-hidden-global guard).
registerKernelCache({
    name: 'felsenstein.expByParams',
    reset: resetFelsensteinCaches,
    size: () => _expByParams.size,
});
