/**
 * F5.10 v1 — generic content-addressable cache with LRU eviction.
 * Designed for caching per-column Felsenstein log-probabilities
 * keyed by `(tree_hash, column_hash)`, but the implementation is
 * generic over the value type `V` (column log-prob, per-class
 * breakdown, full root profile, etc.) — F2.5/F2.5b cache slots
 * can share this class.
 */

/**
 * Bounded LRU cache.  Insertion order is preserved via the JS Map
 * iteration semantics; on hit we re-insert the entry to move it to
 * the tail (most-recently-used).  When the size exceeds `capacity`,
 * the head (least-recently-used) is evicted.
 *
 * Cost: lookup and store (without eviction) are `O(1)`.  EVICTION, however, picks the victim
 * via `data.keys().next()`, which must skip V8's tombstoned (deleted-but-not-yet-compacted)
 * slots from the front of the Map — so under HEAVY delete+set churn near a large steady state
 * (a high-`capacity` cache that stays full) the per-eviction cost degrades toward `O(holes)`,
 * measured 65–277× slower than a plain Map at 1e5–5e5 capacity.  This class is fine for
 * low-churn / modest-capacity caches (its intended Felsenstein-memo use); for a high-throughput
 * bounded memo that churns millions of entries, prefer a generational two-Map design that drops
 * a whole generation instead of deleting per entry (see `cluster/pair-marginal.ts`
 * `BoundedPairLikelihoodCache`).
 *
 * `capacity = 0` is a special case: the cache is permanently empty
 * (every store is immediately evicted) — useful as a no-op shim when
 * caching is disabled but the call sites still pass `cache?` through.
 */
export class ColumnCache<V> {
    private readonly capacity: number;
    private readonly data = new Map<string, V>();
    private _hits = 0;
    private _misses = 0;
    private _stores = 0;
    private _evictions = 0;

    constructor(capacity: number) {
        if (!(capacity >= 0) || !Number.isFinite(capacity)) {
            throw new Error(`ColumnCache: capacity must be ≥ 0 finite, got ${capacity}`);
        }
        this.capacity = Math.floor(capacity);
    }

    /** Look up `key`; on hit, mark as recently used (move to tail). */
    lookup(key: string): V | undefined {
        if (!this.data.has(key)) {
            this._misses += 1;
            return undefined;
        }
        const v = this.data.get(key)!;
        // Move-to-tail: re-insert.
        this.data.delete(key);
        this.data.set(key, v);
        this._hits += 1;
        return v;
    }

    /** Store `value` at `key`, evicting the LRU entry if full. */
    store(key: string, value: V): void {
        if (this.capacity === 0) return;
        if (this.data.has(key)) {
            // Existing entry: refresh (move-to-tail) without affecting size.
            this.data.delete(key);
            this.data.set(key, value);
            return;
        }
        this.data.set(key, value);
        this._stores += 1;
        while (this.data.size > this.capacity) {
            // LRU is the first inserted entry per Map iteration order.
            const firstKey = this.data.keys().next().value as string;
            this.data.delete(firstKey);
            this._evictions += 1;
        }
    }

    /** Number of cached entries currently. */
    size(): number {
        return this.data.size;
    }

    /** Telemetry: hits, misses, stores, evictions since construction. */
    stats(): { hits: number; misses: number; stores: number; evictions: number; size: number; capacity: number } {
        return {
            hits: this._hits, misses: this._misses, stores: this._stores,
            evictions: this._evictions, size: this.data.size, capacity: this.capacity,
        };
    }

    /** Clear all entries.  Stats counters preserved (for run-scoped accounting). */
    clear(): void {
        this.data.clear();
    }
}
