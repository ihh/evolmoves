/**
 * DP-6c — {@link BoundedPairLikelihoodCache}, the memory-bounded pPmarg per-class-pair memo
 * (ts/cluster/pair-marginal.ts).  Container semantics + the decisive correctness property: as a
 * memo of a DETERMINISTIC key→value, it returns the same value whether an entry is present,
 * absent, or evicted-then-recomputed — so eviction can never change a result.  (The integration
 * proof that this leaves a whole reassign chain bit-identical lives in column-crp-reassign.test.ts.)
 */
import { BoundedPairLikelihoodCache } from '../cluster/pair-marginal';

describe('BoundedPairLikelihoodCache', () => {
  test('bounds live entries to maxEntries under heavy churn (no unbounded growth)', () => {
    const c = new BoundedPairLikelihoodCache(1000);
    for (let i = 0; i < 100_000; i++) c.set('k' + i, i);
    // Two generations of ≤ maxEntries/2 each ⇒ live ≤ maxEntries.
    expect(c.size()).toBeLessThanOrEqual(1000);
    expect(c.size()).toBeGreaterThan(0);
    const st = c.stats();
    expect(st.evictions).toBeGreaterThan(90_000);   // most of the 100k were evicted
    expect(st.rotations).toBeGreaterThan(100);
  });

  test('recent keys hit, far-older keys are evicted (and would recompute)', () => {
    const c = new BoundedPairLikelihoodCache(1000);
    for (let i = 0; i < 100_000; i++) c.set('k' + i, i * 10);
    expect(c.get('k99999')).toBe(999990);           // most-recent survives
    expect(c.get('k0')).toBeUndefined();            // long-evicted ⇒ miss ⇒ caller recomputes
  });

  test('maxEntries = Infinity ⇒ unbounded (never evicts), bit-identical to a plain Map', () => {
    const c = new BoundedPairLikelihoodCache(Infinity);
    for (let i = 0; i < 20_000; i++) c.set('k' + i, i + 0.5);
    for (let i = 0; i < 20_000; i++) expect(c.get('k' + i)).toBe(i + 0.5);  // ALL retained
    expect(c.stats().evictions).toBe(0);
  });

  test('maxEntries = 0 ⇒ caching disabled (every get misses; set is a no-op)', () => {
    const c = new BoundedPairLikelihoodCache(0);
    c.set('k', 1.23);
    expect(c.get('k')).toBeUndefined();
    expect(c.size()).toBe(0);
  });

  test('NaN maxEntries throws (loud, not silent)', () => {
    expect(() => new BoundedPairLikelihoodCache(NaN)).toThrow(/NaN/);
  });

  test('a promoted cold-generation hit survives the next rotation', () => {
    // maxEntries 4 ⇒ rotateAt 2.  Seed a key, push it into cold, keep touching it: it must persist.
    const c = new BoundedPairLikelihoodCache(4);
    c.set('keep', 7);                 // hot={keep}
    c.set('a', 1);                    // hot={keep,a} → size 2 ⇒ rotate: cold={keep,a}, hot={}
    expect(c.get('keep')).toBe(7);    // found in cold → promoted into hot
    c.set('b', 2); c.set('cc', 3);    // churn forces another rotation; 'keep' was promoted so it rides along
    expect(c.get('keep')).toBe(7);    // still present (promotion saved it from the dropped generation)
  });

  test('memo-equivalence: a tiny cache returns the SAME values as no cache for a deterministic f', () => {
    // The cache memoises f(key); with forced eviction the get-or-compute wrapper must still return
    // f(key) for every key — i.e. eviction only ever costs a recompute, never a wrong value.
    const f = (k: string): number => {
      let h = 0; for (let i = 0; i < k.length; i++) h = (h * 31 + k.charCodeAt(i)) % 1e9;
      return Math.sin(h) * 100;
    };
    const cache = new BoundedPairLikelihoodCache(8);   // far smaller than the key set
    const getOrCompute = (k: string): number => {
      const hit = cache.get(k);
      if (hit !== undefined) return hit;
      const v = f(k); cache.set(k, v); return v;
    };
    // Interleave revisits (some hit, some evicted-then-recomputed) over a key set ≫ cache size.
    for (let round = 0; round < 5; round++) {
      for (let i = 0; i < 200; i++) {
        const k = 'col' + (i % 137);
        expect(getOrCompute(k)).toBe(f(k));            // ALWAYS the true value
      }
    }
  });
});
