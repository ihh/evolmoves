/**
 * forkRng / forkRngN — deterministic child RNG streams for async-safe RNG use (the ForkedRng type-enforcement,
 * doc/plans/wasm-everywhere.md).  Forking eliminates the async-RNG-interleaving hazard: two concurrent async
 * ops that draw a SHARED stream interleave in scheduling-dependent (⇒ cross-engine-divergent) order; forking
 * one child per op makes the aggregate bit-identical regardless of which op's promise resolves first.
 */
import { forkRng, forkRngN, mersenneTwisterRNG, ForkedRng } from '../rng';
import { RandomNumberGenerator } from '../mathutil';

describe('forkRng — deterministic child streams (ForkedRng)', () => {
    it('is deterministic: same parent state → identical child stream', () => {
        const c1 = forkRng(mersenneTwisterRNG(42));
        const c2 = forkRng(mersenneTwisterRNG(42));
        for (let i = 0; i < 20; i++) expect(c1()).toBe(c2());
    });

    it('advances the parent by exactly one draw', () => {
        const p = mersenneTwisterRNG(7);
        forkRng(p);                    // consumes parent draw #1 (to seed the child)
        const next = p();              // this is parent draw #2
        const ref = mersenneTwisterRNG(7);
        ref();                         // draw #1 (what forkRng consumed)
        expect(next).toBe(ref());      // draw #2 matches ⇒ fork cost is exactly one parent draw
    });

    it('sibling forks are distinct, independent streams', () => {
        const p = mersenneTwisterRNG(99);
        const a = forkRng(p), b = forkRng(p);
        const av = Array.from({ length: 10 }, () => a());
        const bv = Array.from({ length: 10 }, () => b());
        expect(av).not.toEqual(bv);
    });

    it('forkRngN: n deterministic, mutually-distinct children (one per concurrent op)', () => {
        const kids1 = forkRngN(mersenneTwisterRNG(5), 3);
        const kids2 = forkRngN(mersenneTwisterRNG(5), 3);
        for (let k = 0; k < 3; k++) for (let i = 0; i < 5; i++) expect(kids1[k]()).toBe(kids2[k]());
        const kids3 = forkRngN(mersenneTwisterRNG(5), 3);
        expect(kids3[0]()).not.toBe(kids3[1]());
        expect(kids3[1]()).not.toBe(kids3[2]());
    });

    it('concurrency-safety: per-op forks are order-independent (the whole point)', async () => {
        // Two async ops draw their OWN forked streams; the result is identical regardless of which resolves
        // first.  (Drawing a SHARED master here would interleave by resolution order and differ between runs.)
        const run = async (delayA: number, delayB: number) => {
            const [ra, rb] = forkRngN(mersenneTwisterRNG(123), 2);
            const opA = new Promise<number[]>(res => setTimeout(() => res([ra(), ra()]), delayA));
            const opB = new Promise<number[]>(res => setTimeout(() => res([rb(), rb()]), delayB));
            return Promise.all([opA, opB]);
        };
        expect(await run(0, 4)).toEqual(await run(4, 0));   // A-first vs B-first ⇒ identical
    });

    it('type: ForkedRng ⊆ RandomNumberGenerator, but a plain RNG is NOT a ForkedRng', () => {
        const forked: ForkedRng = forkRng(mersenneTwisterRNG(1));
        const asBase: RandomNumberGenerator = forked;      // OK — a ForkedRng IS a RandomNumberGenerator
        expect(typeof asBase()).toBe('number');
        // @ts-expect-error — a plain RandomNumberGenerator is NOT assignable to ForkedRng (the enforcement)
        const bad: ForkedRng = mersenneTwisterRNG(2);
        expect(typeof bad()).toBe('number');
    });
});
