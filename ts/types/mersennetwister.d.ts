/**
 * Minimal ambient declaration for the `mersennetwister` npm package, which
 * does not ship its own .d.ts.  Surfaces only the constructor and the
 * `random()` method that we actually use.
 */
declare module 'mersennetwister' {
    class MersenneTwister {
        constructor(seed?: number);
        /** Returns a uniform double in [0, 1). */
        random(): number;
        /** Reseeds the generator. */
        seed(seed: number): void;
        /** Returns a uniform 32-bit unsigned integer. */
        int(): number;
        /** The internal MT19937 state vector (624 words).  Exposed so an exact
         *  stream position can be snapshotted + restored (ledger checkpoint/resume,
         *  `ts/rng.ts` `checkpointMTRNG`). */
        mt: number[];
        /** The internal MT19937 state index (0..624). */
        mti: number;
    }
    export default MersenneTwister;
}
