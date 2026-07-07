/**
 * checkpointMTRNG — exact MT19937 state serialization for the ledger's seedIn/seedOut.
 *
 * The ledger block f(X,M,n,S)→(X',S') is only verifiable if S (the RNG state) is captured EXACTLY: a plain
 * seed can't resume mid-stream, and the bit-exact re-run check requires the precise stream position.  These
 * pin (a) resuming from a saved state reproduces the exact subsequent stream, (b) the hex wire codec
 * round-trips it (incl. across the mti=624 refill boundary), and (c) saveState deep-copies.
 */
import { checkpointMTRNG, mtStateToHex, mtStateFromHex } from '../rng';

describe('checkpointMTRNG — exact MT19937 resume', () => {
    it('resuming from a saved state reproduces the EXACT subsequent stream', () => {
        const a = checkpointMTRNG(12345);
        for (let i = 0; i < 500; i++) a();                       // advance to an arbitrary position
        const state = a.saveState();
        const cont = Array.from({ length: 200 }, () => a());     // the "true" continuation
        const b = checkpointMTRNG(state);                        // resume at seedOut
        for (let i = 0; i < 200; i++) expect(b()).toBe(cont[i]); // bit-exact
    });

    it('hex codec round-trips + resumes exactly (across the mti=624 refill boundary)', () => {
        const a = checkpointMTRNG(777);
        for (let i = 0; i < 630; i++) a();                       // > 624 ⇒ crosses a refill
        const state = a.saveState();
        const restored = mtStateFromHex(mtStateToHex(state));
        expect(restored.mti).toBe(state.mti);
        expect(restored.mt).toEqual(state.mt);
        const cont = Array.from({ length: 100 }, () => a());
        const b = checkpointMTRNG(mtStateFromHex(mtStateToHex(state)));
        for (let i = 0; i < 100; i++) expect(b()).toBe(cont[i]);
        expect(mtStateToHex(state).length).toBe(625 * 8);        // 624 words + index, 8 hex chars each
    });

    it('saveState deep-copies (drawing after the snapshot does not mutate it)', () => {
        const a = checkpointMTRNG(1);
        const s = a.saveState();
        const before = s.mt.slice();
        for (let i = 0; i < 50; i++) a();
        expect(s.mt).toEqual(before);
    });

    it('rejects malformed hex', () => {
        expect(() => mtStateFromHex('abc')).toThrow();
    });
});
