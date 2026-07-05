/**
 * Regression: the Infinity-sentinel integer caps (--band-width, --forward-memory-budget) must coerce
 * to `Infinity` IDEMPOTENTLY and through a JSON round-trip.
 *
 * The EvolBrew "frozen MSA" bug (2026-07-05): `bandWidth` defaults to `Infinity` (full envelope). A
 * built RunManifest stores the ALREADY-coerced NUMBER `Infinity`; a manifest JSON round-trip turns it
 * into `null` (`JSON.stringify(Infinity) === null`), and the runner's SECOND `parseOptions` did
 * `parseInt(Infinity | null)` → `NaN`.  A `NaN` band width silently BANDS an unbanded envelope, so the
 * SMIDE Forward returns `NaN`, every alignment move's H-R is `NaN`, and all alignment moves are
 * rejected (the MSA never moves) — while tree moves (which don't build the alignment Forward) work.
 * The whole in-browser globins run froze on exactly this.
 */
import { parseOptions } from '../options-spec';

describe('Infinity-sentinel integer caps coerce idempotently + JSON-safely', () => {
    for (const key of ['bandWidth', 'forwardMemoryBudget']) {
        it(`${key}: 'Infinity' / Infinity / null / NaN all → Infinity; a real cap stays finite`, () => {
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            const p = (v: unknown) => (parseOptions({ [key]: v } as any) as Record<string, unknown>)[key];
            expect(p('Infinity')).toBe(Infinity);   // the CLI string sentinel
            expect(p(Infinity)).toBe(Infinity);      // an already-coerced number (the double-parse path)
            expect(p(null)).toBe(Infinity);          // a manifest JSON round-trip (Infinity → null)
            expect(p(NaN)).toBe(Infinity);           // corrupted
            expect(p('7')).toBe(7);                  // a genuine finite cap is untouched
            expect(p(7)).toBe(7);
        });
    }

    it('non-Infinity-default int options still reject garbage as NaN (no accidental Infinity)', () => {
        // `thinning` (default '1') must NOT swallow a bad value into Infinity — the Infinity fallback is
        // gated on `s.default === 'Infinity'`.
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        expect((parseOptions({ thinning: null } as any) as Record<string, unknown>).thinning).toBeNaN();
    });
});
