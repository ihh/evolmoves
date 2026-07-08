/**
 * ANTI-DRIFT GUARD: every OPTION_SPEC must carry an EXPLICIT boolean `ledgerSafe` classification.
 *
 * This is the whole point of `ledgerSafe` living on the spec (not in a hand-maintained side list):
 * adding a new CLI option forces the author to classify it as reproducible (part of the sampled
 * trajectory) or not (debug / diagnostic / verbosity / output-formatting / ambient).  Forgetting is a
 * red test here, caught at build time — the client-side ledger-safe pre-flight is only as good as this.
 */
import { OPTION_SPECS, optionSpecsFor } from '../options-spec';
import { ledgerSafeOptionKeys } from '../ledger/ledger-safe';

describe('ledgerSafe classification (anti-drift guard)', () => {
    it('every OPTION_SPEC has an explicit boolean ledgerSafe (no undefined)', () => {
        const unclassified = OPTION_SPECS.filter((s) => typeof s.ledgerSafe !== 'boolean');
        expect(unclassified.map((s) => `${s.command}:${s.key}`)).toEqual([]);
    });

    it('the derived safe-key set is a strict subset of the mcmc keys (some are deliberately unsafe)', () => {
        const mcmcKeys = new Set(optionSpecsFor('mcmc').map((s) => s.key));
        const safe = ledgerSafeOptionKeys();
        for (const k of safe) expect(mcmcKeys.has(k)).toBe(true);
        expect(safe.size).toBeGreaterThan(0);
        expect(safe.size).toBeLessThan(mcmcKeys.size);   // at least one mcmc option is classified unsafe
    });

    it('the reproducibility-critical options are classified safe', () => {
        const safe = ledgerSafeOptionKeys();
        for (const k of ['seed', 'iterations', 'model', 'alphabet', 'ledgerTier', 'dates', 'gtr', 'sampleIndel']) {
            expect(safe.has(k)).toBe(true);
        }
    });

    it('the debug / diagnostic / ambient-execution flags are classified UNsafe', () => {
        const safe = ledgerSafeOptionKeys();
        for (const k of ['gpu', 'maxSeconds', 'verbose', 'quiet', 'trace', 'diagnosticsJson', 'nnLogTrajectories']) {
            expect(safe.has(k)).toBe(false);
        }
    });
});
