/**
 * ANTI-DRIFT GUARD: every OPTION_SPEC must carry an EXPLICIT `manifestRole` classification, one of the
 * three literals `'binding' | 'non-binding' | 'tier-forcing'`.
 *
 * This is the whole point of `manifestRole` living on the spec (not in a hand-maintained side list):
 * adding a new CLI option forces the author to classify it as binding (defines the sampled trajectory),
 * non-binding (does not affect it — debug / diagnostic / output / run-control), or tier-forcing (forces a
 * compute backend — never posted).  Forgetting is a red test here, caught at build time — the client-side
 * manifest-role pre-flight is only as good as this.
 */
import { OPTION_SPECS, optionSpecsFor } from '../options-spec';
import { bindingOptionKeys, nonBindingOptionKeys, tierForcingOptionKeys } from '../ledger/ledger-safe';

const ROLES = ['binding', 'non-binding', 'tier-forcing'] as const;

describe('manifestRole classification (anti-drift guard)', () => {
    it('every OPTION_SPEC has an explicit manifestRole that is one of the three literals', () => {
        const unclassified = OPTION_SPECS.filter((s) => !(ROLES as readonly string[]).includes(s.manifestRole));
        expect(unclassified.map((s) => `${s.command}:${s.key}=${String(s.manifestRole)}`)).toEqual([]);
    });

    it('the binding keys are a strict subset of the mcmc keys (some are non-binding / tier-forcing)', () => {
        const mcmcKeys = new Set(optionSpecsFor('mcmc').map((s) => s.key));
        const binding = bindingOptionKeys();
        for (const k of binding) expect(mcmcKeys.has(k)).toBe(true);
        expect(binding.size).toBeGreaterThan(0);
        expect(binding.size).toBeLessThan(mcmcKeys.size);   // at least one mcmc option is not binding
    });

    it('the three role key-sets partition the mcmc options with no overlap', () => {
        const mcmcKeys = new Set(optionSpecsFor('mcmc').map((s) => s.key));
        const binding = bindingOptionKeys();
        const nonBinding = nonBindingOptionKeys();
        const tierForcing = tierForcingOptionKeys();
        expect(binding.size + nonBinding.size + tierForcing.size).toBe(mcmcKeys.size);
        for (const k of [...binding, ...nonBinding, ...tierForcing]) expect(mcmcKeys.has(k)).toBe(true);
    });

    it('the reproducibility-critical options are classified binding', () => {
        const binding = bindingOptionKeys();
        for (const k of ['seed', 'iterations', 'model', 'alphabet', 'ledgerTier', 'dates', 'gtr', 'sampleIndel']) {
            expect(binding.has(k)).toBe(true);
        }
    });

    it('the debug / diagnostic / output flags are classified non-binding', () => {
        const nonBinding = nonBindingOptionKeys();
        for (const k of ['maxSeconds', 'verbose', 'quiet', 'trace', 'diagnosticsJson', 'nnLogTrajectories']) {
            expect(nonBinding.has(k)).toBe(true);
        }
    });

    it('gpu is the SOLE tier-forcing option', () => {
        const tierForcing = tierForcingOptionKeys();
        expect([...tierForcing]).toEqual(['gpu']);
    });
});
