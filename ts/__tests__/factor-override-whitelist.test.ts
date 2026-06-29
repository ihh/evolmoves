/**
 * Tier-(i) polish: validateLikelihoodOverrideOwnership now rejects a registered
 * likelihood-factor override whose name the likelihood never CONSUMES — such an
 * override is silently dead (the plugin author thinks it's active but it does
 * nothing).  The recognised set is the model's consumed factors
 * ({@link KNOWN_LIKELIHOOD_FACTORS} for TKF92).  Duplicate-ownership and the
 * back-compat (no recognised set ⇒ name check skipped) behaviours are preserved.
 */
import { validateLikelihoodOverrideOwnership, LogTargetTerm } from '../priors';
import { KNOWN_LIKELIHOOD_FACTORS } from '../mcmc';

const overridingTerm = (name: string, factors: string[]): LogTargetTerm =>
    ({
        name,
        stateSchema: [],
        likelihoodFactorOverrides: new Map(factors.map((f) => [f, (async () => 0) as never])),
    } as unknown as LogTargetTerm);

describe('validateLikelihoodOverrideOwnership — recognised-factor whitelist', () => {
    test('a recognised factor passes', () => {
        expect(() => validateLikelihoodOverrideOwnership(
            [overridingTerm('t', ['substitution-felsenstein'])], KNOWN_LIKELIHOOD_FACTORS,
        )).not.toThrow();
        // all three consumed factors are accepted
        for (const f of KNOWN_LIKELIHOOD_FACTORS) {
            expect(() => validateLikelihoodOverrideOwnership([overridingTerm('t', [f])], KNOWN_LIKELIHOOD_FACTORS)).not.toThrow();
        }
    });

    test('an UNrecognised (never-consumed) factor throws — surfaces a silently-dead override', () => {
        expect(() => validateLikelihoodOverrideOwnership(
            [overridingTerm('plugin', ['my-experimental-factor'])], KNOWN_LIKELIHOOD_FACTORS,
        )).toThrow(/not consumed by the likelihood|silently dead/i);
    });

    test('without a recognised set, the name check is skipped (back-compat); duplicates still throw', () => {
        // no recognizedFactors ⇒ unrecognised name allowed (legacy behaviour)
        expect(() => validateLikelihoodOverrideOwnership([overridingTerm('p', ['anything'])])).not.toThrow();
        // duplicate ownership of the same factor always throws (with or without the set)
        expect(() => validateLikelihoodOverrideOwnership(
            [overridingTerm('a', ['substitution-felsenstein']), overridingTerm('b', ['substitution-felsenstein'])],
            KNOWN_LIKELIHOOD_FACTORS,
        )).toThrow(/multiple terms|at most one override/i);
    });
});
