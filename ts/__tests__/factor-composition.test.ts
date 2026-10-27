/**
 * Drift guard for `FactorPluginDescriptor.factorComposition` — the ONE declarative bit from which
 * `ts/factor-registry.ts deriveFactorComposition` derives two whole-class safety properties:
 *
 *   (a) `conflictsWith: ['gamma-rate-mixture','invariable-sites']` for every SUBSTITUTION owner that
 *       is not `folded-composable` — because a +Γ/+I mixture folded into `params.sub` is invisible to
 *       a factor override (and to a `folded-exclusive` owner's own class structure).
 *   (b) `disablesMoves: ['sliceBranch']` for every `override-single-class` owner — because
 *       `sliceBranchMoveProposal` takes no `TargetConfig`, scores the BASE `params.sub` +
 *       `computeLogIndel`, and returns `kind:'gibbs', logHR: 0`, i.e. it ACCEPTS a wrongly-scored
 *       slice with probability one (a wrong stationary law, not a rejected proposal).
 *
 * Both lists had drifted when they were hand-maintained — 4 substitution owners were missing (a),
 * and 10 owners were missing (b) — which is why they are derived now.  These tests fail if a NEW
 * factor owner forgets to declare its composition, or if a derivation is weakened.
 */
import { factorPluginRegistry, FactorPluginDescriptor } from '../factor-registry';

/** The ONLY two owners that fold into `params.sub` instead of installing a factor override.  Any
 *  other owner claiming to fold is either a genuine new capability (update this list deliberately,
 *  with the reason) or — far more likely — a mis-declaration that would silently re-enable both
 *  (a) and (b) for a plugin that cannot survive them. */
const FOLDED: Record<string, 'folded-composable' | 'folded-exclusive'> = {
    // GTR's parameters fold into `params.sub` AND leave the rate axis free ⇒ +Γ/+I compose on top.
    gtr: 'folded-composable',
    // C-mixture folds too, but supplies its own per-class structure ⇒ a rate mixture on top is not
    // expressible (its `conflictsWith` predates the derivation and is reproduced by it exactly).
    'c-mixture': 'folded-exclusive',
};

const RATE_MIXTURE = ['gamma-rate-mixture', 'invariable-sites'];

describe('factorComposition is declared and its consequences are derived', () => {
    test('every factor owner declares a factorComposition', () => {
        const undeclared = factorPluginRegistry.filter((p) => !p.factorComposition).map((p) => p.name);
        expect(undeclared).toEqual([]);
    });

    test('only the two known folded owners are folded; everything else overrides', () => {
        const folded = Object.fromEntries(
            factorPluginRegistry
                .filter((p) => p.factorComposition !== 'override-single-class')
                .map((p) => [p.name, p.factorComposition]),
        );
        expect(folded).toEqual(FOLDED);
    });

    test('(a) a substitution owner that is not folded-composable conflicts with +Γ / +I', () => {
        for (const p of factorPluginRegistry) {
            const expected = p.ownsSubstitution && p.factorComposition !== 'folded-composable';
            const got = RATE_MIXTURE.every((n) => p.conflictsWith?.includes(n));
            expect([p.name, got]).toEqual([p.name, !!expected]);
        }
    });

    test('(b) every override-single-class owner disables sliceBranch', () => {
        for (const p of factorPluginRegistry) {
            const expected = p.factorComposition === 'override-single-class';
            expect([p.name, !!p.disablesMoves?.includes('sliceBranch')]).toEqual([p.name, expected]);
        }
    });

    test('the derivation is a UNION — it never drops a hand-declared entry', () => {
        // Electric Monk declares 13 moves of its own; the derived `sliceBranch` must join them, not
        // replace them.  (Its full set is separately pinned by `electric-monk-moves.test.ts`.)
        const em = factorPluginRegistry.find((p) => p.name === 'electric-monk')!;
        expect(em.disablesMoves!.length).toBeGreaterThan(1);
        expect(em.disablesMoves).toContain('alignSubtree');
        expect(em.disablesMoves).toContain('sliceBranch');
        // and c-mixture's pre-existing conflictsWith is reproduced exactly, not duplicated
        const cm = factorPluginRegistry.find((p) => p.name === 'c-mixture')!;
        expect(cm.conflictsWith).toEqual(RATE_MIXTURE);
    });

    test('the four owners whose conflictsWith was MISSING now declare it', () => {
        // The reproduced defect: `--sample-raser-persite --gamma 4` exited 0 with +Γ silently ignored.
        for (const name of ['raser-persite', 'tkfdp', 'dynfield', 'mixdom-sampled']) {
            const p = factorPluginRegistry.find((d) => d.name === name) as FactorPluginDescriptor;
            expect([name, p.conflictsWith]).toEqual([name, RATE_MIXTURE]);
        }
    });
});
