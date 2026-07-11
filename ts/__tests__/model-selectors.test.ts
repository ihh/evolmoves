/**
 * CLI reframe (task #18): the `--subst-model` / `--indel-model` high-level structure selectors.
 * Pins the gate contract: `--subst-model gtr` == `--gtr`, `--indel-model electric-monk` ==
 * `--electric-monk`, family names enable the right plugin, fixed-matrix names pass through, the
 * translation is a default (explicit flags win) and idempotent, and unknown names refuse.
 */
import {
    resolveSubstModelSelector, resolveIndelModelSelector, applyModelSelectors,
} from '../model-selectors';

describe('--subst-model selector', () => {
    it('the STRUCTURE families enable the matching plugin (base auto-picked)', () => {
        expect(resolveSubstModelSelector('gtr')).toEqual({ optsFlags: { gtr: true }, baseModel: undefined });
        expect(resolveSubstModelSelector('cat')).toEqual({ optsFlags: { sampleCat: true }, baseModel: undefined });
        expect(resolveSubstModelSelector('cat-gtr')).toEqual({ optsFlags: { sampleCat: true, catGtr: true }, baseModel: undefined });
        expect(resolveSubstModelSelector('cmixture')).toEqual({ optsFlags: { sampleCmixture: true }, baseModel: undefined });
        expect(resolveSubstModelSelector('mutsel')).toEqual({ optsFlags: { sampleMutsel: true }, baseModel: undefined });
        expect(resolveSubstModelSelector('m0')).toEqual({ optsFlags: { sampleGyOmega: true }, baseModel: undefined });
        expect(resolveSubstModelSelector('raser')).toEqual({ optsFlags: { sampleRaser: true }, baseModel: undefined });
        expect(resolveSubstModelSelector('fubar')).toEqual({ optsFlags: { sampleSiteOmega: true }, baseModel: undefined });
    });

    it('is case/spacing insensitive for family names', () => {
        expect(resolveSubstModelSelector(' GTR ')).toEqual({ optsFlags: { gtr: true }, baseModel: undefined });
        expect(resolveSubstModelSelector('CAT-GTR')).toEqual({ optsFlags: { sampleCat: true, catGtr: true }, baseModel: undefined });
    });

    it('FIXED built-in matrices pass through as a base model (with aliases)', () => {
        expect(resolveSubstModelSelector('hky85')).toEqual({ baseModel: 'hky85' });
        expect(resolveSubstModelSelector('hky')).toEqual({ baseModel: 'hky85' });   // alias
        expect(resolveSubstModelSelector('jc')).toEqual({ baseModel: 'jc69' });      // alias
        expect(resolveSubstModelSelector('lg')).toEqual({ baseModel: 'lg' });
        expect(resolveSubstModelSelector('gy94')).toEqual({ baseModel: 'gy94' });    // fixed, NOT the m0 plugin
    });

    it('refuses an unknown name', () => {
        expect(() => resolveSubstModelSelector('nonsense')).toThrow(/not a known model/);
    });
});

describe('--indel-model selector', () => {
    it('maps presets/families to the right indel flags', () => {
        expect(resolveIndelModelSelector('tkf92')).toEqual({ optsFlags: {} });
        expect(resolveIndelModelSelector('mixfrag')).toEqual({ optsFlags: { mixfrag: true } });
        expect(resolveIndelModelSelector('sample-mixfrag')).toEqual({ optsFlags: { sampleMixfrag: true } });
        expect(resolveIndelModelSelector('electric-monk')).toEqual({ optsFlags: { electricMonk: true } });
        expect(resolveIndelModelSelector('off')).toEqual({ optsFlags: { electricMonk: true } });
        expect(resolveIndelModelSelector('beast')).toEqual({ optsFlags: { electricMonk: true } });
    });
    it('refuses an unknown name', () => {
        expect(() => resolveIndelModelSelector('nope')).toThrow(/not a known indel model/);
    });
});

describe('applyModelSelectors (in-place translation on the option bag)', () => {
    it('GATE: --subst-model gtr sets exactly what --gtr sets', () => {
        const viaSelector: Record<string, unknown> = { substModel: 'gtr' };
        applyModelSelectors(viaSelector);
        const viaFlag: Record<string, unknown> = { gtr: true, substModel: undefined };
        expect(viaSelector).toEqual(viaFlag);
    });

    it('GATE: --indel-model electric-monk sets exactly what --electric-monk sets', () => {
        const opts: Record<string, unknown> = { indelModel: 'electric-monk' };
        applyModelSelectors(opts);
        expect(opts).toEqual({ electricMonk: true, indelModel: undefined });
    });

    it('a fixed-matrix subst-model canonicalises the base and enables no plugin', () => {
        const opts: Record<string, unknown> = { substModel: 'hky' };
        applyModelSelectors(opts);
        expect(opts).toEqual({ substModel: 'hky85' });
        expect(opts.gtr).toBeUndefined();
    });

    it('explicit flags WIN (the selector only sets defaults)', () => {
        // A user asks for --subst-model gtr but ALSO --sample-gy-omega: the explicit plugin is untouched.
        const opts: Record<string, unknown> = { substModel: 'm0', sampleGyOmega: true };
        applyModelSelectors(opts);
        expect(opts.sampleGyOmega).toBe(true);
    });

    it('is idempotent (safe on the launch-replay path)', () => {
        const opts: Record<string, unknown> = { substModel: 'gtr', indelModel: 'mixfrag' };
        applyModelSelectors(opts);
        const once = { ...opts };
        applyModelSelectors(opts);
        expect(opts).toEqual(once);
    });

    it('BEHAVIOR PIN: with no selectors set, it does not touch the option bag', () => {
        const opts: Record<string, unknown> = { gtr: true, iterations: 1000, seed: 42, mixfrag: true };
        const before = { ...opts };
        applyModelSelectors(opts);
        expect(opts).toEqual(before);
    });
});
