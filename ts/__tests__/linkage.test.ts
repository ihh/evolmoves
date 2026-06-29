/**
 * F2.8 — the LinkageSpec (first-class, config-driven parameter sharing).
 *
 * Pins the machinery that makes "all params shared by default, but an arbitrary
 * partition (shared-indel-only, codon-ω-per-family, …) is a config flip not a
 * refactor": scope is resolved per-slot through the spec, which WINS over any
 * term-declared scope, with a single source of truth.
 */
import {
    resolveScope,
    linkShared,
    linkUnlinked,
    splitTermsByLinkage,
    LinkageSpec,
} from '../linkage';
import { LogTargetTerm } from '../priors';

// Minimal term: splitTermsByLinkage reads only name + stateSchema.
const mkTerm = (name: string, slots: { slotName: string; kind: string; scope?: 'global' | 'perFamily' }[]): LogTargetTerm =>
    ({ name, stateSchema: slots } as LogTargetTerm);

describe('resolveScope — single source of truth, spec wins', () => {
    test('precedence: spec slot > declared > spec default > perFamily', () => {
        const spec: LinkageSpec = { scopeBySlot: new Map([['a', 'global']]), defaultScope: 'perFamily' };
        // spec entry wins, even over a contrary declared scope
        expect(resolveScope('a', 'perFamily', spec)).toBe('global');
        // no spec entry ⇒ declared scope used
        expect(resolveScope('b', 'global', spec)).toBe('global');
        // no spec entry, no declared ⇒ spec default
        expect(resolveScope('c', undefined, spec)).toBe('perFamily');
        // no spec at all, no declared ⇒ ultimate default perFamily
        expect(resolveScope('d', undefined, undefined)).toBe('perFamily');
        // no spec, declared honored
        expect(resolveScope('e', 'global', undefined)).toBe('global');
        // spec with global default
        expect(resolveScope('f', undefined, { scopeBySlot: new Map(), defaultScope: 'global' })).toBe('global');
    });
});

describe('presets', () => {
    test('linkShared marks the given slots global; linkUnlinked shares nothing', () => {
        const shared = linkShared(['gtr.exch', 'indel.rates']);
        expect(resolveScope('gtr.exch', undefined, shared)).toBe('global');
        expect(resolveScope('indel.rates', undefined, shared)).toBe('global');
        expect(resolveScope('tree.branchLengths', undefined, shared)).toBe('perFamily');

        const none = linkUnlinked();
        expect(resolveScope('gtr.exch', 'global', none)).toBe('global'); // declared still honored (no spec entry)
        expect(resolveScope('anything', undefined, none)).toBe('perFamily');
    });

    test('the shared-indel-only hypothetical is just a different linkShared set (config, not code)', () => {
        const indelOnly = linkShared(['indel.rates', 'mixdom.indel']);
        expect(resolveScope('indel.rates', undefined, indelOnly)).toBe('global');
        expect(resolveScope('gtr.exch', undefined, indelOnly)).toBe('perFamily'); // sub params NOT shared here
    });
});

describe('splitTermsByLinkage', () => {
    const sub = mkTerm('gtr', [{ slotName: 'gtr.exch', kind: 'RealArray' }, { slotName: 'gtr.freq', kind: 'RealArray' }]);
    const indel = mkTerm('indel', [{ slotName: 'indel.rates', kind: 'RealArray' }]);
    const treePrior = mkTerm('treePrior', []); // no slots

    test('spec-driven: shares exactly the spec slots, term-uniformly', () => {
        const spec = linkShared(['gtr.exch', 'gtr.freq', 'indel.rates']);
        const { globalTerms, localTerms } = splitTermsByLinkage([sub, indel, treePrior], spec);
        expect(globalTerms.map((t) => t.name).sort()).toEqual(['gtr', 'indel']);
        expect(localTerms.map((t) => t.name)).toEqual(['treePrior']); // empty-schema ⇒ local
    });

    test('declared scope honored when no spec; spec OVERRIDES declared', () => {
        const declaredGlobal = mkTerm('g', [{ slotName: 'x', kind: 'RealArray', scope: 'global' }]);
        // no spec ⇒ declared wins ⇒ global
        expect(splitTermsByLinkage([declaredGlobal]).globalTerms.map((t) => t.name)).toEqual(['g']);
        // spec forces perFamily ⇒ local (spec wins over declared)
        const force = { scopeBySlot: new Map([['x', 'perFamily' as const]]) };
        expect(splitTermsByLinkage([declaredGlobal], force).globalTerms).toEqual([]);
        expect(splitTermsByLinkage([declaredGlobal], force).localTerms.map((t) => t.name)).toEqual(['g']);
    });

    test('a term whose slots resolve to MIXED scopes throws (author as two terms)', () => {
        // gtr term: exch global but freq per-family ⇒ mixed ⇒ throw.
        const spec = linkShared(['gtr.exch']); // only exch global; freq falls to perFamily
        expect(() => splitTermsByLinkage([sub], spec)).toThrow(/MIXED scopes/);
    });

    test('all-perFamily (no spec, no declared) ⇒ everything local', () => {
        const { globalTerms, localTerms } = splitTermsByLinkage([sub, indel]);
        expect(globalTerms).toEqual([]);
        expect(localTerms.map((t) => t.name).sort()).toEqual(['gtr', 'indel']);
    });
});
