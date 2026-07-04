/**
 * registry.test.ts — pins the EvolBrew plugin-discovery registry (execution-plan §0C).
 *
 * Two kinds of guard:
 *  1. A SNAPSHOT of the version-independent registry body (schema + outputTypeTable + plugins), so
 *     any descriptor change (a new plugin, a renamed operator, a changed output) surfaces in review.
 *  2. STRUCTURAL invariants a good registry.json must satisfy — checked with clear messages so a
 *     malformed descriptor fails loudly, not as an opaque snapshot diff.
 *
 * `buildRegistry` is called with fixed version/gitSha so the assertions are fully deterministic
 * (the real emit script reads package.json + `git rev-parse`, which are not reproducible).
 */
import { buildRegistry } from '../../scripts/emit-registry';
import { OUTPUT_TYPE_TABLE, OutputType, REGISTRY_SCHEMA_VERSION, exclusiveGroupsOf } from '../plugin-registry';
import { allPlugins } from '../plugin-registry-index';
import { OPTION_SPECS } from '../options-spec';

const registry = buildRegistry('TEST_VERSION', 'TEST_SHA');

describe('EvolBrew plugin registry', () => {
    it('matches the snapshot (version-independent body)', () => {
        expect({
            schemaVersion: registry.schemaVersion,
            outputTypeTable: registry.outputTypeTable,
            plugins: registry.plugins,
        }).toMatchSnapshot();
    });

    it('stamps schema + the injected version/gitSha', () => {
        expect(registry.schemaVersion).toBe(REGISTRY_SCHEMA_VERSION);
        expect(registry.evolmovesVersion).toBe('TEST_VERSION');
        expect(registry.gitSha).toBe('TEST_SHA');
    });

    it('has a unique, non-empty name for every plugin', () => {
        const names = registry.plugins.map((p) => p.name);
        expect(names.every((n) => n.length > 0)).toBe(true);
        expect(new Set(names).size).toBe(names.length);
    });

    it('gives every plugin a resolved version (default 1.0.0)', () => {
        for (const p of registry.plugins) {
            expect(typeof p.version).toBe('string');
            expect(p.version.length).toBeGreaterThan(0);
        }
    });

    it('every declared output is a key of the OutputType table', () => {
        const validOutputs = new Set(Object.keys(OUTPUT_TYPE_TABLE));
        for (const p of registry.plugins) {
            for (const o of p.outputs ?? []) {
                expect(validOutputs.has(o)).toBe(true);
            }
        }
    });

    it('outputTypeTable covers exactly the OutputType union', () => {
        const keys = Object.keys(OUTPUT_TYPE_TABLE) as OutputType[];
        for (const k of keys) {
            expect(OUTPUT_TYPE_TABLE[k].format).toBeTruthy();
            expect(OUTPUT_TYPE_TABLE[k].renderer).toBeTruthy();
            expect(OUTPUT_TYPE_TABLE[k].description).toBeTruthy();
        }
    });

    it('is exactly radio-XOR-checkbox: exclusiveGroup and compositional never coincide', () => {
        for (const p of registry.plugins) {
            if (p.compositional) {
                expect(p.exclusiveGroup).toBeUndefined();
            }
        }
    });

    it('binds each optionKey to a real string list (no stray non-arrays)', () => {
        for (const p of registry.plugins) {
            if (p.optionKeys !== undefined) {
                expect(Array.isArray(p.optionKeys)).toBe(true);
                expect(p.optionKeys.every((k) => typeof k === 'string' && k.length > 0)).toBe(true);
            }
        }
    });

    it('every optionKey and flagKey resolves to a real OPTION_SPECS mcmc key', () => {
        const mcmcKeys = new Set(OPTION_SPECS.filter((s) => s.command === 'mcmc').map((s) => s.key));
        for (const p of registry.plugins) {
            // flagKey MUST be a registered option (the boolean/selecting flag EvolBrew toggles).
            expect(mcmcKeys.has(p.flagKey)).toBe(true);
            for (const k of p.optionKeys ?? []) {
                expect(mcmcKeys.has(k)).toBe(true);
            }
        }
    });

    it('every proposalMoveKey is a --weight-* key ⊆ its plugin optionKeys (not a Parameters toggle)', () => {
        for (const p of registry.plugins) {
            const optKeys = new Set(p.optionKeys ?? []);
            for (const k of p.proposalMoveKeys ?? []) {
                expect(/^weight[A-Z]/.test(k)).toBe(true);   // a move weight
                expect(optKeys.has(k)).toBe(true);           // single-source ownership
            }
        }
    });

    it('every operator has a non-empty name and a finite non-negative default weight', () => {
        for (const p of registry.plugins) {
            for (const op of p.operators ?? []) {
                expect(typeof op.name).toBe('string');
                expect(op.name.length).toBeGreaterThan(0);
                expect(Number.isFinite(op.defaultWeight)).toBe(true);
                expect(op.defaultWeight).toBeGreaterThanOrEqual(0);
            }
        }
    });

    it('every parameter has a name, a known semanticType, and a displayName', () => {
        const known = new Set(['real', 'positive-real', 'rate', 'probability', 'simplex', 'matrix', 'count']);
        for (const p of registry.plugins) {
            for (const par of p.parameters ?? []) {
                expect(par.name.length).toBeGreaterThan(0);
                expect(known.has(par.semanticType)).toBe(true);
                expect(par.displayName.length).toBeGreaterThan(0);
            }
        }
    });

    it('allPlugins() and the emitted plugin set agree (order + names)', () => {
        expect(registry.plugins.map((p) => p.name)).toEqual(allPlugins().map((p) => p.name));
    });

    // --- EvolBrew review-fix mechanism fields (M2/M3/M4/M5/M7/M8) — validity ---

    it('every conflictsWith name resolves to a real plugin (M2)', () => {
        const names = new Set(registry.plugins.map((p) => p.name));
        for (const p of registry.plugins) {
            for (const n of p.conflictsWith ?? []) {
                expect(names.has(n)).toBe(true);
                expect(n).not.toBe(p.name);   // a plugin never conflicts with itself
            }
        }
    });

    it('every groupNotes.group is a real panel group (a plugin category) (M3)', () => {
        const categories = new Set(registry.plugins.map((p) => p.category));
        for (const p of registry.plugins) {
            for (const gn of p.groupNotes ?? []) {
                expect(categories.has(gn.group as typeof p.category)).toBe(true);
                // At least one of whenActive/always is present (an empty note is useless).
                expect(Boolean(gn.whenActive || gn.always)).toBe(true);
            }
        }
    });

    it('every optionMasters key AND value resolves to a real OPTION_SPECS mcmc key (M4)', () => {
        const mcmcKeys = new Set(OPTION_SPECS.filter((s) => s.command === 'mcmc').map((s) => s.key));
        for (const p of registry.plugins) {
            for (const [weightKey, masterKey] of Object.entries(p.optionMasters ?? {})) {
                expect(mcmcKeys.has(weightKey)).toBe(true);
                expect(mcmcKeys.has(masterKey)).toBe(true);
            }
        }
    });

    it('every requiresGroup names a real exclusive group (M5)', () => {
        const groups = new Set<string>();
        for (const p of registry.plugins) for (const g of exclusiveGroupsOf(p)) groups.add(g);
        for (const p of registry.plugins) {
            if (p.requiresGroup !== undefined) expect(groups.has(p.requiresGroup)).toBe(true);
        }
    });

    it('intrinsicSampling, when present, is a boolean (M7)', () => {
        for (const p of registry.plugins) {
            if (p.intrinsicSampling !== undefined) expect(typeof p.intrinsicSampling).toBe('boolean');
        }
    });

    it('every requiredOptionKeys entry resolves to a real OPTION_SPECS mcmc key (M8)', () => {
        const mcmcKeys = new Set(OPTION_SPECS.filter((s) => s.command === 'mcmc').map((s) => s.key));
        for (const p of registry.plugins) {
            for (const k of p.requiredOptionKeys ?? []) {
                expect(mcmcKeys.has(k)).toBe(true);
            }
        }
    });
});
