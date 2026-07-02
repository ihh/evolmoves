/**
 * Plugin registry — the tree-prior `exclusiveGroup` selection (`doc/plans/plugin-registry.md`).
 * Pins that `selectTreePrior` picks the single active prior, returns null for the default
 * coalescent, errors (exit) on two, and that every descriptor builds a real ownsTreePrior term.
 */
import { treePriorRegistry, selectTreePrior } from '../timetree/tree-prior-registry';

describe('tree-prior registry (\\secref{bdsky} et al.)', () => {
    it('every descriptor is a well-formed exclusiveGroup:tree-prior PluginDescriptor', () => {
        expect(treePriorRegistry.length).toBe(6);   // yule, birth-death, fbd, bdsky, bdsir, masco
        for (const d of treePriorRegistry) {
            expect(d.exclusiveGroup).toBe('tree-prior');
            expect(d.impliesTimeTree).toBe(true);
            expect(typeof d.flagKey).toBe('string');
            expect(d.cliFlag).toMatch(/^--/);
            expect(typeof d.build).toBe('function');
            expect(d.impliesTimeTreeMessage).toContain('--time-tree');
            expect((d.outputs ?? [])).toContain('timed-tree');
        }
        // flag keys are unique
        const keys = treePriorRegistry.map(d => d.flagKey);
        expect(new Set(keys).size).toBe(keys.length);
    });

    it('selectTreePrior returns null (default coalescent) when no flag is set', () => {
        expect(selectTreePrior({})).toBeNull();
    });

    it('selectTreePrior picks the single active prior', () => {
        expect(selectTreePrior({ yule: true })!.name).toBe('yule-tree-prior');
        expect(selectTreePrior({ bdsir: true })!.flagKey).toBe('bdsir');
        expect(selectTreePrior({ bdsky: true })!.cliFlag).toBe('--bdsky');
    });

    it('selectTreePrior errors + exits when two priors are set', () => {
        const realExit = process.exit, realWrite = process.stderr.write.bind(process.stderr);
        let msg = '';
        (process as any).exit = (code?: number) => { throw new Error(`EXIT${code}`); };
        (process.stderr as any).write = (s: string) => { msg += s; return true; };
        try {
            expect(() => selectTreePrior({ bdsky: true, fbd: true })).toThrow(/EXIT1/);
            expect(msg).toMatch(/both own the tree prior/);
            expect(msg).toContain('--bdsky');
            expect(msg).toContain('--fbd');
        } finally {
            (process as any).exit = realExit; (process.stderr as any).write = realWrite;
        }
    });

    it('every descriptor builds a real ownsTreePrior term (or MASCO with demes)', async () => {
        for (const d of treePriorRegistry) {
            const term = await d.build({}, { mascoDemes: ['A', 'B'] });
            expect(term.ownsTreePrior).toBe(true);
            expect(typeof term.logProb).toBe('function');
        }
    });
});
