/**
 * Plugin registry — the tree-prior `exclusiveGroup` selection (`doc/plans/plugin-registry.md`).
 * Pins that `selectTreePrior` picks the single active prior, returns null for the default
 * coalescent, errors (exit) on two, and that every descriptor builds a real ownsTreePrior term.
 */
import { treePriorRegistry, selectTreePrior } from '../timetree/tree-prior-registry';
import { factorPluginRegistry, checkFactorExclusivity } from '../factor-registry';

describe('tree-prior registry (\\secref{bdsky} et al.)', () => {
    it('every descriptor is a well-formed exclusiveGroup:tree-prior PluginDescriptor', () => {
        expect(treePriorRegistry.length).toBe(12);   // yule, birth-death, fbd, bdsky, bdsir, phydyn, seir-phydyn, epiinf, growth-exp, growth-logistic, bdmm, masco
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
            const term = await d.build({}, { mascoDemes: ['A', 'B'], bdmmTypes: ['A', 'B'], seirPhydynDemes: ['A', 'B'] });
            expect(term.ownsTreePrior).toBe(true);
            expect(typeof term.logProb).toBe('function');
        }
    });
});

describe('factor registry — likelihood-factor exclusivity (\\secref{cat} et al.)', () => {
    /** Run checkFactorExclusivity capturing whether it would exit. */
    function exits(opts: any): { exited: boolean; msg: string } {
        const realExit = process.exit, realWrite = process.stderr.write.bind(process.stderr);
        let exited = false, msg = '';
        (process as any).exit = () => { throw new Error('EXIT'); };
        (process.stderr as any).write = (s: string) => { msg += s; return true; };
        try { checkFactorExclusivity(opts); } catch { exited = true; }
        finally { (process as any).exit = realExit; (process.stderr as any).write = realWrite; }
        return { exited, msg };
    }

    it('registry lists the substitution owners + the indel owners; mixdom owns both, summed-out owns indel', () => {
        const sub = factorPluginRegistry.filter(p => p.ownsSubstitution).map(p => p.flagKey);
        const indel = factorPluginRegistry.filter(p => p.ownsIndel).map(p => p.flagKey);
        expect(sub).toEqual(['gtr', 'sampleCmixture', 'sampleGyOmega', 'sampleSiteOmega', 'sampleRaser', 'sampleRaserPersite', 'branchOmega', 'branchSiteOmega', 'sampleMutsel', 'sampleMutselSites', 'sampleTkfdp', 'sampleDynfield', 'partition', 'sampleCat', 'mixdom', 'sampleMixdom']);
        expect(indel).toEqual(['mixdom', 'sampleMixdom', 'electricMonk', 'summedOutMsa', 'mixfrag', 'sampleMixfrag']);
    });

    it('single owner (or none) is allowed; cross-factor owners compose', () => {
        expect(exits({}).exited).toBe(false);
        expect(exits({ gtr: true }).exited).toBe(false);
        expect(exits({ sampleCat: true }).exited).toBe(false);
        expect(exits({ gtr: true, mixfrag: true }).exited).toBe(false);          // substitution + indel compose
        expect(exits({ sampleCat: true, sampleMixfrag: true }).exited).toBe(false);
        // the spurious cross-factor exclusions the old scattered checks WRONGLY imposed — now allowed
        // (dynfield/cat own only substitution; mixfrag only indel; verified to run end-to-end):
        expect(exits({ sampleDynfield: true, mixfrag: true }).exited).toBe(false);
        expect(exits({ sampleCat: true, mixfrag: true }).exited).toBe(false);
        // summed-out owns ONLY the indel factor now, so it composes with a substitution owner:
        expect(exits({ summedOutMsa: true, sampleCat: true }).exited).toBe(false);
        expect(exits({ summedOutMsa: true, gtr: true }).exited).toBe(false);
    });

    it('two owners of the SAME factor are rejected (incl. the old latent gaps)', () => {
        expect(exits({ gtr: true, sampleCat: true }).exited).toBe(true);          // two substitution owners
        expect(exits({ sampleGyOmega: true, sampleTkfdp: true }).exited).toBe(true);
        expect(exits({ mixfrag: true, sampleMixfrag: true }).exited).toBe(true);   // two indel owners
        expect(exits({ mixdom: true, mixfrag: true }).exited).toBe(true);          // mixdom owns indel too
        expect(exits({ mixdom: true, summedOutMsa: true }).exited).toBe(true);     // both own the indel factor
        expect(exits({ summedOutMsa: true, mixfrag: true }).exited).toBe(true);    // summed-out + mixfrag: two indel owners
    });
});
