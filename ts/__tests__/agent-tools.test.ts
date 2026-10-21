/**
 * agent-tools.test.ts — the host-agnostic Layer-1 capability API (MCP increment 1).
 *
 * Guards the four v1 tools (`listModels`, `describeModel`, `checkComposition`, `buildRun`) that
 * BOTH the MCP server (Host A) and a future browser agent (Host B) call.  They are thin projections
 * over the shipped registry (`allPlugins`) + composition gate (`validateComposition`) + manifest
 * builder (`buildRunManifest`), so these tests pin the projection, reusing the manifest-builder
 * fixtures (two tree-priors, gtr+cat, MASCO-needs-deme-data).
 */
import {
    listModels, describeModel, checkComposition, buildRun,
    AGENT_TOOLS, callAgentTool,
} from '../agent/tools';
import { allPlugins } from '../plugin-registry-index';

describe('agent/tools — listModels', () => {
    it('lists the whole catalogue with no filter (matches allPlugins count)', () => {
        expect(listModels()).toHaveLength(allPlugins().length);
    });

    it('filters by category', () => {
        const treePriors = listModels({ category: 'tree-prior' });
        expect(treePriors.length).toBeGreaterThan(0);
        expect(treePriors.every((m) => m.category === 'tree-prior')).toBe(true);
        // A known tree prior is present; a known substitution factor is not.
        expect(treePriors.map((m) => m.name)).toContain('yule-tree-prior');
        expect(treePriors.map((m) => m.name)).not.toContain('gtr');
    });

    it('filters by alphabet (codon-only factors drop out on protein data)', () => {
        const protein = listModels({ alphabet: 'protein' });
        const codon = listModels({ alphabet: 'codon' });
        // goldman-yang is codon-only (alphabetKinds:['codon']) → present for codon, absent for protein.
        expect(codon.map((m) => m.name)).toContain('goldman-yang');
        expect(protein.map((m) => m.name)).not.toContain('goldman-yang');
        // gtr has no alphabetKinds ⇒ serves any alphabet ⇒ present for both.
        expect(protein.map((m) => m.name)).toContain('gtr');
    });

    it('filters by a free-text goal (case-insensitive substring)', () => {
        const hits = listModels({ goal: 'selection' });
        expect(hits.length).toBeGreaterThan(0);
        // Every hit mentions the goal somewhere in its searchable text.
        expect(hits.map((m) => m.name)).toContain('codon-site-omega');
    });

    it('returns compact summaries with the documented shape', () => {
        const gtr = listModels({ category: 'substitution' }).find((m) => m.name === 'gtr')!;
        expect(gtr).toMatchObject({ name: 'gtr', category: 'substitution' });
        expect(typeof gtr.displayName).toBe('string');
        expect(typeof gtr.description).toBe('string');
        expect(gtr.outputs).toBeDefined();
    });
});

describe('agent/tools — describeModel', () => {
    it("returns a known plugin's params, exclusive groups, and outputs (goldman-yang)", () => {
        const d = describeModel('goldman-yang');
        expect(d.name).toBe('goldman-yang');
        expect(d.alphabetKinds).toEqual(['codon']);
        // GY94 owns the substitution factor → the exclusive-group projection includes it.
        expect(d.exclusiveGroups).toContain('substitution-factor');
        // It samples ω (codon.omega) — a parameter with a statistical semanticType.
        expect(d.parameters.map((p) => p.name)).toContain('codon.omega');
        expect(d.parameters.find((p) => p.name === 'codon.omega')!.semanticType).toBeDefined();
        expect(d.outputs).toContain('scalar-posterior');
    });

    it('surfaces conflictsWith / requiresGroup / requiresInput where declared', () => {
        // A relaxed clock requires an active tree-prior group.
        expect(describeModel('ucln-clock').requiresGroup).toBe('tree-prior');
        // The C-mixture declares conflicts with +Γ / +I.
        expect(describeModel('c-mixture').conflictsWith ?? []).toEqual(expect.arrayContaining(['gamma-rate-mixture']));
        // A serial tree prior requires the `dates` input.
        expect(describeModel('bdsky-tree-prior').requiresInput).toEqual(expect.arrayContaining(['dates']));
        expect(describeModel('bdsky-tree-prior').inputLeafAnnotations).toEqual({ dates: 'sampling.date' });
    });

    it('throws on an unknown model name', () => {
        expect(() => describeModel('no-such-model')).toThrow(/unknown model/);
    });
});

describe('agent/tools — checkComposition', () => {
    it('flags two tree priors as an exclusive-group violation', () => {
        const r = checkComposition({ activePlugins: ['yule-tree-prior', 'bdsky-tree-prior'] });
        expect(r.ok).toBe(false);
        expect(r.violations.map((v) => v.code)).toContain('exclusive-group');
    });

    it('flags two substitution factors (gtr + cat) as an exclusive-group violation', () => {
        const r = checkComposition({ activePlugins: ['gtr', 'cat'] });
        expect(r.ok).toBe(false);
        expect(r.violations.map((v) => v.code)).toContain('exclusive-group');
        expect(r.violations.find((v) => v.code === 'exclusive-group')!.message).toMatch(/substitution-factor/);
    });

    it('returns {ok:true} for a legal composition (tree prior + factor + compositional term)', () => {
        const r = checkComposition({
            activePlugins: ['bdsky-tree-prior', 'gtr', 'invariable-sites'],
            optionValues: { dates: '/d.tsv' },   // bdsky is serial ⇒ needs dates
        });
        expect(r.ok).toBe(true);
        expect(r.violations).toEqual([]);
    });

    it('fires the alphabet-mismatch check when an alphabet is supplied (codon GY94 on protein)', () => {
        const r = checkComposition({ activePlugins: ['goldman-yang'], alphabet: 'protein' });
        expect(r.ok).toBe(false);
        expect(r.violations.map((v) => v.code)).toContain('alphabet-mismatch');
    });
});

describe('agent/tools — buildRun', () => {
    it('returns a launch-shaped manifest for a legal config', () => {
        const r = buildRun({
            activePlugins: ['gtr'],
            optionValues: { iterations: '5' },
            inputPath: '/abs/in.stk', modelPath: '/abs/m.json',
            evolmovesVersion: '1.0.0', gitSha: null, timestamp: '',
        });
        expect(r.ok).toBe(true);
        if (r.ok) {
            expect(r.manifest.manifestVersion).toBe(1);
            expect(r.manifest.command).toBe('mcmc');
            expect(r.manifest.options.gtr).toBe(true);
            expect(r.manifest.inputs.inputAbsPath).toBe('/abs/in.stk');
        }
    });

    it('returns {ok:false, violations} for an illegal config rather than throwing', () => {
        const r = buildRun({
            activePlugins: ['yule-tree-prior', 'bdsky-tree-prior'],
            inputPath: '/abs/in.stk', modelPath: '/abs/m.json',
        });
        expect(r.ok).toBe(false);
        if (!r.ok) {
            expect(r.violations.map((v) => v.code)).toContain('exclusive-group');
        }
    });
});

describe('agent/tools — AGENT_TOOLS descriptors + callAgentTool dispatcher', () => {
    it('exposes the read/build + run-lifecycle tools with JSON-Schema input schemas', () => {
        expect(AGENT_TOOLS.map((t) => t.name).sort()).toEqual(
            ['build_run', 'check_composition', 'describe_model', 'get_diagnostics', 'import_beast', 'launch', 'list_models', 'stop', 'summarize_results'],
        );
        for (const t of AGENT_TOOLS) {
            expect(typeof t.description).toBe('string');
            expect(t.inputSchema.type).toBe('object');
        }
    });

    it('projects the category enum for list_models from the registry', () => {
        const listTool = AGENT_TOOLS.find((t) => t.name === 'list_models')!;
        const props = listTool.inputSchema.properties as Record<string, { enum?: string[] }>;
        expect(props.category.enum).toEqual(expect.arrayContaining(['tree-prior', 'substitution']));
    });

    it('callAgentTool dispatches by name to the Layer-1 functions', async () => {
        expect(await callAgentTool('list_models', { category: 'tree-prior' })).toHaveLength(
            listModels({ category: 'tree-prior' }).length,
        );
        const cc = await callAgentTool('check_composition', { activePlugins: ['gtr', 'cat'] }) as { ok: boolean };
        expect(cc.ok).toBe(false);
        await expect(callAgentTool('no_such_tool', {})).rejects.toThrow(/unknown tool/);
    });

    it('run-lifecycle tools report "not available" when no RunHost is wired', async () => {
        await expect(callAgentTool('launch', { activePlugins: [], inputData: '' })).rejects.toThrow(/run-lifecycle not available/);
        await expect(callAgentTool('get_diagnostics', { runId: 'run-1' })).rejects.toThrow(/run-lifecycle not available/);
        await expect(callAgentTool('stop', { runId: 'run-1' })).rejects.toThrow(/run-lifecycle not available/);
        await expect(callAgentTool('summarize_results', { runId: 'run-1' })).rejects.toThrow(/run-lifecycle not available/);
    });
});
