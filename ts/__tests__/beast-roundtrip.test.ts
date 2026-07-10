/**
 * beast-roundtrip.test.ts — the S1 round-trip: a BEAST XML round-trips through the SHARED funnel
 * (`beastToBuilderConfig` → `validateComposition` → `buildRunManifest`), and the `import_beast`
 * agent tool exposes it.
 *
 * These are the S3 seed assertions: a real BEAST analysis PROJECTS onto a legal `BuilderConfig`
 * (activePlugins + option values + inline Stockholm), that config COMPOSES legally, it BUILDS a
 * manifest without throwing, and unsupported constructs are SURFACED (never dropped).
 */
import { describe, it, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import { parseBeastXML } from '../io/beast-xml';
import { beastToBuilderConfig } from '../io/beast-import';
import { validateComposition, buildRunManifest } from '../evolbrew/manifest-builder';
import { allPlugins } from '../plugin-registry-index';
import { importBeast, callAgentTool, AGENT_TOOLS } from '../agent/tools';

const EXAMPLE_DIR = path.join(__dirname, '..', '..', 'doc', 'examples', 'beast');

function convert(name: string) {
    const xml = fs.readFileSync(path.join(EXAMPLE_DIR, name), 'utf8');
    return beastToBuilderConfig(parseBeastXML(xml));
}

describe('beastToBuilderConfig — round-trip through the shared funnel', () => {
    it('(a) constant coalescent + HKY → constant-coalescent + gtr; composes + builds', () => {
        const { config } = convert('a-constant-coalescent-hky.xml');
        // The GTR+coalescent analysis maps to the tree-prior + gtr plugins.
        expect(config.activePlugins).toContain('constant-coalescent');
        expect(config.activePlugins).toContain('gtr');
        // Self-contained: the alignment is embedded inline as Stockholm.
        expect(config.inputData).toBeDefined();
        expect(config.inputData!).toContain('# STOCKHOLM 1.0');
        expect(config.inputData!).toContain('Human');

        // It composes legally (a real BEAST analysis funnels through the SAME gate)…
        const gate = validateComposition(config, allPlugins());
        expect(gate.ok).toBe(true);
        // …and builds a manifest without throwing.
        const manifest = buildRunManifest(config, allPlugins());
        expect(manifest.command).toBe('mcmc');
        expect(manifest.options.timeTree).toBe(true);
        expect(manifest.options.gtr).toBe(true);
        // Inline alignment ⇒ inputAbsPath empty, inputData carried.
        expect(manifest.inputs.inputData).toBeDefined();
    });

    it('(e) GTR+Γ+I → gtr + gamma-rate-mixture + invariable-sites; gamma value round-trips', () => {
        const { config } = convert('e-gtr-gamma-invariant.xml');
        expect(config.activePlugins).toEqual(
            expect.arrayContaining(['gtr', 'gamma-rate-mixture', 'invariable-sites']),
        );
        // The value flag `--gamma 4` becomes optionValues.gamma (a string, as a form yields it).
        expect(config.optionValues?.gamma).toBe('4');
        expect(config.optionValues?.invariable).toBe(true);

        expect(validateComposition(config, allPlugins()).ok).toBe(true);
        const manifest = buildRunManifest(config, allPlugins());
        // parseOptions coerces the int downstream.
        expect(manifest.options.gamma).toBe(4);
        expect(manifest.options.invariable).toBe(true);
    });

    it('(b) exponential-growth coalescent → growth-coalescent-exp + gtr; dates carried through', () => {
        const conv = convert('b-exponential-growth-coalescent.xml');
        expect(conv.config.activePlugins).toContain('growth-coalescent-exp-tree-prior');
        expect(conv.config.activePlugins).toContain('gtr');
        // The `--dates` flag projects to the dates option; the TSV content is carried separately.
        expect(conv.config.optionValues?.dates).toBeDefined();
        expect(conv.datesTSV).toBeDefined();
        expect(conv.datesTSV!).toContain('seqA\t2015');

        expect(validateComposition(conv.config, allPlugins()).ok).toBe(true);
        expect(() => buildRunManifest(conv.config, allPlugins())).not.toThrow();
    });

    it('(j) strict clock → strictClock option (NOT the default UCLN relaxed clock); composes + builds', () => {
        const { config } = convert('j-strict-clock-gtr.xml');
        // The strict clock imports as --strict-clock, projecting to the strictClock boolean option
        // AND activating the strict-clock plugin — a strict-clock analysis must NOT silently become UCLN.
        expect(config.optionValues?.strictClock).toBe(true);
        expect(config.activePlugins).toContain('strict-clock');
        // The default UCLN relaxed clock plugin must NOT be selected.
        expect(config.activePlugins).not.toContain('ucln-clock');
        // Still a legal, buildable Mode-2 config.
        expect(config.optionValues?.timeTree ?? true).toBeTruthy();
        expect(validateComposition(config, allPlugins()).ok).toBe(true);
        const manifest = buildRunManifest(config, allPlugins());
        expect(manifest.options.strictClock).toBe(true);
    });

    it('(k) codon branch-SITE model → branch-site-omega with the RESOLVED foreground taxa; composes + builds', () => {
        const { config } = convert('k-branch-site-omega.xml');
        // Distinguished as the branch-SITE model (per-branch × per-site) and activated.
        expect(config.activePlugins).toContain('branch-site-omega');
        // The foreground clade is RESOLVED from the XML taxonset to actual leaf names.
        expect(config.optionValues?.branchSiteOmega).toBe('geneA,geneB');
        // It owns the substitution factor, so the M0 --sample-gy-omega must NOT co-activate.
        expect(config.activePlugins).not.toContain('goldman-yang');
        expect(config.optionValues?.sampleGyOmega).toBeUndefined();
        expect(validateComposition(config, allPlugins()).ok).toBe(true);
        expect(() => buildRunManifest(config, allPlugins())).not.toThrow();
    });

    it('(l) codon TWO-RATIO branch model → branch-omega with the foreground taxa resolved by id-reference', () => {
        const { config } = convert('l-branch-omega-tworatio.xml');
        // Distinguished as the two-ratio BRANCH model (per-branch only, no per-site classes).
        expect(config.activePlugins).toContain('branch-omega');
        expect(config.activePlugins).not.toContain('branch-site-omega');
        // Foreground resolved via the clade="@foreground" reference to a top-level taxonset.
        expect(config.optionValues?.branchOmega).toBe('geneA,geneB');
        expect(validateComposition(config, allPlugins()).ok).toBe(true);
        expect(() => buildRunManifest(config, allPlugins())).not.toThrow();
    });

    it('every example library XML projects to a legal, buildable config', () => {
        for (const name of fs.readdirSync(EXAMPLE_DIR).filter(f => f.endsWith('.xml'))) {
            const { config } = convert(name);
            const gate = validateComposition(config, allPlugins());
            expect(gate.ok).toBe(true);
            expect(() => buildRunManifest(config, allPlugins())).not.toThrow();
        }
    });

    it('surfaces unsupported constructs (a non-parametric Bayesian Skyline) — never drops them', () => {
        const src = `<beast version="2.6">
  <data id="aln" dataType="nucleotide"><sequence taxon="A" value="ACGT"/><sequence taxon="B" value="ACGA"/></data>
  <tree id="Tree"/>
  <run><distribution spec="BayesianSkyline" tree="@Tree"/>
       <distribution spec="TreeLikelihood" data="@aln" tree="@Tree"><siteModel spec="SiteModel"><substModel spec="JC69"/></siteModel></distribution></run>
</beast>`;
        const conv = beastToBuilderConfig(parseBeastXML(src));
        expect(conv.unsupported.some(u => /skyline/i.test(u.construct))).toBe(true);
        // The fallback (constant-Ne coalescent) still yields a legal config.
        expect(conv.config.activePlugins).toContain('constant-coalescent');
        expect(validateComposition(conv.config, allPlugins()).ok).toBe(true);
    });
});

describe('agent/tools — import_beast', () => {
    it('is registered as the 9th tool with a single required xml string input', () => {
        const t = AGENT_TOOLS.find(t => t.name === 'import_beast');
        expect(t).toBeDefined();
        expect((t!.inputSchema as { required?: string[] }).required).toEqual(['xml']);
        expect((t!.inputSchema as { properties?: Record<string, unknown> }).properties).toHaveProperty('xml');
    });

    it('importBeast() returns { config, warnings, unsupported } for a BEAST XML', () => {
        const xml = fs.readFileSync(path.join(EXAMPLE_DIR, 'a-constant-coalescent-hky.xml'), 'utf8');
        const out = importBeast(xml);
        expect(out.config.activePlugins).toContain('gtr');
        expect(Array.isArray(out.warnings)).toBe(true);
        expect(Array.isArray(out.unsupported)).toBe(true);
        // The fixed-alignment note is always present (EvolMoves co-samples the MSA).
        expect(out.warnings.some(w => /co-samples|fixed-alignment/i.test(w))).toBe(true);
    });

    it('dispatches through callAgentTool by name', async () => {
        const xml = fs.readFileSync(path.join(EXAMPLE_DIR, 'e-gtr-gamma-invariant.xml'), 'utf8');
        const res = (await callAgentTool('import_beast', { xml })) as {
            config: { activePlugins: string[]; optionValues?: Record<string, unknown> };
        };
        expect(res.config.activePlugins).toContain('gamma-rate-mixture');
        expect(res.config.optionValues?.gamma).toBe('4');
    });
});
