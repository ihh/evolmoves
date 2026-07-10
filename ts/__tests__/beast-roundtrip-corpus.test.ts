/**
 * beast-roundtrip-corpus.test.ts — the S3 round-trip fixture corpus + harness.
 *
 * For EVERY `doc/examples/beast/*.xml` this is the correctness backbone for the
 * BEAST import / fast-mode / MCP path:
 *
 *   BEAST XML → beastToBuilderConfig → validateComposition (asserts OK, or a
 *   DOCUMENTED expected-unsupported) → buildRunManifest → RunManifest export golden.
 *
 * Each fixture is paired with a `.expected` file whose
 * `# Flags asserted by the test: …` line lists the EvolMoves flags the
 * conversion must (or must NOT, via `NOT --x`) emit — the harness cross-checks
 * every asserted flag against the BUILT manifest (activePlugins + options), so
 * the golden and the code can't drift.
 *
 * The RunManifest is the exportable artifact of import (the run's own Tracer /
 * TreeAnnotator writers in `ts/io/writers.ts` consume MCMC-TRACE output, which
 * belongs to a run, not to a static import); the "export golden" here is the
 * manifest JSON round-tripping byte-stably and re-parsing to the same options.
 */
import { describe, it, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import { parseBeastXML } from '../io/beast-xml';
import { beastToBuilderConfig } from '../io/beast-import';
import { validateComposition, buildRunManifest, RunManifest } from '../evolbrew/manifest-builder';
import { allPlugins } from '../plugin-registry-index';
import { OPTION_SPECS, OptionSpec, optionSpecsFor } from '../options-spec';
import { PluginDescriptor } from '../plugin-registry';

const EXAMPLE_DIR = path.join(__dirname, '..', '..', 'doc', 'examples', 'beast');
const PLUGINS = allPlugins();

/** All fixture XML basenames in the library (sorted, stable). */
function fixtureXmls(): string[] {
    return fs.readdirSync(EXAMPLE_DIR).filter(f => f.endsWith('.xml')).sort();
}

/** Extract the long-flag token (`--foo`) from a commander/plugin cliFlag string. */
function longFlagToken(cliFlag: string | undefined): string | undefined {
    if (!cliFlag) return undefined;
    const m = cliFlag.match(/--[A-Za-z0-9][A-Za-z0-9-]*/);
    return m ? m[0] : undefined;
}

// The flag → (plugin | mcmc-option) lookup — the SAME derivation `beastToBuilderConfig` uses, so a
// `.expected` flag maps to the exact activation/option the importer produces (no parallel list).
const pluginByFlag = new Map<string, PluginDescriptor>();
for (const p of PLUGINS) {
    const key = longFlagToken(p.cliFlag);
    if (key && !pluginByFlag.has(key)) pluginByFlag.set(key, p);   // first-wins: tree priors before clocks
}
const optionByFlag = new Map<string, OptionSpec>();
for (const s of OPTION_SPECS) {
    if (s.command !== 'mcmc') continue;
    const key = longFlagToken(s.cliFlag);
    if (key && !optionByFlag.has(key)) optionByFlag.set(key, s);
}

/** Is a built-manifest option value "present" (truthy — a set boolean or a supplied value)? */
function optionPresent(manifest: RunManifest, key: string): boolean {
    const v = manifest.options[key];
    return v !== undefined && v !== false && v !== '' && v !== null;
}

/** Does the converted config/manifest carry `flag` (positive assertion)? */
function flagPresent(config: { activePlugins: string[] }, manifest: RunManifest, flag: string): boolean {
    const plugin = pluginByFlag.get(flag);
    if (plugin) return config.activePlugins.includes(plugin.name);
    const opt = optionByFlag.get(flag);
    if (opt) return optionPresent(manifest, opt.key);
    return false;
}

/** One asserted flag from a `.expected` line: `--flag`, and whether it is a NOT (negative) assertion. */
interface AssertedFlag { flag: string; negative: boolean; }

/** Parse the `# Flags asserted by the test: …` line of a `.expected` file into asserted flags. */
function parseExpectedFlags(expectedPath: string): AssertedFlag[] {
    const text = fs.readFileSync(expectedPath, 'utf8');
    const line = text.split(/\r?\n/).find(l => /Flags asserted by the test:/i.test(l));
    if (!line) return [];
    const after = line.split(/Flags asserted by the test:/i)[1] ?? '';
    const out: AssertedFlag[] = [];
    for (const seg of after.split(',')) {
        const m = seg.match(/--[A-Za-z0-9][A-Za-z0-9-]*/);
        if (!m) continue;
        out.push({ flag: m[0], negative: /\bNOT\b/.test(seg) });
    }
    return out;
}

describe('BEAST fixture corpus — XML → BuilderConfig → validateComposition → RunManifest', () => {
    it.each(fixtureXmls())('%s: composes legally and builds a valid mcmc manifest', (name) => {
        const xml = fs.readFileSync(path.join(EXAMPLE_DIR, name), 'utf8');
        const conv = beastToBuilderConfig(parseBeastXML(xml));

        // (1) It composes legally through the SHARED gate (a real BEAST analysis funnels through the
        //     same validateComposition the dashboard / CLI / MCP use).  Every library fixture is a
        //     DOCUMENTED, supported analysis, so we assert OK (an expected-unsupported fixture would be
        //     opted out here by name — none currently).
        const gate = validateComposition(conv.config, PLUGINS);
        expect(gate.ok).toBe(true);

        // (2) It builds a valid mcmc manifest without throwing.
        const manifest = buildRunManifest(conv.config, PLUGINS);
        expect(manifest.command).toBe('mcmc');
        expect(manifest.manifestVersion).toBe(1);

        // (3) Only registered mcmc option keys appear (a stale/typo key would break `evolmoves launch`).
        const validKeys = new Set(optionSpecsFor('mcmc').map(s => s.key));
        for (const k of Object.keys(manifest.options)) {
            expect(validKeys.has(k)).toBe(true);
        }

        // (4) Unsupported constructs are SURFACED as data (never silently dropped).
        expect(Array.isArray(conv.unsupported)).toBe(true);
    });

    it.each(fixtureXmls())('%s: emitted flags match the paired .expected golden', (name) => {
        const expectedPath = path.join(EXAMPLE_DIR, name.replace(/\.xml$/, '.expected'));
        if (!fs.existsSync(expectedPath)) {
            // Every library fixture should have a golden; fail loudly if one is missing.
            throw new Error(`Missing .expected golden for ${name}`);
        }
        const xml = fs.readFileSync(path.join(EXAMPLE_DIR, name), 'utf8');
        const conv = beastToBuilderConfig(parseBeastXML(xml));
        const manifest = buildRunManifest(conv.config, PLUGINS);

        const asserts = parseExpectedFlags(expectedPath);
        expect(asserts.length).toBeGreaterThan(0);
        for (const a of asserts) {
            const present = flagPresent(conv.config, manifest, a.flag);
            // Sanity: the asserted flag must be a known plugin/option flag (else the golden is stale).
            expect(pluginByFlag.has(a.flag) || optionByFlag.has(a.flag)).toBe(true);
            if (a.negative) {
                expect(present).toBe(false);   // NOT --x
            } else {
                expect(present).toBe(true);    // --x
            }
        }
    });

    it.each(fixtureXmls())('%s: RunManifest export round-trips byte-stably + re-parses to the same options', (name) => {
        const xml = fs.readFileSync(path.join(EXAMPLE_DIR, name), 'utf8');
        const conv = beastToBuilderConfig(parseBeastXML(xml));
        const manifest = buildRunManifest(conv.config, PLUGINS);

        // Serialise → deserialise → re-serialise: JSON is the manifest's export format, so it must be
        // idempotent (byte-STABLE).  It is also STRUCTURE-lossless — the only value the JSON text can't
        // hold verbatim is a JS `Infinity` (→ `null`), which `coerceOption` recovers on read (the
        // documented Infinity→null footgun); every option KEY survives.
        const json1 = JSON.stringify(manifest, null, 2);
        const reparsed = JSON.parse(json1) as RunManifest;
        const json2 = JSON.stringify(reparsed, null, 2);
        expect(json2).toBe(json1);
        expect(reparsed.command).toBe('mcmc');
        expect(Object.keys(reparsed.options).sort()).toEqual(Object.keys(manifest.options).sort());
        // Every finite/string/bool value round-trips verbatim (only ±Infinity is lossy on disk).
        for (const [k, v] of Object.entries(manifest.options)) {
            if (typeof v === 'number' && !Number.isFinite(v)) continue;
            expect(reparsed.options[k]).toEqual(v);
        }
    });

    it('covers a coalescent + UCLN relaxed-clock combo (dated tips), distinct from the strict-clock fixtures', () => {
        // The (m) fixture fills the gap: a DEFAULT relaxed clock (not strict) on a dated constant coalescent.
        const conv = beastToBuilderConfig(parseBeastXML(
            fs.readFileSync(path.join(EXAMPLE_DIR, 'm-coalescent-relaxed-clock.xml'), 'utf8')));
        const manifest = buildRunManifest(conv.config, PLUGINS);
        expect(conv.config.activePlugins).toContain('constant-coalescent');
        expect(conv.config.activePlugins).toContain('gtr');
        // A relaxed clock must NOT become a strict clock.
        expect(manifest.options.strictClock).not.toBe(true);
        expect(manifest.options.timeTree).toBe(true);
        // Dated tips carried through.
        expect(conv.datesTSV).toBeDefined();
        expect(manifest.options.dates).toBeDefined();
    });
});
