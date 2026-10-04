/**
 * manifest-builder.test.ts — the EvolBrew v1 UI→kernel contract.
 *
 * Unit guards on the pure builder, PLUS the load-bearing acceptance test: a builder-emitted
 * `manifest.json` runs unchanged via `evolmoves launch` and produces a coherent chain (execution-plan
 * Phase 1: "EvolBrew-emitted manifest → evolmoves launch → coherent chain").
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { spawnSync } from 'child_process';
import {
    buildRunManifest,
    buildManifestOptions,
    validateSelection,
    validateComposition,
    assertComposition,
} from '../evolbrew/manifest-builder';
import { allPlugins } from '../plugin-registry-index';

const PLUGINS = allPlugins();

const TEST_DATA = path.resolve(__dirname, '__data__');
const STK_FILE = path.join(TEST_DATA, 'test.stk');
const MODEL_FILE = path.join(TEST_DATA, 'lg.json');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function tmpFile(ext: string): string {
    return path.join(os.tmpdir(), `evolbrew-mb-${Date.now()}-${Math.random().toString(36).slice(2)}${ext}`);
}

describe('manifest-builder — pure logic', () => {
    it('turns on a boolean plugin flag and coerces option values via parseOptions', () => {
        const opts = buildManifestOptions({
            activePlugins: ['gtr'],
            optionValues: { iterations: '20', seed: '7' },
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS);
        expect(opts.gtr).toBe(true);
        expect(opts.iterations).toBe(20);       // int-coerced
        expect(opts.seed).toBe(7);
        expect(opts.input).toBe('/in.stk');
        expect(opts.model).toBe('/m.json');
        // A defaulted flag is carried with its coerced default.
        expect(opts.thinning).toBe(10);
        // `manifest` is never emitted into a run-config.
        expect('manifest' in opts).toBe(false);
    });

    it('implies --time-tree when a tree prior requires it', () => {
        const opts = buildManifestOptions({
            activePlugins: ['bdsky-tree-prior'],
            optionValues: { dates: '/dates.tsv' },   // (M10) bdsky is a serial prior — requires --dates
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS);
        expect(opts.bdsky).toBe(true);
        expect(opts.timeTree).toBe(true);
    });

    it('(M10) a serial tree prior requires the dates input (bdsky throws without --dates, builds with it)', () => {
        // Without --dates every tip is age 0 ⇒ a degenerate through-time-sampling run; the builder refuses.
        expect(() => buildManifestOptions({
            activePlugins: ['bdsky-tree-prior'],
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS)).toThrow(/requires.*dates|dates.*input/);
        // With --dates supplied it builds.
        const ok = buildManifestOptions({
            activePlugins: ['bdsky-tree-prior'],
            optionValues: { dates: '/dates.tsv' },
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS);
        expect(ok.bdsky).toBe(true);
        expect(ok.timeTree).toBe(true);
    });

    it('requires a value for a value-flag plugin (e.g. +Γ needs K)', () => {
        expect(() => buildManifestOptions({
            activePlugins: ['gamma-rate-mixture'],
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS)).toThrow(/value-flag/);
        // With the value supplied it succeeds and coerces to int.
        const ok = buildManifestOptions({
            activePlugins: ['gamma-rate-mixture'],
            optionValues: { gamma: '4' },
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS);
        expect(ok.gamma).toBe(4);
    });

    it('(M9) rejects an alphabet-restricted factor on the wrong alphabet, allows codon / unknown', () => {
        // goldman-yang carries alphabetKinds:['codon'] — 61-codon GY94 can't run on protein data.
        expect(() => buildManifestOptions({
            activePlugins: ['goldman-yang'], alphabet: 'protein', inputPath: '/in.stk',
        }, PLUGINS)).toThrow(/codon/);
        // codon alphabet is fine.
        expect(() => buildManifestOptions({
            activePlugins: ['goldman-yang'], alphabet: 'codon', inputPath: '/in.stk',
        }, PLUGINS)).not.toThrow();
        // Unknown alphabet (auto-detect: no alphabet, no model file) is allowed — the kernel validates
        // at run time; the generic rule errs toward showing/allowing a possibly-valid choice.
        expect(() => buildManifestOptions({
            activePlugins: ['goldman-yang'], inputPath: '/in.stk',
        }, PLUGINS)).not.toThrow();
    });

    it('an OPTIONAL-argument value-flag (--sample-mixfrag [file]) stands alone (no value required)', () => {
        // `[file]` is optional ("no argument ⇒ built-in defaults"), UNLIKE `<taxa>` — selecting it
        // without a value must build (flag → true), not throw.
        const opts = buildManifestOptions({
            activePlugins: ['mixfrag-sampled'],
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS);
        expect(opts.sampleMixfrag).toBe(true);
        // A supplied init-file value is still honoured.
        const withFile = buildManifestOptions({
            activePlugins: ['mixfrag-sampled'],
            optionValues: { sampleMixfrag: '/init.json' },
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS);
        expect(withFile.sampleMixfrag).toBe('/init.json');
    });

    it('the fixed/sampled collapse: MixFrag emits --mixfrag, or --sample-mixfrag when its toggle is on', () => {
        // Fixed model, sample toggle OFF → the fixed flag.
        const fixed = buildManifestOptions({
            activePlugins: ['mixfrag'],
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS);
        expect(fixed.mixfrag).toBe(true);
        expect(fixed.sampleMixfrag).toBeUndefined();
        // Same model, "sample its parameters" toggle ON (its sampledFlagKey) → the SAMPLED flag, and
        // the fixed flag is NOT also set (they share an exclusive group).
        const sampled = buildManifestOptions({
            activePlugins: ['mixfrag'],
            optionValues: { sampleMixfrag: true },
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS);
        expect(sampled.sampleMixfrag).toBe(true);
        expect(sampled.mixfrag).toBeUndefined();   // fixed flag not set (dropped)
    });

    it('rejects two plugins in the same exclusive group', () => {
        expect(() => validateSelection(['yule-tree-prior', 'bdsky-tree-prior'], PLUGINS)).toThrow(/tree-prior/);
        expect(() => validateSelection(['gtr', 'cat'], PLUGINS)).toThrow(/substitution-factor/);
        // A tree prior + a factor + a compositional term compose fine.
        expect(() => validateSelection(['bdsky-tree-prior', 'gtr', 'invariable-sites'], PLUGINS)).not.toThrow();
    });

    it('assembles a launch-shaped manifest (v1, mcmc, inputs/outputs)', () => {
        const m = buildRunManifest({
            activePlugins: ['gtr'],
            optionValues: { iterations: '5' },
            inputPath: '/abs/in.stk', modelPath: '/abs/m.json',
            outputPath: '/abs/out.stk',
            evolmovesVersion: '9.9.9', gitSha: null, timestamp: '',
        }, PLUGINS);
        expect(m.manifestVersion).toBe(1);
        expect(m.command).toBe('mcmc');
        expect(m.inputs.inputAbsPath).toBe('/abs/in.stk');
        expect(m.inputs.modelAbsPath).toBe('/abs/m.json');
        expect(m.outputs.outputAbsPath).toBe('/abs/out.stk');
        expect(m.outputs.traceAbsPath).toBe(null);
        expect(m.options.gtr).toBe(true);
    });

    // Inline (browser-entered) data → self-contained manifest: content is embedded in inputs.inputData /
    // modelData / leafAnnotationData rather than referenced by a run-machine path.
    it('embeds inline alignment content in inputs.inputData with NO path required', () => {
        const m = buildRunManifest({
            activePlugins: [],
            inputData: '# STOCKHOLM 1.0\nA ACGT\nB ACGA\n//\n',
            evolmovesVersion: '1.0.0', gitSha: null, timestamp: '',
        }, PLUGINS);
        expect(m.inputs.inputData).toBe('# STOCKHOLM 1.0\nA ACGT\nB ACGA\n//\n');
        // No path is required; the absolute path is an empty placeholder.
        expect(m.inputs.inputAbsPath).toBe('');
        // options.input is NOT set — launch materialises inputData to a temp file and supplies the path.
        expect('input' in m.options).toBe(false);
    });

    it('embeds inline model JSON in inputs.modelData and does NOT emit --model or --alphabet', () => {
        const m = buildRunManifest({
            activePlugins: [],
            inputPath: '/abs/in.stk',
            modelData: '{"alphabet":"acgt"}',
            alphabet: 'dna',   // ignored: a pasted model wins over a preset alphabet
            evolmovesVersion: '1.0.0', gitSha: null, timestamp: '',
        }, PLUGINS);
        expect(m.inputs.modelData).toBe('{"alphabet":"acgt"}');
        expect(m.inputs.modelAbsPath).toBe(null);
        expect('model' in m.options).toBe(false);
        expect('alphabet' in m.options).toBe(false);
    });

    it('carries inline tip-dates as a sampling.date leafAnnotationData entry', () => {
        const m = buildRunManifest({
            activePlugins: [],
            inputData: '# STOCKHOLM 1.0\nA ACGT\n//\n',
            leafAnnotationData: [{ feature: 'sampling.date', content: 'A\t2019.5\n' }],
            evolmovesVersion: '1.0.0', gitSha: null, timestamp: '',
        }, PLUGINS);
        expect(m.inputs.leafAnnotationData).toEqual([{ feature: 'sampling.date', content: 'A\t2019.5\n' }]);
    });

    it('requires SOME input alignment (a path or inline data), throwing when neither is given', () => {
        expect(() => buildRunManifest({
            activePlugins: [], evolmovesVersion: '1.0.0', gitSha: null, timestamp: '',
        } as never, PLUGINS)).toThrow(/input alignment is required/);
    });

    it('is deterministic: identical config → byte-identical manifest', () => {
        const cfg = {
            activePlugins: ['gtr', 'invariable-sites'],
            optionValues: { iterations: '10', seed: '3' },
            inputPath: '/a', modelPath: '/b', evolmovesVersion: '1.0.0', gitSha: 'x', timestamp: 'T',
        };
        expect(JSON.stringify(buildRunManifest(cfg, PLUGINS))).toBe(JSON.stringify(buildRunManifest(cfg, PLUGINS)));
    });

    // Substitution PROMOTE (base→parametric target): the UI activates gtr / goldman-yang, which the
    // builder maps to --gtr / --sample-gy-omega. gtr samples π by default (weightGtrFreq) with the
    // exchangeabilities opt-in off (weightGtrExch=0).
    it('promoting a base model to GTR emits --gtr (π sampled, exchangeabilities opt-in off)', () => {
        const o = buildManifestOptions({ activePlugins: ['gtr'], inputPath: '/a', alphabet: 'dna' }, PLUGINS);
        expect(o.gtr).toBe(true);
        expect(o.weightGtrFreq).toBe(1);
        expect(o.weightGtrExch).toBe(0);
    });
    it('promoting a codon base to Goldman-Yang emits --sample-gy-omega', () => {
        const o = buildManifestOptions({ activePlugins: ['goldman-yang'], inputPath: '/a', alphabet: 'codon' }, PLUGINS);
        expect(o.sampleGyOmega).toBe(true);
    });

    // (M1 reconcile, doc/archive/evolbrew-review-mechanisms.md) The base-TKF92-indel "Sample the indel
    // parameters" group now selects the 'indel-rates' plugin (so ownership emits its keys and deselect
    // drops them) rather than setting the raw sampleIndel option with no plugin. An ORPHAN raw
    // sampleIndel (owned by indel-rates, plugin NOT selected) is correctly dropped by M1 ownership.
    it('the base-indel group emits --sample-indel + move weights via the indel-rates plugin (M1 ownership)', () => {
        const o = buildManifestOptions({
            activePlugins: ['indel-rates'],
            optionValues: { weightIndelKappa: '1' },
            inputPath: '/a', alphabet: 'dna',
        }, PLUGINS);
        expect(o.sampleIndel).toBe(true);
        expect(o.weightIndelKappa).toBe(1);
        // M1: an owned value with its plugin deselected no longer leaks into the manifest.
        const orphan = buildManifestOptions({
            activePlugins: [],
            optionValues: { sampleIndel: true, weightIndelKappa: '1' },
            inputPath: '/a', alphabet: 'dna',
        }, PLUGINS);
        expect(orphan.sampleIndel).not.toBe(true);
    });
    it("the 'indel-rates' plugin emits --sample-indel with the κ/rate/r move weights", () => {
        const o = buildManifestOptions({ activePlugins: ['indel-rates'], inputPath: '/a', alphabet: 'dna' }, PLUGINS);
        expect(o.sampleIndel).toBe(true);
        expect(o.weightIndelKappa).toBeGreaterThan(0);
        expect(o.weightIndelRate).toBeGreaterThan(0);
        expect(o.weightIndelR).toBeGreaterThan(0);
    });
});

// EvolBrew review-fix mechanisms (doc/archive/evolbrew-review-mechanisms.md): M1 ownership-aware
// emission, M2 declarative conflictsWith validation, M8 required-option validation.
describe('manifest-builder — review-fix mechanisms (M1/M2/M8)', () => {
    it('M1: a stale optValue for a NON-active plugin is dropped; an ACTIVE plugin owns its value', () => {
        // branchOmega is owned by the (deselected) branch-omega plugin → dropped; cat is the active model.
        const dropped = buildManifestOptions({
            activePlugins: ['cat'],
            optionValues: { branchOmega: 'A,B' },
            inputPath: '/a', modelPath: '/m.json',
        }, PLUGINS);
        expect(dropped.branchOmega).toBeUndefined();
        // The SAME key, with its owning plugin active, IS emitted.
        const kept = buildManifestOptions({
            activePlugins: ['branch-omega'],
            optionValues: { branchOmega: 'A,B' },
            inputPath: '/a', modelPath: '/m.json',
        }, PLUGINS);
        expect(kept.branchOmega).toBe('A,B');
    });

    it('M1: unowned/global option values (iterations, seed) always pass regardless of selection', () => {
        const o = buildManifestOptions({
            activePlugins: [],
            optionValues: { iterations: '13', seed: '5' },
            inputPath: '/a',
        }, PLUGINS);
        expect(o.iterations).toBe(13);
        expect(o.seed).toBe(5);
    });

    it('M2: validateSelection rejects a declared conflictsWith combo (c-mixture + invariable-sites)', () => {
        expect(() => validateSelection(['c-mixture', 'invariable-sites'], PLUGINS)).toThrow(/conflictsWith|mutually exclusive/);
        expect(() => validateSelection(['c-mixture', 'gamma-rate-mixture'], PLUGINS)).toThrow(/conflictsWith|mutually exclusive/);
        // c-mixture composes fine with a tree prior + a clock (no declared conflict).
        expect(() => validateSelection(['c-mixture', 'yule-tree-prior'], PLUGINS)).not.toThrow();
    });

    it('M8: an active plugin missing a required option throws a clear, named error', () => {
        // MASCO needs --masco-deme-data; without it the build must fail (not silently emit a broken run).
        expect(() => buildManifestOptions({
            activePlugins: ['masco-tree-prior'],
            inputPath: '/a',
        }, PLUGINS)).toThrow(/masco-deme-data|mascoDemeData/);
        // With the required file supplied it builds.
        const ok = buildManifestOptions({
            activePlugins: ['masco-tree-prior'],
            optionValues: { mascoDemeData: '/demes.tsv' },
            inputPath: '/a',
        }, PLUGINS);
        expect(ok.mascoDemeData).toBe('/demes.tsv');
        expect(ok.timeTree).toBe(true);
    });
});

// The bespoke EvolBrew "Trees" panel emits, from the SAME activePlugins/optionValues, exactly one of
// three tree-prior states: free branch lengths (uniform | exponential), or a dated tree prior (which
// implies --time-tree) with a molecular clock. These pin the manifest contract for each.
describe('manifest-builder — Trees panel contract (tree-prior / branch-length / clock)', () => {
    it('free + uniform branch lengths (no tree-prior plugin) stays Mode-1: timeTree not enabled, no blPriorRate', () => {
        const o = buildManifestOptions({ activePlugins: [], inputPath: '/a' }, PLUGINS);
        // timeTree is a boolean flag, so the builder carries it as `false` (Mode-1) rather than
        // omitting it; the contract is only that it is NOT enabled (Mode-2 off).
        expect(o.timeTree).not.toBe(true);
        expect(o.blPriorRate).toBeUndefined();
    });

    it('free + exponential branch lengths emits blPriorRate (coerced) and does NOT enable timeTree', () => {
        const o = buildManifestOptions({
            activePlugins: ['exponential-branch-length'],
            optionValues: { blPriorRate: '0.5' },
            inputPath: '/a',
        }, PLUGINS);
        expect(o.blPriorRate).toBe(0.5);
        // The Exp branch-length prior is a Mode-1 regulariser — it must NOT imply a time-tree.
        expect(o.timeTree).not.toBe(true);
    });

    it('a dated tree prior (Yule) implies timeTree', () => {
        const o = buildManifestOptions({ activePlugins: ['yule-tree-prior'], inputPath: '/a' }, PLUGINS);
        expect(o.timeTree).toBe(true);
    });

    it('dated + strict-clock and dated + ucln-clock both imply timeTree (strict is currently a manifest no-op)', () => {
        const strict = buildManifestOptions({ activePlugins: ['yule-tree-prior', 'strict-clock'], inputPath: '/a' }, PLUGINS);
        expect(strict.timeTree).toBe(true);
        const ucln = buildManifestOptions({ activePlugins: ['yule-tree-prior', 'ucln-clock'], inputPath: '/a' }, PLUGINS);
        expect(ucln.timeTree).toBe(true);
    });
});

// S2.2 — the single composition legality gate.  `validateComposition` is the PURE two-form core
// (never throws for a legality violation; returns coded violations); `assertComposition` is the
// fail-loud wrapper the builder enforces.  It COMPOSES the previously-scattered config-expressible
// validators (exclusive-group, conflictsWith, requiresGroup, alphabet, requiresInput, requiredOption).
describe('manifest-builder — validateComposition / assertComposition (S2.2)', () => {
    it('a legal composition is {ok:true} with no violations, and assertComposition does not throw', () => {
        const cfg = { activePlugins: ['bdsky-tree-prior', 'gtr', 'invariable-sites'], optionValues: { dates: '/d.tsv' }, inputPath: '/a' };
        const r = validateComposition(cfg, PLUGINS);
        expect(r.ok).toBe(true);
        expect(r.violations).toEqual([]);
        expect(() => assertComposition(cfg, PLUGINS)).not.toThrow();
    });

    it('exclusive-group clash → ok:false, code exclusive-group; assertComposition throws', () => {
        const cfg = { activePlugins: ['yule-tree-prior', 'bdsky-tree-prior'], inputPath: '/a' };
        const r = validateComposition(cfg, PLUGINS);
        expect(r.ok).toBe(false);
        expect(r.violations.map((v) => v.code)).toContain('exclusive-group');
        expect(r.violations.find((v) => v.code === 'exclusive-group')!.message).toMatch(/tree-prior/);
        expect(() => assertComposition(cfg, PLUGINS)).toThrow(/not legal|tree-prior/);
    });

    it('conflictsWith clash → ok:false, code conflicts-with', () => {
        const cfg = { activePlugins: ['c-mixture', 'invariable-sites'], inputPath: '/a' };
        const r = validateComposition(cfg, PLUGINS);
        expect(r.ok).toBe(false);
        expect(r.violations.map((v) => v.code)).toContain('conflicts-with');
        expect(() => assertComposition(cfg, PLUGINS)).toThrow(/mutually exclusive|conflictsWith/);
    });

    // #90B — every factor-OVERRIDE substitution owner single-classes a rate mixture in TS (its subOverride
    // ignores params.sub, where +Γ/+I fold as a blocky matrix), so composing it with --gamma / --invariable
    // diverges from the engine (which folds the mixture).  The combo is REFUSED at both tiers via
    // conflictsWith (bit-identical: both error at composition time).  GTR — the one RESIDENT owner that
    // folds +Γ correctly — is NOT in this set and keeps composing with +Γ/+I.
    it('#90B — override substitution owners × +Γ/+I are all refused (conflicts-with)', () => {
        const OVERRIDE_OWNERS = ['goldman-yang', 'codon-site-omega', 'raser', 'branch-omega', 'branch-site-omega',
            'mutsel', 'mutsel-sites', 'cat', 'partition-rate', 'mixdom', 'c-mixture'];
        for (const owner of OVERRIDE_OWNERS) {
            for (const mix of ['gamma-rate-mixture', 'invariable-sites']) {
                const r = validateComposition({ activePlugins: [owner, mix], alphabet: 'codon', inputPath: '/a' }, PLUGINS);
                expect(r.ok).toBe(false);
                expect(r.violations.map((v) => v.code)).toContain('conflicts-with');
            }
        }
        // GTR (resident owner) composes with +Γ/+I (folds the mixture into params.sub) — NOT refused.
        expect(validateComposition({ activePlugins: ['gtr', 'gamma-rate-mixture'], inputPath: '/a' }, PLUGINS).violations.map((v) => v.code)).not.toContain('conflicts-with');
        expect(validateComposition({ activePlugins: ['gtr', 'invariable-sites'], inputPath: '/a' }, PLUGINS).violations.map((v) => v.code)).not.toContain('conflicts-with');
    });

    it('missing required option (M8) → ok:false, code missing-required-option (MASCO needs deme-data)', () => {
        const bad = { activePlugins: ['masco-tree-prior'], inputPath: '/a' };
        const r = validateComposition(bad, PLUGINS);
        expect(r.ok).toBe(false);
        expect(r.violations.map((v) => v.code)).toContain('missing-required-option');
        expect(r.violations.find((v) => v.code === 'missing-required-option')!.message).toMatch(/masco-deme-data|mascoDemeData/);
        // With the option supplied it is legal.
        expect(validateComposition({ ...bad, optionValues: { mascoDemeData: '/demes.tsv' } }, PLUGINS).ok).toBe(true);
    });

    it('missing required input (M10) → ok:false, code missing-required-input (serial bdsky needs dates)', () => {
        const r = validateComposition({ activePlugins: ['bdsky-tree-prior'], inputPath: '/a' }, PLUGINS);
        expect(r.ok).toBe(false);
        expect(r.violations.map((v) => v.code)).toContain('missing-required-input');
        expect(r.violations.find((v) => v.code === 'missing-required-input')!.message).toMatch(/dates/);
    });

    it('illegal alphabet combo (M9) → ok:false, code alphabet-mismatch (codon GY94 on protein)', () => {
        const r = validateComposition({ activePlugins: ['goldman-yang'], alphabet: 'protein', inputPath: '/a' }, PLUGINS);
        expect(r.ok).toBe(false);
        expect(r.violations.map((v) => v.code)).toContain('alphabet-mismatch');
        expect(r.violations.find((v) => v.code === 'alphabet-mismatch')!.message).toMatch(/codon/);
        // codon alphabet is legal.
        expect(validateComposition({ activePlugins: ['goldman-yang'], alphabet: 'codon', inputPath: '/a' }, PLUGINS).ok).toBe(true);
    });

    it('required-group (M5) → ok:false when a molecular clock has no active tree prior; legal with one', () => {
        const bad = validateComposition({ activePlugins: ['ucln-clock'], inputPath: '/a' }, PLUGINS);
        expect(bad.ok).toBe(false);
        expect(bad.violations.map((v) => v.code)).toContain('required-group');
        const ok = validateComposition({ activePlugins: ['yule-tree-prior', 'ucln-clock'], inputPath: '/a' }, PLUGINS);
        expect(ok.ok).toBe(true);
    });

    it('aggregates multiple violations; assertComposition lists them all', () => {
        // Two clashing tree priors AND a missing required input.
        const cfg = { activePlugins: ['yule-tree-prior', 'bdsky-tree-prior'], inputPath: '/a' };
        const r = validateComposition(cfg, PLUGINS);
        expect(r.violations.length).toBeGreaterThanOrEqual(2);
        let msg = '';
        try { assertComposition(cfg, PLUGINS); } catch (e) { msg = (e as Error).message; }
        expect(msg).toMatch(/exclusive-group/);
        expect(msg).toMatch(/missing-required-input/);
    });

    it('throws (not {ok:false}) on genuinely malformed input — an unknown plugin name', () => {
        expect(() => validateComposition({ activePlugins: ['no-such-plugin'], inputPath: '/a' }, PLUGINS)).toThrow(/unknown plugin/);
    });

    it('buildRunManifest enforces the gate: an illegal selection throws the aggregated error', () => {
        expect(() => buildRunManifest({
            activePlugins: ['yule-tree-prior', 'bdsky-tree-prior'],
            inputPath: '/a', evolmovesVersion: '1.0.0', gitSha: null, timestamp: '',
        }, PLUGINS)).toThrow(/not legal/);
    });
});

describe('manifest-builder — evolmoves launch round-trip', () => {
    it('a builder-emitted manifest runs unchanged via `evolmoves launch`', () => {
        const manifestFile = tmpFile('.manifest.json');
        const outputFile = tmpFile('.stk');
        try {
            const manifest = buildRunManifest({
                activePlugins: [],   // plain TKF92 base run — the simplest coherent chain
                optionValues: { iterations: '5', seed: '42', thinning: '5', quiet: true },
                inputPath: STK_FILE,
                modelPath: MODEL_FILE,
                outputPath: outputFile,
                evolmovesVersion: '0.0.0', gitSha: null,
                timestamp: new Date(0).toISOString(),
            }, PLUGINS);
            fs.writeFileSync(manifestFile, JSON.stringify(manifest, null, 2) + '\n');

            const r = spawnSync('npx', ['tsx', CLI, 'launch', manifestFile], {
                encoding: 'utf-8', timeout: 120000,
                cwd: path.resolve(__dirname, '..', '..'),
            });
            expect(r.status).toBe(0);
            expect(fs.existsSync(outputFile)).toBe(true);
            expect(fs.readFileSync(outputFile, 'utf-8')).toContain('# STOCKHOLM 1.0');
        } finally {
            for (const f of [manifestFile, outputFile]) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    }, 130000);

    // The load-bearing inline-data gate: a manifest carrying the alignment INLINE (inputs.inputData) must
    // run BYTE-IDENTICALLY to one pointing at a file with the SAME content (launch materialises the inline
    // blob to a temp file transparently — the run reads content, never the path).
    it('a manifest with inline inputData runs byte-identically to one pointing at a file with the same content', () => {
        const inlineManifest = tmpFile('.inline.manifest.json');
        const pathManifest = tmpFile('.path.manifest.json');
        const outInline = tmpFile('.inline.stk');
        const outPath = tmpFile('.path.stk');
        const files = [inlineManifest, pathManifest, outInline, outPath];
        try {
            const stkContent = fs.readFileSync(STK_FILE, 'utf-8');
            const commonOpts = { iterations: '8', seed: '123', thinning: '2', quiet: true };

            // (1) Inline: the alignment content is embedded in inputs.inputData (no inputPath).
            const inline = buildRunManifest({
                activePlugins: [], optionValues: commonOpts,
                inputData: stkContent, modelPath: MODEL_FILE, outputPath: outInline,
                evolmovesVersion: '0.0.0', gitSha: null, timestamp: new Date(0).toISOString(),
            }, PLUGINS);
            expect(inline.inputs.inputData).toBe(stkContent);
            expect(inline.inputs.inputAbsPath).toBe('');
            fs.writeFileSync(inlineManifest, JSON.stringify(inline, null, 2) + '\n');

            // (2) Path: the SAME content referenced by inputAbsPath.
            const viaPath = buildRunManifest({
                activePlugins: [], optionValues: commonOpts,
                inputPath: STK_FILE, modelPath: MODEL_FILE, outputPath: outPath,
                evolmovesVersion: '0.0.0', gitSha: null, timestamp: new Date(0).toISOString(),
            }, PLUGINS);
            expect(viaPath.inputs.inputData).toBeUndefined();
            fs.writeFileSync(pathManifest, JSON.stringify(viaPath, null, 2) + '\n');

            const cwd = path.resolve(__dirname, '..', '..');
            const r1 = spawnSync('npx', ['tsx', CLI, 'launch', inlineManifest], { encoding: 'utf-8', timeout: 120000, cwd });
            const r2 = spawnSync('npx', ['tsx', CLI, 'launch', pathManifest], { encoding: 'utf-8', timeout: 120000, cwd });
            expect(r1.status).toBe(0);
            expect(r2.status).toBe(0);
            expect(fs.existsSync(outInline)).toBe(true);
            expect(fs.existsSync(outPath)).toBe(true);
            // Byte-for-byte identical outputs — the materialisation is transparent.
            expect(fs.readFileSync(outInline, 'utf-8')).toBe(fs.readFileSync(outPath, 'utf-8'));
        } finally {
            for (const f of files) if (fs.existsSync(f)) fs.unlinkSync(f);
        }
    }, 180000);
});
