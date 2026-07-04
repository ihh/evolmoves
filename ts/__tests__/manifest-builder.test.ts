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
            inputPath: '/in.stk', modelPath: '/m.json',
        }, PLUGINS);
        expect(opts.bdsky).toBe(true);
        expect(opts.timeTree).toBe(true);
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

    // The base TKF92 indel is co-sampled via the "TKF92 (base indel)" Parameters group, which drives
    // the raw sampleIndel / weightIndel* options directly (no plugin selection). The 'indel-rates'
    // plugin path (below) still exists and produces the SAME options via the CLI/manifest route.
    it('the base-indel Parameters group drives --sample-indel + move weights via raw optionValues (no plugin)', () => {
        const o = buildManifestOptions({
            activePlugins: [],
            optionValues: { sampleIndel: true, weightIndelKappa: '1' },
            inputPath: '/a', alphabet: 'dna',
        }, PLUGINS);
        expect(o.sampleIndel).toBe(true);
        expect(o.weightIndelKappa).toBe(1);
    });
    it("the 'indel-rates' plugin emits --sample-indel with the κ/rate/r move weights", () => {
        const o = buildManifestOptions({ activePlugins: ['indel-rates'], inputPath: '/a', alphabet: 'dna' }, PLUGINS);
        expect(o.sampleIndel).toBe(true);
        expect(o.weightIndelKappa).toBeGreaterThan(0);
        expect(o.weightIndelRate).toBeGreaterThan(0);
        expect(o.weightIndelR).toBeGreaterThan(0);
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
});
