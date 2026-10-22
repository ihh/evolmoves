/**
 * import-B2 gate: the native `__build-manifest <builder-config.json>` emits a RunManifest JSON that is
 * BYTE-FOR-BYTE equal to the TS `buildRunManifest(sameConfig, allPlugins())`.  This pins the whole
 * serialization layer — `buildManifestOptions` (validateSelection / M9 preset-alphabet / M10
 * requiresInput / the flag-activation loop / ownership-aware overlay / parse_options / drop-default
 * negation-booleans) + `buildRunManifest`'s top-level + `inputs`/`outputs` KEY ORDER.
 *
 * Byte-identity requires (a) serde_json built with `preserve_order` (Rust) + JS insertion-order
 * (TS) so the `options` + `inputs` keys land in the same sequence, and (b) the only non-reproducible
 * fields (`evolmovesVersion`/`gitSha`/`timestamp`) pinned to fixed values in the config itself — which
 * IS the required normalization (both tiers then stamp the same values).
 *
 * The TS side runs IN-PROCESS (`buildRunManifest` is browser-safe/pure), so no TS subprocess is spawned.
 */
import { describe, test, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { buildRunManifest, type BuilderConfig } from '../evolbrew/manifest-builder';
import { allPlugins } from '../plugin-registry-index';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');

function runNative(configPath: string): { status: number | null; stdout: string; stderr: string } {
  const r = spawnSync(NATIVE, ['--reproducible', '__build-manifest', configPath], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
  return { status: r.status, stdout: r.stdout ?? '', stderr: r.stderr ?? '' };
}
function tmp(name: string, body: string): string {
  const p = path.join(os.tmpdir(), `bm-${name}-${Date.now()}-${Math.random().toString(36).slice(2)}.json`);
  fs.writeFileSync(p, body);
  return p;
}

// The three non-reproducible fields, pinned identically in every config (the required normalization).
const STAMP = { evolmovesVersion: '9.9.9', gitSha: 'deadbeefcafe', timestamp: '2020-01-01T00:00:00.000Z' };

// A small inline Stockholm + a minimal model JSON, reused by the inline-data configs.
const STO = '# STOCKHOLM 1.0\n#=GF NH (A:0.1,B:0.1)R;\nA ACGT\nB ACGA\n//\n';
const MODEL = '{"alphabet":"ACGT","subrate":[[-3,1,1,1],[1,-3,1,1],[1,1,-3,1],[1,1,1,-3]]}';

const CASES: { label: string; config: BuilderConfig }[] = [
  {
    label: 'defaults-only (minimal path config)',
    config: { activePlugins: [], inputPath: '/abs/in.sto', outputPath: '/abs/out.sto', ...STAMP },
  },
  {
    label: 'GTR + gamma (factor plugin + direct int option)',
    config: {
      activePlugins: ['gtr'],
      optionValues: { gamma: '4' },
      inputPath: '/abs/in.sto',
      outputPath: '/abs/out.sto',
      tracePath: '/abs/trace.tsv',
      ...STAMP,
    },
  },
  {
    label: 'yule tree-prior (impliesTimeTree)',
    config: { activePlugins: ['yule-tree-prior'], inputPath: '/abs/in.sto', ...STAMP },
  },
  {
    label: 'inline inputData + modelData + leafAnnotationData (inputs key-order)',
    config: {
      activePlugins: [],
      inputData: STO,
      modelData: MODEL,
      leafAnnotationData: [{ feature: 'sampling.date', content: 'A\t2020.0\nB\t2021.0\n' }],
      outputPath: '/abs/out.sto',
      ...STAMP,
    },
  },
  {
    label: 'path inputs + modelPath + leafAnnotations (modelAbsPath before leafAnnotationAbsPaths)',
    config: {
      activePlugins: [],
      inputPath: '/abs/in.sto',
      modelPath: '/abs/model.json',
      leafAnnotations: [{ feature: 'sampling.date', path: '/abs/dates.tsv' }],
      outputPath: '/abs/out.sto',
      ...STAMP,
    },
  },
  {
    label: 'preset alphabet (dna) + substModel',
    config: {
      activePlugins: [],
      alphabet: 'dna',
      substModel: 'hky85',
      inputPath: '/abs/in.sto',
      ...STAMP,
    },
  },
];

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('import-B2: native __build-manifest == TS buildRunManifest (byte-for-byte)', () => {
  const plugins = allPlugins();
  for (const { label, config } of CASES) {
    test(`byte-identical: ${label}`, () => {
      const ts = JSON.stringify(buildRunManifest(config, plugins));
      const cfgPath = tmp('cfg', JSON.stringify(config));
      try {
        const n = runNative(cfgPath);
        expect(n.stderr).toBe('');
        expect(n.status).toBe(0);
        expect(n.stdout.trim()).toBe(ts);
      } finally {
        try { fs.unlinkSync(cfgPath); } catch { /* */ }
      }
    }, 120000);
  }
});
