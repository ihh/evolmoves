/**
 * import-B3: the native `import <xml>` subcommand writes a `manifest.json` BYTE-FOR-BYTE identical to
 * the TS `evolmoves import` CLI, across the `doc/examples/beast/*.xml` corpus — modulo the three
 * inherently non-reproducible fields (`evolmovesVersion`/`gitSha`/`timestamp`) and the absolute
 * out-dir prefix (each tier writes to its own temp dir), which are NORMALIZED to sentinels before the
 * comparison.  This pins the whole BEAST→BuilderConfig projection (beastToEvolMoves flag mapping +
 * beastToBuilderConfig) + validateComposition + buildRunManifest + the sidecar-path repointing + the
 * pretty-print (serde_json `to_string_pretty` == JS `JSON.stringify(_, null, 2)`).
 *
 * The timestamp-free sidecars (input.sto/dates.tsv/trait.tsv) are already pinned byte-for-byte by
 * native-cli-import-sidecars; this gate adds the manifest.
 */
import { describe, test, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const CORPUS = path.join(REPO, 'doc', 'examples', 'beast');

function runNative(args: string[]) {
  return spawnSync(NATIVE, ['--reproducible', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function runTS(args: string[]) {
  return spawnSync('npx', ['tsx', CLI, 'import', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function tmpdir(tag: string): string {
  const p = path.join(os.tmpdir(), `impm-${tag}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.mkdirSync(p, { recursive: true });
  return p;
}

/** Replace the (tier-specific) out-dir prefix + the three non-reproducible provenance fields with
 *  stable sentinels, so the REMAINING manifest bytes must match exactly. */
function normalize(text: string, outDir: string): string {
  let s = text.split(outDir).join('<OUT>');
  s = s.replace(/^(\s*"evolmovesVersion": ).*(,)$/m, '$1"<V>"$2');
  s = s.replace(/^(\s*"gitSha": ).*(,)$/m, '$1"<SHA>"$2');
  s = s.replace(/^(\s*"timestamp": ).*(,)$/m, '$1"<TS>"$2');
  return s;
}

const maybe = fs.existsSync(NATIVE) && fs.existsSync(CORPUS) ? describe : describe.skip;

maybe('import-B3: native BEAST manifest.json == TS CLI (normalized byte-for-byte)', () => {
  const xmls = fs.readdirSync(CORPUS).filter(f => f.endsWith('.xml')).sort();
  expect(xmls.length).toBeGreaterThan(0);

  for (const xml of xmls) {
    test(`${xml}: manifest.json byte-identical (out-dir + provenance normalized)`, () => {
      const xmlPath = path.join(CORPUS, xml);
      const nd = tmpdir('n'); const td = tmpdir('t');
      try {
        const n = runNative(['import', xmlPath, '-o', nd, '-q']);
        const t = runTS([xmlPath, '-o', td, '-q']);
        expect(t.status).toBe(0);
        expect(n.status).toBe(0);
        const np = path.join(nd, 'manifest.json');
        const tp = path.join(td, 'manifest.json');
        expect(fs.existsSync(tp)).toBe(true);
        expect(fs.existsSync(np)).toBe(true);
        const nm = normalize(fs.readFileSync(np, 'utf-8'), nd);
        const tm = normalize(fs.readFileSync(tp, 'utf-8'), td);
        expect(nm).toBe(tm);
      } finally {
        fs.rmSync(nd, { recursive: true, force: true });
        fs.rmSync(td, { recursive: true, force: true });
      }
    }, 120000);
  }
});
