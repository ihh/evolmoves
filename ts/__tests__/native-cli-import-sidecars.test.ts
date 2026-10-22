/**
 * import-A: the native `import <xml>` subcommand must emit the TIMESTAMP-FREE BEAST sidecars
 * (`input.sto` + `dates.tsv` + `trait.tsv`) BYTE-FOR-BYTE identical to the TS CLI, across the
 * `doc/examples/beast/*.xml` corpus.  (The timestamped `manifest.json` is import-B, deferred — it
 * embeds a wall-clock `timestamp`/`gitSha`, so it can't be byte-compared without normalization; the
 * sidecars are deterministic.)  The Rust BEAST XML parser is a port of the custom `ts/io/beast-xml.ts`
 * (no XML crate); the sidecar extraction ports the alignment→Stockholm + extractTipData half of
 * `beast-import.ts`.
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
  const p = path.join(os.tmpdir(), `imp-${tag}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.mkdirSync(p, { recursive: true });
  return p;
}

const maybe = fs.existsSync(NATIVE) && fs.existsSync(CORPUS) ? describe : describe.skip;

maybe('import-A: native BEAST sidecars == TS CLI byte-for-byte', () => {
  const xmls = fs.readdirSync(CORPUS).filter(f => f.endsWith('.xml')).sort();
  expect(xmls.length).toBeGreaterThan(0);

  for (const xml of xmls) {
    test(`${xml}: input.sto + dates.tsv + trait.tsv byte-identical`, () => {
      const xmlPath = path.join(CORPUS, xml);
      const nd = tmpdir('n'); const td = tmpdir('t');
      try {
        const n = runNative(['import', xmlPath, '-o', nd, '-q']);
        const t = runTS([xmlPath, '-o', td, '-q']);
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        // Compare every sidecar the TS CLI produced (the deterministic, timestamp-free artifacts).
        for (const f of ['input.sto', 'dates.tsv', 'trait.tsv']) {
          const tp = path.join(td, f);
          if (fs.existsSync(tp)) {
            const np = path.join(nd, f);
            expect(fs.existsSync(np)).toBe(true);
            expect(fs.readFileSync(np, 'utf-8')).toBe(fs.readFileSync(tp, 'utf-8'));
          }
        }
      } finally {
        fs.rmSync(nd, { recursive: true, force: true });
        fs.rmSync(td, { recursive: true, force: true });
      }
    }, 120000);
  }

  test('error contract: missing file + malformed (no root) both exit 1', () => {
    expect(runNative(['import', '/no/such/file.xml']).status).toBe(1);
    const bad = path.join(os.tmpdir(), `imp-bad-${Date.now()}.xml`);
    fs.writeFileSync(bad, 'not xml at all, no angle brackets');
    try {
      const n = runNative(['import', bad, '-o', tmpdir('bad')]);
      const t = runTS([bad, '-o', tmpdir('badt')]);
      expect(n.status).toBe(1);
      expect(t.status).toBe(1);
    } finally {
      fs.unlinkSync(bad);
    }
  }, 60000);
});
