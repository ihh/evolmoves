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

/**
 * import-A2: the GOLDEN CELL's own question, run through BOTH tiers.
 *
 * ⛔ WHY THIS EXISTS.  `rust/tests/golden/INDEX.json`'s `cli/import-sidecars` names import-A above as
 * its `gate_at_mint`, and the golden harness's rule is that a freeze must be a TRANSCRIPTION of
 * existing green differential evidence.  A completeness critic measured that import-A could not be
 * that evidence for two of the cell's four layers: it runs `import … -q`, which ZEROES stderr (1086 B
 * -> 0 B, measured) and it never reads stdout at all — while the cell's argv carries no `-q` and
 * freezes BOTH streams.  So `stdout.txt` (the layer the cell advertises as the end-to-end gate on
 * token-form certification) and `stderr.txt` rested on the mint's own run.
 *
 * ★ The argv is RENDERED FROM THE CELL rather than retyped, so "the gate asks the cell's question" is
 * true BY CONSTRUCTION instead of being a claim in a `cross_checks` string — which is how it came to
 * be false.  The needles likewise come from the cell's own `minted.ts_stderr_needles`, so this suite
 * re-verifies the recorded cross-tier evidence on every run; before it, nothing re-checked those
 * needles after the mint.
 */
const GOLDEN_ROOT = path.join(REPO, 'rust', 'tests', 'golden');
const GOLDEN_CELL_ID = 'cli/import-sidecars';
const goldenAvailable = fs.existsSync(NATIVE) && fs.existsSync(path.join(GOLDEN_ROOT, 'INDEX.json'));

(goldenAvailable ? describe : describe.skip)('import-A2: the golden cell cli/import-sidecars, both tiers', () => {
  const idx = JSON.parse(fs.readFileSync(path.join(GOLDEN_ROOT, 'INDEX.json'), 'utf-8'));
  const spec = (idx.cells as Array<Record<string, unknown>>).find(c => c.id === GOLDEN_CELL_ID);
  const cellPath = spec ? path.join(GOLDEN_ROOT, String(spec.file)) : '';
  const cell = spec ? JSON.parse(fs.readFileSync(cellPath, 'utf-8')) : undefined;

  test('the cell exists, freezes both process streams, and passes NO -q', () => {
    expect(spec).toBeDefined();
    const argv = spec!.argv as string[];
    // The premise import-A violates, asserted rather than assumed: a quiet run has no stderr to freeze.
    expect(argv).not.toContain('-q');
    expect(argv).not.toContain('--quiet');
    expect(spec!.layers as string[]).toEqual(expect.arrayContaining(['stdout.txt', 'stderr.txt']));
  });

  test("stdout is token-equal across tiers, and every recorded ts_stderr_needle is in BOTH stderrs", () => {
    const argv = spec!.argv as string[];
    const inputs = (spec!.inputs ?? []) as Array<{ token: string; file: string }>;
    const nd = tmpdir('golden-n'); const td = tmpdir('golden-t');
    // Render the cell's argv for one tier: {{in:…}} -> the content-addressed input, {{outdir}} -> a dir.
    const render = (dir: string) => argv.map(t => {
      if (t === '{{outdir}}') return path.join(dir, 'outdir');
      const m = /^\{\{in:(.+)\}\}$/.exec(t);
      if (m) {
        const ir = inputs.find(i => i.token === m[1]);
        expect(ir).toBeDefined();
        return path.join(GOLDEN_ROOT, ir!.file);
      }
      return t;
    });
    try {
      const nArgv = render(nd);
      const tArgv = render(td);
      // ⚠ The TS CLI's `import` takes the xml + flags WITHOUT the leading subcommand word (runTS adds
      // it), so drop argv[0] for that leg only.  Everything else is the cell's argv verbatim.
      expect(nArgv[0]).toBe('import');
      const n = runNative(nArgv);
      const t = runTS(tArgv.slice(1));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);

      // (a) stdout: `import` prints ONLY the manifest path, so the two legs differ by their out-dir BY
      //     CONSTRUCTION and are equal exactly in TOKEN form — the certification shape the cell uses.
      const tok = (text: string, dir: string) => text.split(path.join(dir, 'outdir')).join('{{outdir}}');
      expect(n.stdout.trim().length).toBeGreaterThan(0);
      expect(n.stdout).not.toBe(t.stdout);                               // raw differs: non-vacuity
      expect(tok(n.stdout, nd)).toBe(tok(t.stdout, td));                 // token form agrees
      expect(tok(n.stdout, nd)).toContain('{{outdir}}/manifest.json');

      // (b) stderr: NATIVE-ONLY as a layer (the two tiers word the file list differently — native
      //     absolute, TS `path.relative`), so the cross-tier evidence is the needle set the cell
      //     records.  Read from the cell, not retyped here.
      const needles = (cell.minted?.ts_stderr_needles ?? []) as string[];
      expect(needles.length).toBeGreaterThan(0);
      for (const needle of needles) {
        expect(n.stderr).toContain(needle);
        expect(t.stderr).toContain(needle);
      }
    } finally {
      fs.rmSync(nd, { recursive: true, force: true });
      fs.rmSync(td, { recursive: true, force: true });
    }
  }, 180000);
});
