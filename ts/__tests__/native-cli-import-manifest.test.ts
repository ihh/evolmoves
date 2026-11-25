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
import { GOLDEN_ROOT, loadCellSpec, renderCellArgv, toTokenForm } from './__test_helpers__/golden-cell-argv';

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

/**
 * import-B4 (W1-5): the GOLDEN CELL `cli/import-manifest`, with the provenance omitted AT SOURCE.
 *
 * ⛔ WHY THIS IS A SEPARATE DESCRIBE, and why import-B3 above cannot be this cell's evidence: B3
 * compares the manifest through `normalize()`, a FOUR-ENTRY REDACTION over the output of the thing
 * under test — the shape the endgame plan's §4.5 refuses BY NAME — and a redaction is BLIND to any
 * divergence in the field it rewrites.  MEASURED: `evolmovesVersion` is `1.0.0` natively and `0.0.0`
 * from the TS CLI (a live TS defect: `readEvolmovesVersion()` reads `package.json` via `__dirname`,
 * which does not exist under ESM, so every `npx tsx` manifest silently claims 0.0.0).  B3 rewrites
 * BOTH sides to `"<V>"` and passes.
 *
 * With `--no-provenance` there is nothing to redact: the three fields fall through to the builder's
 * own defaults on both tiers, so the only remaining difference is the out-dir — and substituting THAT
 * is lossless token-reverse substitution, not redaction (the token says which argv argument produced
 * the path, so a wrong or relative path still fails).  The assertion is therefore strictly stronger
 * than B3's.
 *
 * ★ The argv is RENDERED FROM THE CELL rather than retyped, so "the gate asks the cell's question"
 * cannot drift — the discipline adopted after the sibling cell's hand-written claim was found false.
 */
const goldenAvailable = fs.existsSync(NATIVE) && fs.existsSync(path.join(GOLDEN_ROOT, 'INDEX.json'));

(goldenAvailable ? describe : describe.skip)('import-B4: the golden cell cli/import-manifest', () => {
  const spec = loadCellSpec('cli/import-manifest');

  test("--no-provenance: the two tiers' manifest.json is byte-identical with ONLY the out-dir substituted", () => {
    expect(spec.argv).toContain('--no-provenance');
    const nd = tmpdir('golden-n'); const td = tmpdir('golden-t');
    try {
      // ★ ONE shared renderer (`__test_helpers__/golden-cell-argv`), not a per-suite copy: two of these
      //   loops appeared within a day, and an adversarial review found them one commit after the same
      //   replica class had been killed on the Rust side.  The shared one also REFUSES an unknown
      //   token instead of passing it through as a literal.
      const nArgv = renderCellArgv(spec, nd);
      const tArgv = renderCellArgv(spec, td);
      expect(nArgv[0]).toBe('import');
      const n = runNative(nArgv);
      const t = runTS(tArgv.slice(1));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nm = fs.readFileSync(path.join(nd, 'outdir', 'manifest.json'), 'utf-8');
      const tm = fs.readFileSync(path.join(td, 'outdir', 'manifest.json'), 'utf-8');
      // ⚠ NON-VACUITY: the raw bytes DIFFER (each tier wrote its own out-dir), so an accidentally
      //    equal comparison cannot be what makes this pass.
      expect(nm).not.toBe(tm);
      expect(toTokenForm(nm, spec, nd)).toBe(toTokenForm(tm, spec, td));
      // ...and the provenance really is omitted rather than normalised away: these are the frozen
      // cell's own W1-5 instruments, asserted here against a LIVE run of both tiers.
      // ⚠ `evolmovesVersion` is ASYMMETRIC and the assertion is kept anyway, with its limit stated: the
      //    reference writes "0.0.0" with AND without the flag (`readEvolmovesVersion()` resolves
      //    package.json via `__dirname`, which does not exist under ESM — the live TS defect in the
      //    plan's W6.B register), so on the TS leg that one line passes whether or not TS honours the
      //    flag for that field.  It still asserts the NATIVE omission, and the sibling test below is
      //    what holds BOTH tiers to stamping when the flag is absent.  An adversarial review named the
      //    asymmetry; recording it beats quietly dropping a third of the loop.
      for (const field of ['"evolmovesVersion": "0.0.0"', '"gitSha": null', '"timestamp": ""']) {
        expect(nm).toContain(field);
        expect(tm).toContain(field);
      }
    } finally {
      fs.rmSync(nd, { recursive: true, force: true });
      fs.rmSync(td, { recursive: true, force: true });
    }
  }, 180000);

  test('WITHOUT the flag BOTH tiers stamp a wall clock, so the flag is load-bearing on both legs', () => {
    const nd = tmpdir('stamp-n');
    const td = tmpdir('stamp-t');
    try {
      const xmlPath = path.join(GOLDEN_ROOT, spec.inputs![0].file);
      const n = runNative(['import', xmlPath, '-o', path.join(nd, 'outdir'), '-q']);
      const t = runTS([xmlPath, '-o', path.join(td, 'outdir'), '-q']);
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      // ⚠ BOTH legs, not just the native one.  An earlier version of this test ran only the native
      // tier while its NAME said "both tiers" — so a TS-side regression that made the omission
      // UNCONDITIONAL would have left the whole suite green (the B4 comparison above passes when both
      // tiers omit, by construction).  An adversarial review caught it.  The flag has to be
      // load-bearing on the leg that CERTIFIES the cell, which is the reference leg.
      for (const [label, dir] of [['native', nd], ['reference', td]] as Array<[string, string]>) {
        const m = fs.readFileSync(path.join(dir, 'outdir', 'manifest.json'), 'utf-8');
        expect(m).toMatch(/"timestamp": "\d{4}-\d{2}-\d{2}T/);
        expect(m).not.toContain('"timestamp": ""');
        expect(label).toBeTruthy();
      }
    } finally {
      fs.rmSync(nd, { recursive: true, force: true });
      fs.rmSync(td, { recursive: true, force: true });
    }
  }, 180000);
});
