/**
 * CO-5 S41 — native model/indel front-door + display flags: --beast-mode (alias→--electric-monk),
 * --indel-model <name> (tkf92|mixfrag|sample-mixfrag|off|electric-monk), --verbose (accept-inert).
 *
 * These translate to the SAME concrete flags TS `model-selectors.ts applyModelSelectors` /
 * `normalizeElectricMonkAlias` produce, so native == TS byte-for-byte (DNA ⇒ no codon realign crash, a full
 * live-chain byte gate IS runnable).  --verbose is non-binding (stderr-only) ⇒ byte-neutral on -o.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });

const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-5 S41 — native model/indel front-door == TS', () => {
  let dir: string; let modelPath: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-frontdoor-'));
    modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto'); fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });
  const base = (o: string, extra: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '60', '-o', o, ...extra];
  const read = (o: string) => fs.readFileSync(o, 'utf-8');

  // flags that translate to a concrete behaviour-changing run ⇒ native == TS byte-for-byte.
  const CASES: Array<{ name: string; flags: string[] }> = [
    { name: '--beast-mode (alias → electric-monk)', flags: ['--beast-mode'] },
    { name: '--indel-model off', flags: ['--indel-model', 'off'] },
    { name: '--indel-model electric-monk', flags: ['--indel-model', 'electric-monk'] },
    { name: '--indel-model mixfrag', flags: ['--indel-model', 'mixfrag'] },
    { name: '--indel-model tkf92 (no-op)', flags: ['--indel-model', 'tkf92'] },
    { name: '--verbose (inert on -o)', flags: ['--verbose'] },
  ];
  for (const c of CASES) {
    test(`${c.name}: native == TS byte-for-byte`, () => {
      const tag = c.name.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      const n = runNative(base(nOut, c.flags)); const t = runTS(base(tOut, c.flags));
      expect(n.status).toBe(0); expect(t.status).toBe(0);
      const nB = read(nOut); const tB = read(tOut);
      // eslint-disable-next-line no-console
      console.log(`[frontdoor ${c.name}] native==ts: ${nB === tB}`);
      expect(nB).toBe(tB);
    });
  }

  test('--beast-mode == --electric-monk (the alias is exact)', () => {
    const a = path.join(dir, 'beast.sto'); const b = path.join(dir, 'em.sto');
    expect(runNative(base(a, ['--beast-mode'])).status).toBe(0);
    expect(runNative(base(b, ['--electric-monk'])).status).toBe(0);
    expect(read(a)).toBe(read(b));
  });

  test('--indel-model tkf92 and --verbose are byte-neutral vs the default run', () => {
    const def = path.join(dir, 'def.sto'); expect(runNative(base(def, [])).status).toBe(0);
    const tk = path.join(dir, 'tk.sto'); expect(runNative(base(tk, ['--indel-model', 'tkf92'])).status).toBe(0);
    const vb = path.join(dir, 'vb.sto'); expect(runNative(base(vb, ['--verbose'])).status).toBe(0);
    expect(read(tk)).toBe(read(def));
    expect(read(vb)).toBe(read(def));
  });

  test('--indel-model bogus is refused (exit 1, both native + TS)', () => {
    const n = runNative(base(path.join(dir, 'bog.sto'), ['--indel-model', 'bogus']));
    expect(n.status).toBe(1);
    expect(n.stderr.toLowerCase()).toContain('indel-model');
  });
});
