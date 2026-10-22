/**
 * CO-5 S37 — native `--adapt-weights` (+ --adapt-objective / --adapt-weights-interval / --adapt-weights-gain).
 * The §X4a/b/c diminishing-adaptation controller: periodically re-weight the active moves toward the largest
 * ESJD ('esjd') or share-balanced alignment-ESJD/topology-RF² ('mixed').  ★ The native CLI DEFAULT is
 * class_weight_topology=3, so --adapt-weights is the §X4c RAW-m_i/C-class path — main.rs emits the raw move
 * weight + class weight SEPARATELY in the adapt_json (reweighting the pre-multiplied effective weight would
 * ULP-desync selection: the L6 non-associativity landmine).  DNA ⇒ a full native-vs-TS byte gate.
 *
 * Fires at interval 40 over 140 iterations (3 adaptations) so the adapt run provably diverges from the
 * non-adapt default run after the first interval (both share the seed + initial weights up to iter 40).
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

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-5 S37 — native --adapt-weights (§X4c raw/class split) == TS', () => {
  let dir: string; let modelPath: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-adaptw-'));
    modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto'); fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });
  // 140 iters / interval 40 ⇒ adapts at 40/80/120 (N > interval); default class_weight_topology=3 ⇒ §X4c.
  const base = (o: string, extra: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '140', '-o', o, ...extra];
  const read = (o: string) => fs.readFileSync(o, 'utf-8');

  for (const obj of ['esjd', 'mixed']) {
    test(`--adapt-weights --adapt-objective ${obj}: native == TS byte-for-byte + non-vacuous`, () => {
      const nOut = path.join(dir, `n-${obj}.sto`); const tOut = path.join(dir, `t-${obj}.sto`); const def = path.join(dir, `def-${obj}.sto`);
      const flags = ['--adapt-weights', '--adapt-objective', obj, '--adapt-weights-interval', '40'];
      expect(runNative(base(nOut, flags)).status).toBe(0);
      expect(runTS(base(tOut, flags)).status).toBe(0);
      expect(runNative(base(def, [])).status).toBe(0); // the SAME chain without --adapt-weights
      const nB = read(nOut); const tB = read(tOut);
      // eslint-disable-next-line no-console
      console.log(`[adapt ${obj}] native==ts: ${nB === tB} | differs-from-non-adapt: ${nB !== read(def)}`);
      expect(nB).toBe(tB);                 // §X4c native == TS byte-for-byte (the raw/class split is correct)
      expect(nB).not.toBe(read(def));      // adaptation actually re-weighted (chains diverge after iter 40)
      expect(nB).toContain('# STOCKHOLM');
    });
  }

  test('--adapt-weights-gain is honored (a different gain gives a different trajectory, still == TS)', () => {
    const nHi = path.join(dir, 'n-hi.sto'); const tHi = path.join(dir, 't-hi.sto'); const nLo = path.join(dir, 'n-lo.sto');
    const hi = ['--adapt-weights', '--adapt-weights-interval', '40', '--adapt-weights-gain', '0.9'];
    const lo = ['--adapt-weights', '--adapt-weights-interval', '40', '--adapt-weights-gain', '0.05'];
    expect(runNative(base(nHi, hi)).status).toBe(0);
    expect(runTS(base(tHi, hi)).status).toBe(0);
    expect(runNative(base(nLo, lo)).status).toBe(0);
    expect(read(nHi)).toBe(read(tHi));       // native == TS at a non-default gain
    expect(read(nHi)).not.toBe(read(nLo));   // the gain bites (different diminishing-adaptation step)
  });

  test('--adapt-objective with an unknown value is refused (exit 1)', () => {
    const r = runNative(base(path.join(dir, 'x.sto'), ['--adapt-weights', '--adapt-objective', 'bogus']));
    expect(r.status).toBe(1);
    expect(r.stderr.toLowerCase()).toContain('adapt-objective');
  });

  test('absent --adapt-weights is byte-identical to a plain run (empty adapt_json)', () => {
    const noAdapt = path.join(dir, 'noadapt.sto'); const plain = path.join(dir, 'plain.sto');
    // --adapt-objective/-interval/-gain present but WITHOUT --adapt-weights ⇒ inert (empty adapt_json).
    expect(runNative(base(noAdapt, ['--adapt-objective', 'mixed', '--adapt-weights-interval', '40'])).status).toBe(0);
    expect(runNative(base(plain, [])).status).toBe(0);
    expect(read(noAdapt)).toBe(read(plain));
  });
});
