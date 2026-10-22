/**
 * CO-5 S40 — native `--weights <file>` (load calibrated cross-class shares).  The JSON
 * ({"classWeights":{topology,alignment,branchLength,param}}, as `calibrate-weights --emit-weights` writes)
 * sets the class shares; an explicit --class-weight-* always wins (file fills only the shares not passed) —
 * matching TS cli/evolmoves.ts:640-657 (`opts[flag] === undefined`).  DNA ⇒ a full native-vs-TS byte gate.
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
// A non-default calibrated weights file (topology != the default 3 ⇒ non-vacuous).
const WFILE = { classWeights: { topology: 2, alignment: 0.5, branchLength: 1.5, param: 0.8 } };

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-5 S40 — native --weights (calibrated class shares) == TS', () => {
  let dir: string; let modelPath: string; let stoIn: string; let wPath: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-weights-'));
    modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto'); fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
    wPath = path.join(dir, 'weights.json'); fs.writeFileSync(wPath, JSON.stringify(WFILE));
  });
  const base = (o: string, extra: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '60', '-o', o, ...extra];
  const read = (o: string) => fs.readFileSync(o, 'utf-8');

  test('--weights file: native == TS byte-for-byte + non-vacuous vs default', () => {
    const nOut = path.join(dir, 'n.sto'); const tOut = path.join(dir, 't.sto'); const def = path.join(dir, 'def.sto');
    expect(runNative(base(nOut, ['--weights', wPath])).status).toBe(0);
    expect(runTS(base(tOut, ['--weights', wPath])).status).toBe(0);
    expect(runNative(base(def, [])).status).toBe(0);
    const nB = read(nOut); const tB = read(tOut);
    // eslint-disable-next-line no-console
    console.log(`[weights-file] native==ts: ${nB === tB} | differs-from-default: ${nB !== read(def)}`);
    expect(nB).toBe(tB);
    expect(nB).not.toBe(read(def));   // the non-default shares actually bit (topology 2 vs default 3)
  });

  test('--weights file == the equivalent explicit --class-weight-* (file sets the shares)', () => {
    const fileOut = path.join(dir, 'wfile.sto'); const explOut = path.join(dir, 'wexpl.sto');
    expect(runNative(base(fileOut, ['--weights', wPath])).status).toBe(0);
    expect(runNative(base(explOut, ['--class-weight-topology', '2', '--class-weight-alignment', '0.5',
      '--class-weight-branch-length', '1.5', '--class-weight-param', '0.8'])).status).toBe(0);
    expect(read(fileOut)).toBe(read(explOut));
  });

  test('explicit --class-weight-* overrides the file (file fills only the unset shares)', () => {
    // file + explicit topology=5 ⇒ topology 5, the other three from the file.
    const mixOut = path.join(dir, 'wmix.sto'); const explOut = path.join(dir, 'wmixexpl.sto');
    expect(runNative(base(mixOut, ['--weights', wPath, '--class-weight-topology', '5'])).status).toBe(0);
    expect(runNative(base(explOut, ['--class-weight-topology', '5', '--class-weight-alignment', '0.5',
      '--class-weight-branch-length', '1.5', '--class-weight-param', '0.8'])).status).toBe(0);
    expect(read(mixOut)).toBe(read(explOut));
    // and it also matches TS with the same file+override (the precedence is identical).
    const tOut = path.join(dir, 'wmixts.sto');
    expect(runTS(base(tOut, ['--weights', wPath, '--class-weight-topology', '5'])).status).toBe(0);
    expect(read(mixOut)).toBe(read(tOut));
  });

  test('--weights on a missing file is refused (exit 1)', () => {
    const r = runNative(base(path.join(dir, 'x.sto'), ['--weights', path.join(dir, 'nope.json')]));
    expect(r.status).toBe(1);
    expect(r.stderr.toLowerCase()).toContain('weights');
  });
});
