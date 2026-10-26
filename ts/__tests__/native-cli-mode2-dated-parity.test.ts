/**
 * Mode-2 dated+calibrated native-vs-TS byte-identity (ledger-audit tier).  The native binary at
 * `--reproducible` must produce a BYTE-IDENTICAL `-o` to `npx tsx mcmc` for a dated+calibrated constant-
 * coalescent chain across seeds + lengths.  This gate pins the regression fixed in the "Mode-2 dated reject
 * re-derive" canary: a rejected Mode-2 slide used to RE-DERIVE `history.branch_length` (`rate·(t_p−t_n)`),
 * which can differ by 1 ULP from the pre-move cache (left by a preceding align move) and flip a later
 * knife-edge accept — diverging from TS, which keeps the unchanged history's branchLength verbatim on reject.
 * seed=11/600 is the case that bit; the sweep guards the whole neighbourhood.  Skips if the binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 360000, cwd: REPO });

const NEWICK = '((A:0.1,B:0.2):0.1,(C:0.3,D:0.4):0.2);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`Mode-2 dated+calibrated: native == TS byte-for-byte [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string; let datesTsv: string;
  const base = (seed: number, iters: number, extra: string[]) => ['--input', stoIn, '--alphabet', 'dna',
    '--seed', String(seed), '--iterations', String(iters), '--time-tree', '--dates', datesTsv,
    '--calibrate', 'A,B,C,D:lognormal:1,0.5:0', ...extra];
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-m2dated-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
    datesTsv = path.join(dir, 'dates.tsv');
    fs.writeFileSync(datesTsv, 'A\t2020.0\nB\t2020.5\nC\t2021.0\nD\t2021.5\n');
  });

  // seed 11 / 600 iters = the case that bit (a rejected nodeHeightSlide after an align move); plus a few
  // others × 300/600 for neighbourhood coverage.  naive calibration AND the HD correction.
  const CASES: Array<[number, number, string[]]> = [
    [11, 600, []],
    [11, 600, ['--calibrate-correction']],
    [5, 600, []],
    [42, 300, []],
    [3, 600, ['--calibrate-correction']],
  ];
  for (const [seed, iters, extra] of CASES) {
    const tag = `seed${seed}/${iters}${extra.length ? ' +HD' : ''}`;
    test(`${tag}: native -o == TS -o`, () => {
      const sfx = `${seed}_${iters}_${extra.length}`;
      const nO = path.join(dir, `n-${sfx}.sto`); const tO = path.join(dir, `t-${sfx}.sto`);
      const n = runNative([...base(seed, iters, extra), '-o', nO]);
      const t = runTS([...base(seed, iters, extra), '-o', tO]);
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      expect(fs.readFileSync(nO, 'utf-8')).toBe(fs.readFileSync(tO, 'utf-8'));
    });
  }
});
