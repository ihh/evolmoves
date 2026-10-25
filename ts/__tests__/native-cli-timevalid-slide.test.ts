/**
 * T1.1 (--weight-timevalid-slide / --weight-timevalid-slide-mtm) — native `mcmc --time-tree` with the dated
 * Mode-2 topology movers (engine codes 54/55, §29 Inc-16) must produce output BYTE-IDENTICAL to
 * `npx tsx ts/cli/evolmoves.ts mcmc`.  The engine already had the moves; the native CLI never wired the two
 * flags, so a native `--time-tree` run was needlessly fixed-topology.  The native CLI injects the
 * CLASS-WEIGHTED (× C_topology, matching TS `wTVS = weight · classWeightOf('timeValidSlide')`) weights into
 * the derived Mode2Wire; the engine enforces the UCLN-required guard.  Both tiers spawned via --alphabet
 * (the modelless path).  Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

// All UCLN (the default clock) — timeValidSlide/-Mtm require a relaxed clock (they resample per-branch rates).
const CASES: Array<{ tag: string; flags: string[]; dated?: boolean }> = [
  { tag: 'single-try (UCLN)', flags: ['--weight-timevalid-slide', '1'] },
  { tag: 'MTM (UCLN)', flags: ['--weight-timevalid-slide-mtm', '1'] },
  { tag: 'both single+MTM', flags: ['--weight-timevalid-slide', '1', '--weight-timevalid-slide-mtm', '1'] },
  { tag: 'single-try + class-weight-topology 2', flags: ['--weight-timevalid-slide', '1', '--class-weight-topology', '2'] },
  { tag: 'MTM serial (dated)', flags: ['--weight-timevalid-slide-mtm', '1'], dated: true },
];

const DATES = 'A\t2020\nB\t2019\nC\t2018\nD\t2021\n';

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T1.1 timevalid-slide: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string; let datesF: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-tvs-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
    datesF = path.join(dir, 'dates.tsv'); fs.writeFileSync(datesF, DATES);
  });

  for (const c of CASES) {
    test(`${c.tag}: native == TS byte-for-byte`, () => {
      const tag = c.tag.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      const common = (o: string) => ['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '80',
        '--time-tree', ...(c.dated ? ['--dates', datesF] : []), '-o', o, ...c.flags];
      const n = runNative(common(nOut));
      const t = runTS(common(tOut));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[T1.1 ${c.tag}] native==ts: ${nB === tB}`);
      expect(nB).toBe(tB);
    });
  }

  test('--weight-timevalid-slide without --time-tree is refused (exit 1)', () => {
    const r = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '10',
      '--weight-timevalid-slide', '1', '-o', path.join(dir, 'refuse-no-tt.sto')]);
    expect(r.status).toBe(1);
    expect((r.stderr ?? '').toLowerCase()).toContain('timevalid');
  });

  test('--weight-timevalid-slide with --strict-clock is refused (exit 1; needs UCLN)', () => {
    const r = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '10',
      '--time-tree', '--strict-clock', '--weight-timevalid-slide', '1', '-o', path.join(dir, 'refuse-strict.sto')]);
    expect(r.status).toBe(1);
    expect((r.stderr ?? '').toLowerCase()).toContain('ucln');
  });
});
