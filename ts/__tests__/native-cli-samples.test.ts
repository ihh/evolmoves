/**
 * T1.2 (--samples) — native `mcmc --samples` writes the thinned post-burn-in posterior trace as a
 * multi-record Stockholm with a `#=GF logL` per record (consumed by consensus-alignment / consensus-tree /
 * posterior-predictive), BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc --samples`.  v1 = FIXED-parameter
 * runs (the per-draw `#=GF param.<slot>` GFs for sampled-param runs are v2); sampled-param / dated-time-tree
 * runs are refused (exit 1), not silently written without the param GFs.  Skips if the native binary isn't built.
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

// Fixed-parameter runs (base TKF92 / modelless) — exercise thinning + post-burn-in slicing alignment.
const CASES: Array<{ tag: string; flags: string[] }> = [
  { tag: 'base', flags: [] },
  { tag: 'thinning 5', flags: ['--thinning', '5'] },
  { tag: 'burn-in 20', flags: ['--burn-in', '20'] },
  { tag: 'thinning 3 + burn-in 15', flags: ['--thinning', '3', '--burn-in', '15'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T1.2 --samples: native == TS byte-for-byte [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-samples-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });

  for (const c of CASES) {
    test(`${c.tag}: native --samples == TS --samples`, () => {
      const tag = c.tag.replace(/\W+/g, '_');
      const nS = path.join(dir, `n-${tag}.samples`); const tS = path.join(dir, `t-${tag}.samples`);
      const common = (s: string) => ['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '80',
        '-o', path.join(dir, `o-${tag}.sto`), '--samples', s, ...c.flags];
      const n = runNative(common(nS));
      const t = runTS(common(tS));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nB = fs.readFileSync(nS, 'utf-8'); const tB = fs.readFileSync(tS, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[T1.2 ${c.tag}] native==ts: ${nB === tB} (records n=${(nB.match(/\/\//g) ?? []).length} t=${(tB.match(/\/\//g) ?? []).length})`);
      expect(nB).toBe(tB);
    });
  }

  // v1 refuses sampled-param / dated runs (would need the per-draw param GFs).
  for (const [tag, flag] of [['--gtr', ['--gtr']], ['--sample-indel', ['--sample-indel']], ['--time-tree', ['--time-tree']]] as const) {
    test(`${tag} + --samples is refused (exit 1, v2 deferred)`, () => {
      const r = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '10',
        ...flag, '-o', path.join(dir, `ref-${tag}.sto`), '--samples', path.join(dir, `ref-${tag}.samples`)]);
      expect(r.status).toBe(1);
      expect((r.stderr ?? '').toLowerCase()).toContain('samples');
    });
  }
});
