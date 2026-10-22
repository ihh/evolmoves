/**
 * N7 S34 — native `mcmc --sample-raser-persite` (RASER per-site ν, engine #110) must produce output
 * BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc --sample-raser-persite`.  Per-column ν-class over a
 * FIXED grid of covarion compound generators (FUBAR pattern) + conjugate Dirichlet weights + the two Gibbs
 * ops; ANY alphabet; FIXED-alignment (disables all alignment + topology + sliceBranch, keeps treeScale/
 * branchSlide).  Native→TS-CLI (both spawned).  Skips if the native binary isn't built.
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

// DNA-4 (aligned; RASER-persite is fixed-alignment ⇒ columns are the per-site z keys).
// Use the modelless `--alphabet` path (both tiers accept it identically; `-m jc69` is a native-only built-in
// name that the TS CLI treats as a missing file).
const FIXTURES: Array<{ name: string; alphabet: string; newick: string; rows: string[] }> = [
  { name: 'DNA-4', alphabet: 'dna', newick: '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);',
    rows: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'] },
  { name: 'protein-6', alphabet: 'protein', newick: '(((A:0.1,B:0.2):0.1,C:0.3):0.15,((D:0.2,E:0.1):0.1,F:0.25):0.2);',
    rows: ['A ACDEFGHIKL', 'B ACDEFGHIKM', 'C ACDEFGHIKN', 'D ACDEFGHIKP', 'E ACDEFGHIKQ', 'F ACDEFGHIKR'] },
];
// grid/nu-grid/conc variants (default grid=4, explicit nu-grid, custom conc).
const VARIANTS: Array<{ tag: string; flags: string[] }> = [
  { tag: 'default-grid4', flags: ['--sample-raser-persite'] },
  { tag: 'grid3+conc2', flags: ['--sample-raser-persite', '--raser-persite-grid', '3', '--raser-persite-conc', '2'] },
  { tag: 'explicit-nu-grid', flags: ['--sample-raser-persite', '--raser-persite-nu-grid', '0,0.3,1.5'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`N7 S34 RASER per-site: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-rpst-')); });

  for (const fx of FIXTURES) {
    for (const v of VARIANTS) {
      test(`${fx.name} ${v.tag}: native == TS byte-for-byte`, () => {
        const tag = `${fx.name}_${v.tag}`.replace(/\W+/g, '_');
        const stoIn = path.join(dir, `in-${tag}.sto`);
        fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${fx.newick}\n${fx.rows.join('\n')}\n//\n`);
        const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
        const common = (o: string) => ['--input', stoIn, '--alphabet', fx.alphabet, '--seed', '42', '--iterations', '80', '-o', o, ...v.flags];
        const n = runNative(common(nOut));
        const t = runTS(common(tOut));
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
        // eslint-disable-next-line no-console
        console.log(`[s34 ${fx.name}/${v.tag}] native==ts: ${nB === tB}`);
        expect(nB).toBe(tB);
      });
    }
  }
});
