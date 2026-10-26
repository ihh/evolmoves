/**
 * T2.3 — native `mcmc --sample-cat --weight-cat-profile-informed <w>` (CAT data-informed profile move, #146)
 * must produce output BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc …`.  The data-informed move
 * (CatProfileInformedOperator) proposes a class's equilibrium π' ~ Dir(n(π)) where n(π) is the exact
 * expected-occupancy pseudo-count (leaf-obs votes + the π-dependent root-marginal Felsenstein E-step over the
 * class's columns), accepted against the reverse-E-step firewall Hastings + the exact CAT likelihood/prior.
 * Opt-in (default weight 0 ⇒ not pooled ⇒ shipped CAT byte-identical); pooled AFTER profileSlide, BEFORE the
 * optional CAT-GTR rhoSlide.  FIXED-alignment (CAT disables align/topology).  Native→TS-CLI (both spawned).
 * Skips if the native binary isn't built.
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

// DNA-4 + protein-6 aligned (CAT is fixed-alignment ⇒ columns are the per-site z keys).  Modelless
// `--alphabet` path (both tiers accept it identically).
const FIXTURES: Array<{ name: string; alphabet: string; newick: string; rows: string[] }> = [
  { name: 'DNA-4', alphabet: 'dna', newick: '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);',
    rows: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'] },
  { name: 'protein-6', alphabet: 'protein', newick: '(((A:0.1,B:0.2):0.1,C:0.3):0.15,((D:0.2,E:0.1):0.1,F:0.25):0.2);',
    rows: ['A ACDEFGHIKL', 'B ACDEFGHIKM', 'C ACDEFGHIKN', 'D ACDEFGHIKP', 'E ACDEFGHIKQ', 'F ACDEFGHIKR'] },
];
const VARIANTS: Array<{ tag: string; flags: string[] }> = [
  // informed alongside the default random-walk profileSlide (both profile moves in the pool).
  { tag: 'informed+slide', flags: ['--sample-cat', '--weight-cat-profile-informed', '1'] },
  // informed-ONLY (profileSlide off) — proves the informed arm in isolation.
  { tag: 'informed-only', flags: ['--sample-cat', '--weight-cat-profile-informed', '1', '--weight-cat-profile', '0'] },
  // CAT-GTR: informed pooled BEFORE rhoSlide — proves the op-pool order holds with rhoSlide present.
  { tag: 'catgtr-informed', flags: ['--sample-cat', '--cat-gtr', '--weight-cat-profile-informed', '1'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T2.3 CAT data-informed profile: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-cpi-')); });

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
        if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[t2.3 native stderr ${tag}]`, n.stderr); }
        if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[t2.3 TS stderr ${tag}]`, t.stderr); }
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
        // eslint-disable-next-line no-console
        console.log(`[t2.3 ${fx.name}/${v.tag}] native==ts: ${nB === tB}`);
        expect(nB).toBe(tB);
      });
    }
  }
});
