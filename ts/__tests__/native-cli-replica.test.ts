/**
 * C2b: native `mcmc --replica` (replica-exchange MC³, serial swap loop) must produce a cold-rung output
 * BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc --replica` on the SAME input/seed/model/ladder.  The
 * TS CLI's default `--rung-concurrency 1` is the SERIAL path (buildRungSubConfig per rung with the positional
 * seed `seed + c·1_000_003 + totalIterDone·31`), which the native `run_replica_native` driver mirrors: K rungs
 * at the geometric ladder `hot^(c/(K-1))`, each inter-swap block a fresh `run_mcmc_native` on the carried
 * history at the rung's (T_sub, T_indel) [C2a two-axis tempering], adjacent swaps via MT(seed+0x99999) on the
 * two-axis untempered criterion, cold rung (c=0) = output.  Base-TKF92 v1 (the TS CLI default replica model).
 * Native→TS-CLI (both spawned).  Skips if the native binary isn't built.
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

// Reversible dense DNA model (uniform π + symmetric subrate ⇒ passes the §27c reversibility gate).
const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const FIXTURES: Array<{ name: string; newick: string; rows: string[] }> = [
  { name: 'DNA-4 (rooted-binary)', newick: '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);', rows: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'] },
  { name: 'DNA-6', newick: '(((A:0.1,B:0.2):0.1,C:0.3):0.15,((D:0.2,E:0.1):0.1,F:0.25):0.2);', rows: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC', 'E ACGTTCGTAC', 'F ACGAACGTAC'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`C2b native mcmc --replica cold-rung == tsx --replica [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let modelPath: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c2b-'));
    modelPath = path.join(dir, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL));
  });

  for (const fx of FIXTURES) {
    for (const [K, HOT, SWAP, SEED, N] of [[4, 4, 10, 42, 60], [2, 3, 20, 7, 80]] as const) {
      test(`${fx.name}: K=${K} hot=${HOT} swap=${SWAP} seed=${SEED} n=${N} — native cold-rung == tsx byte-for-byte`, () => {
        const tag = `${fx.name.replace(/\W+/g, '_')}_K${K}_s${SEED}`;
        const stoIn = path.join(dir, `in-${tag}.sto`);
        fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${fx.newick}\n${fx.rows.join('\n')}\n//\n`);
        const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
        const common = (o: string) => ['--input', stoIn, '-m', modelPath, '--seed', String(SEED),
          '--replica', '--rungs', String(K), '--hot-temp', String(HOT), '--swap-interval', String(SWAP),
          '--iterations', String(N), '-o', o];
        const n = runNative(common(nOut));
        const t = runTS([...common(tOut), '--rung-concurrency', '1']); // serial path (the default; explicit for clarity)
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
        // eslint-disable-next-line no-console
        console.log(`[c2b-replica ${fx.name} K=${K} s=${SEED}] native==ts: ${nB === tB} | cold tree: ${(nB.match(/#=GF NH (.*)/) ?? [])[1]?.slice(0, 50)}`);
        expect(nB).toBe(tB);
        expect(nB).toContain('# STOCKHOLM 1.0');
      });
    }
  }

  // CO-7: --replica now SUPPORTS the Folded sampled-param rungs (--gtr / --sample-indel / --sample-gy-omega /
  // --sample-raser / --sample-mutsel) AND the +Γ/+I rate mixture (see native-cli-replica-folded.test.ts).
  // Still-refused: Mode-2 (--time-tree), the per-column owner models, electric-monk, MixFrag, trait.
  // ⛔⛔ RE-BASELINED 2026-12-28 — this asserted `--replica --time-tree` still refuses, and that refusal
  //    was LIFTED on 2026-12-27.  ★ It was RED AT HEAD and nobody knew: the `native-cli` tier had NEVER
  //    COMPLETED ON MAIN (240 min serial against `cancel-in-progress`), and the first SHARDED run
  //    surfaced it along with two siblings.  The recorded rule, paid again: *a commit that lifts a
  //    refusal owes the tier that pins it*.
  //
  // ★ STRICTLY STRONGER than the refusal it replaces, and deliberately so: a bare `status === 0` would
  //   be satisfied by a port that ACCEPTED `--time-tree` under `--replica` and silently ignored it.  The
  //   cell therefore requires cross-tier BYTE-IDENTITY of `-o`, which a silent drop cannot produce.
  test('--replica --time-tree: PORTED 2026-12-27, now runs and agrees with the reference on -o', () => {
    const stoIn = path.join(dir, 'in-tt.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${FIXTURES[0].newick}\n${FIXTURES[0].rows.join('\n')}\n//\n`);
    const nOut = path.join(dir, 'tt-n.sto');
    const tOut = path.join(dir, 'tt-t.sto');
    const argv = (o: string) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--replica',
      '--time-tree', '--iterations', '20', '-o', o];
    const r = runNative(argv(nOut));
    expect(r.status).toBe(0);
    const t = runTS(argv(tOut));
    expect(t.status).toBe(0);
    // ⛔ NON-VACUITY: `cmp` on two missing files is the invalid-probe trap this estate has recorded
    //    four times — both runs must have WRITTEN before the comparison means anything.
    for (const f of [nOut, tOut]) {
      expect(fs.existsSync(f)).toBe(true);
      expect(fs.statSync(f).size).toBeGreaterThan(0);
    }
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
  }, 600_000);
});
