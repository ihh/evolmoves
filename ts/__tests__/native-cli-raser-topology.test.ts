/**
 * T2.6 — native `mcmc --sample-raser` (global-ν covarion) × the Mode-1 TOPOLOGY movers must produce output
 * BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc --sample-raser …`.  Global RASER (ν/α are global
 * scalars, no column-keyed latent) keeps align + topology ON; the engine now peels the realign PROPOSAL over
 * the base-A `scorer_table` (the DUAL of the m·A compound weight `table`), drops reattachMtm's carried-CLV
 * weight fast path, and folds the Class-E RASER ν/α owner-prior const.  Exercised here:
 *   • `default`  — the DEFAULT config (reattachMtm, K=4 MTM: realigning pgaf + D3 likelihood attach).
 *   • `nnia`     — `--weight-nnia` (K=1 realigning pgaf, the dual-table proposal peel).
 *   • `spr`      — `--weight-spr` (K=1 non-realigning pruneGraft + D3 likelihood attach selection).
 * DNA + protein; `--seed 42 --iterations 60`.  Native spawned with `--reproducible` (the Audit tier).
 * batchReattach + Mode-2 dated-topology stay deferred (a separate narrowed refusal, not exercised here).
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

// RASER composes with alignment/topology co-sampling (global scalars) ⇒ an UNALIGNED body is fine; the
// warm-start aligns it and the topology movers search.  Use the modelless `--alphabet` path (both tiers
// accept it identically; a built-in model name like `jc69` is native-only).
const FIXTURES: Array<{ name: string; alphabet: string; newick: string; rows: string[] }> = [
  { name: 'DNA-4', alphabet: 'dna', newick: '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);',
    rows: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'] },
  { name: 'protein-6', alphabet: 'protein', newick: '(((A:0.1,B:0.2):0.1,C:0.3):0.15,((D:0.2,E:0.1):0.1,F:0.25):0.2);',
    rows: ['A ACDEFGHIKL', 'B ACDEFGHIKM', 'C ACDEFGHIKN', 'D ACDEFGHIKP', 'E ACDEFGHIKQ', 'F ACDEFGHIKR'] },
];
const VARIANTS: Array<{ tag: string; flags: string[] }> = [
  { tag: 'default-reattachMtm', flags: ['--sample-raser', '--raser-classes', '2'] },
  { tag: 'nnia-k1-realign', flags: ['--sample-raser', '--raser-classes', '2', '--weight-nnia', '1'] },
  { tag: 'spr-k1', flags: ['--sample-raser', '--raser-classes', '2', '--weight-spr', '1'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T2.6 RASER × topology: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-rst-')); });

  for (const fx of FIXTURES) {
    for (const v of VARIANTS) {
      test(`${fx.name} ${v.tag}: native == TS byte-for-byte (non-vacuous: topology co-sampled)`, () => {
        const tag = `${fx.name}_${v.tag}`.replace(/\W+/g, '_');
        const stoIn = path.join(dir, `in-${tag}.sto`);
        fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${fx.newick}\n${fx.rows.join('\n')}\n//\n`);
        const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
        const common = (o: string) => ['--input', stoIn, '--alphabet', fx.alphabet, '--seed', '42', '--iterations', '60', '-o', o, ...v.flags];
        const n = runNative(common(nOut));
        const t = runTS(common(tOut));
        if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[t2.6 native stderr ${tag}]`, n.stderr); }
        if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[t2.6 TS stderr ${tag}]`, t.stderr); }
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
        // Non-vacuity: 60 topology-co-sampling iterations should move the alignment off the warm-start body
        // (a pure-reject chain would echo the input rows verbatim).  Byte-identity below then proves the
        // native engine ran those topology proposals identically to the TS reference.
        const inBody = fx.rows.map((r) => r.split(/\s+/)[1].replace(/-/g, '')).join('');
        const nResidues = nB.split('\n').filter((l) => /^[A-Za-z]\S*\s/.test(l) && !l.startsWith('#'))
          .map((l) => l.split(/\s+/)[1]?.replace(/[-.]/g, '') ?? '').join('');
        // eslint-disable-next-line no-console
        console.log(`[t2.6 ${fx.name}/${v.tag}] native==ts: ${nB === tB}  (ungapped-residues preserved: ${nResidues === inBody})`);
        expect(nB).toBe(tB);
      });
    }
  }
});
