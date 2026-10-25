/**
 * T1.3 (--auto-burn-in) — native `mcmc --auto-burn-in` detects the burn-in cut POST-HOC via the Geweke
 * stationarity test over the thinned logL trace and discards the pre-cut thinned records from --samples /
 * --trace (the chain is unchanged — a post-run slice), BYTE-IDENTICAL to `npx tsx mcmc --auto-burn-in`.
 * Port of ts/diagnostics.ts `autoBurnIn` (already in rust/src/analysis/trace_diag.rs) wired at the CLI.
 * Covers a cut==0 case (stationary trace) AND a cut>0 case (proves the slice actually drops records).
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

const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

// seed 11 / 120 iters / thinning 1 yields a NON-ZERO Geweke cut (53 of 120) — exercises the real slice;
// seed 42 / 200 / thinning 2 is stationary from the start (cut 0) — exercises the cut==0 path.
const CASES: Array<{ tag: string; flags: string[]; expectCut: 'zero' | 'nonzero' }> = [
  { tag: 'stationary (cut 0)', flags: ['--seed', '42', '--iterations', '200', '--thinning', '2'], expectCut: 'zero' },
  { tag: 'transient (cut>0)', flags: ['--seed', '11', '--iterations', '120', '--thinning', '1'], expectCut: 'nonzero' },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T1.3 --auto-burn-in: native == TS byte-for-byte [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-abi-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });

  const recs = (p: string) => (fs.readFileSync(p, 'utf-8').match(/\/\//g) ?? []).length;
  const rows = (p: string) => fs.readFileSync(p, 'utf-8').trimEnd().split('\n').length - 1; // minus header

  for (const c of CASES) {
    test(`${c.tag}: native --auto-burn-in --samples --trace == TS`, () => {
      const tag = c.tag.replace(/\W+/g, '_');
      const common = (sfx: string) => ['--input', stoIn, '--alphabet', 'dna', '-o', path.join(dir, `o-${sfx}-${tag}.sto`),
        '--samples', path.join(dir, `${sfx}-${tag}.samples`), '--trace', path.join(dir, `${sfx}-${tag}.trace`), ...c.flags];
      // With --auto-burn-in.
      const nAb = runNative([...common('n'), '--auto-burn-in']);
      const tAb = runTS([...common('t'), '--auto-burn-in']);
      expect(nAb.status).toBe(0);
      expect(tAb.status).toBe(0);
      const nS = fs.readFileSync(path.join(dir, `n-${tag}.samples`), 'utf-8');
      const tS = fs.readFileSync(path.join(dir, `t-${tag}.samples`), 'utf-8');
      const nT = fs.readFileSync(path.join(dir, `n-${tag}.trace`), 'utf-8');
      const tT = fs.readFileSync(path.join(dir, `t-${tag}.trace`), 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[T1.3 ${c.tag}] samples native==ts: ${nS === tS} (recs ${(nS.match(/\/\//g) ?? []).length}); trace native==ts: ${nT === tT}`);
      expect(nS).toBe(tS);
      expect(nT).toBe(tT);

      if (c.expectCut === 'nonzero') {
        // Non-vacuous: the cut actually drops records vs the same run WITHOUT --auto-burn-in.
        const nFull = runNative(common('nf'));
        expect(nFull.status).toBe(0);
        const fullRecs = recs(path.join(dir, 'nf-' + tag + '.samples'));
        const cutRecs = (nS.match(/\/\//g) ?? []).length;
        // eslint-disable-next-line no-console
        console.log(`[T1.3 ${c.tag}] NON-VACUOUS: cut ${cutRecs} < full ${fullRecs} samples records`);
        expect(cutRecs).toBeLessThan(fullRecs);
        // trace rows cut consistently with samples.
        expect(rows(path.join(dir, `n-${tag}.trace`))).toBe(cutRecs);
      }
    });
  }
});
