/**
 * A2: the native `mcmc --target-ess N` hands-free single-chain ESS auto-stop must byte-match `tsx
 * ts/cli/evolmoves.ts mcmc --target-ess N` — the chain BREAKS early once the post-burn-in trace ESS (see
 * `--ess-metric`) reaches N, via the §I1 R5a-2/R5b machinery already gated engine-vs-runMCMC.  This gate
 * confirms the native CLI wiring (flag → config → engine stop) produces the SAME final Stockholm as the TS
 * CLI (same stop iteration ⇒ same final history).  Uses `-m <dense.json>` so loadModel matches both tiers.
 * Skips cleanly if the native binary is not built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });

// Reversible dense DNA model (§27c-safe) with distinctive indel rates.
const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const NWK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'].join('\n');

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`A2 native mcmc --target-ess == TS CLI [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let modelPath: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-a2-'));
    modelPath = path.join(dir, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
  });

  // metric 'logL' (no sigs) + 'alignment' (DEFAULT — needs the sampled-history sigs for the stop).
  for (const metric of ['logL', 'alignment']) {
    test(`--target-ess 4 --ess-metric ${metric}: native -o == tsx -o byte-for-byte (early auto-stop)`, () => {
      const nOut = path.join(dir, `n-${metric}.sto`);
      const tOut = path.join(dir, `t-${metric}.sto`);
      // --thinning 1 so the sample count passes essMinSamples (50) within -n and the stop FIRES early
      // (~sample 60), making this NON-VACUOUS (thinning 10 ⇒ only 40 samples < 50 ⇒ never stops).
      const common = (o: string) => [
        '--input', stoIn, '-m', modelPath, '--iterations', '400', '--seed', '42', '--thinning', '1',
        '--target-ess', '4', '--ess-metric', metric, '--diagnostic-interval', '20', '-o', o,
      ];
      const n = runNative(common(nOut));
      const t = runTS(common(tOut));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nBytes = fs.readFileSync(nOut, 'utf-8');
      const tBytes = fs.readFileSync(tOut, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[a2 ${metric}] native==ts: ${nBytes === tBytes}`);
      expect(nBytes).toBe(tBytes);
      expect(nBytes).toContain('# STOCKHOLM 1.0');
      // NON-VACUITY: the early-stopped chain's final history differs from a full-400 run (the stop fired).
      const fullOut = path.join(dir, `full-${metric}.sto`);
      runNative(['--input', stoIn, '-m', modelPath, '--iterations', '400', '--seed', '42', '--thinning', '1', '-o', fullOut]);
      expect(fs.readFileSync(fullOut, 'utf-8')).not.toBe(nBytes);
    });
  }

  test('--ess-metric bogus: clean error (exit 1), not a panic', () => {
    const r = runNative(['--input', stoIn, '-m', modelPath, '--iterations', '20', '--seed', '1',
      '--target-ess', '5', '--ess-metric', 'nonsense', '-o', path.join(dir, 'x.sto')]);
    expect(r.status).not.toBe(0);
    expect((r.stderr ?? '').toLowerCase()).toContain('ess-metric');
  });
});
