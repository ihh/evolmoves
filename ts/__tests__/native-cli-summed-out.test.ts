/**
 * CO-5 S40 — native `--summed-out-msa` / `--summed-out-model`.  The summed-out-MSA target
 * π(H,anc) ∝ P_seq(seqs)·P(align|seqs) (CO-3; engine §CO3-chain gated 0.00e+0) rides the x5 channel
 * (summed_out_model 0 fixed-pairhmm / 1 tkf92-identity + w_resample_ancestral).  It OWNS both likelihood
 * factors ⇒ mutually exclusive with the other indel-factor owners; topology moves off, alignment +
 * branch-length + resampleAncestral on.  DNA ⇒ a full native-vs-TS byte gate (no codon realign crash).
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

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-5 S40 — native --summed-out-msa == TS', () => {
  let dir: string; let modelPath: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-summedout-'));
    modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto'); fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });
  const base = (o: string, extra: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '60', '-o', o, ...extra];
  const read = (o: string) => fs.readFileSync(o, 'utf-8');

  for (const model of ['fixed-pairhmm', 'tkf92-identity']) {
    test(`--summed-out-msa --summed-out-model ${model}: native == TS byte-for-byte`, () => {
      const tag = model.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      const n = runNative(base(nOut, ['--summed-out-msa', '--summed-out-model', model]));
      const t = runTS(base(tOut, ['--summed-out-msa', '--summed-out-model', model]));
      expect(n.status).toBe(0); expect(t.status).toBe(0);
      const nB = read(nOut); const tB = read(tOut);
      // eslint-disable-next-line no-console
      console.log(`[summed-out ${model}] native==ts: ${nB === tB}`);
      expect(nB).toBe(tB);
      expect(nB).toContain('# STOCKHOLM');
    });
  }

  test('--summed-out-msa (default fixed-pairhmm) is non-vacuous vs the base run + == TS', () => {
    const so = path.join(dir, 'so.sto'); const def = path.join(dir, 'def.sto'); const tso = path.join(dir, 'tso.sto');
    expect(runNative(base(so, ['--summed-out-msa'])).status).toBe(0);
    expect(runNative(base(def, [])).status).toBe(0);
    expect(runTS(base(tso, ['--summed-out-msa'])).status).toBe(0);
    expect(read(so)).not.toBe(read(def));   // the summed-out target actually changes the chain
    expect(read(so)).toBe(read(tso));
  });

  test('owns-both-factors exclusivity: --summed-out-msa + an indel owner is refused (exit 1)', () => {
    for (const owner of [['--mixfrag'], ['--sample-mixfrag'], ['--mixdom'], ['--sample-mixdom'], ['--electric-monk']]) {
      const r = runNative(base(path.join(dir, `x-${owner[0].replace(/\W+/g, '')}.sto`), ['--summed-out-msa', ...owner]));
      expect(r.status).toBe(1);
      expect(r.stderr.toLowerCase()).toContain('summed-out');
    }
  });

  test('--align-aux uniform is refused (deferred-by-name); bad --summed-out-model refused', () => {
    const u = runNative(base(path.join(dir, 'u.sto'), ['--summed-out-msa', '--align-aux', 'uniform']));
    expect(u.status).toBe(1);
    expect(u.stderr.toLowerCase()).toContain('uniform');
    const b = runNative(base(path.join(dir, 'b.sto'), ['--summed-out-msa', '--summed-out-model', 'bogus']));
    expect(b.status).toBe(1);
    expect(b.stderr.toLowerCase()).toContain('summed-out-model');
  });
});
