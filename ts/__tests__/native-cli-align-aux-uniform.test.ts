/**
 * `--summed-out-msa --align-aux uniform` — ported 2026-12-23.
 *
 * ★ WHY THE PORT IS ONE SMALL FUNCTION.  The reference's two auxiliaries differ only in the
 * normalised nuisance factor `P(align | seqs)` that carries the explicit MSA without biasing the
 * sequence marginal.  `tkf92` is the model-based per-branch specific-path / joint-Forward
 * conditional — O(L²) per branch.  `uniform` is a CLOSED FORM
 * (`ts/alignment-auxiliary.ts logUniformMatchesAux`):
 *
 *     log q = −log(min(Lx,Ly)+1) − logBinom(Lx, m) − logBinom(Ly, m)
 *
 * depending on the alignment ONLY through its match count `m` and on the sequences only through
 * their LENGTHS — O(1) per branch.  It normalises to 1 over all monotone match sets, because there
 * are `C(Lx,m)·C(Ly,m)` alignments at match count `m`.
 *
 * ⚠ FIXTURE: protein-clean4, NOT test.stk.  `--summed-out-msa` is one of the three owners that trip
 * the EXTENDED-residue guard, and test.stk carries `*` internal-node placeholders — so every cut on
 * it refuses for a reason that has nothing to do with `--align-aux` (✔ measured: the DEFAULT
 * `--align-aux tkf92` control refuses identically on that fixture).
 */
import { spawnSync } from 'child_process';
import * as crypto from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');
const FIX = path.join(__dirname, '__data__', 'protein-clean4.stk');
const HAVE = fs.existsSync(NATIVE);
const d = HAVE ? describe : describe.skip;
const sha = (f: string) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex').slice(0, 16);

d('--summed-out-msa --align-aux uniform', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-aa-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  const run = (native: boolean, tag: string, extra: string[], n = '40', seed = '7') => {
    const out = path.join(dir, `${native ? 'rs' : 'ts'}_${tag}.sto`);
    const trc = path.join(dir, `${native ? 'rs' : 'ts'}_${tag}.tsv`);
    const argv = ['mcmc', '-i', FIX, '-m', LG, '-n', n, '-s', seed, '-o', out,
      '--trace', trc, '--thinning', '1', '--summed-out-msa', ...extra];
    const r = native
      ? spawnSync(NATIVE, ['--reproducible', ...argv], { encoding: 'utf-8', timeout: 300000, cwd: REPO })
      : spawnSync('npx', ['tsx', CLI, ...argv], { encoding: 'utf-8', timeout: 420000, cwd: REPO });
    return { r, out, trc };
  };

  it.each([
    ['fixed-pairhmm', '7'], ['fixed-pairhmm', '42'], ['tkf92-identity', '7'], ['tkf92-identity', '42'],
  ])('native == TS with --align-aux uniform × --summed-out-model %s (seed %s)', (model, seed) => {
    const tag = `u_${model}_${seed}`;
    const ts = run(false, tag, ['--align-aux', 'uniform', '--summed-out-model', model], '40', seed);
    const rs = run(true, tag, ['--align-aux', 'uniform', '--summed-out-model', model], '40', seed);
    expect(ts.r.status).toBe(0);
    expect(rs.r.status).toBe(0);
    expect(sha(rs.trc)).toBe(sha(ts.trc));
    expect(sha(rs.out)).toBe(sha(ts.out));
  }, 900000);

  it('the DEFAULT tkf92 auxiliary is unchanged by the port', () => {
    const ts = run(false, 'def', ['--align-aux', 'tkf92']);
    const rs = run(true, 'def', ['--align-aux', 'tkf92']);
    expect(ts.r.status).toBe(0);
    expect(rs.r.status).toBe(0);
    expect(sha(rs.trc)).toBe(sha(ts.trc));
    expect(sha(rs.out)).toBe(sha(ts.out));
  }, 900000);

  // ★★ NON-VACUITY, and it carries the whole gate: the two auxiliaries are different normalised
  //    measures over the SAME state space, so a chain that ignored `--align-aux` entirely would be
  //    byte-identical to the default — and every parity cell above would pass against a flag that
  //    does nothing.  ✔ MEASURED to differ on 10 of 10 cuts (3 seeds × 2 lengths + 4 model cuts).
  it('the two auxiliaries give DIFFERENT chains on BOTH tiers', () => {
    const tsU = run(false, 'nv_u', ['--align-aux', 'uniform']);
    const tsT = run(false, 'nv_t', ['--align-aux', 'tkf92']);
    const rsU = run(true, 'nv_u', ['--align-aux', 'uniform']);
    const rsT = run(true, 'nv_t', ['--align-aux', 'tkf92']);
    for (const x of [tsU, tsT, rsU, rsT]) expect(x.r.status).toBe(0);
    expect(sha(tsU.trc)).not.toBe(sha(tsT.trc));
    expect(sha(rsU.trc)).not.toBe(sha(rsT.trc));
  }, 900000);

  it('an unknown mode is refused by BOTH tiers on the same needle', () => {
    const ts = run(false, 'bad', ['--align-aux', 'banana']);
    const rs = run(true, 'bad', ['--align-aux', 'banana']);
    expect(ts.r.status).not.toBe(0);
    expect(rs.r.status).toBe(1);
    for (const e of [ts.r.stderr, rs.r.stderr]) expect(e).toMatch(/--align-aux must be/);
    // ★ And the native must no longer claim `uniform` is unported — a reader sent to port it would
    //   be sent to work that is done.
    expect(rs.r.stderr).not.toMatch(/not ported|deferred-by-name/);
  }, 600000);
});
