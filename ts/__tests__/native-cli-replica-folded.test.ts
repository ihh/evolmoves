/**
 * CO-7 — native `--replica` for the FOLDED sampled-param rungs (--sample-indel / --gtr / --sample-gy-omega /
 * --sample-raser / --sample-mutsel).  C2b (#131) shipped the base-TKF92 serial MC³; this extends it to carry
 * each rung's drifted FOLDED substitution/indel state across blocks + swaps (RungCarry = TS chainExtras[c];
 * C2a tempering is already correct for the Folded SubFactor).  Gate: the cold-rung Stockholm is native ==
 * `tsx evolmoves.ts mcmc --replica --rung-concurrency 1` BYTE-FOR-BYTE, with multiple swap blocks (so the
 * per-rung carry + swap-along is exercised) and the param actually DRIFTING (explicit sampling weights).
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

const DNA_MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const DNA_NWK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const DNA_ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];
const CODON_NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'];
// codon: treeScale+branchSlide + the ω/fitness slide ONLY (no align/topology ⇒ avoids the codon-realign bug).
const NOREALIGN = ['--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0',
  '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];
// Replica with 4 swap blocks (iterations 40 / swap-interval 10) so the per-rung carry + swap-along is exercised.
const REPLICA = ['--replica', '--rungs', '3', '--hot-temp', '3', '--swap-interval', '10', '--iterations', '40', '--seed', '42'];

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-7 — native --replica FOLDED sampled-param rungs == TS --rung-concurrency 1', () => {
  let dir: string; let dnaModel: string; let dnaSto: string; let codonSto: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-replica-folded-'));
    dnaModel = path.join(dir, 'dna.json'); fs.writeFileSync(dnaModel, JSON.stringify(DNA_MODEL));
    dnaSto = path.join(dir, 'dna.sto'); fs.writeFileSync(dnaSto, `# STOCKHOLM 1.0\n#=GF NH ${DNA_NWK}\n${DNA_ROWS.join('\n')}\n//\n`);
    codonSto = path.join(dir, 'codon.sto'); fs.writeFileSync(codonSto, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS.join('\n')}\n//\n`);
  });
  const read = (o: string) => fs.readFileSync(o, 'utf-8');

  // RASER (global ν) × topology is deferred-by-name in the engine ⇒ raser runs with topology OFF (align +
  // branch-length + ν slide only — the supported raser scope).
  const TOPO_OFF = ['--weight-spra-pendant-mtm', '0', '--weight-spr', '0', '--weight-nni', '0', '--weight-nnia', '0',
    '--weight-spra', '0', '--weight-slide-node', '0', '--weight-slide-node-align', '0', '--weight-batch-reattach', '0'];
  // Each family drifts its FOLDED param (explicit sampling weights) so the per-rung carry across blocks matters.
  const DNA_FAMILIES: Array<{ name: string; flags: string[] }> = [
    { name: '--gtr (freq+exch block-Gibbs)', flags: ['--gtr', '--weight-gtr-freq', '1', '--weight-gtr-exch', '1'] },
    { name: '--sample-indel (λ/μ/r slides)', flags: ['--sample-indel'] },
    { name: '--sample-raser (ν global, topology off)', flags: ['--sample-raser', ...TOPO_OFF] },
  ];
  for (const fam of DNA_FAMILIES) {
    test(`${fam.name}: native --replica == TS --rung-concurrency 1 (byte-for-byte cold rung)`, () => {
      const nOut = path.join(dir, `n-${fam.name.replace(/\W+/g, '_')}.sto`);
      const tOut = path.join(dir, `t-${fam.name.replace(/\W+/g, '_')}.sto`);
      const argsN = ['--input', dnaSto, '-m', dnaModel, ...REPLICA, ...fam.flags, '-o', nOut];
      const argsT = ['--input', dnaSto, '-m', dnaModel, ...REPLICA, '--rung-concurrency', '1', ...fam.flags, '-o', tOut];
      const n = runNative(argsN); const t = runTS(argsT);
      expect(n.status).toBe(0); expect(t.status).toBe(0);
      // eslint-disable-next-line no-console
      console.log(`[replica ${fam.name}] native==ts: ${read(nOut) === read(tOut)}`);
      expect(read(nOut)).toBe(read(tOut));
      expect(read(nOut)).toContain('# STOCKHOLM');
    });
  }

  // The folded rate mixture (+Γ/+I) composes with the DEFAULT move set (it's a rate mixture, not an owner);
  // the per-rung sub_mix [p_inv, gamma_alpha] carries across blocks + the α/p_inv sampleInitial draw is skipped
  // on resume (the CO-7 sampleInitial-skip guard) so each rung's mixture stays in lockstep with TS.
  const MIX_FAMILIES: Array<{ name: string; flags: string[] }> = [
    { name: '+Γ (--gamma 4)', flags: ['--gamma', '4'] },
    { name: '+I (--invariable)', flags: ['--invariable'] },
    { name: '+I+Γ (--gamma 4 --invariable)', flags: ['--gamma', '4', '--invariable'] },
  ];
  for (const fam of MIX_FAMILIES) {
    test(`${fam.name}: native --replica == TS --rung-concurrency 1 (byte-for-byte cold rung)`, () => {
      const nOut = path.join(dir, `nm-${fam.name.replace(/\W+/g, '_')}.sto`);
      const tOut = path.join(dir, `tm-${fam.name.replace(/\W+/g, '_')}.sto`);
      const argsN = ['--input', dnaSto, '-m', dnaModel, ...REPLICA, ...fam.flags, '-o', nOut];
      const argsT = ['--input', dnaSto, '-m', dnaModel, ...REPLICA, '--rung-concurrency', '1', ...fam.flags, '-o', tOut];
      const n = runNative(argsN); const t = runTS(argsT);
      expect(n.status).toBe(0); expect(t.status).toBe(0);
      // eslint-disable-next-line no-console
      console.log(`[replica ${fam.name}] native==ts: ${read(nOut) === read(tOut)}`);
      expect(read(nOut)).toBe(read(tOut));
    });
  }

  const CODON_FAMILIES: Array<{ name: string; flags: string[] }> = [
    { name: '--sample-gy-omega (ω)', flags: ['--sample-gy-omega'] },
    { name: '--sample-mutsel (fitness)', flags: ['--sample-mutsel'] },
  ];
  for (const fam of CODON_FAMILIES) {
    (fs.existsSync(ECM) ? test : test.skip)(`${fam.name}: native --replica == TS --rung-concurrency 1 (codon, no-realign)`, () => {
      const nOut = path.join(dir, `nc-${fam.name.replace(/\W+/g, '_')}.sto`);
      const tOut = path.join(dir, `tc-${fam.name.replace(/\W+/g, '_')}.sto`);
      const argsN = ['--input', codonSto, '-m', ECM, ...REPLICA, ...NOREALIGN, ...fam.flags, '-o', nOut];
      const argsT = ['--input', codonSto, '-m', ECM, ...REPLICA, '--rung-concurrency', '1', ...NOREALIGN, ...fam.flags, '-o', tOut];
      const n = runNative(argsN); const t = runTS(argsT);
      expect(n.status).toBe(0); expect(t.status).toBe(0);
      // eslint-disable-next-line no-console
      console.log(`[replica ${fam.name}] native==ts: ${read(nOut) === read(tOut)}`);
      expect(read(nOut)).toBe(read(tOut));
    });
  }

  // ⛔⛔ RE-BASELINED 2026-12-28, same class and same cause as its sibling in `native-cli-replica`:
  //    `--replica × --time-tree` was LIFTED on 2026-12-27 and this cell still asserted the refusal.
  //    Both were RED AT HEAD, found by the FIRST sharded `native-cli` run — the tier had never completed
  //    on main before.  ★ Re-based as a parity cell rather than deleted: a bare exit-0 check would pass
  //    for a port that accepted the flag and ignored it, so the assertion is cross-tier byte-identity.
  test('--time-tree Mode-2 rung: PORTED 2026-12-27, now runs and agrees with the reference on -o', () => {
    const nOut = path.join(dir, 'tt-n.sto');
    const tOut = path.join(dir, 'tt-t.sto');
    const argv = (o: string) => ['--input', dnaSto, '-m', dnaModel, ...REPLICA, '--time-tree', '-o', o];
    const n = runNative(argv(nOut));
    expect(n.status).toBe(0);
    const t = runTS(argv(tOut));
    expect(t.status).toBe(0);
    for (const f of [nOut, tOut]) {
      expect(fs.existsSync(f)).toBe(true);
      expect(fs.statSync(f).size).toBeGreaterThan(0);
    }
    expect(read(nOut)).toBe(read(tOut));
  }, 600_000);

  // T2.6 ENABLED --sample-raser × Mode-1 topology (reattachMtm/pruneGraft/nni/nniAlign/SPRA/slideNode),
  // so the DEFAULT move set now RUNS (this assertion used to expect the pre-T2.6 refusal).
  test('--sample-raser × Mode-1 topology (default moves) RUNS (post-T2.6)', () => {
    const r = runNative(['--input', dnaSto, '-m', dnaModel, '--seed', '42', '--iterations', '20', '--sample-raser', '-o', path.join(dir, 'y.sto')]);
    expect(r.status).toBe(0);
  });

  // ★ B3 step 2 — batchReattach is LIFTED (it used to be pinned here as a graceful die).  Both of the
  // panics that justified the refusal were the SAME obs-table crossing, at the two call sites Cluster D's
  // `PeelTables` newtype did not reach; giving `candidate_logits_for_host` / `score_dated_edge_exact` a
  // `ProposalSpace` made that a compile error.  Byte-identity + non-vacuity for the pair live in
  // `native-cli-raser-bmtr.test.ts`; here we only pin that it RUNS clean.
  test('--sample-raser × batchReattach RUNS (B3 step 2 lifted the refusal)', () => {
    const r = runNative(['--input', dnaSto, '-m', dnaModel, '--seed', '42', '--iterations', '20',
      '--sample-raser', '--weight-batch-reattach', '1', '-o', path.join(dir, 'y-bmtr.sto')]);
    if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[raser bmtr]', r.stderr); }
    expect(r.status).toBe(0);
    expect(r.stderr).not.toContain('panicked at');
  });

  // ★ RE-BASELINED from a refusal pin to a RUNS-CLEAN pin (B3 step 5) — the SECOND stale copy of this
  // pin (its sibling lives in `native-cli-owner-caps.test.ts`).  Mode-2 dated topology used to be refused
  // on a MEASURED one-ULP derived-branch-length difference vs TS; that residual was NOT RASER's — it
  // reproduces on a PLAIN `--time-tree` chain with no owner, because `time_valid_slide_move`'s accept arm
  // re-derived EVERY branch length from (times, rates) while TS re-derives none in Mode-2.  Fixed in the
  // engine, so NOTHING is refused for this owner any more.  Byte-identity + non-vacuity for the pair live
  // in `native-cli-dated-bl-derive.test.ts`; here we only pin that it RUNS clean.
  test('--sample-raser × Mode-2 dated topology RUNS (B3 step 5 lifted the refusal)', () => {
    const r = runNative(['--input', dnaSto, '-m', dnaModel, '--seed', '42', '--iterations', '20',
      '--sample-raser', '--time-tree', '-o', path.join(dir, 'y-dated.sto')]);
    if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[raser dated]', r.stderr); }
    expect(r.status).toBe(0);
    expect(r.stderr).not.toContain('panicked at');
    expect(r.stderr).not.toContain('deferred-by-name');
  });
});
