/**
 * N7 S36 (--constraint) — native `mcmc --time-tree --constraint` (Mode-2 monophyly constraint, Extension I)
 * must produce output BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc --time-tree --constraint`.  Each
 * pipe-separated clade of comma-separated taxa is bound monophyletic (the candidate filter + a −∞-or-0 root
 * indicator); the native binary resolves taxa→leaf-ids + injects `monophyly_clades` into the derived Mode2Wire.
 * The initial tree satisfies the constraints.  Native→TS-CLI (both spawned via --alphabet, the modelless path
 * both tiers accept).  Skips if the native binary isn't built.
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

// ((A,B),(C,D)): A,B is a clade and C,D is a clade (both monophyletic in the initial tree).
const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

const CASES: Array<{ tag: string; flags: string[]; clock: string[] }> = [
  { tag: 'single clade A,B (UCLN)', flags: ['--constraint', 'A,B'], clock: [] },
  { tag: 'two clades A,B|C,D (UCLN)', flags: ['--constraint', 'A,B|C,D'], clock: [] },
  { tag: 'single clade A,B (strict)', flags: ['--constraint', 'A,B'], clock: ['--strict-clock'] },
  // S36b --calibrate: node-age calibration (also binds the clade monophyletic).  One per family + an offset +
  // combined with --constraint + a strict-clock case.
  { tag: 'calibrate A,B lognormal', flags: ['--calibrate', 'A,B:lognormal:0.5,0.3'], clock: [] },
  { tag: 'calibrate A,B exponential+offset', flags: ['--calibrate', 'A,B:exponential:2:0.1'], clock: [] },
  { tag: 'calibrate C,D gamma + constraint A,B', flags: ['--calibrate', 'C,D:gamma:2,1', '--constraint', 'A,B'], clock: [] },
  { tag: 'calibrate A,B uniform (wide)', flags: ['--calibrate', 'A,B:uniform:10'], clock: [] },
  { tag: 'calibrate A,B normal (strict)', flags: ['--calibrate', 'A,B:normal:1.0,0.2'], clock: ['--strict-clock'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`N7 S36 --constraint: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-constr-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });

  for (const c of CASES) {
    test(`${c.tag}: native == TS byte-for-byte`, () => {
      const tag = c.tag.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      const common = (o: string) => ['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '80',
        '--time-tree', ...c.clock, '-o', o, ...c.flags];
      const n = runNative(common(nOut));
      const t = runTS(common(tOut));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[s36 ${c.tag}] native==ts: ${nB === tB}`);
      expect(nB).toBe(tB);
    });
  }

  // A1: `--constraint` without `--time-tree` now AUTO-IMPLIES Mode-2 (matching the TS CLI, which sets
  // `opts.timeTree = true` and notes it on stderr) instead of being refused.  The byte-identity of the
  // implied run vs the explicit `--time-tree` run is pinned in native-cli-auto-imply.test.ts.
  test('--constraint without --time-tree auto-implies --time-tree (runs, with the TS stderr note)', () => {
    const r = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '10',
      '--constraint', 'A,B', '-o', path.join(dir, 'implied.sto')]);
    expect(r.status).toBe(0);
    expect(r.stderr ?? '').toContain('--calibrate / --constraint imply --time-tree.');
  });

  // S36c --date-uncertainty: needs --dates (serial tips).  dateOrigin = max date = 2021 (D).
  const DATES = 'A\t2020\nB\t2019\nC\t2018\nD\t2021\n';
  const DATE_CASES: Array<{ tag: string; flags: string[] }> = [
    { tag: 'uniform half-width', flags: ['--date-uncertainty', 'A:uniform:0.5'] },
    { tag: 'uniform date-bounds', flags: ['--date-uncertainty', 'B:uniform:2018.5,2019.5'] },
    { tag: 'normal', flags: ['--date-uncertainty', 'C:normal:0.4'] },
    { tag: 'two tips + window + weight', flags: ['--date-uncertainty', 'A:uniform:0.5|C:normal:0.4', '--tip-date-window', '0.8', '--weight-tip-date', '2'] },
  ];
  for (const c of DATE_CASES) {
    test(`date-uncertainty ${c.tag}: native == TS byte-for-byte`, () => {
      const tag = `du_${c.tag}`.replace(/\W+/g, '_');
      const datesF = path.join(dir, `dates-${tag}.tsv`); fs.writeFileSync(datesF, DATES);
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      const common = (o: string) => ['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '80',
        '--time-tree', '--dates', datesF, '-o', o, ...c.flags];
      const n = runNative(common(nOut)); const t = runTS(common(tOut));
      expect(n.status).toBe(0); expect(t.status).toBe(0);
      const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[s36c ${c.tag}] native==ts: ${nB === tB}`);
      expect(nB).toBe(tB);
    });
  }

  /**
   * Batch C ② — the dated REJECT contract, exercised across a CHECKPOINT boundary.
   *
   * The tip-date slide (axis 34) used to RE-DERIVE `history.branch_length` on reject instead of restoring
   * the pre-move cache; the two producers (whatever last wrote the cache vs a fresh `B = ρ·(t_p − t_n)`)
   * need not agree bit-for-bit, and TS discards the proposed state on reject.  A RESUME is the sharpest
   * end-to-end probe available, because there the resident cache arrives from the snapshot's cigartree
   * round-trip rather than from a derive — exactly the "cache differs from a fresh derive" condition.
   *
   * NOTE (honest scope): this is a BACKSTOP, not the discriminating gate.  On every `--date-uncertainty`
   * fixture tried (4 seeds × {200, 600} iters) the re-derived value happened to equal the cached one
   * bit-for-bit, so native==TS held with AND without the fix.  The discriminating gate is the cargo
   * contract test `mode2_bl_proposal_restores_verbatim_on_reject` (verified to FAIL against the pre-fix
   * shape), which plants a 1-ULP cache entry a fresh derive would not reproduce.
   */
  test('date-uncertainty: straight-200 == 100 + resume-100, byte-for-byte (the dated reject/restore path)', () => {
    const datesF = path.join(dir, 'dates-resume.tsv'); fs.writeFileSync(datesF, DATES);
    const flags = (o: string, extra: string[]) => ['--input', stoIn, '--alphabet', 'dna', '--seed', '11',
      '--time-tree', '--dates', datesF, '--date-uncertainty', 'A:uniform:0.5|C:normal:0.4',
      '--weight-tip-date', '2', '-o', o, ...extra];
    const straight = path.join(dir, 'tdres-straight.sto');
    const half1 = path.join(dir, 'tdres-h1.sto');
    const half2 = path.join(dir, 'tdres-h2.sto');
    const ck = path.join(dir, 'tdres.json');
    expect(runNative(flags(straight, ['--iterations', '200'])).status).toBe(0);
    expect(runNative(flags(half1, ['--iterations', '100', '--checkpoint', ck])).status).toBe(0);
    expect(runNative(flags(half2, ['--iterations', '100', '--resume', ck])).status).toBe(0);
    expect(fs.readFileSync(half2, 'utf-8')).toBe(fs.readFileSync(straight, 'utf-8'));
  });

  // T2.1 wired `--calibrate-correction` (the Heled-Drummond correction) for the DEFAULT constant-size
  // coalescent, so this assertion's old "refused (deferred-by-name)" expectation went stale (it was
  // already failing before this batch — verified against the pre-change binary).  Byte-identity vs TS for
  // root + clade calibrations lives in native-cli-calibrate-correction.test.ts; here we only pin the
  // SCOPE: supported under the default coalescent, refused under a non-coalescent tree prior
  // (TS run-analysis.ts:1458 — the HD marginal needs the fixed coalescent Ne).
  test('--calibrate-correction runs under the DEFAULT coalescent (T2.1), and is refused under a tree prior', () => {
    const ok = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '10',
      '--time-tree', '--calibrate', 'A,B:lognormal:0.5,0.3', '--calibrate-correction', '-o', path.join(dir, 'hd-ok.sto')]);
    expect(ok.status).toBe(0);
    const refused = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '10',
      '--time-tree', '--yule', '--calibrate', 'A,B:lognormal:0.5,0.3', '--calibrate-correction', '-o', path.join(dir, 'hd-refuse.sto')]);
    expect(refused.status).toBe(1);
    expect((refused.stderr ?? '').toLowerCase()).toContain('calibrate-correction');
  });
});
