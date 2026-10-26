/**
 * The native `mcmc` FLAG SURFACE vs the TS CLI's.
 *
 * Ten TS `mcmc` flags were not defined on the native binary at all, so a copied TS command line died with
 * clap's `error: unexpected argument '--x' found` (exit 2) — which tells the user nothing about WHY.  The
 * native surface now covers them:
 *
 *  • IMPLEMENTED: `-q/--quiet` (suppress the informational `note:` lines — display-only, so the sampled
 *    chain and the `-o` output are byte-identical with and without it), and the TS BOOLEAN spelling of
 *    `--gpu` (TS's is a boolean `mcmc` flag; the native's is a 3-valued global, so a valueless `--gpu`
 *    now means `both` while `--gpu neither|felsenstein|both` keeps working).
 *  • PARSED-BUT-REFUSED BY NAME (exit 1, each naming what is missing): `--families`, `--family-workers`,
 *    `--shared-tree`, `--auto`, `--chains`, `--asdsf`, `--subst-model`, `--nn-log-trajectories`.
 *
 * `--json` is deliberately absent from both lists: TS `mcmc` has no `--json` option either, so
 * "unknown/unexpected argument" on both tiers is already the faithful answer — pinned below so a future
 * TS addition shows up here.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });

const NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');

// Each refused flag: its argv form and a distinctive fragment of the message it must produce.
const REFUSED: Array<{ argv: string[]; needle: string }> = [
  { argv: ['--families', 'other.sto'], needle: '--families (multi-family mode' },
  { argv: ['--family-workers', '2'], needle: '--family-workers only applies to --families' },
  { argv: ['--shared-tree'], needle: '--shared-tree only applies to --families' },
  { argv: ['--auto'], needle: '--auto (hands-free mode' },
  { argv: ['--chains', '4'], needle: '--chains sets the number of independent chains' },
  { argv: ['--asdsf', '0.01'], needle: '--asdsf sets the threshold' },
  { argv: ['--subst-model', 'gtr'], needle: '--subst-model (the high-level substitution-model front door)' },
  { argv: ['--nn-log-trajectories', 'traj.jsonl'], needle: '--nn-log-trajectories' },
];

const ready = fs.existsSync(NATIVE) && fs.existsSync(ECM);
(ready ? describe : describe.skip)(`native mcmc flag surface [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  let stoIn: string;
  const base = () => ['--input', stoIn, '-m', ECM, '--sample-gy-omega', '--seed', '42', '--iterations', '5'];
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-flags-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
  });

  for (const { argv, needle } of REFUSED) {
    test(`${argv[0]}: named refusal (exit 1), not a clap "unexpected argument" abort`, () => {
      const r = runNative([...base(), '-o', path.join(dir, `r${argv[0]}.sto`), ...argv]);
      expect(r.status).toBe(1);                                 // a clap abort is exit 2
      expect(r.stderr).not.toContain('unexpected argument');
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).toContain(needle);
      expect(r.stderr).toContain('deferred-by-name');
    });
  }

  test('-q/--quiet: accepted, suppresses the note: lines, and the -o output is byte-identical', () => {
    const loud = path.join(dir, 'loud.sto');
    const quiet = path.join(dir, 'quiet.sto');
    // --sample-site-omega emits the owner move-disable notes, so there is something to suppress.
    const flags = (o: string, extra: string[]) => ['--input', stoIn, '-m', ECM, '--sample-site-omega',
      '--seed', '42', '--iterations', '10', '-o', o, ...extra];
    const a = runNative(flags(loud, []));
    const b = runNative(flags(quiet, ['-q']));
    const c = runNative(flags(path.join(dir, 'quiet2.sto'), ['--quiet']));
    expect(a.status).toBe(0);
    expect(b.status).toBe(0);
    expect(c.status).toBe(0);
    expect(a.stderr).toContain('note:');          // loud run emits notes
    expect(b.stderr).not.toContain('note:');      // -q suppresses them
    expect(c.stderr).not.toContain('note:');      // --quiet too
    expect(fs.readFileSync(quiet, 'utf-8')).toBe(fs.readFileSync(loud, 'utf-8')); // display-only
  });

  test('--gpu accepts the TS BOOLEAN spelling (valueless) and the native 3-valued spelling', () => {
    // Valueless --gpu means `both`, so it must be REJECTED as contradictory with --reproducible —
    // proving it parsed as a GPU request rather than failing with "a value is required".
    const v = runNative([...base(), '-o', path.join(dir, 'gpu1.sto'), '--gpu']);
    expect(v.stderr).not.toContain('a value is required');
    expect(v.stderr).not.toContain('unexpected argument');
    expect(v.stderr).toContain('contradictory');
    // The native spelling is unaffected; `neither` is the default tier so the run proceeds.
    const n = spawnSync(NATIVE, ['mcmc', ...base(), '-o', path.join(dir, 'gpu2.sto'), '--gpu', 'neither'],
      { encoding: 'utf-8', timeout: 180000, cwd: REPO });
    if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[gpu neither]', n.stderr); }
    expect(n.status).toBe(0);
  });

  test('--json is unknown on BOTH tiers (nothing to port — TS mcmc has no --json either)', () => {
    const t = runTS([...base(), '-o', path.join(dir, 'json-ts.sto'), '--json']);
    expect(t.status).not.toBe(0);
    expect(t.stderr).toContain("unknown option '--json'");
    const n = runNative([...base(), '-o', path.join(dir, 'json-n.sto'), '--json']);
    expect(n.status).not.toBe(0);
  });
});
