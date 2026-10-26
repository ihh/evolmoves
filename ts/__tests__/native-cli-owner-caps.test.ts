/**
 * Cluster B/E/I — the substitution-owner capability surface of the native CLI.
 *
 * `rust/src/engine/move_classes.rs` now declares each owner's permitted align/topology moves as PURE DATA
 * (`OWNER_CAPS`), and the native CLI is responsible for reaching the engine only with configurations the
 * engine (and the TypeScript reference) can actually run.  This suite pins the three outcomes that used to
 * be wrong:
 *
 *  1. `--sample-site-omega` with the DEFAULT move weights used to reach the engine carrying the default
 *     reattachMtm / alignBranch / alignNode weights and raise a RAW PANIC (exit 101).  TS zeroes
 *     `FIXED_ALIGNMENT_DISABLED_MOVES` for it (`ts/run-analysis.ts`), so the native now forces the same
 *     zeroing and the run is BYTE-IDENTICAL to TS.
 *  2. `--sample-mutsel-sites` also panicked, but TS has NO disable block for it — TS RUNS the realign move
 *     and then dies on the pre-existing codon-realign kernel bug.  Silently zeroing would make the native
 *     produce a trajectory TS cannot, so it is refused BY NAME instead.
 *  3. `--time-tree` × the owner-of-both-factors terms (MixDom / summed-out-MSA).  The engine's old blanket
 *     `assert!(mode2.is_none())` refusals are deleted (it has outgrown them), but the TS reference still
 *     throws on those compositions ("the 'indel.ordering' slot is unset" / "the 'ancestral.sequences' slot
 *     is unset"), so the native refuses them at the CLI faithfulness boundary until TS is fixed.
 *
 * Every refusal is pinned on the stderr MESSAGE and on a CLEAN exit 1 — never on `status !== 0` alone.  An
 * exit code cannot say WHICH guard fired, and that exact circularity is how the (now retracted)
 * "codon-model slideNode defect" survived for a release.  Native spawned with `--reproducible` (Audit tier).
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const LG = path.join(__dirname, '__data__', 'lg.json');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

const CODON_NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');
const PROT_NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const PROT_ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');

const ready = fs.existsSync(NATIVE) && fs.existsSync(ECM) && fs.existsSync(LG);
(ready ? describe : describe.skip)(`owner capability surface [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  let codonIn: string;
  let protIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-caps-'));
    codonIn = path.join(dir, 'codon.sto');
    protIn = path.join(dir, 'prot.sto');
    fs.writeFileSync(codonIn, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
    fs.writeFileSync(protIn, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
  });

  // (1) The panic → parity fix.  DEFAULT move weights: no `--weight-*` overrides at all, which is exactly
  // the invocation that used to abort inside the engine.
  test('--sample-site-omega with DEFAULT move weights: native == TS byte-for-byte (was a raw engine panic)', () => {
    const flags = (o: string) => ['--input', codonIn, '-m', ECM, '--seed', '42', '--iterations', '20',
      '--sample-site-omega', '-o', o];
    const nOut = path.join(dir, 'so-n.sto');
    const tOut = path.join(dir, 'so-t.sto');
    const n = runNative(flags(nOut));
    const t = runTS(flags(tOut));
    if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[site-omega native]', n.stderr); }
    if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[site-omega TS]', t.stderr); }
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
    // ...and no panic text anywhere (a panic would have carried "panicked at").
    expect(n.stderr).not.toContain('panicked at');
  });

  // (2) The graceful-refusal fix.  TS does NOT zero these moves, so the native must refuse, not zero.
  test('--sample-mutsel-sites with DEFAULT move weights: clean named refusal, not a panic', () => {
    const r = runNative(['--input', codonIn, '-m', ECM, '--seed', '42', '--iterations', '20',
      '--sample-mutsel-sites', '2', '-o', path.join(dir, 'mss.sto')]);
    expect(r.status).toBe(1);                       // clean die(), not 101
    expect(r.stderr).not.toContain('panicked at');
    expect(r.stderr).toContain('--sample-mutsel-sites is FIXED-alignment');
    expect(r.stderr).toContain('deferred-by-name');
  });

  test('--sample-mutsel-sites with the align/topology moves zeroed: runs (the refusal is scoped to the moves)', () => {
    const zeroed = ['--weight-branch', '0', '--weight-node', '0', '--weight-align', '0',
      '--weight-spra-pendant-mtm', '0', '--weight-spr', '0', '--weight-spra', '0', '--weight-nni', '0',
      '--weight-nnia', '0', '--weight-slide-node', '0', '--weight-slide-node-align', '0',
      '--weight-batch-reattach', '0', '--weight-slice-branch', '0'];
    const r = runNative(['--input', codonIn, '-m', ECM, '--seed', '42', '--iterations', '20',
      '--sample-mutsel-sites', '2', '--weight-scale', '1', '--weight-slide', '1', ...zeroed,
      '-o', path.join(dir, 'mss-ok.sto')]);
    if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[mutsel-sites zeroed]', r.stderr); }
    expect(r.status).toBe(0);
  });

  // (3) Cluster E: the engine's blanket Mode-2 refusals are gone; the CLI refuses by name because the TS
  // REFERENCE throws.  Pin the TS throw too, so this test tells us the moment TS is fixed.
  for (const flag of ['--mixdom', '--sample-mixdom']) {
    test(`--time-tree ${flag}: native refuses by name (TS reference throws on the unseeded ordering slot)`, () => {
      const r = runNative(['--input', protIn, '-m', LG, '--seed', '13', '--iterations', '10',
        '--time-tree', flag, '-o', path.join(dir, `tt${flag}.sto`)]);
      expect(r.status).toBe(1);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).toContain("the 'indel.ordering' slot is unset");
      expect(r.stderr).toContain('Refused by name');
    });
  }

  test('--time-tree --summed-out-msa: native refuses by name (TS reference throws on the unseeded ancestral slot)', () => {
    const r = runNative(['--input', protIn, '-m', LG, '--seed', '13', '--iterations', '10',
      '--time-tree', '--summed-out-msa', '-o', path.join(dir, 'tt-so.sto')]);
    expect(r.status).toBe(1);
    expect(r.stderr).not.toContain('panicked at');
    expect(r.stderr).toContain("the 'ancestral.sequences' slot is unset");
    expect(r.stderr).toContain('Refused by name');
  });

  // The REASON for (3): pin the TS-side throw.  When TS stops throwing, this fails and the native refusal
  // above should be lifted + replaced by a byte-identity gate.
  test('TS reference still throws on --time-tree --mixdom (the blocker for a byte-identity gate)', () => {
    const t = runTS(['--input', protIn, '-m', LG, '--seed', '13', '--iterations', '10',
      '--time-tree', '--mixdom', '-o', path.join(dir, 'tt-md-ts.sto')]);
    expect(t.status).not.toBe(0);
    expect(t.stderr).toContain("'indel.ordering' slot is unset");
  });
});
