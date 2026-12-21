/**
 * M3b `\secref{deferredpendant}` — native `mcmc --weight-batch-reattach N --bmtr-defer-pendant` must
 * produce output BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc …`.
 *
 * ⛔ A D-C CAPABILITY GAP THIS SUITE CLOSES: the reference runs the Rao-Blackwellised deferred-pendant
 * variant; until this landed the native refused the flag by name.
 *
 * ★ The variant scores each candidate by the pendant MARGINAL (`log Σ_φ target`) instead of one sampled
 * state path, then draws the pendant for the WINNER alone, after selection and OUTSIDE the acceptance.
 * Its correctness is the matched-reverse INVOLUTION, not weight-matching — `deferredWeight` and the
 * sampled-pendant estimate legitimately DIVERGE (the reference measures ~0.4 nat on gapped pendants).
 *
 * ⛔⛔ **A UNIFORM PERTURBATION OF THIS WEIGHT PROVES NOTHING, AND THAT IS MEASURED.**  The deferred
 * weight appears on BOTH sides of `log_a = log_zf − log_zr`, so a term scaled the same way everywhere
 * is very nearly COMMON-MODE.  ✔ MEASURED on this fixture against a pre-change binary (sha
 * `651062ca…` → `f6e6eccb…`, so the perturbation was demonstrably live): scaling `getLogForward` by
 * 1.05 — a ~1.25-nat shift per candidate — left BOTH `-o` and the full `--trace --thinning 1`
 * BYTE-IDENTICAL, as did dropping the `tkf92RootLengthLogProb(Lm)` correction entirely, even on a
 * gapped `--sample-indel` fixture where `Lm` demonstrably varies (0 / 11 / 14 / 15 / 16).
 * ⇒ what DOES bite is an ASYMMETRIC defect: swapping `tgt_fwd` and `tgt_home` moves the output, the
 * trace, and the acceptance 9/17 → 13/17 (over-accepting).  A gate here must be a CROSS-TIER byte
 * comparison, which is sensitive to the weight's absolute value, rather than a self-perturbation.
 *
 * ⚠ Non-vacuity is read off the native's `--move-stats` and CROSS-CHECKED against the reference's own
 * acceptance table, which does carry a `batchReattach` row — unlike `tkfdpTopology` (port-debt I-7).
 *
 * Native→TS-CLI, both spawned.  Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 420000, cwd: REPO });

const DNA = { name: 'DNA-5', alphabet: 'dna', newick: '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25,E:0.3);',
  rows: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC', 'E ACGTACGTAG'] };
const PROT = { name: 'protein-6', alphabet: 'protein', newick: '((A:0.1,B:0.2):0.1,(C:0.3,D:0.2):0.15,(E:0.1,F:0.25):0.2);',
  rows: ['A ACDEFGHIKL', 'B ACDEFGHIKM', 'C ACDEFGHIKN', 'D ACDEFGHIKP', 'E ACDEFGHIKQ', 'F ACDEFGHIKR'] };

type Fx = typeof DNA;
const CASES: Array<{ tag: string; fx: Fx; seed: string; iters: string; flags: string[] }> = [
  // The documented invocation.  `--bmtr-candidates` defaults to 32, which on these trees EXCEEDS the
  // candidate set ⇒ the EXHAUSTIVE regime (the external proposal `g` is inert, g-fold = 0).
  { tag: 'exhaustive', fx: DNA, seed: '42', iters: '60', flags: [] },
  // ⛔ N = 2 forces the SUBSAMPLED regime, where the branch-selection Hastings is DISTRIBUTED into each
  //    weight as the `g`-fold rather than added as a separate logAttach.  Without this cell the whole
  //    g-fold arm is untested, and it is the one piece that is BMTR's own rather than reattachMtm's.
  { tag: 'subsampled-n2', fx: DNA, seed: '42', iters: '60', flags: ['--bmtr-candidates', '2'] },
  // The `uniform` external: `g` all-zeros, so a different code path builds the logits.
  { tag: 'uniform-g', fx: DNA, seed: '42', iters: '60', flags: ['--bmtr-external', 'uniform'] },
  { tag: 'dna-seed7', fx: DNA, seed: '7', iters: '60', flags: [] },
  { tag: 'protein', fx: PROT, seed: '7', iters: '60', flags: [] },
  { tag: 'protein-n3-long', fx: PROT, seed: '11', iters: '100', flags: ['--bmtr-candidates', '3'] },
];

/** `batchReattach\t9\t17` — a row of the native's `--move-stats` TSV (`move\taccepted\tproposed`). */
function moveStatsRow(tsv: string, move: string): { proposed: number; accepted: number } | null {
  for (const line of tsv.split('\n')) {
    const f = line.split('\t');
    if (f[0] === move && f.length >= 3) return { accepted: Number(f[1]), proposed: Number(f[2]) };
  }
  return null;
}
/** `Batched multi-try reattachment (BMTR)   9 /  17  (52.9%)` — the reference's own row. */
function tsBmtrRow(stderr: string): { proposed: number; accepted: number } | null {
  const m = /Batched multi-try reattachment[^\n]*?(\d+)\s*\/\s*(\d+)/.exec(stderr);
  return m ? { accepted: Number(m[1]), proposed: Number(m[2]) } : null;
}

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`M3b deferred-pendant BMTR: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-defer-')); });

  const writeIn = (fx: Fx, tag: string) => {
    const p = path.join(dir, `in-${tag}.sto`);
    fs.writeFileSync(p, `# STOCKHOLM 1.0\n#=GF NH ${fx.newick}\n${fx.rows.join('\n')}\n//\n`);
    return p;
  };

  for (const c of CASES) {
    test(`${c.fx.name} ${c.tag}: native == TS byte-for-byte, move non-vacuous`, () => {
      const tag = `${c.fx.name}_${c.tag}`.replace(/\W+/g, '_');
      const stoIn = writeIn(c.fx, tag);
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      const stats = path.join(dir, `ms-${tag}.tsv`);
      const common = (o: string) => ['--input', stoIn, '--alphabet', c.fx.alphabet, '--seed', c.seed,
        '--iterations', c.iters, '-o', o, '--weight-batch-reattach', '4', '--bmtr-defer-pendant', ...c.flags];
      // ⚠ `--move-stats` is native-only (no TS counterpart) so it rides the native leg alone; the argv
      //    the two tiers share is `common(...)`.
      const n = runNative([...common(nOut), '--move-stats', stats]);
      const t = runTS(common(tOut));
      if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[defer native stderr ${tag}]`, n.stderr); }
      if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[defer TS stderr ${tag}]`, t.stderr); }
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);

      // ⛔ NON-VACUITY FIRST, and from BOTH tiers: the counts must agree, which is a statement about the
      //    CHAIN that the byte comparison alone does not make (two different chains could in principle
      //    write the same final history).
      const nAcc = moveStatsRow(fs.readFileSync(stats, 'utf-8'), 'batchReattach');
      const tAcc = tsBmtrRow(t.stderr);
      // eslint-disable-next-line no-console
      console.log(`[defer ${c.fx.name}/${c.tag}] native ${nAcc?.accepted}/${nAcc?.proposed} · TS ${tAcc?.accepted}/${tAcc?.proposed}`);
      expect(nAcc).not.toBeNull();
      expect(tAcc).not.toBeNull();
      expect(nAcc!.proposed).toBeGreaterThan(0);
      expect(nAcc!.accepted).toBeGreaterThan(0);
      expect(nAcc).toEqual(tAcc);

      expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
    }, 600000);
  }

  // ⛔ THE CONTROL THAT MAKES THE CELLS ABOVE MEAN SOMETHING: the flag must actually CHANGE the chain.
  //    Without it, every byte-identity cell would pass against a binary that parsed the flag and
  //    ignored it — the silent-drop class this estate has shipped before.  ✔ Asserted on BOTH tiers,
  //    so neither can be the one that quietly does nothing.
  test('the flag CHANGES the chain on BOTH tiers (not a parsed-and-ignored no-op)', () => {
    const stoIn = writeIn(DNA, 'ctl');
    const mk = (o: string, defer: boolean) => ['--input', stoIn, '--alphabet', 'dna', '--seed', '42',
      '--iterations', '60', '-o', o, '--weight-batch-reattach', '4', ...(defer ? ['--bmtr-defer-pendant'] : [])];
    const nOff = path.join(dir, 'c-n-off.sto'), nOn = path.join(dir, 'c-n-on.sto');
    const tOff = path.join(dir, 'c-t-off.sto'), tOn = path.join(dir, 'c-t-on.sto');
    expect(runNative(mk(nOff, false)).status).toBe(0);
    expect(runNative(mk(nOn, true)).status).toBe(0);
    expect(runTS(mk(tOff, false)).status).toBe(0);
    expect(runTS(mk(tOn, true)).status).toBe(0);
    expect(fs.readFileSync(nOn, 'utf-8')).not.toBe(fs.readFileSync(nOff, 'utf-8'));
    expect(fs.readFileSync(tOn, 'utf-8')).not.toBe(fs.readFileSync(tOff, 'utf-8'));
    // …and the sampled-pendant baseline must itself still be cross-tier identical, so a difference
    // above cannot be a divergence in the OTHER direction.
    expect(fs.readFileSync(nOff, 'utf-8')).toBe(fs.readFileSync(tOff, 'utf-8'));
  }, 600000);

  // ⛔ The two preconditions the reference enforces, mirrored and pinned on the MESSAGE.
  test('--bmtr-defer-pendant without the move is refused BY NAME', () => {
    const stoIn = writeIn(DNA, 'r1');
    const r = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '5',
      '-o', path.join(dir, 'o-r1.sto'), '--bmtr-defer-pendant']);
    expect(r.status).not.toBe(0);
    expect(r.stderr).toContain('--bmtr-defer-pendant has no effect without --weight-batch-reattach');
    expect(r.stderr).not.toContain('panicked at');
  }, 120000);

  test('--bmtr-defer-pendant with --bmtr-no-realign is refused BY NAME', () => {
    const stoIn = writeIn(DNA, 'r2');
    const r = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '5',
      '-o', path.join(dir, 'o-r2.sto'), '--weight-batch-reattach', '4', '--bmtr-defer-pendant', '--bmtr-no-realign']);
    expect(r.status).not.toBe(0);
    expect(r.stderr).toContain('--bmtr-defer-pendant requires the REALIGNING forward');
    expect(r.stderr).not.toContain('panicked at');
  }, 120000);
});
