/**
 * F2.8 mode-B `--shared-tree` (`\secref{linkage}`) — native `mcmc --families … --shared-tree` must
 * produce per-family output BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc …`.
 *
 * ⛔ A D-C CAPABILITY GAP THIS SUITE CLOSES: the reference runs the shared-tree sampler (one topology
 * + one set of branch lengths across the collection, each family keeping its own alignment and
 * carrying a scalar rate multiplier `r_f`); until this landed the native refused the flag by name.
 *
 * ⛔⛔ **WHAT THE BYTE COMPARISON ALONE WOULD NOT HAVE CAUGHT, and it is why the acceptance tally and
 * the rate multiplier are asserted too.**  ✔ MEASURED while porting: a block length of
 * `ceil(n/rounds)` instead of the reference's `floor` ran ONE EXTRA alignment move per family per
 * round — and every family's MSA still matched byte-for-byte.  What exposed it was a 1-ULP BRANCH
 * LENGTH, because the alignment moves re-split and re-merge edges as `(l_a + l_b) − l_a`.  A gate
 * that compared only the aligned columns would have been green against a chain running 4/3 of the
 * reference's work.
 *
 * ⚠ The rate multiplier is the sharpest cheap signal: `r_0 ≡ 1` is the identifiability ANCHOR (`r_f`
 * and the overall scale of `b_e` form an exact ridge), so `r_1` is a real sampled quantity that
 * depends on the whole chain, and the reference prints it to 3 dp on its own.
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
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 420000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 600000, cwd: REPO });

const DNA_TREE = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25,E:0.3);';
const PROT_TREE = '((A:0.1,B:0.2):0.1,(C:0.3,D:0.2):0.15,(E:0.1,F:0.25):0.2);';
const DNA: Record<string, string[]> = {
  f0: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC', 'E ACGTACGTAG'],
  f1: ['A TTGCATGCAT', 'B TTGCATGCAA', 'C TAGCATGCAT', 'D TTGCATCCAT', 'E TTGCATGCAG'],
  f2: ['A GGCATGCATG', 'B GGCATGCATC', 'C GTCATGCATG', 'D GGCATGGATG', 'E GGCATGCATT'],
};
const PROT: Record<string, string[]> = {
  p0: ['A ACDEFGHIKL', 'B ACDEFGHIKM', 'C ACDEFGHIKN', 'D ACDEFGHIKP', 'E ACDEFGHIKQ', 'F ACDEFGHIKR'],
  p1: ['A MKWVTFISLL', 'B MKWVTFISLI', 'C MKWVTFISLV', 'D MKWVTFISLA', 'E MKWVTFISLG', 'F MKWVTFISLT'],
};
/** The SAME taxa on a DIFFERENT labelling — the pair an edge-set-only check cannot separate. */
const DNA_RELABELLED = '((A:0.11,C:0.22):0.15,(B:0.33,D:0.44):0.25,E:0.3);';

/** `Family 1 written to … (rate multiplier r=0.739)` — printed by BOTH tiers. */
const rateOf = (stderr: string, f: number): number | null => {
  const m = new RegExp(`Family ${f} written to[^\\n]*rate multiplier r=([0-9.]+)`).exec(stderr);
  return m ? Number(m[1]) : null;
};
/** `Shared tree/param moves: 13/16 accepted (81.3%).` — printed by BOTH tiers. */
const sharedAcc = (stderr: string): { a: number; p: number } | null => {
  const m = /Shared tree\/param moves: (\d+)\/(\d+) accepted/.exec(stderr);
  return m ? { a: Number(m[1]), p: Number(m[2]) } : null;
};

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`F2.8 mode-B --shared-tree: native == tsx, per family [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  const write = (tag: string, tree: string, rows: string[]) => {
    const p = path.join(dir, `${tag}.sto`);
    fs.writeFileSync(p, `# STOCKHOLM 1.0\n#=GF NH ${tree}\n${rows.join('\n')}\n//\n`);
    return p;
  };
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-st-'));
  });

  const CASES: Array<{ tag: string; fams: number; alphabet: string; tree: string; rows: Record<string, string[]>; seed: string; iters: string }> = [
    { tag: 'dna-2fam', fams: 1, alphabet: 'dna', tree: DNA_TREE, rows: DNA, seed: '42', iters: '30' },
    { tag: 'dna-seed7', fams: 1, alphabet: 'dna', tree: DNA_TREE, rows: DNA, seed: '7', iters: '30' },
    // ⚠ 64 iterations over the default 8 rounds is EXACTLY 8 per block, so `floor` and `ceil` agree —
    //    which is the case the block-length defect survives.  It rides beside the 30- and 40-iteration
    //    cells, where they do NOT agree, so the pair is what discriminates.
    { tag: 'dna-exact-rounds', fams: 1, alphabet: 'dna', tree: DNA_TREE, rows: DNA, seed: '11', iters: '64' },
    { tag: 'dna-3fam', fams: 2, alphabet: 'dna', tree: DNA_TREE, rows: DNA, seed: '42', iters: '40' },
    { tag: 'dna-long', fams: 1, alphabet: 'dna', tree: DNA_TREE, rows: DNA, seed: '3', iters: '120' },
    { tag: 'protein', fams: 1, alphabet: 'protein', tree: PROT_TREE, rows: PROT, seed: '42', iters: '40' },
  ];

  for (const c of CASES) {
    test(`${c.tag}: every family byte-identical, rates and acceptance agree`, () => {
      const keys = Object.keys(c.rows);
      const files = keys.map((k) => write(`${c.tag}-${k}`, c.tree, c.rows[k]));
      const famArgs: string[] = [];
      for (let i = 1; i <= c.fams; i++) famArgs.push('--families', files[i]);
      const nOut = path.join(dir, `n-${c.tag}.sto`);
      const tOut = path.join(dir, `t-${c.tag}.sto`);
      const argv = (o: string) => ['--input', files[0], ...famArgs, '--alphabet', c.alphabet,
        '--seed', c.seed, '--iterations', c.iters, '-o', o, '--shared-tree'];
      const n = runNative(argv(nOut));
      const t = runTS(argv(tOut));
      if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[st native ${c.tag}]`, n.stderr); }
      if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[st TS ${c.tag}]`, t.stderr); }
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);

      // ⛔ NON-VACUITY + the two cross-tier CHAIN statements the byte comparison does not make.
      const nAcc = sharedAcc(n.stderr);
      const tAcc = sharedAcc(t.stderr);
      // eslint-disable-next-line no-console
      console.log(`[st ${c.tag}] native ${nAcc?.a}/${nAcc?.p} · TS ${tAcc?.a}/${tAcc?.p} · r1 native ${rateOf(n.stderr, 1)} TS ${rateOf(t.stderr, 1)}`);
      expect(nAcc).not.toBeNull();
      expect(nAcc!.p).toBeGreaterThan(0);
      expect(nAcc!.a).toBeGreaterThan(0);
      expect(nAcc).toEqual(tAcc);
      // r_0 is the ANCHOR and must be exactly 1 on both tiers; r_1 is sampled and must agree.
      expect(rateOf(n.stderr, 0)).toBe(1);
      expect(rateOf(t.stderr, 0)).toBe(1);
      expect(rateOf(n.stderr, 1)).toBe(rateOf(t.stderr, 1));
      // ⛔ …and it must have MOVED off the anchor, or the rate-multiplier move is inert and every
      //    comparison above would hold for a sampler that never proposed one.
      expect(rateOf(n.stderr, 1)).not.toBe(1);

      for (let f = 0; f <= c.fams; f++) {
        const nf = `${nOut.replace(/\.sto$/, '')}.fam${f}.sto`;
        const tf = `${tOut.replace(/\.sto$/, '')}.fam${f}.sto`;
        expect(fs.existsSync(nf)).toBe(true);
        expect(fs.readFileSync(nf, 'utf-8')).toBe(fs.readFileSync(tf, 'utf-8'));
      }
    }, 900000);
  }

  // ⛔ THE CONTROL: --shared-tree must CHANGE the result, or every cell above would pass against a
  //    binary that parsed the flag and ran plain --families.
  test('the flag CHANGES the result on BOTH tiers (not parsed-and-ignored)', () => {
    const files = Object.keys(DNA).map((k) => write(`ctl-${k}`, DNA_TREE, DNA[k]));
    const base = (o: string) => ['--input', files[0], '--families', files[1], '--alphabet', 'dna',
      '--seed', '42', '--iterations', '30', '-o', o];
    const nOn = path.join(dir, 'c-n-on.sto'), nOff = path.join(dir, 'c-n-off.sto');
    const tOn = path.join(dir, 'c-t-on.sto'), tOff = path.join(dir, 'c-t-off.sto');
    expect(runNative([...base(nOn), '--shared-tree']).status).toBe(0);
    expect(runNative(base(nOff)).status).toBe(0);
    expect(runTS([...base(tOn), '--shared-tree']).status).toBe(0);
    expect(runTS(base(tOff)).status).toBe(0);
    const rd = (p: string, f: number) => fs.readFileSync(`${p.replace(/\.sto$/, '')}.fam${f}.sto`, 'utf-8');
    expect(rd(nOn, 1)).not.toBe(rd(nOff, 1));
    expect(rd(tOn, 1)).not.toBe(rd(tOff, 1));
    // …and the no-flag baseline is itself cross-tier identical, so the difference above cannot be a
    // divergence in the OTHER direction.
    expect(rd(nOff, 1)).toBe(rd(tOff, 1));
  }, 900000);

  // ⛔⛔ The MEASURED hazard: node ids follow Newick TOKEN ORDER, so these two trees have the
  //    IDENTICAL id-keyed edge set and differ only in which TAXON sits at each id.  An edge-set-only
  //    check PASSED this pair and ran the collection, applying each shared b_e entry to a different
  //    taxon pair per family — a plausible file at exit 0 under a model nobody asked for.
  test('a differing node↔leaf labelling is refused BY NAME on both tiers', () => {
    const f0 = write('rl-f0', DNA_TREE, DNA.f0);
    const bad = write('rl-bad', DNA_RELABELLED, DNA.f1);
    const argv = (o: string) => ['--input', f0, '--families', bad, '--alphabet', 'dna',
      '--seed', '42', '--iterations', '10', '-o', o, '--shared-tree'];
    const n = runNative(argv(path.join(dir, 'rl-n.sto')));
    expect(n.status).not.toBe(0);
    expect(n.stderr).toContain('node↔leaf labelling');
    expect(n.stderr).not.toContain('panicked at');
    // The REFERENCE refuses the same input, so this is faithfulness and not extra strictness.
    const t = runTS(argv(path.join(dir, 'rl-t.sto')));
    expect(t.stderr).toContain("tree differs from family 0's");
  }, 600000);

  // ⚠ A DECLARED NARROWING, not a mirrored refusal: ✔ the reference ACCEPTS --shared-tree alone and
  //    silently ignores it (exit 0, an ordinary single-family run). The native refuses rather than
  //    running a chain whose flag did nothing — the issue-#159 silent-drop class.
  test('--shared-tree without --families is refused BY NAME (a declared narrowing)', () => {
    const f0 = write('solo-f0', DNA_TREE, DNA.f0);
    const n = runNative(['--input', f0, '--alphabet', 'dna', '--seed', '42', '--iterations', '10',
      '-o', path.join(dir, 'solo-n.sto'), '--shared-tree']);
    expect(n.status).not.toBe(0);
    expect(n.stderr).toContain('no effect without --families');
    const t = runTS(['--input', f0, '--alphabet', 'dna', '--seed', '42', '--iterations', '10',
      '-o', path.join(dir, 'solo-t.sto'), '--shared-tree']);
    expect(t.status).toBe(0); // the reference RUNS it — pinned, so the narrowing stays declared
  }, 600000);

  // ★★ RE-BASELINED 2026-12-25: `--shared-topology-moves` is PORTED (reference increment 6c), so the
  //    refusal this cell pinned is GONE and the cell is re-pointed at what is STILL refused rather
  //    than deleted — the two remaining halves are real capability gaps and must stay covered.
  //    ⚠ The ported move's own cross-tier parity lives in `native-cli-shared-topology.test.ts`; this
  //    cell asserts only that the SURVIVING refusal is correctly scoped.
  // ⛔⛔ RE-BASELINED 2026-12-28 IN THE SAME COMMIT THAT INVALIDATED IT: `--shared-topology-beta` is
  //    PORTED, so only the MTM half is still refused.  ★ Fixing it here rather than letting a later
  //    `native-cli` run find it is the whole lesson of the five stale pins that run surfaced earlier the
  //    same day — *a commit that lifts a refusal owes the tier that pins it*, and this is that debt paid
  //    at the moment it is incurred.
  // ⛔⛔ RE-BASELINED AGAIN 2026-12-28, hours after the β re-baseline above: `--shared-topology-mtm K`
  //    is PORTED too, so NOTHING in this family is refused any more.  ★ Found by GREPPING for the flag
  //    across `ts/__tests__/` before running anything — which is exactly the three-second check that was
  //    skipped during the β port, letting CI's first completed `native-cli` run find a stale pin in the
  //    SIBLING suite.  The grep lists three files; β's commit touched one.
  test('no --shared-topology knob is refused any more, and each one RUNS', () => {
    const f0 = write('stm-f0', DNA_TREE, DNA.f0);
    const f1 = write('stm-f1', DNA_TREE, DNA.f1);
    const base = ['--input', f0, '--families', f1, '--alphabet', 'dna', '--seed', '42',
      '--iterations', '10', '-o', path.join(dir, 'stm.sto'), '--shared-tree', '--shared-topology-moves', '2'];
    {
      const n = runNative([...base, '--shared-topology-mtm', '3']);
      if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[st mtm]', n.stderr); }
      expect(n.status).toBe(0);
      expect(n.stderr).not.toContain('panicked at');
      // ★ The banner must REPORT K.  It hardcoded "(MTM K=1)" until this port, so a K=3 run announced
      //   itself as K=1 — a readout no parity cell was watching, because they compare the family FILES
      //   and the acceptance TALLY SUBSTRING, never the banner.
      expect(n.stderr).toContain('(MTM K=3)');
      // ⛔ And the RETIRED refusal wording must be GONE in BOTH its forms.
      expect(n.stderr).not.toContain('is not ported');
      expect(n.stderr).not.toContain('deferred-by-name');
    }
    // ★ β IS NO LONGER REFUSED — the direction this cell used to assert.
    {
      const n = runNative([...base, '--shared-topology-beta', '0.2']);
      if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[st beta]', n.stderr); }
      expect(n.status).toBe(0);
      expect(n.stderr).not.toContain('--shared-topology-beta');
      expect(n.stderr).not.toContain('panicked at');
    }
    // ⛔ THE ANTI-OVER-REFUSAL LEG: the move at the reference's OWN defaults must RUN.  Without it a
    //    future tightening to `is_some()` would reject a command line the port serves correctly and
    //    nothing here would notice.
    const ok = runNative(base);
    expect(ok.status).toBe(0);
  }, 600000);

  /**
   * ★★★ **`--shared-topology-beta` PARITY — the data-guided interchange selection, PORTED 2026-12-28.**
   *
   * The native draws the shared interchange ∝ exp(Σ_f β·carried-logSub_f) and carries the forward/reverse
   * pooled importance ratio `log q(rev|H') − log q(fwd|H)`.
   *
   * ⛔⛔ **THE FIXTURE IS THE CONTENT-ADDRESSED 8-TAXON ONE, NOT THIS SUITE'S 5-TAXON `DNA`, AND THAT IS
   * LOAD-BEARING.**  ✔ MEASURED: on a 4-taxon fixture β = 0.2 and β = 0.3 are BYTE-IDENTICAL — the
   * candidate edge set is too small for the selection to land differently — so a port that got the β
   * SCALING wrong by a constant factor would PASS a gate built there.  8 taxa give ~10 candidate target
   * edges per prune and every adjacent β pair separates.  Generator + the separation measurement:
   * `scripts/fixtures/gen-multifamily.mjs`.
   *
   * ★ The NON-VACUITY leg is asserted here rather than assumed: β = 0 must DIFFER from β = 0.2 on this
   * fixture.  Without it, a port that parsed `--shared-topology-beta` and ignored it would be
   * byte-identical to the reference's UNIFORM run and pass the parity leg.
   */
  test('--shared-topology-beta: byte-identical cross-tier, on a fixture where beta demonstrably bites', () => {
    const f0 = path.join(REPO, 'rust/tests/golden/inputs/41a98b3cead052b5/mf8-fam0.sto');
    const f1 = path.join(REPO, 'rust/tests/golden/inputs/8d66b909f34fc3b2/mf8-fam1.sto');
    expect(fs.existsSync(f0) && fs.existsSync(f1)).toBe(true);
    const argv = (out: string, beta: string) => ['--input', f0, '--families', f1, '--alphabet', 'dna',
      '--shared-tree', '--shared-topology-moves', '3', '--shared-topology-beta', beta,
      '--seed', '42', '--iterations', '30', '-o', out];
    const nB = path.join(dir, 'stb-n'), tB = path.join(dir, 'stb-t'), n0 = path.join(dir, 'stb-n0');

    const n = runNative(argv(nB, '0.2'));
    expect(n.status).toBe(0);
    const t = runTS(argv(tB, '0.2'));
    expect(t.status).toBe(0);
    const z = runNative(argv(n0, '0'));
    expect(z.status).toBe(0);

    // ⛔ NON-VACUITY: every leg must have WRITTEN before anything is compared — `cmp` on missing files
    //    is the invalid-probe trap this estate has recorded four times.
    const files = [`${nB}.fam0.sto`, `${nB}.fam1.sto`, `${tB}.fam0.sto`, `${tB}.fam1.sto`,
                   `${n0}.fam0.sto`, `${n0}.fam1.sto`];
    for (const f of files) {
      expect(fs.existsSync(f)).toBe(true);
      expect(fs.statSync(f).size).toBeGreaterThan(0);
    }

    // ★ β BITES on this fixture — the assertion that keeps the parity leg from being vacuous.
    expect(fs.readFileSync(`${nB}.fam0.sto`, 'utf-8')).not.toBe(fs.readFileSync(`${n0}.fam0.sto`, 'utf-8'));

    // ★ PARITY, on BOTH family outputs.
    expect(fs.readFileSync(`${nB}.fam0.sto`, 'utf-8')).toBe(fs.readFileSync(`${tB}.fam0.sto`, 'utf-8'));
    expect(fs.readFileSync(`${nB}.fam1.sto`, 'utf-8')).toBe(fs.readFileSync(`${tB}.fam1.sto`, 'utf-8'));

    // ★ AND THE ACCEPTANCE TABLE, which is what caught the readout bug this port exposed: the native
    //   counted only SCORED steps as proposed while the reference's `tProposed++` is unconditional, so
    //   β > 0 reported 19/35 against 19/40 — ACCEPTS identical, DENOMINATOR wrong.  A gate on the
    //   outputs alone was blind to it.
    const rate = (e: string) => (/([0-9]+\/[0-9]+) accepted/.exec(e) ?? [])[1];
    expect(rate(n.stderr)).toBe(rate(t.stderr));
  }, 900000);
});
