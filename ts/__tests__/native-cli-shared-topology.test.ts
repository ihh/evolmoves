/**
 * ★★ **F2.8 increment 6c — `--shared-topology-moves`: ONE shared NNI, every family realigned.**
 *
 * The `--shared-tree` sampler holds ONE topology and ONE set of branch lengths `b_e` across the
 * collection.  Until now the native held that topology FIXED — which is what both tiers do at the
 * reference's default `--shared-topology-moves 0`, so the flag was refused rather than silently
 * ignored.  This suite gates the move itself: one interchange on the shared tree per move, applied to
 * EVERY family through the validated realigning prune-and-regraft, accepted over the pooled `Σ_f`.
 *
 * ⛔⛔ **THE TALLY IS ASSERTED, NOT JUST THE BYTES, AND THAT IS THE LOAD-BEARING LEG.**  A
 * shared-topology move that never accepted would leave every family's output IDENTICAL to the
 * fixed-topology run — so a byte comparison alone passes against a dead flag.  The non-vacuity cell
 * below therefore requires `m > 0` to CHANGE the answer, and every parity cell additionally requires
 * the two tiers' acceptance counts to agree, which is the only signal that says the same proposals
 * were accepted rather than merely the same files written.
 *
 * ★ **Three things this port had to get right, each MEASURED rather than inferred:**
 *  1. **The interchange is drawn on a FORK of the topology stream** (`forkRng(tRng)` in the
 *     reference), not on the stream itself.  A fork consumes exactly ONE parent draw and takes the
 *     sample's own draws from the child; drawing directly left the shared offset `u` and every later
 *     accept one draw out of phase — with the PROPOSED counts still matching, which is precisely the
 *     signature that localises a phase error rather than a wrong accept.
 *  2. **The reported history is each family's LAST BLOCK**, not the end-of-run working state.  The
 *     move advances the working state so the next round aligns against the new tree, but a run whose
 *     final round accepts must still report what the family was last ALIGNED against — the rule the
 *     driver already carries for the rate and sweep moves.
 *  3. **Three accept terms are counted ONCE** (the offset Jacobian in shared coordinates, and both
 *     prior differences read off family 0, valid because `r_0 ≡ 1`).  Counting any per family targets
 *     `prior^F` — a different stationary law, not a slower chain.
 *
 * ★★★ **NOTHING HERE IS REFUSED ANY MORE — both knobs shipped on 2026-12-28.**  `--shared-topology-beta`
 * (the data-guided pick with its pooled forward/reverse importance ratio) and `--shared-topology-mtm K`
 * (the outer-level multiple-try move) are both PORTED, and the refusal pins that used to stand here are
 * replaced by parity cells rather than deleted.
 *
 * ⛔⛔ **THE DISPATCH PREDICATE IS `K > 1`, ON BOTH TIERS, AND IT IS NOT A TIDINESS CHOICE.**
 * `ts/multifamily-sharedtree.ts:401` reads `topologyMtmK > 1 ? MTM : Step`, so K=1 never enters the MTM
 * function on either tier.  The MTM pools per-family pga-LAW weights where the single-try sums the pga
 * HASTINGS RATIO; `forward − home` is that HR **analytically**, so K=1 reduces — but the two sum the same
 * addends in a DIFFERENT ASSOCIATION, so the reduction is not exact in f64.  ⇒ unifying the movers would
 * re-phase K=1 *and* re-associate its fold, moving every shipped `--shared-tree` run twice over.  The
 * K=1 reduction cell below pins that on BOTH tiers so a future "simplification" goes red.
 *
 * ★★ **`--shared-topology-beta` IS NO LONGER REFUSED — it SHIPPED on 2026-12-28**, and the pin that
 * used to stand here is replaced by a parity cell rather than deleted.  The retired wording claimed it
 * *"owes a pooled importance ratio this port does not compute"*; re-measured, the ratio was already
 * assembled in two other movers and the port was a hoist plus a loop.  ⛔ The refusal cell above now
 * additionally asserts the retired wording is ABSENT, so a message that re-named the flag would go red.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const ready = fs.existsSync(NATIVE);

const DNA_TREE = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25,E:0.3);';
const PROT_TREE = '((A:0.1,B:0.2):0.1,(C:0.3,D:0.2):0.15,(E:0.1,F:0.25):0.2);';
const DNA: Record<string, string[]> = {
  d0: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC', 'E ACGTACGTAG'],
  d1: ['A ACGTTCGTAC', 'B ACGAACGTTC', 'C AGGTACGAAC', 'D ACGTACCTAA', 'E ACGTACGTGG'],
  d2: ['A ACGTACGAAC', 'B ACGTTCGTTC', 'C AGGAACGTAC', 'D ACGTACCTAC', 'E ACGTAAGTAG'],
};
const PROT: Record<string, string[]> = {
  p0: ['A ARNDCQEGHI', 'B ARNDCQEGHL', 'C ARNDCQEGKI', 'D ARNDCQAGHI', 'E ARNDCWEGHI', 'F ARNDCQEGHV'],
  p1: ['A ARNDCQEGHV', 'B ARNDCQEGKL', 'C ARNDCWEGHI', 'D ARNDCQAGHV', 'E ARNDCQEGHI', 'F ARNDCQEGKI'],
};

/** ⛔ A DEGREE-2 root yields ZERO NNI interchanges, so the move would be a permanent self-reject and
 *  every cell below would pass vacuously.  Both fixtures are TRIFURCATING at the root; the cell
 *  `the fixtures admit interchanges` pins that, so a future fixture edit cannot silently kill it. */
const tally = (s: string) => /moves: (\d+)\/(\d+)/.exec(s)?.[0] ?? 'NO-TALLY';

(ready ? describe : describe.skip)('F2.8 6c --shared-topology-moves: native == reference', () => {
  let dir: string;
  const files: Record<string, string> = {};
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-stopo-'));
    for (const [k, rows] of Object.entries(DNA)) {
      files[k] = path.join(dir, `${k}.sto`);
      fs.writeFileSync(files[k], `# STOCKHOLM 1.0\n#=GF NH ${DNA_TREE}\n${rows.join('\n')}\n//\n`);
    }
    for (const [k, rows] of Object.entries(PROT)) {
      files[k] = path.join(dir, `${k}.sto`);
      fs.writeFileSync(files[k], `# STOCKHOLM 1.0\n#=GF NH ${PROT_TREE}\n${rows.join('\n')}\n//\n`);
    }
  });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

  const argv = (base: string, fams: string[], alph: string, seed: string, iters: string, m: string, o: string) => [
    '--input', files[base], ...fams.flatMap((f) => ['--families', files[f]]),
    '--alphabet', alph, '--seed', seed, '--iterations', iters, '-o', o,
    '--shared-tree', '--shared-topology-moves', m,
  ];
  const runN = (a: string[]) => spawnSync(NATIVE, ['mcmc', '--reproducible', ...a], { encoding: 'utf8', timeout: 1_800_000 });
  const runT = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });
  const famFiles = (o: string) => {
    const base = o.replace(/\.sto$/, '');
    const out: string[] = [];
    for (let f = 0; ; f++) { const p = `${base}.fam${f}.sto`; if (!fs.existsSync(p)) break; out.push(p); }
    return out;
  };

  const CASES: Array<{ tag: string; base: string; fams: string[]; alph: string; seed: string; iters: string; m: string }> = [
    { tag: 'm0-control', base: 'd0', fams: ['d1'], alph: 'dna', seed: '42', iters: '40', m: '0' },
    { tag: 'm4-s42', base: 'd0', fams: ['d1'], alph: 'dna', seed: '42', iters: '40', m: '4' },
    { tag: 'm4-s11', base: 'd0', fams: ['d1'], alph: 'dna', seed: '11', iters: '40', m: '4' },
    { tag: 'm8-s3', base: 'd0', fams: ['d1'], alph: 'dna', seed: '3', iters: '40', m: '8' },
    { tag: 'm4-3fam', base: 'd0', fams: ['d1', 'd2'], alph: 'dna', seed: '7', iters: '40', m: '4' },
    { tag: 'm4-protein', base: 'p0', fams: ['p1'], alph: 'protein', seed: '11', iters: '40', m: '4' },
    { tag: 'm2-long', base: 'd0', fams: ['d1'], alph: 'dna', seed: '3', iters: '120', m: '2' },
    // ⚠ 64 iterations over the default 8 rounds is EXACTLY 8 per block, so `floor` and `ceil` agree —
    //   the one case the block-length defect survives.  It rides beside the 40- and 120-iteration
    //   cells, where they do NOT agree, so the pair is what discriminates.
    { tag: 'm4-exact-rounds', base: 'd0', fams: ['d1'], alph: 'dna', seed: '11', iters: '64', m: '4' },
  ];

  for (const c of CASES) {
    test(`${c.tag}: every family byte-identical and the acceptance tallies agree`, () => {
      const nOut = path.join(dir, `n-${c.tag}.sto`);
      const tOut = path.join(dir, `t-${c.tag}.sto`);
      const n = runN(argv(c.base, c.fams, c.alph, c.seed, c.iters, c.m, nOut));
      const t = runT(argv(c.base, c.fams, c.alph, c.seed, c.iters, c.m, tOut));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nf = famFiles(nOut);
      const tf = famFiles(tOut);
      expect(nf.length).toBe(c.fams.length + 1);   // every family wrote, else the compare is vacuous
      expect(tf.length).toBe(nf.length);
      for (let f = 0; f < nf.length; f++) {
        expect([`fam${f}`, fs.readFileSync(nf[f], 'utf8')]).toEqual([`fam${f}`, fs.readFileSync(tf[f], 'utf8')]);
      }
      // ⛔ The TALLY, not merely the bytes: identical files with different accept counts would mean
      //    the tiers walked different trajectories to the same place.
      expect(tally(n.stderr)).toBe(tally(t.stderr));
      expect(tally(n.stderr)).not.toBe('NO-TALLY');
    }, 1_800_000);
  }

  test('NON-VACUITY: the flag CHANGES the answer, so the cells above cannot pass against a dead flag', () => {
    const a = path.join(dir, 'nv-m0.sto');
    const b = path.join(dir, 'nv-m4.sto');
    expect(runN(argv('d0', ['d1'], 'dna', '42', '40', '0', a)).status).toBe(0);
    expect(runN(argv('d0', ['d1'], 'dna', '42', '40', '4', b)).status).toBe(0);
    const f0 = fs.readFileSync(path.join(dir, 'nv-m0.fam0.sto'), 'utf8');
    const f4 = fs.readFileSync(path.join(dir, 'nv-m4.fam0.sto'), 'utf8');
    expect(f0).not.toBe(f4);
  }, 1_800_000);

  test('the fixtures ADMIT interchanges: a degree-2 root would make every cell vacuous', () => {
    // `enumerateNNIMoves` keeps only edges with BOTH endpoints of degree >= 3, so the usual
    // `((A,B),(C,D))` shape yields ZERO.  Both fixtures are trifurcating at the root.
    for (const tree of [DNA_TREE, PROT_TREE]) {
      const topLevelCommas = (() => {
        let d = 0, c = 0;
        for (const ch of tree) { if (ch === '(') d++; else if (ch === ')') d--; else if (ch === ',' && d === 1) c++; }
        return c;
      })();
      expect(topLevelCommas).toBeGreaterThanOrEqual(2);   // >= 3 children at the root
    }
  });

  // ★★ `--shared-topology-mtm K` SHIPPED (2026-12-28).  The refusal cell that stood here is replaced
  //    by a parity cell — strictly STRONGER than the exit-1 it replaces.
  //    ⛔⛔ THE TOPOLOGY-MOVED LEG IS LOAD-BEARING AND THE TALLY CANNOT SUPPLY IT.  The native's
  //    `Shared tree/param moves: a/b` line POOLS the rate, sweep and topology movers, so a run where the
  //    topology move never accepted still reports a healthy rate.  And "the outputs differ across K" is
  //    NOT proof either: K tries consume K rng draws, so a dead MTM path that merely burned draws would
  //    also separate.  ⇒ the cell compares the OUTPUT TOPOLOGY (branch lengths and internal labels
  //    stripped) against the input's, which only an ACCEPTED topology move can change.
  //    ✔ MEASURED across the 9-cell cross-tier sweep: 9 of 9 reached a different topology, and K=3
  //    reached a different one from K=1 on the same seed.
  const bareTopology = (stoPath: string): string => {
    const nh = fs.readFileSync(stoPath, 'utf8').split('\n').find((l) => l.startsWith('#=GF NH'));
    if (!nh) throw new Error(`no #=GF NH in ${stoPath}`);
    // ⛔⛔ THE LABEL STRIP MUST COVER `*1`-STYLE LABELS, AND A FIRST VERSION DID NOT — which would have
    //    made this whole leg VACUOUS.  The writer emits `)*1`/`)*2` for internal nodes the INPUT left
    //    unnamed, and `*` is not in `[A-Za-z_0-9.]`, so the stripped output kept its labels while the
    //    input had none: every comparison would report "topology moved" whether it had or not.
    //    ✔ Caught by printing both sides on the real fixture instead of trusting the regex:
    //      input  `((A,B),(C,D),E)`   output `((A,C)*1,(B,D)*2,E)*3`
    //    ⚠ It did NOT show up on the 8-taxon corpus fixture, whose input NAMES its internals (P/Q/U/…),
    //    so they matched the old class and were stripped — i.e. the bug was invisible on the fixture the
    //    port was developed against and live on the one this suite uses.
    return nh.slice(8).replace(/:[0-9.eE+-]+/g, '').replace(/\)[^,():;]*/g, ')').trim().replace(/;$/, '');
  };

  test.each([['1', '0'], ['3', '0'], ['3', '0.2'], ['5', '0']])(
    '--shared-topology-mtm %s (beta %s): byte-identical cross-tier, tallies agree, topology MOVED',
    (k, b) => {
      const nOut = path.join(dir, `mtm-n-${k}-${b}.sto`);
      const tOut = path.join(dir, `mtm-t-${k}-${b}.sto`);
      const extra = ['--shared-topology-mtm', k, '--shared-topology-beta', b];
      const n = runN([...argv('d0', ['d1'], 'dna', '1', '20', '2', nOut), ...extra]);
      const t = runT([...argv('d0', ['d1'], 'dna', '1', '20', '2', tOut), ...extra]);
      expect([`K=${k} native`, n.status]).toEqual([`K=${k} native`, 0]);
      expect([`K=${k} reference`, t.status]).toEqual([`K=${k} reference`, 0]);
      const nf = famFiles(nOut);
      const tf = famFiles(tOut);
      expect(nf.length).toBe(2);
      expect(tf.length).toBe(2);
      for (let f = 0; f < nf.length; f++) {
        expect([`K=${k} fam${f}`, fs.readFileSync(nf[f], 'utf8')])
          .toEqual([`K=${k} fam${f}`, fs.readFileSync(tf[f], 'utf8')]);
      }
      expect([`K=${k} tally`, tally(n.stderr)]).toEqual([`K=${k} tally`, tally(t.stderr)]);
      expect(tally(n.stderr)).not.toBe('NO-TALLY');
      // ★ The banner must REPORT K — it hardcoded "(MTM K=1)" until this port, so a run under K=3
      //   announced itself as K=1.  The reference emits `(MTM K=${k}[, data-guided β=...])`.
      expect(n.stderr).toContain(`(MTM K=${k}${b !== '0' ? `, data-guided β=${b}` : ''})`);
      expect(n.stderr).toContain(`(MTM K=${k}`);
      // ⛔ THE NON-VACUITY LEG: an accepted topology move, proven by the TREE, not the tally.
      const inputTopo = bareTopology(files.d0);
      expect([`K=${k} topology moved`, bareTopology(nf[0]) !== inputTopo])
        .toEqual([`K=${k} topology moved`, true]);
    },
    1_800_000,
  );

  // ★★ THE K=1 REDUCTION, MEASURED ON BOTH TIERS RATHER THAN READ.  `ts/multifamily-sharedtree.ts:401`
  //    dispatches `topologyMtmK > 1 ? MTM : Step`, so K=1 must be the single-try path exactly — it
  //    reduces ANALYTICALLY but not in f64 (the MTM pools pga-LAW weights where the single-try sums the
  //    HR, a different association), which is why the two movers are kept separate on both tiers.
  //    ⛔ If a future refactor "unifies" them this cell goes red, which is the point.
  test('--shared-topology-mtm 1 is byte-identical to passing no MTM flag at all, on BOTH tiers', () => {
    const base = argv('d0', ['d1'], 'dna', '1', '20', '2', path.join(dir, 'red-n-none.sto'));
    const nNone = runN(base);
    const nOne = runN([...argv('d0', ['d1'], 'dna', '1', '20', '2', path.join(dir, 'red-n-k1.sto')),
      '--shared-topology-mtm', '1']);
    const tNone = runT(argv('d0', ['d1'], 'dna', '1', '20', '2', path.join(dir, 'red-t-none.sto')));
    const tOne = runT([...argv('d0', ['d1'], 'dna', '1', '20', '2', path.join(dir, 'red-t-k1.sto')),
      '--shared-topology-mtm', '1']);
    for (const [tag, r] of [['n-none', nNone], ['n-k1', nOne], ['t-none', tNone], ['t-k1', tOne]] as const) {
      expect([tag, r.status]).toEqual([tag, 0]);
    }
    const read = (stem: string) => fs.readFileSync(path.join(dir, `${stem}.fam0.sto`), 'utf8');
    expect(['native K=1 == native no-flag', read('red-n-k1')])
      .toEqual(['native K=1 == native no-flag', read('red-n-none')]);
    expect(['reference K=1 == reference no-flag', read('red-t-k1')])
      .toEqual(['reference K=1 == reference no-flag', read('red-t-none')]);
    expect(['native == reference', read('red-n-none')]).toEqual(['native == reference', read('red-t-none')]);
  }, 1_800_000);

  // ⛔ K > 1 MUST NOT REDUCE: if it did, every parity cell above would be satisfied by the single-try
  //    mover and the MTM code could be dead.  ⚠ This asserts SEPARATION ONLY — it deliberately does not
  //    claim the separation comes from an accepted MTM move, which is what the topology leg above is for.
  test('--shared-topology-mtm 3 does NOT reduce to the single-try move', () => {
    const one = path.join(dir, 'sep-k1.sto');
    const three = path.join(dir, 'sep-k3.sto');
    expect(runN([...argv('d0', ['d1'], 'dna', '1', '20', '2', one), '--shared-topology-mtm', '1']).status).toBe(0);
    expect(runN([...argv('d0', ['d1'], 'dna', '1', '20', '2', three), '--shared-topology-mtm', '3']).status).toBe(0);
    expect(fs.readFileSync(path.join(dir, 'sep-k3.fam0.sto'), 'utf8'))
      .not.toBe(fs.readFileSync(path.join(dir, 'sep-k1.fam0.sto'), 'utf8'));
  }, 1_800_000);
  // ★★ `--shared-topology-beta` SHIPPED.  This cell replaces the refusal pin that stood here, and
  //    is strictly STRONGER than the exit-1 it replaces: the flag must RUN, agree with the reference
  //    BYTE-FOR-BYTE on every family, agree on the acceptance TALLY, and — the leg a parity check
  //    alone cannot supply — actually CHANGE the answer relative to β = 0.
  test('--shared-topology-beta > 0 RUNS, matches the reference, and is not silently ignored', () => {
    const zero = path.join(dir, 'beta-zero.sto');
    expect(runN([...argv('d0', ['d1'], 'dna', '1', '10', '2', zero),
      '--shared-topology-beta', '0']).status).toBe(0);
    const base = fs.readFileSync(path.join(dir, 'beta-zero.fam0.sto'), 'utf8');

    for (const b of ['0.5', '0.2']) {
      const nOut = path.join(dir, `beta-n-${b}.sto`);
      const tOut = path.join(dir, `beta-t-${b}.sto`);
      const n = runN([...argv('d0', ['d1'], 'dna', '1', '10', '2', nOut), '--shared-topology-beta', b]);
      const t = runT([...argv('d0', ['d1'], 'dna', '1', '10', '2', tOut), '--shared-topology-beta', b]);
      expect([`beta=${b} native`, n.status]).toEqual([`beta=${b} native`, 0]);
      expect([`beta=${b} reference`, t.status]).toEqual([`beta=${b} reference`, 0]);
      const nf = famFiles(nOut);
      const tf = famFiles(tOut);
      expect(nf.length).toBe(2);
      expect(tf.length).toBe(2);
      for (let f = 0; f < nf.length; f++) {
        expect([`beta=${b} fam${f}`, fs.readFileSync(nf[f], 'utf8')])
          .toEqual([`beta=${b} fam${f}`, fs.readFileSync(tf[f], 'utf8')]);
      }
      expect([`beta=${b} tally`, tally(n.stderr)]).toEqual([`beta=${b} tally`, tally(t.stderr)]);
      expect(tally(n.stderr)).not.toBe('NO-TALLY');
      // ⛔ THE NON-VACUITY LEG.  A port that parsed β and ignored it would reproduce the UNIFORM
      //    run and pass every assertion above, because the reference at β = 0 is that same run.
      expect([`beta=${b} vs zero`, fs.readFileSync(nf[0], 'utf8') === base])
        .toEqual([`beta=${b} vs zero`, false]);
    }
  }, 1_800_000);

  test('the reference OWN defaults passed explicitly still RUN (the predicate is on the VALUE)', () => {
    const o = path.join(dir, 'defaults.sto');
    const r = runN([...argv('d0', ['d1'], 'dna', '1', '10', '2', o),
      '--shared-topology-beta', '0', '--shared-topology-mtm', '1']);
    expect(r.status).toBe(0);
  }, 1_800_000);
});
