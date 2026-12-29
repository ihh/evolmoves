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
 * ⚠ **STILL REFUSED, and the predicate is on the VALUE not `is_some()`:** `--shared-topology-mtm > 1`,
 * a different proposal (an outer-level multiple-try move).  Passing the reference's own defaults
 * EXPLICITLY must still run.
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

  test('--shared-topology-mtm > 1 is REFUSED BY NAME, and the RETIRED beta wording is gone', () => {
    const o = path.join(dir, 'ref-mtm3.sto');
    const r = runN([...argv('d0', ['d1'], 'dna', '1', '10', '2', o), '--shared-topology-mtm', '3']);
    expect(r.status).toBe(1);
    expect(r.stderr).toMatch(/--shared-topology-mtm/);
    // ⛔ The message must NOT claim the MOVE is unported — it is; only this half is.  ⚠ And it must
    //    name β as WORKING, not merely stay silent about it: β shipped on 2026-12-28 and a user
    //    reading this refusal must not conclude the data-guided pick is unavailable too.
    expect(r.stderr).toMatch(/--shared-topology-moves and --shared-topology-beta ARE supported/);
    // ⛔⛔ AND the RETIRED blocker wording must be gone.  The row used to read that β *"owes the
    //    pooled importance ratio, which this port does not compute"*; it now computes it, and the
    //    message says so positively.  Keying on the flag NAME would be wrong here — the message names
    //    β on purpose — so this keys on the retired CLAIM instead.
    expect(r.stderr).not.toMatch(/does not compute/);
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
