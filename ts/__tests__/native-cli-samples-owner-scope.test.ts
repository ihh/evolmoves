/**
 * ★★ **`--samples` × a sampled owner — a refusal NARROWED from 21 members to 5, every one measured
 * (2026-12-25).**
 *
 * `--samples` writes the thinned posterior trace that `consensus-alignment` / `consensus-tree` /
 * `posterior-predictive` consume.  The native refused it for TWENTY-ONE flags, on the stated ground
 * that a conservative over-refuse *"is safe — an explicit refusal, never a wrong file"*.
 * ✔ MEASURED cross-tier with the guard lifted (`-n 40 --thinning 10`, byte-comparing the samples file
 * AND `-o`): **16 of the 21 were already BYTE-IDENTICAL**, so the guard was refusing command lines the
 * native already serves correctly.
 *
 * ★ **THE MECHANISM, and it is why the split falls exactly here.**  The reference's per-draw block is
 * `SAMPLED_PARAM_SLOTS` (`ts/postproc/sample-params.ts`) — a CLOSED list of twelve `RealArray` slots:
 * `indel.{multiplier,rates}`, `gtr.{exchangeabilities,frequencies,normalize}`,
 * `mix.{weights,frequencies,exchangeabilities,normalize}`,
 * `rates.{gammaAlpha,gammaK,invariantFraction}`.  An owner whose latent is NOT in that list — every
 * per-column owner, `codon.omega`, `mutsel.fitness`, `tree.*` — contributes NO `#=GF param.<slot>`
 * line at all.  What those runs carry is `#=GF param.unsimulable <flag>`, which the native ALREADY
 * emits, so the files match.
 *
 * ⛔ **WHAT THAT MEANS FOR READING A GREEN CELL HERE:** most of these runs produce a samples file whose
 * only `#=GF param.*` line is the unsimulable MARKER.  A cell that merely compared bytes would pass
 * for an uninteresting reason, so the supported cells ALSO assert that the reference wrote NO
 * `param.<slot>` line — i.e. that there was nothing for the native to be missing.  That assertion is
 * what makes the lift a measurement rather than a coincidence, and it goes RED if the reference ever
 * adds a slot for one of them, which is exactly when the flag should go back to being refused.
 *
 * ⚠ TWO CORRECTIONS TO THE RETIRED REFUSAL'S OWN TEXT, both mine to make:
 *   · its `--mixdom` clause recorded a CONSTANT `1.7053025658242404e-13` offset in `#=GF logL` as the
 *     blocker — ✔ it does NOT reproduce at four configs (seeds 7/11/42, n=40/120/200, and
 *     `--sample-mixdom`), where the logL lines are byte-identical.  Closed by an intervening commit,
 *     so the clause is GONE rather than re-worded;
 *   · `--partition` first measured BOTH-REFUSE and that was an INVALID PROBE of mine — the spec is
 *     `lo-hi:name` and I passed `1-5`, so both tiers refused the ARGUMENT, not the composition.
 *
 * ⚠ **COVERAGE, STATED RATHER THAN IMPLIED: 12 of the 16 lifted flags get a cell; the REFUSED side
 * gets ALL FIVE.**  The asymmetry is deliberate — a drop from the PREDICATE silently un-refuses a
 * configuration that really does differ, and no supported cell could see it, so that side is pinned
 * exhaustively (plus a count assertion).  The four lifted flags measured byte-identical and NOT
 * cell-covered, each with its reason:
 *   · `--sample-tkfdp` — COST: it needed `-n 20` and a 2400 s budget to measure at all; a cell at
 *     this suite's `-n 40` would time out, and one at `-n 20` would run a different question;
 *   · `--trait-ctmc` — needs a per-leaf trait sidecar this suite has no fixture for;
 *   · `--branch-site-omega` / `--sample-mutsel-sites` — codon-only, and their nearest siblings
 *     (`--branch-omega`, `--sample-mutsel`) ARE covered on the same codon fixture, so the shared
 *     mechanism (`no listed slot ⇒ no param line`) is exercised; what is unexercised is the per-flag
 *     instance, which is why they are named here rather than counted as covered.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const PROT = path.join(D, 'protein-clean4.stk');
const CODON = path.join(D, 'codon-x4.stk');
const LG = path.join(D, 'lg.json');
const LGC10 = path.join(D, 'lg-c10.json');
const ECM = path.join(D, 'ecm-rest.json');
const ready = [NATIVE, PROT, CODON, LG, LGC10, ECM].every((p) => fs.existsSync(p));

/** The reference's closed per-draw slot list (ts/postproc/sample-params.ts SAMPLED_PARAM_SLOTS). */
const PARAM_SLOTS = [
  'indel.multiplier', 'indel.rates',
  'gtr.exchangeabilities', 'gtr.frequencies', 'gtr.normalize',
  'mix.weights', 'mix.frequencies', 'mix.exchangeabilities', 'mix.normalize',
  'rates.gammaAlpha', 'rates.gammaK', 'rates.invariantFraction',
];

type Cell = { tag: string; input: string; model: string; flags: string[] };

/** LIFTED — measured byte-identical, and measured to carry no per-draw slot line. */
const SUPPORTED: Cell[] = [
  { tag: 'raser',         input: PROT,  model: LG,  flags: ['--sample-raser'] },
  { tag: 'raser-persite', input: PROT,  model: LG,  flags: ['--sample-raser-persite'] },
  { tag: 'cat',           input: PROT,  model: LG,  flags: ['--sample-cat'] },
  { tag: 'time-tree',     input: PROT,  model: LG,  flags: ['--time-tree', '--yule'] },
  { tag: 'mixfrag',       input: PROT,  model: LG,  flags: ['--sample-mixfrag'] },
  { tag: 'mixdom',        input: PROT,  model: LG,  flags: ['--mixdom'] },
  { tag: 'sample-mixdom', input: PROT,  model: LG,  flags: ['--sample-mixdom'] },
  { tag: 'partition',     input: PROT,  model: LG,  flags: ['--partition', '1-5:A,6-10:B'] },
  { tag: 'gy-omega',      input: CODON, model: ECM, flags: ['--sample-gy-omega'] },
  { tag: 'mutsel',        input: CODON, model: ECM, flags: ['--sample-mutsel'] },
  { tag: 'site-omega',    input: CODON, model: ECM, flags: ['--sample-site-omega'] },
  { tag: 'branch-omega',  input: CODON, model: ECM, flags: ['--branch-omega', 'A,B'] },
];

/**
 * KEPT — each owns a slot in SAMPLED_PARAM_SLOTS, so the reference writes a per-draw block.
 *
 * ⛔ THIS LIST IS THE WHOLE PREDICATE, and that is deliberate: it is the half where a drop goes
 *    unnoticed.  A future edit that removes a flag from the guard would silently un-refuse a
 *    configuration whose samples file really does differ, and no SUPPORTED cell could see it.
 *    A `the five are exactly these` assertion below pins the count.
 */
const REFUSED: Array<{ tag: string; flags: string[]; slot: string; model?: string }> = [
  { tag: 'sample-indel',    flags: ['--sample-indel'],    slot: 'indel.rates' },
  { tag: 'gamma',           flags: ['--gamma', '4'],      slot: 'rates.gammaAlpha' },
  { tag: 'invariable',      flags: ['--invariable'],      slot: 'rates.invariantFraction' },
  { tag: 'gtr',             flags: ['--gtr'],             slot: 'gtr.exchangeabilities' },
  // ★ The fifth member, and it needs its own model for the REFERENCE leg, not the native one.
  //   ⚠ I first wrote that the NATIVE refuses it on `lg.json` for an unrelated reason; ✔ MEASURED,
  //   that is FALSE — the native gives the --samples message on BOTH models, because the --samples
  //   guard runs before the profile-mixture model guard, so the refusal half would pass on either.
  //   It is the PREMISE half that needs the mixture model: TS on `lg.json` exits 1 with
  //   "--sample-cmixture requires a profile-mixture", so a cell left on LG would assert the premise
  //   against a run that never happened.  ✔ On `lg-c10.json` TS writes FOUR listed slots —
  //   mix.{weights,frequencies,exchangeabilities,normalize}.
  { tag: 'sample-cmixture', flags: ['--sample-cmixture'], slot: 'mix.weights', model: LGC10 },
];

function run(tier: 'native' | 'ts', c: Cell, dir: string) {
  const tag = `${tier}-${c.tag}`;
  const out = path.join(dir, `${tag}.sto`);
  const samples = path.join(dir, `${tag}.samples.sto`);
  const args = ['-i', c.input, '-m', c.model, '-o', out, '-n', '40', '-s', '42',
    '--thinning', '10', '--samples', samples, ...c.flags];
  const r = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 1_800_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });
  return { r, out, samples };
}

(ready ? describe : describe.skip)('--samples × a sampled owner: v2 shipped, the refusal is GONE', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'samplescope-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  for (const c of SUPPORTED) {
    test(`${c.tag}: LIFTED — byte-identical, and the reference writes NO per-draw slot`, () => {
      const n = run('native', c, dir);
      const t = run('ts', c, dir);
      if (n.r.status !== 0) throw new Error(`native ${c.tag} exited ${n.r.status}: ${n.r.stderr}`);
      if (t.r.status !== 0) throw new Error(`ts ${c.tag} exited ${t.r.status}: ${t.r.stderr}`);
      expect(fs.readFileSync(n.samples).equals(fs.readFileSync(t.samples))).toBe(true);
      expect(fs.readFileSync(n.out).equals(fs.readFileSync(t.out))).toBe(true);

      // ⛔ THE LOAD-BEARING LEG.  Byte-identity alone would pass for an uninteresting reason; what
      //    makes the lift correct is that there was NOTHING for the native to be missing.  If the
      //    reference ever starts writing a per-draw slot for this owner, this goes RED and the flag
      //    must go back into the refusal rather than the assertion being relaxed.
      const text = fs.readFileSync(t.samples, 'utf8');
      for (const slot of PARAM_SLOTS) {
        expect(text).not.toContain(`#=GF param.${slot}`);
      }
      // NON-VACUITY: the file must actually hold records, or "contains no slot line" is trivial.
      expect((text.match(/^# STOCKHOLM/gm) ?? []).length).toBeGreaterThan(1);
    }, 3_600_000);
  }

  for (const c of REFUSED) {
    test(`${c.tag}: v2 PORTED — byte-identical, and the reference DOES write ${c.slot}`, () => {
      const cell: Cell = { tag: `v2-${c.tag}`, input: PROT, model: c.model ?? LG, flags: c.flags };
      const n = run('native', cell, dir);
      const t = run('ts', cell, dir);
      if (n.r.status !== 0) throw new Error(`native ${c.tag} exited ${n.r.status}: ${n.r.stderr}`);
      if (t.r.status !== 0) throw new Error(`ts ${c.tag} exited ${t.r.status}: ${t.r.stderr}`);

      // ⛔ NON-VACUITY FIRST, and it is the leg that makes this cell about v2 at all: the reference
      //    must genuinely write a per-draw block for this flag.  Without it the byte comparison
      //    would pass for the uninteresting reason the SUPPORTED cells pass for — no slot line on
      //    either side — and the per-draw channel could be entirely dead.
      const tsText = fs.readFileSync(t.samples, 'utf8');
      expect(tsText).toContain(`#=GF param.${c.slot}`);
      // It must appear on EVERY record, not just the first: the whole point is per-DRAW values.
      const records = (tsText.match(/^# STOCKHOLM/gm) ?? []).length;
      const slotLines = (tsText.match(new RegExp(`^#=GF param\\.${c.slot.replace('.', '\\.')} `, 'gm')) ?? []).length;
      expect(records).toBeGreaterThan(1);
      expect(slotLines).toBe(records);

      expect(fs.readFileSync(n.samples).equals(fs.readFileSync(t.samples))).toBe(true);
      expect(fs.readFileSync(n.out).equals(fs.readFileSync(t.out))).toBe(true);
    }, 3_600_000);
  }

  test('the per-draw values actually MOVE between draws for a sampled parameter', () => {
    // ⛔ THE DEAD-CHANNEL CELL.  A writer that emitted the SAME row every record — the start values,
    //    or the final ones — would be byte-identical to a reference that did the same thing only if
    //    the reference also froze them, which it does not.  Asserting the values VARY is what
    //    separates a per-draw channel from a per-run constant copied N times.
    const cell: Cell = { tag: 'vary', input: PROT, model: LG, flags: ['--sample-indel'] };
    const n = run('native', cell, dir);
    if (n.r.status !== 0) throw new Error(`native exited ${n.r.status}: ${n.r.stderr}`);
    const lines = fs.readFileSync(n.samples, 'utf8')
      .split('\n').filter((l) => l.startsWith('#=GF param.indel.rates '));
    expect(lines.length).toBeGreaterThan(1);
    expect(new Set(lines).size).toBeGreaterThan(1);
  }, 3_600_000);

  test('the v2 slot-owning set is EXACTLY five flags, and the suite pins every one', () => {
    // ⛔ The number is the claim.  The guard named 21, then 5, and now none — but the FIVE are
    //    still the flags whose latents are in SAMPLED_PARAM_SLOTS, i.e. the ones whose cells carry
    //    the non-vacuity leg above.  A later edit that adds or drops a member must move this
    //    literal in a reviewed diff rather than silently.
    expect(REFUSED.length).toBe(5);
    expect(REFUSED.map((r) => r.tag).sort()).toEqual(
      ['gamma', 'gtr', 'invariable', 'sample-cmixture', 'sample-indel'],
    );
    // Every refused flag's slot must be one the reference actually declares.
    for (const r of REFUSED) expect(PARAM_SLOTS).toContain(r.slot);
  });


  test('the Rust SAMPLED_PARAM_SLOTS list IS the reference’s, in the reference’s ORDER', () => {
    // ★ THE W2-5 SHAPE: the durable half is the frozen Rust list; THIS cell is the cross-tier
    //   certification that dies with the reference.  Both sides are read LIVE — the TS export from
    //   its module, the Rust list scraped from its own source — so neither can be a transcription
    //   someone updated on one side only.
    const rustSrc = fs.readFileSync(
      path.join(REPO, 'rust', 'src', 'engine', 'slots.rs'), 'utf8');
    const m = /pub const SAMPLED_PARAM_SLOTS: &\[&str\] = &\[([\s\S]*?)\];/.exec(rustSrc);
    expect(m).not.toBeNull();
    const rustList = [...m![1].matchAll(/"([^"]+)"/g)].map((x) => x[1]);

    // The reference's own list, imported rather than retyped.
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const { SAMPLED_PARAM_SLOTS } = require('../postproc/sample-params');
    const tsList: string[] = [...SAMPLED_PARAM_SLOTS];

    // ⛔ ORDER, not just membership: the reference ITERATES this list and pushes a field per slot
    //   PRESENT, so the order IS the emission order and a sorted comparison would miss a permutation
    //   that changes every --samples file's bytes.
    expect(rustList).toEqual(tsList);
    expect(rustList).toHaveLength(12);
    // Non-vacuity: the scrape must have found real names, not an empty match.
    expect(rustList).toContain('gtr.exchangeabilities');
  });

  test('CONTROL: a FIXED-parameter run was already supported and still is', () => {
    const c: Cell = { tag: 'baseline', input: PROT, model: LG, flags: [] };
    const n = run('native', c, dir);
    const t = run('ts', c, dir);
    expect(n.r.status).toBe(0);
    expect(fs.readFileSync(n.samples).equals(fs.readFileSync(t.samples))).toBe(true);
    expect(fs.readFileSync(t.samples, 'utf8')).not.toContain('#=GF param.');
  }, 3_600_000);
});
