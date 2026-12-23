/**
 * An EXTENDED observed residue (IUPAC degenerate code / `*` placeholder) composed with a
 * compound-alphabet owner — the W6.B row that was `port` (UNSIZED) and is MIRRORED (2026-12-23).
 *
 * ⛔⛔ WHY IT WAS UNSIZED FOR TWO WEEKS, and the reusable half.  The register said *"the refusal
 * could not be made to FIRE"*: a 2026-12-06 probe tried an IUPAC code with `--sample-cat` and `*`
 * rows with `--sample-tkfdp`, found both run on BOTH tiers at exit 0, and concluded the guard might
 * be narrower than its message.  ✔ NEITHER owner can trip it.  The guard is
 * `extended_leaf_obs_uncomposed_owner`, which scans `OWNER_CAPS` for
 * `composes_with_extended_leaf_obs: false` — and that set is exactly
 *
 *     { --sample-raser, --sample-raser-persite, --summed-out-msa }
 *
 * cat and tkfdp both COMPOSE.  An invalid probe read as the answer, and a row sat unsized because of
 * it.  ★ When a refusal "cannot be made to fire", read the PREDICATE and enumerate its triggers —
 * do not conclude the guard is dead from the owners you happened to try.
 *
 * ⛔ AND THE COMPOSITION IS BROKEN ON BOTH TIERS, so no capability is lost.  ✔ MEASURED: all three
 * live-trigger owners CRASH the reference with an uncaught exception and a Node stack trace —
 *   --sample-raser          "AlignSubtree returned NaN logHR (kernel bug)"
 *   --sample-raser-persite  "BranchSliding returned NaN logAccept"
 *   --summed-out-msa        "makeTKFLogLikelihood ... override returned NaN"
 * — while the native refuses by name at exit 1.  The reference's OWN message calls it a kernel bug.
 * That is the `--weight-timevalid-slide` shape: a mirrored decline where the native is the better
 * tier (one named line against a stack trace), NOT a port gap.
 *
 * ★★ THE CANONICAL CONTROL IS WHAT MAKES THIS A MEASUREMENT.  Without it, "both tiers exit 1" is
 * equally consistent with a malformed fixture.  On canonical residues of the SAME shape all three
 * owners run at exit 0 and are BYTE-IDENTICAL cross-tier, so the only thing the IUPAC fixture
 * changes is the degenerate residue.
 *
 * ⚠ THE GATE PINS THE MEASUREMENT, NOT THE REFUSAL.  If the reference is ever fixed to RUN these
 * compositions, the premise cells go RED and this row becomes a real `port` item again — it must be
 * re-classed, not have its assertion loosened.  Fixtures are INLINE so this suite carries no
 * `__tests__/__data__` travel obligation for W10-2.
 *
 * Native→TS-CLI, both spawned.  Skips if the native binary is not built.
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
const HAVE = fs.existsSync(NATIVE);
const d = HAVE ? describe : describe.skip;

const NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
/** `B` (Asp/Asn) and `X` (any) are the EXTENDED residues; everything else is canonical. */
const IUPAC_ROWS = ['A ACDEFGHIKL', 'B ADBEFGAIKL', 'C ACDEWGHIXK', 'D ACNEFGHIKL'];
/** The SAME shape with those two positions made canonical — the control. */
const CLEAN_ROWS = ['A ACDEFGHIKL', 'B ADDEFGAIKL', 'C ACDEWGHIMK', 'D ACNEFGHIKL'];

/** Measured from OWNER_CAPS: the owners with `composes_with_extended_leaf_obs: false`. */
const TRIGGERS = ['--sample-raser', '--sample-raser-persite', '--summed-out-msa'] as const;
/** Owners the 2026-12-06 probe used, which CANNOT trip the guard — kept as the anti-regression leg. */
const NON_TRIGGERS = ['--sample-cat', '--sample-tkfdp'] as const;

const sha = (f: string) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex').slice(0, 16);

d('extended observed residue × a compound-alphabet owner (a re-classed Port row)', () => {
  let dir = '', iupac = '', clean = '';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-extres-'));
    iupac = path.join(dir, 'iupac.sto');
    clean = path.join(dir, 'clean.sto');
    fs.writeFileSync(iupac, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${IUPAC_ROWS.join('\n')}\n//\n`);
    fs.writeFileSync(clean, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${CLEAN_ROWS.join('\n')}\n//\n`);
  });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  const runTS = (input: string, owner: string, out: string) =>
    spawnSync('npx', ['tsx', CLI, 'mcmc', '-i', input, '-m', LG, '-n', '6', '-s', '42', '-o', out, owner],
      { encoding: 'utf-8', timeout: 420000, cwd: REPO });
  const runNative = (input: string, owner: string, out: string) =>
    spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', input, '-m', LG, '-n', '6', '-s', '42', '-o', out, owner],
      { encoding: 'utf-8', timeout: 300000, cwd: REPO });

  // ── THE PREMISE: the reference does not run it either, and it FAILS UNGRACEFULLY. ────────────
  it.each(TRIGGERS)('%s — the reference CRASHES on an extended residue; the native refuses by name', (owner) => {
    const tag = owner.replace(/-/g, '');
    const ts = runTS(iupac, owner, path.join(dir, `ts_${tag}.sto`));
    const rs = runNative(iupac, owner, path.join(dir, `rs_${tag}.sto`));

    // The reference declines — and specifically by THROWING, with a Node stack trace.  Asserting the
    // exit code alone would not distinguish a crash from a graceful refusal, and the distinction is
    // the whole reason this row is `mirrored-refusal` with the native as the better tier.
    expect(ts.status).not.toBe(0);
    expect(ts.stderr).toMatch(/NaN/);
    expect(ts.stderr).toMatch(/^\s+at /m);          // a stack trace: uncaught, not handled

    // The native declines by NAME, at exit 1, with no stack trace.
    expect(rs.status).toBe(1);
    expect(rs.stderr).toMatch(/an EXTENDED observed residue in the input/);
    expect(rs.stderr).toContain(owner);
    expect(rs.stderr).not.toMatch(/^\s+at /m);
  }, 600000);

  // ── THE CONTROL: the same shape with canonical residues agrees byte-for-byte. ────────────────
  it.each(TRIGGERS)('%s — canonical residues run on both tiers and agree byte-for-byte', (owner) => {
    const tag = owner.replace(/-/g, '');
    const tsOut = path.join(dir, `tsc_${tag}.sto`);
    const rsOut = path.join(dir, `rsc_${tag}.sto`);
    const ts = runTS(clean, owner, tsOut);
    const rs = runNative(clean, owner, rsOut);
    expect(ts.status).toBe(0);
    expect(rs.status).toBe(0);
    // Without this the premise cells above are consistent with a simply-malformed fixture.
    expect(sha(rsOut)).toBe(sha(tsOut));
  }, 600000);

  // ── THE ANTI-REGRESSION LEG: the owners the stale probe used must still NOT trip the guard. ──
  // These are what made the row look unsizeable.  If one of them ever starts tripping it, the
  // predicate has widened and the refusal's scope claim needs re-deriving rather than trusting.
  //
  // ⛔⛔ THE ASSERTION IS ON THE MESSAGE, NOT THE EXIT CODE, and that is a correction to this very
  // cell.  Its first version pinned `exit 0` — an INVALID PROBE: `--sample-tkfdp` requires a
  // PROFILE-MIXTURE model and refuses a plain `lg.json` with "requires a profile-mixture model
  // (-m lg-c10.json etc.)", which has nothing whatever to do with the extended-residue guard.  The
  // cell went red for a reason it was not testing — the same class of mistake as the 2026-12-06
  // probe this whole row exists to correct, made inside its own repair.  (Supplying lg-c10.json
  // instead is not the fix either: that run takes >2 minutes, which is not a gate.)
  it.each(NON_TRIGGERS)('%s does NOT trip the extended-residue guard', (owner) => {
    const tag = owner.replace(/-/g, '');
    const rs = runNative(iupac, owner, path.join(dir, `rsn_${tag}.sto`));
    expect(rs.stderr).not.toMatch(/an EXTENDED observed residue in the input/);
  }, 600000);

  // ⚠ NON-VACUITY FOR THE LEG ABOVE.  A `not.toMatch` passes trivially for an owner that refuses
  // EARLY for any unrelated reason, so on its own it would certify nothing.  At least one
  // non-trigger must genuinely RUN to completion with an extended residue present — which is the
  // property the leg is really claiming.
  it('--sample-cat genuinely RUNS with an extended residue (the leg above is not vacuous)', () => {
    const rs = runNative(iupac, '--sample-cat', path.join(dir, 'rsnv_cat.sto'));
    expect(rs.status).toBe(0);
  }, 600000);
});
