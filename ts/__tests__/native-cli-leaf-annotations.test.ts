/**
 * `mcmc --leaf-annotations <feature=file...>` — ported 2026-12-24.
 *
 * ⛔⛔ THE FLAG IS CHAIN-INERT, AND THAT IS WHAT IS PORTED.  ✔ RE-MEASURED on the reference
 * (4-taxon DNA, n=40, `--trace --thinning 1`): with and without the flag the TRACE *and* `-o`
 * are BYTE-IDENTICAL.  And every consumer demands its OWN sidecar — `--masco
 * --leaf-annotations phylogeography.deme=<tsv>` is REFUSED with "--masco requires
 * --masco-deme-data", `--trait-ctmc` likewise with "--trait-ctmc requires --trait-data" — so
 * the generic channel subsumes NOTHING today.  ⇒ what the port owes is the TWO REACHABLE
 * effects, and nothing else: the MANIFEST keys, and chain-start TSV VALIDATION.  It is
 * deliberately NOT wired to any term; if a consumer ever reads this channel on either tier,
 * BOTH need revisiting together.
 *
 * ★★ THE FEATURE VOCABULARY IS NOT VALIDATED, and a port that policed it would refuse input
 * the reference accepts.  `LEAF_ANNOTATION_SPECS` (`ts/leaf-annotations.ts`) is an EMPTY stub
 * — "populated by future plugins" — and the CLI SELF-REGISTERS whatever name it is handed, so
 * ✔ MEASURED: `notafeature=<tsv>` runs, and so does an EMPTY feature name (`=<tsv>`).
 *
 * ⛔⛔ THE REFERENCE HAS TWO PARSERS FOR THE SAME ARGUMENT AND THEY DIFFER ON PURPOSE.  Its
 * manifest-side loop is `if (eq < 0) continue` (SKIP) and its sidecar-loader loop is
 * `exit(1)` (DIE), with the manifest written FIRST.  ✔ MEASURED: `--leaf-annotations
 * noequalssign --manifest m.json` WRITES m.json — raw entry in `options.leafAnnotations`,
 * `inputs.leafAnnotationAbsPaths` OMITTED — and THEN exits 1.  Collapsing the two into one
 * parser loses either the manifest or the refusal.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');
const HAVE = fs.existsSync(NATIVE);
const d = HAVE ? describe : describe.skip;

const INPUT = `# STOCKHOLM 1.0
#=GF NH ((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);
A ACGTACGTAC
B ACGTACGTTC
C AGGTACGTAC
D ACGTACCTAC
//
`;
/** ⚠ NAMED internal nodes — the only shape that can express the "an internal node is not a leaf" case. */
const NAMED = `# STOCKHOLM 1.0
#=GF NH ((A:0.11,B:0.22)x:0.15,(C:0.33,D:0.44)y:0.25)z;
A ACGTACGTAC
B ACGTACGTTC
C AGGTACGTAC
D ACGTACCTAC
//
`;

d('mcmc --leaf-annotations', () => {
  let root = '';
  beforeAll(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-la-'));
    fs.writeFileSync(path.join(root, 'in.sto'), INPUT);
    fs.writeFileSync(path.join(root, 'named.sto'), NAMED);
    fs.writeFileSync(path.join(root, 'ok.tsv'), 'A\teurope\nB\teurope\nC\tasia\nD\tasia\n');
    fs.writeFileSync(path.join(root, 'partial.tsv'), 'A\teurope\nB\teurope\n');
    fs.writeFileSync(path.join(root, 'comments.tsv'), '# a comment\n\nA\teurope\n');
    fs.writeFileSync(path.join(root, 'dates.tsv'), 'A\t2000\nB\t2001\nC\t2002\nD\t2003\n');
    fs.writeFileSync(path.join(root, 'unknown.tsv'), 'A\teurope\nNOSUCH\tasia\n');
    fs.writeFileSync(path.join(root, 'threecol.tsv'), 'A\teurope\tEXTRA\n');
    fs.writeFileSync(path.join(root, 'internal.tsv'), 'A\teurope\nx\tasia\n');
  });
  afterAll(() => { if (root) fs.rmSync(root, { recursive: true, force: true }); });

  // Each tier runs in its OWN cwd with the SAME relative sink names, so a manifest path cannot
  // differ by anything but its directory.
  const run = (native: boolean, tag: string, input: string, extra: string[]) => {
    const dir = path.join(root, `${native ? 'rs' : 'ts'}_${tag}`);
    fs.mkdirSync(dir, { recursive: true });
    const argv = ['mcmc', '-i', path.join(root, input), '-m', LG,
                  '-o', 'out.sto', '--manifest', 'm.json', '-n', '5', '-s', '7', '-q', ...extra];
    const r = native
      ? spawnSync(NATIVE, ['--reproducible', ...argv], { encoding: 'utf-8', timeout: 300000, cwd: dir })
      : spawnSync('npx', ['tsx', CLI, ...argv], { encoding: 'utf-8', timeout: 420000, cwd: dir });
    const mf = path.join(dir, 'm.json');
    const out = path.join(dir, 'out.sto');
    return {
      r, dir,
      manifest: fs.existsSync(mf) ? JSON.parse(fs.readFileSync(mf, 'utf-8')) : null,
      output: fs.existsSync(out) ? fs.readFileSync(out) : null,
    };
  };
  // ⛔⛔ THE TABLE HOLDS BASENAMES, AND `root` IS RESOLVED INSIDE THE TEST BODY.
  //    `it.each(...)` evaluates its table at MODULE LOAD, before `beforeAll` assigns `root`, so a
  //    table built with `path.join(root, …)` captures the EMPTY string and every cell runs against
  //    a bare basename.  ✔ MEASURED when it bit: all seven accept cells failed with
  //    `ENOENT … open 'ok.tsv'` — and, far worse, the five REFUSAL cells PASSED, because a
  //    nonexistent sidecar makes BOTH tiers exit 1 and the native's own `read --leaf-annotations
  //    <f>=<p>: No such file` still matched the `/--leaf-annotations/` needle.  A refusal cell is
  //    green against ANY breakage unless it pins the refusal it is actually about.
  const laOf = (s: string) => `phylogeography.deme=${path.join(root, s)}`;

  // ───────────────────────── accepted cuts: byte-identical, manifest equal ─────────────────
  //    Each row is (tag, input, (root) => argv) so the paths resolve at RUN time.
  type Cut = [string, string, () => string[]];
  const ACCEPT: Cut[] = [
    ['valid', 'in.sto', () => ['--leaf-annotations', laOf('ok.tsv')]],
    // ⚠ a sidecar covering only SOME leaves is ACCEPTED — the CLI self-registers each feature
    //   with `requiredPerLeaf: false`, so a partial TSV must NOT be refused.
    ['partial', 'in.sto', () => ['--leaf-annotations', laOf('partial.tsv')]],
    ['comments', 'in.sto', () => ['--leaf-annotations', laOf('comments.tsv')]],
    // ⚠ an EMPTY feature name and an UNREGISTERED one both run; see the header.
    ['empty-feature', 'in.sto', () => ['--leaf-annotations', `=${path.join(root, 'ok.tsv')}`]],
    ['unknown-feature', 'in.sto', () => ['--leaf-annotations', `notafeature=${path.join(root, 'ok.tsv')}`]],
    ['two-pairs', 'in.sto', () => ['--leaf-annotations', laOf('ok.tsv'),
                                   `sampling.date=${path.join(root, 'dates.tsv')}`]],
    ['with-dates', 'in.sto', () => ['--dates', path.join(root, 'dates.tsv'),
                                    '--leaf-annotations', laOf('ok.tsv')]],
  ];

  it.each(ACCEPT)('native == TS: %s', (tag, input, argv) => {
    const extra = argv();
    const ts = run(false, tag, input, extra);
    const rs = run(true, tag, input, extra);
    // ⚠ Carry the stderr into the failure message: a bare "expected 0, received 1" on a
    //   SPAWNED tier says nothing about which tier failed or why.
    expect(`ts exit=${ts.r.status} ${ts.r.stderr ?? ''}`).toMatch(/^ts exit=0/);
    expect(`rs exit=${rs.r.status} ${rs.r.stderr ?? ''}`).toMatch(/^rs exit=0/);
    // the chain
    expect(rs.output).not.toBeNull();
    expect(rs.output!.equals(ts.output!)).toBe(true);
    // the two REACHABLE effects
    expect(rs.manifest.inputs).toEqual(ts.manifest.inputs);
    const strip = (m: Record<string, unknown>) => {
      const c = { ...m };
      for (const k of ['timestamp', 'gitSha', 'evolmovesVersion']) delete c[k];
      return c;
    };
    expect(strip(rs.manifest.options)).toEqual(strip(ts.manifest.options));
  }, 900000);

  // ───────────────────────── refused cuts: SAME exit, and the manifest still written ───────
  // ⛔ EACH ROW CARRIES ITS OWN NEEDLE.  A shared `/--leaf-annotations/` needle is satisfied by
  //    the WRONG refusal — which is exactly how these five passed against a broken fixture.
  type Refusal = [string, string, () => string[], RegExp];
  const REFUSE: Refusal[] = [
    ['unknown-taxon', 'in.sto', () => ['--leaf-annotations', laOf('unknown.tsv')],
     /taxon "NOSUCH" is not in the input tree/],
    ['three-columns', 'in.sto', () => ['--leaf-annotations', laOf('threecol.tsv')],
     /line 1: expected exactly 2 tab-separated columns, got 3/],
    ['no-equals', 'in.sto', () => ['--leaf-annotations', 'noequalssign'],
     /entry 'noequalssign' must be feature=file/],
    ['missing-file', 'in.sto', () => ['--leaf-annotations', 'phylogeography.deme=/nonexistent-la.tsv'],
     /read --leaf-annotations phylogeography\.deme=\/nonexistent-la\.tsv/],
    // ⛔ an INTERNAL node name is a DIFFERENT mistake from an unknown one, with a different
    //    remedy — the reference raises them from two different functions, and the native's
    //    `leaf_node_by_name` keeps them separable.  A bare "not a leaf" for both would send the
    //    reader of a typo'd row looking for a tree problem.
    ['internal-node', 'named.sto', () => ['--leaf-annotations', laOf('internal.tsv')],
     /taxon "x" is an INTERNAL node/],
  ];

  it.each(REFUSE)('native refuses what TS refuses: %s', (tag, input, argv, needle) => {
    const extra = argv();
    const ts = run(false, tag, input, extra);
    const rs = run(true, tag, input, extra);
    expect(ts.r.status).not.toBe(0);
    expect(rs.r.status).toBe(ts.r.status);
    // the refusal THIS cell is about — not merely "some --leaf-annotations refusal"
    expect(rs.r.stderr).toMatch(needle);
    expect(rs.r.stderr).not.toMatch(/unexpected argument|not ported|deferred-by-name/);
    // ★★ THE PLACEMENT IS THE DELIVERABLE, and this is the cell that pins it.  The first cut
    //    put the validation beside the `--dates` reader, which lives INSIDE
    //    `let mode2_json = if time_tree`, so every one of these five cases exited 0 on a run
    //    without `--time-tree` while the reference exited 1.  A refusal that cannot be reached
    //    is not a refusal.
    expect(rs.manifest).not.toBeNull();   // the reference writes it BEFORE validating
    expect(ts.manifest).not.toBeNull();
  }, 900000);

  // ⛔ …and the SAME five must still refuse WITH `--time-tree`, so a future edit cannot "fix"
  //    the placement by moving it back under the Mode-2 gate and pass this suite on the
  //    dated path alone.
  it.each(REFUSE)('…and still refuses under --time-tree: %s', (tag, input, argv, needle) => {
    const rs = run(true, `tt_${tag}`, input, [...argv(), '--time-tree']);
    expect(rs.r.status).toBe(1);
    expect(rs.r.stderr).toMatch(needle);
  }, 900000);

  // ───────────────────────── the two reachable effects, pinned directly ────────────────────
  it('the manifest records the flag: ARRAY in options, RESOLVED pairs in inputs', () => {
    const rs = run(true, 'mf', 'in.sto',
      ['--dates', path.join(root, 'dates.tsv'), '--leaf-annotations', laOf('ok.tsv')]);
    expect(rs.r.status).toBe(0);
    // commander-VARIADIC ⇒ a JSON ARRAY of the RAW arguments
    expect(Array.isArray(rs.manifest.options.leafAnnotations)).toBe(true);
    expect(rs.manifest.options.leafAnnotations).toEqual([laOf('ok.tsv')]);
    // ⛔ ORDER: the `--leaf-annotations` entries come FIRST, the synthetic `sampling.date`
    //    entry for `--dates` LAST — the reference's own assembly order.
    const abs = rs.manifest.inputs.leafAnnotationAbsPaths;
    expect(abs.map((e: { feature: string }) => e.feature))
      .toEqual(['phylogeography.deme', 'sampling.date']);
    // `options` keeps the RAW argument; `inputs` RESOLVES it
    expect(abs[0].path).toBe(path.join(root, 'ok.tsv'));
  }, 900000);

  it('the key is OMITTED when no sidecar is supplied, and when the entry is malformed', () => {
    const none = run(true, 'none', 'in.sto', []);
    expect(none.r.status).toBe(0);
    expect('leafAnnotationAbsPaths' in none.manifest.inputs).toBe(false);

    // ⛔ the two-parser behaviour: the manifest-side loop SKIPS a malformed entry (so the key
    //    is absent) while keeping the raw argument in `options`, and the LOADER then dies.
    const bad = run(true, 'badmf', 'in.sto', ['--leaf-annotations', 'noequalssign']);
    expect(bad.r.status).toBe(1);
    expect(bad.manifest).not.toBeNull();
    expect('leafAnnotationAbsPaths' in bad.manifest.inputs).toBe(false);
    expect(bad.manifest.options.leafAnnotations).toEqual(['noequalssign']);
  }, 900000);

  it('the flag is CHAIN-INERT on both tiers — the premise the port rests on', () => {
    const extra = ['--trace', 'tr.tsv', '--thinning', '1'];
    const withFlag = run(true, 'inert_with', 'in.sto', [...extra, '--leaf-annotations', laOf('ok.tsv')]);
    const without = run(true, 'inert_without', 'in.sto', extra);
    expect(withFlag.r.status).toBe(0);
    expect(without.r.status).toBe(0);
    expect(withFlag.output!.equals(without.output!)).toBe(true);
    const tr = (x: { dir: string }) => fs.readFileSync(path.join(x.dir, 'tr.tsv'));
    expect(tr(withFlag).equals(tr(without))).toBe(true);
    // non-vacuity: the trace has to carry something for the comparison to mean anything
    expect(tr(without).toString().trim().split('\n').length).toBeGreaterThan(3);
  }, 900000);
});
