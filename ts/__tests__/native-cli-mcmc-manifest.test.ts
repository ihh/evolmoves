/**
 * `mcmc --manifest <file>` — ported 2026-12-23.
 *
 * ⛔ NOT `buildRunManifest`.  The reference's `mcmc --manifest` writes the RAW commander options bag
 * (`ts/cli/evolmoves.ts writeManifest`, called BEFORE the run starts); `buildRunManifest` is the
 * EvolBrew / `import` path.  ✔ MEASURED: 258 option keys here against the builder's ~310, so the
 * builder cannot serve this flag.
 *
 * ★★ THE KEY SET AND THE VALUE TYPES ARE BOTH DERIVED FROM THE OPTION SPEC, and both were MEASURED
 * before any of the port was written — which is what stopped two silent wrong answers:
 *
 *   keys  = {spec rows with a FIELD-level default} ∪ {negation booleans} ∪ {supplied}
 *   value = a supplied flag WITH a value -> its raw string
 *           a supplied VALUELESS flag    -> a real JSON boolean (false for a `--no-…`)
 *           otherwise                    -> the spec default STRING, verbatim
 *
 * ⛔ The second line is the one a reasonable port gets wrong: 253 of the 258 values are STRINGS,
 * because the manifest records commander's bag BEFORE `coerceOption` types it — an `int` option is
 * `"1000"`.  And the type is decided by WHETHER COMMANDER SET THE KEY, not by the option's `kind`:
 * `minimalRealignEnvelope` is the string `"false"` (spec-defaulted) in the same manifest where
 * `gtrNormalize` is a real `false` (supplied `--no-gtr-normalize`).
 *
 * ⚠ `evolmovesVersion` is EXCLUDED from the comparison, and not as a convenience: the reference's
 * value is ENVIRONMENT-DEPENDENT.  `readEvolmovesVersion()` resolves `package.json` through
 * `__dirname`, which does not exist under ESM, so ✔ it is `"0.0.0"` under `npx tsx` (the production
 * CLI) and `"1.0.0"` under jest.  There is no single value a port could match, so the native emits
 * the TRUE version; the field is informational (`readManifest` validates `manifestVersion` and
 * `command`, never this) so nothing downstream is affected.  `timestamp`/`gitSha` are excluded as
 * wall-clock/HEAD, with their SHAPE asserted instead.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');
const FIX = path.join(__dirname, '__data__', 'protein-clean4.stk');
const HAVE = fs.existsSync(NATIVE);
const d = HAVE ? describe : describe.skip;

/** Volatile or structurally unmatchable; see the header. */
const EXCLUDED = ['timestamp', 'gitSha', 'evolmovesVersion'] as const;

d('mcmc --manifest', () => {
  let root = '';
  beforeAll(() => { root = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-mf-')); });
  afterAll(() => { if (root) fs.rmSync(root, { recursive: true, force: true }); });

  // ⚠ Each tier runs in its OWN cwd with the SAME relative filenames, so `outputs.outputAbsPath`
  //   differs by directory alone.  Comparing them would be comparing the harness, so the envelope
  //   check asserts the SHAPE of those paths rather than their text.
  const run = (native: boolean, tag: string, extra: string[]) => {
    const dir = path.join(root, `${native ? 'rs' : 'ts'}_${tag}`);
    fs.mkdirSync(dir, { recursive: true });
    const argv = ['mcmc', '-i', FIX, '-m', LG, '-o', 'out.sto', '--manifest', 'm.json', ...extra];
    const r = native
      ? spawnSync(NATIVE, ['--reproducible', ...argv], { encoding: 'utf-8', timeout: 300000, cwd: dir })
      : spawnSync('npx', ['tsx', CLI, ...argv], { encoding: 'utf-8', timeout: 420000, cwd: dir });
    const f = path.join(dir, 'm.json');
    return { r, manifest: fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, 'utf-8')) : null, dir };
  };

  const CUTS: Array<[string, string[]]> = [
    ['defaults', ['-n', '5', '-s', '7']],
    ['supplied-non-defaults', ['-n', '11', '-s', '3', '--thinning', '2', '--burn-in', '2']],
    ['boolean-on', ['-n', '5', '-s', '7', '--gtr']],
    ['negation-flipped', ['-n', '5', '-s', '7', '--no-gtr-normalize']],
    ['enum-and-number', ['-n', '5', '-s', '7', '--reattach-attach', 'uniform', '--pendant-sigma', '0.7']],
    ['no-default-flag', ['-n', '5', '-s', '7', '--gamma', '4']],
    ['trace-sink', ['-n', '5', '-s', '7', '--trace', 'tr.tsv', '--thinning', '1']],
    ['three-booleans', ['-n', '5', '-s', '7', '--gtr', '--no-gtr-normalize', '--sample-indel']],
    ['flag-equals-value', ['-n', '5', '-s', '7', '--pendant-sigma=0.4']],
  ];

  it.each(CUTS)('native == TS options bag: %s', (tag, extra) => {
    const ts = run(false, tag, extra);
    const rs = run(true, tag, extra);
    expect(ts.r.status).toBe(0);
    expect(rs.r.status).toBe(0);
    expect(rs.manifest).not.toBeNull();
    // The KEY SET and every VALUE, compared as data.
    expect(Object.keys(rs.manifest.options).sort()).toEqual(Object.keys(ts.manifest.options).sort());
    expect(rs.manifest.options).toEqual(ts.manifest.options);
    expect(rs.manifest.manifestVersion).toBe(ts.manifest.manifestVersion);
    expect(rs.manifest.command).toBe(ts.manifest.command);
    expect(rs.manifest.inputs).toEqual(ts.manifest.inputs);
  }, 900000);

  // ★★ NON-VACUITY, and it carries the gate.  253 of 258 values are the spec's own defaults, so a
  //    port that IGNORED argv entirely would match on the `defaults` cut.  These assert that a
  //    supplied flag actually reaches the bag and OVERRIDES the default.
  it('a supplied flag overrides its default in BOTH tiers', () => {
    const base = run(false, 'nv_base', ['-n', '5', '-s', '7']);
    const ts = run(false, 'nv_ts', ['-n', '11', '-s', '3', '--thinning', '2']);
    const rs = run(true, 'nv_rs', ['-n', '11', '-s', '3', '--thinning', '2']);
    for (const x of [base, ts, rs]) expect(x.r.status).toBe(0);
    // the default bag really does differ from the supplied one (so the cells above are not vacuous)
    expect(ts.manifest.options.iterations).not.toBe(base.manifest.options.iterations);
    for (const [k, v] of [['iterations', '11'], ['seed', '3'], ['thinning', '2']] as const) {
      expect(ts.manifest.options[k]).toBe(v);
      expect(rs.manifest.options[k]).toBe(v);
    }
  }, 900000);

  // ⛔ The value-TYPE rule, pinned directly: these three live in ONE manifest with three different
  //    encodings, and a port that keyed the type off the option's `kind` would get two of them wrong.
  it('boolean encoding follows WHETHER COMMANDER SET IT, not the option kind', () => {
    const extra = ['-n', '5', '-s', '7', '--gtr', '--no-gtr-normalize', '--sample-indel'];
    const ts = run(false, 'ty_ts', extra);
    const rs = run(true, 'ty_rs', extra);
    for (const x of [ts, rs]) {
      expect(x.r.status).toBe(0);
      expect(x.manifest.options.gtr).toBe(true);                       // supplied valueless -> bool
      expect(x.manifest.options.sampleIndel).toBe(true);               // ditto
      expect(x.manifest.options.gtrNormalize).toBe(false);             // supplied negation -> false
      expect(x.manifest.options.cmixtureNormalize).toBe(true);         // absent negation   -> true
      expect(x.manifest.options.minimalRealignEnvelope).toBe('false'); // spec default -> STRING
      expect(typeof x.manifest.options.iterations).toBe('string');     // an int, as a string
    }
  }, 900000);

  it('the volatile trio has the right SHAPE on both tiers', () => {
    const ts = run(false, 'vol_ts', ['-n', '5', '-s', '7']);
    const rs = run(true, 'vol_rs', ['-n', '5', '-s', '7']);
    for (const x of [ts, rs]) {
      expect(x.r.status).toBe(0);
      expect(x.manifest.timestamp).toMatch(/^\d{4}-\d{2}-\d{2}T[\d:.]+Z$/);
      expect(typeof x.manifest.evolmovesVersion).toBe('string');
      if (x.manifest.gitSha !== null) expect(x.manifest.gitSha).toMatch(/^[0-9a-f]{40}$/);
      // outputs are per-cwd, so the SHAPE is what is comparable
      expect(x.manifest.outputs.outputAbsPath).toMatch(/\/out\.sto$/);
      expect(x.manifest.outputs.traceAbsPath).toBeNull();
    }
    for (const k of EXCLUDED) expect(k in ts.manifest).toBe(true);
  }, 900000);

  it('the native no longer claims the flag is unported, and says it wrote the file', () => {
    const rs = run(true, 'note', ['-n', '5', '-s', '7']);
    expect(rs.r.status).toBe(0);
    expect(rs.r.stderr).toMatch(/Wrote run manifest to/);
    expect(rs.r.stderr).not.toMatch(/not ported|deferred-by-name/);
    // and -q suppresses the note, as it does on the reference
    const q = run(true, 'note_q', ['-n', '5', '-s', '7', '-q']);
    expect(q.r.status).toBe(0);
    expect(q.r.stderr).not.toMatch(/Wrote run manifest/);
  }, 900000);
  // ★★ THE VARIADIC CELL, and it exists because its absence shipped a live defect.
  //    `--families <files...>` is commander-VARIADIC, so the reference records a JSON ARRAY of
  //    every path.  The first cut of this port stored only the FIRST token, as a string — a
  //    manifest `launch` would replay as a DIFFERENT, single-family run.  Every one of the nine
  //    parity cuts above passed with that bug present, because not one of them passes a variadic
  //    flag.
  //
  //    ⛔ The discriminator is `...>` but NOT `,...>`: of the four spec flags whose `cliFlag`
  //    contains `...`, only these two are variadic.  `--bdsky-change-times <t,...>` and
  //    `--bdmm-change-times <t,...>` take ONE argument that happens to be a comma-list, so
  //    treating them as variadic would swallow the NEXT flag's value — which is why the control
  //    cell below is not optional.
  it('a VARIADIC flag is an ARRAY of every token, on both tiers', () => {
    const f1 = path.join(root, 'f1.stk');
    const f2 = path.join(root, 'f2.stk');
    fs.copyFileSync(FIX, f1);
    fs.copyFileSync(FIX, f2);
    const extra = ['-n', '5', '-s', '7', '--families', f1, f2];
    const ts = run(false, 'var_ts', extra);
    const rs = run(true, 'var_rs', extra);
    for (const x of [ts, rs]) {
      expect(x.r.status).toBe(0);
      expect(x.manifest.options.families).toEqual([f1, f2]);
    }
    // the whole bag still agrees, with the array in it
    expect(rs.manifest.options).toEqual(ts.manifest.options);

    // ⚠ And a SINGLE occurrence is still an ARRAY, not a bare string — the shape a port that
    //   stored the raw token would get wrong even with one family.
    const one = ['-n', '5', '-s', '7', '--families', f1];
    const ts1 = run(false, 'var1_ts', one);
    const rs1 = run(true, 'var1_rs', one);
    for (const x of [ts1, rs1]) {
      expect(x.r.status).toBe(0);
      expect(Array.isArray(x.manifest.options.families)).toBe(true);
      expect(x.manifest.options.families).toEqual([f1]);
    }
  }, 900000);

  // ⛔ THE CONTROL that keeps the predicate narrow: a `<t,...>` flag is ONE comma-list argument.
  //    If it were treated as variadic it would swallow `--bdsky-intervals`, and `3` with it.
  it('a COMMA-LIST flag stays one string and does not swallow the next flag', () => {
    const extra = ['-n', '5', '-s', '7', '--time-tree', '--bdsky',
                   '--bdsky-change-times', '0.1,0.2', '--bdsky-intervals', '3'];
    const ts = run(false, 'cl_ts', extra);
    const rs = run(true, 'cl_rs', extra);
    for (const x of [ts, rs]) {
      expect(x.r.status).toBe(0);
      expect(x.manifest.options.bdskyChangeTimes).toBe('0.1,0.2');
      expect(x.manifest.options.bdskyIntervals).toBe('3');
    }
    expect(rs.manifest.options).toEqual(ts.manifest.options);
  }, 900000);

  // ★★ RE-BASELINED 2026-12-26, and the red was the DESIGNED SIGNAL.  `--leaf-annotations
  //    <feature=file...>` is the OTHER variadic flag, and this cell used to pin it as REFUSED —
  //    the clap-arity half of that pin is what the original defect was about: a single-valued
  //    declaration made two `feature=file` pairs exit 2 with a usage dump, so the user never saw
  //    the message naming what was missing.  ✔ The flag was PORTED on 2026-12-24 and that commit
  //    did not re-run this tier, so the pin sat red at HEAD.
  //    ⛔ The replacement is STRICTLY STRONGER than the refusal it replaces, and it keeps the
  //    ARITY claim — which is the part this cell exists for.  At BOTH arities the native must now
  //    (a) exit 0, (b) never print clap's `unexpected argument` (the original defect), and
  //    (c) record the flag in the manifest AS A JSON ARRAY of every pair supplied, matching the
  //    reference key for key.  A single-valued port would satisfy (a) and (b) and fail (c) at the
  //    two-pair arity — which is exactly the variadic defect this suite was written to catch.
  it('the second variadic flag RUNS at either arity and records an ARRAY', () => {
    const a = path.join(root, 'ann1.tsv');
    const b = path.join(root, 'ann2.tsv');
    fs.writeFileSync(a, 'A\teurope\nB\teurope\nC\tasia\nD\tasia\n');
    fs.writeFileSync(b, 'A\t2000\nB\t2001\nC\t2002\nD\t2003\n');
    for (const [tag, extra, pairs] of [
      ['la1', ['-n', '5', '-s', '7', '--leaf-annotations', `phylogeography.deme=${a}`], 1],
      ['la2', ['-n', '5', '-s', '7', '--leaf-annotations', `phylogeography.deme=${a}`, `sampling.date=${b}`], 2],
    ] as Array<[string, string[], number]>) {
      const rs = run(true, tag, extra);
      expect(rs.r.status).toBe(0);
      expect(rs.r.stderr).not.toMatch(/unexpected argument/);   // the original clap-arity defect
      const ts = run(false, `${tag}_ts`, extra);
      expect(ts.r.status).toBe(0);
      // ★ THE VARIADIC CLAIM: an ARRAY of every pair, not the first one as a string.
      const got = (rs.manifest.options as Record<string, unknown>).leafAnnotations;
      expect(Array.isArray(got)).toBe(true);
      expect((got as unknown[]).length).toBe(pairs);
      expect(got).toEqual((ts.manifest.options as Record<string, unknown>).leafAnnotations);
    }
  }, 900000);
});
