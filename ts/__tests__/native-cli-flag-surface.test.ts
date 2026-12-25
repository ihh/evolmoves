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
 *  • PARSED-BUT-REFUSED BY NAME (exit 1, each naming what is missing): `--auto`, `--chains`, `--asdsf`,
 *    `--nn-log-trajectories`.  ⚠ `--families`, `--family-workers`, `--shared-tree` and
 *    `--subst-model` have since been PORTED and are no longer in this list; what is pinned for the
 *    first three is now only their PRECONDITION (each is meaningless without `--families`).
 *    (`--subst-model`'s FIXED-MATRIX branch was the last half to land, 2026-12-22.)
 *
 * `--json` is deliberately absent from both lists: TS `mcmc` has no `--json` option either, so
 * "unknown/unexpected argument" on both tiers is already the faithful answer — pinned below so a future
 * TS addition shows up here.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { OPTION_SPECS } from '../options-spec';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });

const NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');

// Each refused flag: its argv form and a distinctive fragment of the message it must produce.
const REFUSED: Array<{ argv: string[]; needle: string; precondition?: boolean }> = [
  // ★ RE-BASELINED (F-1): `--families` is no longer refused outright — its UNCOUPLED cut (no shared
  //   sampling terms) is PORTED and byte-identical to the reference.  The pin therefore moves to the
  //   COUPLED composition, which IS still unported.  ⛔ Keeping a bare `--families` probe here would
  //   have been a pin on a refusal that no longer exists; narrowing it is the re-baseline, and this
  //   cell retires when F-4 lands.
  // ⛔⛔ ALL THREE RE-POINTED 2026-12-21, and they had been RED AT HEAD — pre-existing, not caused by
  //    the change that found them.  They went stale when `--families` (F-1…F-5) and `--shared-tree`
  //    shipped and those commits did not re-run this tier: the recorded lesson, *a commit that lifts
  //    a refusal owes the tier that pins it*, paid again.
  //    ⚠ Two of the three were ALSO probing with a NONEXISTENT path (`other.sto`), so once the flag
  //    was ported the refusal they saw was `read other.sto: No such file` — a message about the
  //    FIXTURE, not about the flag.  A refusal pin must name a guard that can still fire.
  //    ✔ MEASURED: `--sample-indel --families` is now the SHIPPED coupled path (it prints
  //    "Shared (global) parameters: indel.rates"), so the only thing left to pin for these flags is
  //    the PRECONDITION — each is meaningless without `--families`, and says so.
  { argv: ['--family-workers', '2'], needle: 'has no meaning without --families', precondition: true },
  { argv: ['--shared-tree'], needle: 'no effect without --families', precondition: true },
  // ★ RE-POINTED 2026-12-25: `--auto` was NARROWED, not ported — bare `--auto` still selects the
  //   unported multi-chain ASDSF stop and is still refused, but it is now ACCEPTED where it is
  //   redundant (`--auto --target-ess`, `--replica --auto`), so the message moved.  The needle
  //   follows it; deleting the row would stop pinning a refusal that is still live.
  { argv: ['--auto'], needle: '--auto alone selects the MULTI-CHAIN ASDSF' },
  { argv: ['--chains', '4'], needle: '--chains sets the number of independent chains' },
  { argv: ['--asdsf', '0.01'], needle: '--asdsf sets the threshold' },
  // ★★ RE-POINTED AGAIN 2026-12-22: `--subst-model <FIXED MATRIX>` is now PORTED TOO, so this row is
  //    GONE rather than re-worded — both branches of the flag run.  Its departure is the designed
  //    signal of a lifted refusal, and the COMPLETE-SURFACE probe below still asserts the flag is
  //    DEFINED (the property that must not regress).  Parity is gated by `native-cli-subst-model`,
  //    which compares the TRACE: ✔ MEASURED, three of four protein matrices leave `-o` byte-identical
  //    while every trace differs, so an `-o`-only probe here would have been blind to the port.
  //    ⚠ A TYPO is still refused, and `native-cli-subst-model` pins that message.
  // ★ ROW GONE 2026-12-25: `--nn-log-trajectories` is PORTED (byte-identical JSONL on three
  //   cuts).  The COMPLETE-SURFACE probe below still covers it — it asserts every TS `mcmc` flag
  //   is DEFINED, which is the property that must not regress; what changed is that it no longer
  //   refuses.  Gate: `native-cli-nn-log-trajectories.test.ts`.

  // ★ 2026-10-28 owner-composition sweep — FIVE more TS `mcmc` flags were still UNDEFINED here, so a copied
  // TS command line died with clap's `unexpected argument` (exit 2; `--max-seconds` helpfully suggested
  // `--masco`).  Exactly the class the eight above already fixed; CLAUDE.md's "the mcmc FLAG SURFACE now
  // covers every TS flag" was stale by six (these five plus `--strict-input`, which is IMPLEMENTED — see the
  // acceptance test below, and `-m` which became OPTIONAL like TS's).
  // ⚠ `--max-seconds`, `--ledger-tier` and `--trait-kind` were REMOVED from this table on 2026-12-07:
  // they are PORTED (gate `native-cli-front-door-flags.test.ts`).  The COMPLETE-SURFACE probe below
  // still covers them — it asserts every TS `mcmc` flag is DEFINED, which is the property that must not
  // regress; what changed is only that they no longer refuse.
  // ⚠ ROW GONE: `mcmc --manifest` was PORTED on 2026-12-23 and that commit did not re-run this
  //   tier, so this row had been RED at HEAD ever since — *a commit that lifts a refusal owes the
  //   tier that pins it*, paid again.  Gate: `native-cli-manifest.test.ts`.

  { argv: ['--diagnostics-json', 'd.json'], needle: '--diagnostics-json is not ported yet' },
  { argv: ['--trace-dashboard', 'd.html'], needle: '--trace-dashboard (write the standalone HTML trace dashboard)' },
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

  for (const { argv, needle, precondition } of REFUSED) {
    test(`${argv[0]}: named refusal (exit 1), not a clap "unexpected argument" abort`, () => {
      const r = runNative([...base(), '-o', path.join(dir, `r${argv[0]}.sto`), ...argv]);
      expect(r.status).toBe(1);                                 // a clap abort is exit 2
      expect(r.stderr).not.toContain('unexpected argument');
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).toContain(needle);
      // ⛔ A PRECONDITION is not a DEFERRAL, and conflating them is how a ported flag keeps being
      //    described as missing.  `--family-workers` / `--shared-tree` are PORTED; what is refused is
      //    a command line that would do NOTHING (the flag without `--families`), so the message must
      //    NOT claim something is unported — and this cell asserts that it does not.
      if (precondition) expect(r.stderr).not.toContain('deferred-by-name');
      else expect(r.stderr).toContain('deferred-by-name');
    });
  }

  /**
   * ★ THE COMPLETE-SURFACE GATE (2026-10-28 owner-composition sweep).  The hand-maintained `REFUSED`
   * table above can only pin the flags someone remembered; the CLAUDE.md claim "the mcmc FLAG SURFACE now
   * covers every TS flag" was STALE BY SIXTEEN when it was last measured (five output/budget flags, ten
   * multi-family/replica/annotation flags, and `--strict-input`), and the only reason anybody found out was
   * a full diff.  So DIFF IT, every run: every `command: 'mcmc'` flag in the TS option spec must be DEFINED
   * in the native clap set, i.e. must not produce clap's `unexpected argument`.
   *
   * The probe passes the flag ALONE (no value — passing one makes clap report "unexpected argument '1'"
   * for a BOOLEAN flag, a false positive) and points `-i` at a nonexistent file so the run dies
   * immediately after parsing.  `unexpected argument '<flag>'` means the flag is undefined (the defect);
   * anything else — "a value is required", a named refusal, an input-read error — means clap accepted the
   * flag, which is all this gate asserts.  (Whether a DEFINED flag is implemented or refused-by-name is
   * the `REFUSED` table's job.)
   */
  test('COMPLETE SURFACE: every TS mcmc flag is DEFINED natively (no clap "unexpected argument")', () => {
    // ★★ **Reads the option spec as DATA, not as source TEXT — and that fixed a real hole.**
    //
    // This used to `readFileSync('ts/options-spec.ts')` and scrape it with
    // `/command: 'mcmc'[^}]*?cliFlag: "(--[a-z0-9-]+)/g`. Two things went wrong with that:
    //
    // ⛔ (1) It MISSED 9 of 375 flags — every option whose `cliFlag` starts with a SHORT alias, because
    //    the pattern required `cliFlag: "` to be followed IMMEDIATELY by `--`. The nine are
    //    `-i/--input`, `-m/--model`, `-o/--output`, `-n/--iterations`, `-s/--seed`, `-t/--thinning`,
    //    `-b/--burn-in`, `-q/--quiet`, `-v/--verbose`: the most-used flags in the whole CLI, never
    //    probed by the test named COMPLETE SURFACE.
    //
    // ⚠ (2) When the spec's 479 entries moved into `options-spec.generated.ts` (authorship moved to
    //    Rust, 2026-11-29) the regex matched NOTHING. The tripwire below is the only reason that
    //    surfaced as a red test instead of as a permanently vacuous green one — a text scrape depends
    //    on where the data happens to live AND on how it happens to be quoted.
    const flags = new Set<string>();
    for (const s of OPTION_SPECS) {
      if (s.command !== 'mcmc') continue;
      const long = /--[a-z0-9-]+/.exec(s.cliFlag);
      if (long) flags.add(long[0]);
    }
    // Tripwire: the spec is still reachable and still populated. Kept (not dropped as "now impossible")
    // because an import that resolved to an empty array would make every assertion below vacuous.
    expect(flags.size).toBeGreaterThan(300);
    const undefinedFlags: string[] = [];
    for (const f of flags) {
      const r = spawnSync(NATIVE, ['mcmc', '-i', '/nonexistent/evm-probe.sto', f],
        { encoding: 'utf-8', timeout: 30000, cwd: REPO });
      if ((r.stderr ?? '').includes(`unexpected argument '${f}`)) undefinedFlags.push(f);
    }
    expect(undefinedFlags).toEqual([]);
  }, 300000);

  test('--strict-input: ACCEPTED (implemented), not refused and not a clap abort', () => {
    // TS `--strict-input` rejects an unknown input character instead of decoding it leniently to the full
    // wildcard.  It was undefined natively (clap exit 2) until the 2026-10-28 sweep ported the lenient/strict
    // decode into `io::parse_tree_and_msa_tol`.
    const r = runNative([...base(), '-o', path.join(dir, 'strict.sto'), '--strict-input']);
    expect(r.stderr ?? '').not.toContain('unexpected argument');
    expect(r.stderr ?? '').not.toContain('deferred-by-name');
    expect(r.status).toBe(0);
  });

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

  test('★ W6.A-3: --gpu on a build WITHOUT the gpu feature WARNS instead of being a silent no-op', () => {
    // ⛔ MEASURED before the fix: `--gpu felsenstein` gave `-o` output BYTE-IDENTICAL to a run with no
    //    flag, exit 0, and **stderr 0 bytes** — every device kernel is `#[cfg(feature = "gpu")]` and
    //    compiles out.  A GPU measurement taken with the canonical binary was a guaranteed FALSE NULL
    //    that looked like a successful run, which is the silent fallback this project forbids.
    // ⚠ FEATURE-AWARE, and its sibling below is the other half.  ⛔ MEASURED FOOT-GUN: `cargo test
    //   --features "cli gpu"` writes to the SAME `rust/target/release/evolmoves` path the 73
    //   `native-cli-*` suites spawn, so running the gpu tier silently swaps the binary under every one
    //   of them.  A test that assumed the canonical build would then fail with a confusing message
    //   about the wrong branch — which is exactly what happened while this test was being written.
    const info0 = spawnSync(NATIVE, ['build-info'], { encoding: 'utf-8', timeout: 60000, cwd: REPO });
    const feats: string[] = info0.status === 0 ? (JSON.parse(info0.stdout).cargo_features ?? []) : [];
    if (feats.includes('gpu')) {
      // eslint-disable-next-line no-console
      console.warn('[W6.A-3] SKIPPED: this binary IS a gpu build (--features', feats.join('+'),
        '); the gpu half is the sibling test.  Rebuild with `--features cli` to exercise the warn.');
      return;
    }
    // ⚠ NOT `runNative`: that helper prepends `--reproducible`, and `--gpu × --reproducible` is a
    //   DIFFERENT, pre-existing refusal (contradictory tiers, exit 1).  Using it here would have made
    //   this test green against the wrong code path — it measured that refusal, not the warn.
    const gpuRun = (extra: string[]) =>
      spawnSync(NATIVE, ['mcmc', ...base(), ...extra], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
    const n = gpuRun(['-o', path.join(dir, 'gpu-warn.sto'), '--gpu', 'felsenstein']);
    expect(n.status).toBe(0);                        // WARN-and-continue, not refuse: the reference's
    expect(n.stderr).toContain('built WITHOUT the GPU host'); // own --gpu falls back too (D-C)
    expect(n.stderr).toContain('false null');        // it must say what the run is NOT
    // ...and the DEFAULT stays silent, so this cannot become background noise.
    const q = gpuRun(['-o', path.join(dir, 'gpu-quiet.sto')]);
    expect(q.status).toBe(0);
    expect(q.stderr).toBe('');
    const nei = gpuRun(['-o', path.join(dir, 'gpu-nei.sto'), '--gpu', 'neither']);
    expect(nei.stderr).toBe('');
    // ⚠ EXACTLY ONE message on a non-gpu build: the WARN, not the warn plus an offload report.
    expect(n.stderr.trim().split('\n')).toHaveLength(1);
    // ...and the chain is UNCHANGED: the warning is a message, not a behaviour change.
    expect(fs.readFileSync(path.join(dir, 'gpu-warn.sto'), 'utf-8'))
      .toBe(fs.readFileSync(path.join(dir, 'gpu-quiet.sto'), 'utf-8'));
  });

  test('★ W6.A-3 part 2: on a GPU BUILD, --gpu reports what it actually did', () => {
    // ⛔ Fixing "this binary has no GPU host" left the sibling untouched: on a build that CAN offload,
    //    `--gpu` still declined SILENTLY.  ✔ MEASURED on 2× RTX 2080 Ti — output byte-identical to a
    //    plain run at 10 columns AND at 600, exit 0, stderr 0 bytes, with the device demonstrably up.
    //    Four preconditions can decline and the user was told about none of them.
    //
    // ⚠ This test SKIPS on the canonical `--features cli` binary, because there the WARN fires first
    //    and `gpu_on` is cleared — which the sibling test above covers.  It is the gpu-build half, and
    //    saying so beats a silent pass: run `cargo build --release --features 'cli gpu'` to exercise it.
    const info = spawnSync(NATIVE, ['build-info'], { encoding: 'utf-8', timeout: 60000, cwd: REPO });
    const features: string[] = info.status === 0 ? (JSON.parse(info.stdout).cargo_features ?? []) : [];
    if (!features.includes('gpu')) {
      // eslint-disable-next-line no-console
      console.warn('[W6.A-3 part 2] SKIPPED: this binary is --features', features.join('+'),
        '— rebuild with `--features "cli gpu"` to exercise the offload report.');
      return;
    }
    const n = spawnSync(NATIVE, ['--gpu', 'felsenstein', 'mcmc', ...base(),
      '-o', path.join(dir, 'gpu-report.sto')], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
    expect(n.status).toBe(0);
    // The suite's fixture is far below the column crossover, so the honest answer is "the CPU ran it",
    // WITH the reason — which is the whole point: a decline must be legible, not invisible.
    expect(n.stderr).toMatch(/^GPU: /m);
    expect(n.stderr).toContain('below the column crossover');
  }, 300000);

  test('★ W6.A-6: calibrate-weights accepts --alphabet with NO -m (it was clap exit 2)', () => {
    // ⛔ `-m` was REQUIRED and `--alphabet` was not a defined flag, so a command line copied from the
    //    reference — whose `-m` help says "If omitted, a built-in model is used for the --alphabet
    //    (protein defaults to LG)" — died with `unexpected argument`, exit 2.  A capability the
    //    reference offers, presented as a parse error (D-C).
    const n = spawnSync(NATIVE, ['calibrate-weights', '--alphabet', 'protein', '--simulate',
      '--sim-leaves', '6', '--sim-fixtures', '1', '--grid', '1', '--iterations', '40', '--reps', '1',
      '--seed', '11'], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
    expect(n.stderr).not.toContain('unexpected argument');
    expect(n.status).toBe(0);
    expect(n.stderr).toContain('auto-picked for --alphabet protein');
    expect(n.stdout).toContain('C_topology');
  }, 300000);

  test('--json is unknown on BOTH tiers (nothing to port — TS mcmc has no --json either)', () => {
    const t = runTS([...base(), '-o', path.join(dir, 'json-ts.sto'), '--json']);
    expect(t.status).not.toBe(0);
    expect(t.stderr).toContain("unknown option '--json'");
    const n = runNative([...base(), '-o', path.join(dir, 'json-n.sto'), '--json']);
    expect(n.status).not.toBe(0);
  });
});
