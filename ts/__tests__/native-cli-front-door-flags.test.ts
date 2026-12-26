/**
 * W6.B S-row batch — the `mcmc` "front door" flags the native binary used to REFUSE by name
 * (`--subst-model`, `--max-seconds`, `--ledger-tier`, `--trait-kind`), now ported, plus the three
 * siblings in that block that stay refused with a MEASURED reason.
 *
 * ⛔ WHY THE FAMILY/FIXED SPLIT IS LOAD-BEARING, and the one thing a reader should take from this file:
 * `--subst-model` has two branches, and only one of them is a flag resolver.  A STRUCTURE FAMILY
 * (gtr, cat, …) expands to concrete plugin flags; a FIXED MATRIX NAME (wag, jc69, …) is built by the
 * reference through `buildModellessParams(alphabetSpec, substModel)` — NOT through `-m`.  ✔ MEASURED:
 * shadowing `-m` with the name, which is the obvious implementation and the one this port first shipped,
 * gives native ≠ TS on wag, jc69 AND jtt.  So the family branch is ported and the fixed branch is refused
 * by name; the gate below pins BOTH halves, because a future "completion" that routes the fixed names
 * through `-m` would otherwise look like progress.
 *
 * Native→TS-CLI, both spawned.  Skips if the native binary is not built.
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

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 420000, cwd: REPO });

const NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');

d('W6.B S-rows: the mcmc front-door flags', () => {
  let dir = '';
  let input = '';
  let demes = '';
  let base = '';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-frontdoor-'));
    input = path.join(dir, 'prot.sto');
    fs.writeFileSync(input, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
    demes = path.join(dir, 'demes.tsv');
    fs.writeFileSync(demes, '# taxon\tdeme\nA\tx\nB\tx\nC\ty\nD\ty\n');
    // The no-flag reference run, used as the non-vacuity baseline.
    base = path.join(dir, 'base.sto');
    const r = runNative(['-i', input, '-m', LG, '-o', base, '-n', '20', '-s', '42']);
    expect(r.status).toBe(0);
  });

  // ── S1 --subst-model, branch (a): the STRUCTURE FAMILIES.
  //
  // Two claims per family, and they are different claims: (1) `--subst-model <fam>` is byte-identical
  // to the EXPLICIT flags it expands to, which is the resolver's own contract and holds even when the
  // expansion lands on a pre-existing refusal; (2) where both tiers run it, native == TS.
  const FAMILIES: Array<{ sel: string; flags: string[] }> = [
    { sel: 'gtr', flags: ['--gtr'] },
    { sel: 'cat', flags: ['--sample-cat'] },
    { sel: 'cat-gtr', flags: ['--sample-cat', '--cat-gtr'] },
    { sel: 'cmixture', flags: ['--sample-cmixture'] },
    { sel: 'mutsel', flags: ['--sample-mutsel'] },
    { sel: 'm0', flags: ['--sample-gy-omega'] },
    { sel: 'raser', flags: ['--sample-raser'] },
    { sel: 'fubar', flags: ['--sample-site-omega'] },
  ];

  for (const f of FAMILIES) {
    it(`--subst-model ${f.sel} is EXACTLY its explicit flags (native)`, () => {
      const viaSel = path.join(dir, `sel-${f.sel}.sto`);
      const viaFlags = path.join(dir, `flg-${f.sel}.sto`);
      const a = runNative(['-i', input, '-m', LG, '-o', viaSel, '-n', '20', '-s', '42', '--subst-model', f.sel]);
      const b = runNative(['-i', input, '-m', LG, '-o', viaFlags, '-n', '20', '-s', '42', ...f.flags]);
      expect(a.status).toBe(b.status);
      if (a.status === 0) {
        expect(fs.readFileSync(viaSel, 'utf-8')).toBe(fs.readFileSync(viaFlags, 'utf-8'));
      } else {
        // ⚠ An expansion that lands on a PRE-EXISTING owner refusal must reproduce it VERBATIM —
        // ✔ `raser`/`fubar`/… on this fixture hit the extended-observed-residue deferral, and the
        // selector must not reword or swallow it.  A `toBe` on the message is what proves the
        // selector resolved at all rather than failing for a reason of its own.
        expect(a.stderr).toBe(b.stderr);
        expect(a.stderr.length).toBeGreaterThan(0);
      }
    });
  }

  // The three families that RUN on this fixture: native == TS, and each actually changes the chain.
  for (const sel of ['gtr', 'cat', 'cat-gtr']) {
    it(`--subst-model ${sel}: native == TS byte-for-byte, and is non-vacuous`, () => {
      const n = path.join(dir, `n-${sel}.sto`);
      const t = path.join(dir, `t-${sel}.sto`);
      const rn = runNative(['-i', input, '-m', LG, '-o', n, '-n', '20', '-s', '42', '--subst-model', sel]);
      const rt = runTS(['-i', input, '-m', LG, '-o', t, '-n', '20', '-s', '42', '--subst-model', sel]);
      expect(rn.status).toBe(0);
      expect(rt.status).toBe(0);
      expect(fs.readFileSync(n, 'utf-8')).toBe(fs.readFileSync(t, 'utf-8'));
      expect(fs.readFileSync(n, 'utf-8')).not.toBe(fs.readFileSync(base, 'utf-8'));
    });
  }

  // ── S1 branch (b): the FIXED matrix names.
  /**
   * ★★ RE-BASED 2026-12-22 from a refusal pin to an INERTNESS pin — the designed signal of a lifted
   *    refusal.  Branch (b) is now PORTED (parity gated by `native-cli-subst-model`), but this cell
   *    passes a `-m` FILE, and there `--subst-model` is inert on BOTH tiers.
   *
   * ⛔ THAT INERTNESS IS THE REFERENCE'S DOCUMENTED BEHAVIOUR, not a drop: its own help says the name
   *    picks the matrix *"with --alphabet (no -m)"*.  ✔ MEASURED on the TRACE (not just `-o`, which is
   *    blind here): `-m lg.json` with no selector, with `wag` and with `jtt` give the IDENTICAL trace.
   *    ⇒ the native must IGNORE it too, and this cell is what stops someone "completing" the flag by
   *    honouring it under `-m` — which would be a native-only divergence.
   */
  it('a FIXED --subst-model matrix name is INERT under a -m FILE, on both tiers', () => {
    const run = (tag: string, extra: string[]) => {
      const o = path.join(dir, `${tag}.sto`);
      const r = runNative(['-i', input, '-m', LG, '-o', o, '-n', '20', '-s', '42', ...extra]);
      expect(r.status).toBe(0);
      return fs.readFileSync(o, 'utf-8');
    };
    const plain = run('mfile-plain', []);
    expect(run('mfile-wag', ['--subst-model', 'wag'])).toBe(plain);
    expect(run('mfile-jtt', ['--subst-model', 'jtt'])).toBe(plain);

    const t = runTS(['-i', input, '-m', LG, '-o', path.join(dir, 'mfile-ts-wag.sto'), '-n', '20', '-s', '42',
      '--subst-model', 'wag']);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(path.join(dir, 'mfile-ts-wag.sto'), 'utf-8')).toBe(plain);
  });

  it('an unknown --subst-model name is refused and lists what IS available', () => {
    const r = runNative(['-i', input, '-m', LG, '-o', path.join(dir, 'nope.sto'), '-n', '3', '-s', '42',
      '--subst-model', 'definitely-not-a-model']);
    expect(r.status).toBe(1);
    expect(r.stderr).toMatch(/gtr/);
  });

  // ── S4 --ledger-tier.  ⚠ MEASURED: in the reference this option has EXACTLY ONE consumer — a stderr
  // note under `--gpu`.  So "porting" it is: accept the enum, warn where the reference warns.  The
  // byte-identity cell is the one that proves it does not leak into the chain.
  it('--ledger-tier: both tiers accept, output byte-identical, chain unchanged', () => {
    for (const tier of ['wasm-f64', 'gpu-f32']) {
      const n = path.join(dir, `n-lt-${tier}.sto`);
      const t = path.join(dir, `t-lt-${tier}.sto`);
      const rn = runNative(['-i', input, '-m', LG, '-o', n, '-n', '20', '-s', '42', '--ledger-tier', tier]);
      const rt = runTS(['-i', input, '-m', LG, '-o', t, '-n', '20', '-s', '42', '--ledger-tier', tier]);
      expect(rn.status).toBe(0);
      expect(rt.status).toBe(0);
      expect(fs.readFileSync(n, 'utf-8')).toBe(fs.readFileSync(t, 'utf-8'));
      expect(fs.readFileSync(n, 'utf-8')).toBe(fs.readFileSync(base, 'utf-8'));
      // Without --gpu the note must NOT fire, on either tier — otherwise it is noise on every run.
      expect(rn.stderr).not.toContain('ledger tier is gpu-f32');
      expect(rt.stderr).not.toContain('ledger tier is gpu-f32');
    }
  });

  it('--ledger-tier rejects a tier that is not one of the two', () => {
    const r = runNative(['-i', input, '-m', LG, '-o', path.join(dir, 'lt.sto'), '-n', '3', '-s', '42',
      '--ledger-tier', 'bogus']);
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('wasm-f64');
    expect(r.stderr).toContain('gpu-f32');
  });

  // ── S7 --trait-kind.  ★ The refusal it replaces claimed a MEASURED gap; re-measured, the flag is
  // INERT ON BOTH TIERS for the configuration it names, and the two tiers are byte-identical with it
  // and without it.  The ONE place the kind is semantically load-bearing is the MASCO collision rule,
  // which the native already keys on and which `native-cli-tranche0-guards` pins separately.
  it('--trait-kind: a custom kind runs, and native == TS with and without it', () => {
    const common = ['-i', input, '-m', LG, '-n', '20', '-s', '42',
      '--trait-ctmc', 'x,y', '--trait-data', demes];
    const nDef = path.join(dir, 'n-tk-def.sto');
    const tDef = path.join(dir, 't-tk-def.sto');
    const nAlt = path.join(dir, 'n-tk-alt.sto');
    const tAlt = path.join(dir, 't-tk-alt.sto');
    expect(runNative([...common, '-o', nDef]).status).toBe(0);
    expect(runTS([...common, '-o', tDef]).status).toBe(0);
    expect(runNative([...common, '-o', nAlt, '--trait-kind', 'trait.host']).status).toBe(0);
    expect(runTS([...common, '-o', tAlt, '--trait-kind', 'trait.host']).status).toBe(0);
    expect(fs.readFileSync(nDef, 'utf-8')).toBe(fs.readFileSync(tDef, 'utf-8'));
    expect(fs.readFileSync(nAlt, 'utf-8')).toBe(fs.readFileSync(tAlt, 'utf-8'));
    // Non-vacuity: the trait factor must actually be doing something, else both halves above are the
    // base chain and the cell would pass against a binary that ignored --trait-ctmc entirely.
    expect(fs.readFileSync(nDef, 'utf-8')).not.toBe(fs.readFileSync(base, 'utf-8'));
  });

  // ── S3 --max-seconds.  ⛔ The row's sizing prescribed a clock read inside the runner loop; that is
  // what the KERNEL-CLOCK FIREWALL forbids, so the budget is converted to a stop predicate at the
  // BOUNDARY exactly as `run-analysis.ts` does.  Two cells, because they are different claims.
  it('--max-seconds with a generous budget leaves the chain byte-identical', () => {
    const n = path.join(dir, 'n-ms-gen.sto');
    const t = path.join(dir, 't-ms-gen.sto');
    expect(runNative(['-i', input, '-m', LG, '-o', n, '-n', '20', '-s', '42', '--max-seconds', '600']).status).toBe(0);
    expect(runTS(['-i', input, '-m', LG, '-o', t, '-n', '20', '-s', '42', '--max-seconds', '600']).status).toBe(0);
    expect(fs.readFileSync(n, 'utf-8')).toBe(fs.readFileSync(t, 'utf-8'));
    expect(fs.readFileSync(n, 'utf-8')).toBe(fs.readFileSync(base, 'utf-8'));
  });

  it('--max-seconds with a small budget STOPS the chain early on both tiers', () => {
    // ⚠ The stopped ITERATION COUNT is wall-clock-dependent and therefore differs between the tiers
    // (and between runs) BY DESIGN — that is a property of the flag, identical on both tiers, not of
    // this port.  So the assertion is the one that is well defined: far fewer than the requested
    // iterations ran, and the run still exited 0 with a usable output.
    const N = 2_000_000;
    const nTrace = path.join(dir, 'n-ms.tsv');
    const tTrace = path.join(dir, 't-ms.tsv');
    const rn = runNative(['-i', input, '-m', LG, '-o', path.join(dir, 'n-ms.sto'), '-n', String(N),
      '-s', '42', '--max-seconds', '3', '--trace', nTrace]);
    expect(rn.status).toBe(0);
    const rt = runTS(['-i', input, '-m', LG, '-o', path.join(dir, 't-ms.sto'), '-n', String(N),
      '-s', '42', '--max-seconds', '3', '--trace', tTrace]);
    expect(rt.status).toBe(0);
    for (const f of [nTrace, tTrace]) {
      const rows = fs.readFileSync(f, 'utf-8').trimEnd().split('\n').length;
      expect(rows).toBeGreaterThan(1);          // the run produced something
      expect(rows).toBeLessThan(N / 100);       // and stopped nowhere near -n
    }
  }, 600000);

  // ★★ ALL THREE WERE REFUSAL PINS AND ALL THREE WERE RE-BASELINED 2026-12-26 — the designed
  //    signal, three times over.  `--manifest` was PORTED 2026-12-23, `--nn-log-trajectories` and
  //    `--diagnostics-json` on 2026-12-25, and none of those commits re-ran this tier, so the block
  //    had been red at HEAD ever since.  A refusal pin SHOULD fail the day its refusal is
  //    deliberately retired; the fix is to move the row, never to loosen it.
  //    ⛔ The replacement is STRICTLY STRONGER than deleting the rows: each flag is a SINK, and a
  //    port that accepted it and wrote nothing (the issue-#159 silent-drop class) would satisfy a
  //    bare exit-0 check.  So each cell requires exit 0 AND a NON-EMPTY file at the named path.
  //    ⚠ `--diagnostics-json` is additionally run WITHOUT `-q`: measured on BOTH tiers, the write
  //    sits inside the reference's `if (!quiet)` acceptance-report block, so `-q` suppresses the
  //    file entirely (reform row R-8).  A cell that passed `-q` would assert nothing.
  const NOW_PORTED: Array<{ flag: string; arg: string }> = [
    { flag: '--diagnostics-json', arg: 'fd-diag.json' },
    { flag: '--manifest', arg: 'fd-manifest.json' },
    { flag: '--nn-log-trajectories', arg: 'fd-nn.jsonl' },
  ];
  for (const c of NOW_PORTED) {
    it(`${c.flag} RUNS and WRITES a non-empty sink (the refusal was retired)`, () => {
      const sink = path.join(dir, c.arg);
      const r = runNative(['-i', input, '-m', LG, '-o', path.join(dir, 'x.sto'), '-n', '40', '-s', '42',
        c.flag, sink]);
      expect(r.status).toBe(0);
      expect(r.stderr).not.toContain('panicked at');
      expect(fs.existsSync(sink)).toBe(true);
      expect(fs.readFileSync(sink, 'utf-8').trim().length).toBeGreaterThan(0);
    }, 300000);
  }
});
