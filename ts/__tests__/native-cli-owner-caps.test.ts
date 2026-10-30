/**
 * Cluster B/E/I — the substitution-owner capability surface of the native CLI.
 *
 * `rust/src/engine/move_classes.rs` now declares each owner's permitted align/topology moves as PURE DATA
 * (`OWNER_CAPS`), and the native CLI is responsible for reaching the engine only with configurations the
 * engine (and the TypeScript reference) can actually run.  This suite pins the three outcomes that used to
 * be wrong:
 *
 *  1. `--sample-site-omega` with the DEFAULT move weights used to reach the engine carrying the default
 *     reattachMtm / alignBranch / alignNode weights and raise a RAW PANIC (exit 101).  TS zeroes
 *     `FIXED_ALIGNMENT_DISABLED_MOVES` for it (`ts/run-analysis.ts`), so the native now forces the same
 *     zeroing and the run is BYTE-IDENTICAL to TS.
 *  2. `--sample-mutsel-sites` also panicked, but TS has NO disable block for it — TS RUNS the realign move
 *     and then dies on the pre-existing codon-realign kernel bug.  Silently zeroing would make the native
 *     produce a trajectory TS cannot, so it is refused BY NAME instead.
 *  3. `--time-tree` × the owner-of-both-factors terms (MixDom / summed-out-MSA).  The engine's old blanket
 *     `assert!(mode2.is_none())` refusals are deleted (it has outgrown them), but the TS reference still
 *     throws on those compositions ("the 'indel.ordering' slot is unset" / "the 'ancestral.sequences' slot
 *     is unset"), so the native refuses them at the CLI faithfulness boundary until TS is fixed.
 *
 * Every refusal is pinned on the stderr MESSAGE and on a CLEAN exit 1 — never on `status !== 0` alone.  An
 * exit code cannot say WHICH guard fired, and that exact circularity is how the (now retracted)
 * "codon-model slideNode defect" survived for a release.  Native spawned with `--reproducible` (Audit tier).
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const LG = path.join(__dirname, '__data__', 'lg.json');
const LG_C10 = path.join(__dirname, '__data__', 'lg-c10.json');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

const CODON_NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');
const PROT_NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const PROT_ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');

const ready = fs.existsSync(NATIVE) && fs.existsSync(ECM) && fs.existsSync(LG) && fs.existsSync(LG_C10);
(ready ? describe : describe.skip)(`owner capability surface [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  let codonIn: string;
  let protIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-caps-'));
    codonIn = path.join(dir, 'codon.sto');
    protIn = path.join(dir, 'prot.sto');
    fs.writeFileSync(codonIn, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
    fs.writeFileSync(protIn, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
  });

  // (1) The panic → parity fix.  DEFAULT move weights: no `--weight-*` overrides at all, which is exactly
  // the invocation that used to abort inside the engine.
  test('--sample-site-omega with DEFAULT move weights: native == TS byte-for-byte (was a raw engine panic)', () => {
    const flags = (o: string) => ['--input', codonIn, '-m', ECM, '--seed', '42', '--iterations', '20',
      '--sample-site-omega', '-o', o];
    const nOut = path.join(dir, 'so-n.sto');
    const tOut = path.join(dir, 'so-t.sto');
    const n = runNative(flags(nOut));
    const t = runTS(flags(tOut));
    if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[site-omega native]', n.stderr); }
    if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[site-omega TS]', t.stderr); }
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
    // ...and no panic text anywhere (a panic would have carried "panicked at").
    expect(n.stderr).not.toContain('panicked at');
  });

  // (2) ★ RE-BASELINED by Cluster H, from "clean named refusal" to the SAME byte-identity property as
  // (1) above — which it can now assert, because the refusal it used to pin was standing in for a TS bug.
  //
  // The native used to `die()` here on the explicit premise that "TS has NO disable block for
  // mutsel-sites, so silently zeroing would make the native produce a trajectory TS CANNOT produce".
  // That premise WAS the defect: `mutsel-sites` carries a COLUMN-KEYED `site.mutselClass` latent and
  // declares no `onHistoryProposed` repair hook, so the realign TS was running silently re-seated every
  // born column to profile 0 — a wrong but FINITE likelihood, exit 0 (reproduced as an accepted
  // "Subtree realignment 1 / 2 (50.0%)" under a log line claiming "FIXED alignment").
  //
  // TS now has the `FIXED_ALIGNMENT_DISABLED_MOVES` block that its structural sibling
  // `--sample-site-omega` always had, and the native mirrors the zeroing instead of refusing.  So this
  // owner joins (1)'s shape exactly: DEFAULT move weights, no `--weight-*` overrides, native == TS.
  test('--sample-mutsel-sites with DEFAULT move weights: native == TS byte-for-byte (was a named refusal)', () => {
    const flags = (o: string) => ['--input', codonIn, '-m', ECM, '--seed', '42', '--iterations', '20',
      '--sample-mutsel-sites', '2', '-o', o];
    const nOut = path.join(dir, 'mss-n.sto');
    const tOut = path.join(dir, 'mss-t.sto');
    const n = runNative(flags(nOut));
    const t = runTS(flags(tOut));
    if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[mutsel-sites native]', n.stderr); }
    if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[mutsel-sites TS]', t.stderr); }
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
    expect(n.stderr).not.toContain('panicked at');
    // ...and BOTH tiers must say they disabled the realigning moves — a silent run here would mean the
    // column-keyed latent was being re-seated again.
    expect(n.stderr).toContain('disables the realigning moves');
    expect(t.stderr).toContain('DISABLED alignment/topology move(s)');
  });

  test('--sample-mutsel-sites with the align/topology moves zeroed explicitly: still runs', () => {
    const zeroed = ['--weight-branch', '0', '--weight-node', '0', '--weight-align', '0',
      '--weight-spra-pendant-mtm', '0', '--weight-spr', '0', '--weight-spra', '0', '--weight-nni', '0',
      '--weight-nnia', '0', '--weight-slide-node', '0', '--weight-slide-node-align', '0',
      '--weight-batch-reattach', '0', '--weight-slice-branch', '0'];
    const r = runNative(['--input', codonIn, '-m', ECM, '--seed', '42', '--iterations', '20',
      '--sample-mutsel-sites', '2', '--weight-scale', '1', '--weight-slide', '1', ...zeroed,
      '-o', path.join(dir, 'mss-ok.sto')]);
    if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[mutsel-sites zeroed]', r.stderr); }
    expect(r.status).toBe(0);
  });

  // (3) Cluster E: the engine's blanket Mode-2 refusals are gone; the CLI refuses by name because the TS
  // REFERENCE throws.  Pin the TS throw too, so this test tells us the moment TS is fixed.
  for (const flag of ['--mixdom', '--sample-mixdom']) {
    test(`--time-tree ${flag}: native refuses by name (TS reference throws on the unseeded ordering slot)`, () => {
      const r = runNative(['--input', protIn, '-m', LG, '--seed', '13', '--iterations', '10',
        '--time-tree', flag, '-o', path.join(dir, `tt${flag}.sto`)]);
      expect(r.status).toBe(1);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).toContain("the 'indel.ordering' slot is unset");
      expect(r.stderr).toContain('Refused by name');
    });
  }

  test('--time-tree --summed-out-msa: native refuses by name (TS reference throws on the unseeded ancestral slot)', () => {
    const r = runNative(['--input', protIn, '-m', LG, '--seed', '13', '--iterations', '10',
      '--time-tree', '--summed-out-msa', '-o', path.join(dir, 'tt-so.sto')]);
    expect(r.status).toBe(1);
    expect(r.stderr).not.toContain('panicked at');
    expect(r.stderr).toContain("the 'ancestral.sequences' slot is unset");
    expect(r.stderr).toContain('Refused by name');
  });

  // The REASON for (3): pin the TS-side throw.  When TS stops throwing, this fails and the native refusal
  // above should be lifted + replaced by a byte-identity gate.
  test('TS reference still throws on --time-tree --mixdom (the blocker for a byte-identity gate)', () => {
    const t = runTS(['--input', protIn, '-m', LG, '--seed', '13', '--iterations', '10',
      '--time-tree', '--mixdom', '-o', path.join(dir, 'tt-md-ts.sto')]);
    expect(t.status).not.toBe(0);
    expect(t.stderr).toContain("'indel.ordering' slot is unset");
  });

  // ────────────────────────────────────────────────────────────────────────────────────────────────
  // (4) Batch B2-{d,e}: the three OWNER_CAPS gaps.  Two were REAL defects found by measurement.
  // ────────────────────────────────────────────────────────────────────────────────────────────────

  /**
   * ★ RE-BASELINED `refuse` → `parity` by BATCH G, because B2-e's PREMISE WENT STALE.
   *
   * B2-e put a named refusal here, having measured `--summed-out-msa --weight-slice-branch 1` as a
   * native-vs-TS divergence.  Its stated reason was that this is "NOT a TS move-weight mirror: TS
   * deliberately KEEPS sliceBranch live here (`summedOutDisabled = FIXED_TOPOLOGY_DISABLED_MOVES`
   * excludes it)".  That was true when written.  Cluster H then (a) gave every `override-single-class`
   * factor owner a DERIVED `disablesMoves: ['sliceBranch']` (`deriveFactorComposition` consequence (b))
   * and (b) added the GENERIC descriptor-driven move-disable applicator in `ts/run-analysis.ts` that
   * acts on it.  MEASURED on the live TS CLI: it prints
   *   `--summed-out-msa: DISABLED move(s) [sliceBranch] — this plugin supplies its own likelihood factor…`
   * and its output is BYTE-IDENTICAL to the same run without the flag.  So TS now ZEROES the move and
   * continues at exit 0, and a native refusal would be the native refusing what the reference runs.
   *
   * The hole was also far wider than `summed-out`: `eff_slice_branch` consulted only `fixed_alignment`,
   * so the owners that keep the alignment LIVE reached the engine's `OWNER_CAPS` assert as a raw
   * exit-101 PANIC — measured for `--sample-cat`, `--sample-raser` and `--mixdom`, all three against a
   * TS that exits 0.  The native now mirrors TS's zeroing from ONE derived predicate (every `OWNER_CAPS`
   * row declares `allows_slice_branch: false`, so "an owner is resident" IS "sliceBranch must be zero"),
   * and all four compositions are byte-identical.  The ENGINE assert stays as the backstop for
   * direct-engine / wasm callers, which have no CLI to zero the weight for them.
   *
   * Cross-checked from the other side by the cargo test
   * `engine::move_classes::tests::owner_caps_slice_branch_matches_registry`, which asserts
   * "TS disables sliceBranch ⇒ the engine must refuse it" against the embedded registry — and which
   * caught the stale `summed-out` record on its first run.
   */
  test('--summed-out-msa × --weight-slice-branch: native MIRRORS TS\'s zeroing, byte-for-byte', () => {
    const flags = (o: string) => ['--input', protIn, '-m', LG, '--seed', '42', '--iterations', '20',
      '--summed-out-msa', '--weight-slice-branch', '1', '-o', o];
    const nOut = path.join(dir, 'so-slice-n.sto');
    const tOut = path.join(dir, 'so-slice-t.sto');
    const r = runNative(flags(nOut));
    expect(r.stderr).not.toContain('panicked at');   // was exit 101 for cat/raser/mixdom
    expect(r.status).toBe(0);                        // TS exits 0 here, so the native must too
    expect(r.stderr).toContain('DISABLED move(s) [sliceBranch]');   // the note mirrors TS's
    const t = runTS(flags(tOut));
    expect(t.status).toBe(0);
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
  });

  /** The same mirror for the three owners that KEEP the alignment live, and so used to reach the
   *  engine's `OWNER_CAPS` assert as a raw exit-101 panic while TS zeroed the move and ran. */
  for (const owner of ['--sample-cat', '--sample-raser', '--mixdom']) {
    test(`${owner} × --weight-slice-branch: native == TS byte-for-byte (was an exit-101 PANIC)`, () => {
      const tag = owner.replace(/\W+/g, '_');
      const flags = (o: string) => ['--input', protIn, '-m', LG, '--seed', '42', '--iterations', '20',
        owner, '--weight-slice-branch', '1', '-o', o];
      const nOut = path.join(dir, `sb-${tag}-n.sto`);
      const tOut = path.join(dir, `sb-${tag}-t.sto`);
      const n = runNative(flags(nOut));
      expect(n.stderr).not.toContain('panicked at');
      expect(n.status).toBe(0);
      const t = runTS(flags(tOut));
      expect(t.status).toBe(0);
      expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
    });
  }

  /** The BISECTION that proved it: the SAME run WITHOUT the flag is byte-identical, so sliceBranch is
   *  exactly the culprit — and this also pins that the refusal is scoped to the one move. */
  test('--summed-out-msa WITHOUT sliceBranch is still native == TS byte-for-byte (the bisection)', () => {
    const flags = (o: string) => ['--input', protIn, '-m', LG, '--seed', '42', '--iterations', '20',
      '--summed-out-msa', '-o', o];
    const nOut = path.join(dir, 'so-ok-n.sto');
    const tOut = path.join(dir, 'so-ok-t.sto');
    const n = runNative(flags(nOut));
    const t = runTS(flags(tOut));
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
  });

  /**
   * B2-d — `tkfdp` had NO capability row, so nothing refused `--sample-tkfdp` × a folded rate mixture.
   * Measured: `--sample-tkfdp` alone completes; adding `--gamma 4` does NOT TERMINATE inside 90 s on
   * either tier.  The row's `needs_trivial_mix` turns that hang into a clear refusal.
   *
   * ★ RE-BASELINED 2026-10-28 (owner-composition sweep): the refusal now comes from the CLI's composition
   * CENSUS, one layer earlier, carrying the TS CLI's own wording ("… and --gamma are mutually exclusive
   * (distinct substitution sub-models); choose one.") instead of the engine row's `mix_msg`.  Two reasons
   * it moved: `cli/validate_composition.rs`'s `SUBSTITUTION_OWNERS` had NO `--sample-tkfdp` row at all (so
   * the `conflictsWith` filter could never match it — a drift now cross-checked against the embedded TS
   * registry), and the engine guard was re-keyed off the STRUCTURE flags because `--invariable` SEEDS
   * `p_inv = 0`, which made `is_trivial()` TRUE in the construction window.  So this pins the message the
   * TS reference actually emits — strictly better than pinning engine prose — and the tkfdp row's own
   * `mix_msg` stays the lib-level backstop for a direct-engine/wasm caller.
   */
  test('--sample-tkfdp × --gamma: named refusal (was a non-terminating run)', () => {
    // NB `-m LG_C10`: `--sample-tkfdp` REQUIRES a profile-mixture model, and a plain model dies with
    // "requires a profile-mixture model" — which an exit-code-only assertion would have accepted as a
    // pass for the wrong reason.  (It did; the message pin below is what caught it.)
    const r = runNative(['--input', protIn, '-m', LG_C10, '--seed', '42', '--iterations', '5',
      '--sample-tkfdp', '--gamma', '4', '-o', path.join(dir, 'tkfdp-g.sto')]);
    expect(r.status).toBe(1);
    expect(r.stderr).not.toContain('panicked at');
    expect(r.stderr).toContain('--sample-tkfdp and --gamma are mutually exclusive');
    expect(r.stderr).toContain('distinct substitution sub-models); choose one.');
  });

  /** ...and the same for `--invariable`, the other half of the folded rate mixture. */
  test('--sample-tkfdp × --invariable: named refusal', () => {
    const r = runNative(['--input', protIn, '-m', LG_C10, '--seed', '42', '--iterations', '5',
      '--sample-tkfdp', '--invariable', '-o', path.join(dir, 'tkfdp-i.sto')]);
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('--sample-tkfdp and --invariable are mutually exclusive');
  });

  /** Scoped: plain `--sample-tkfdp` (no mixture) must still RUN — the refusal is not a blanket ban. */
  test('--sample-tkfdp alone still runs (the refusals are scoped)', () => {
    const r = runNative(['--input', protIn, '-m', LG_C10, '--seed', '42', '--iterations', '5',
      '--sample-tkfdp', '-o', path.join(dir, 'tkfdp-ok.sto')]);
    if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[tkfdp alone]', r.stderr); }
    expect(r.status).toBe(0);
  });

  /**
   * ★ B3 step 2 — RASER × batchReattach is LIFTED (it used to be refused here), and the reason corrects
   * B2-a's conclusion: both of its panics were the SAME obs-table crossing at the two call sites Cluster D's
   * newtype did not reach (`candidate_logits_for_host` / `score_dated_edge_exact` still took a loose
   * `(q, pi, mix, &ObsTable)` and were handed the base-A proposal generator with the m·A target table), not
   * a "further, independent" m·A plumbing gap.  Byte-identity + non-vacuity live in
   * `native-cli-raser-bmtr.test.ts`; here we only pin that it RUNS, so a regression of the lift is loud.
   */
  test('--sample-raser × batchReattach now RUNS (B3 step 2 lifted the refusal)', () => {
    const r = runNative(['--input', protIn, '-m', LG, '--seed', '7', '--iterations', '40',
      '--sample-raser', '--weight-batch-reattach', '6', '-o', path.join(dir, 'raser-bmtr.sto')]);
    if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[raser bmtr]', r.stderr); }
    expect(r.status).toBe(0);
    expect(r.stderr).not.toContain('panicked at');
  });

  /**
   * ★ RE-BASELINED from a refusal pin to a RUNS-CLEAN pin (B3 step 5).  The OTHER half of the pair,
   * Mode-2 dated topology, used to be refused by name on a MEASURED one-ULP derived-branch-length
   * difference vs TS.  That residual was NOT RASER's: it reproduces on a PLAIN `--time-tree` chain with
   * no owner, because `time_valid_slide_move`'s accept arm re-derived EVERY branch length from
   * (times, rates) while TS re-derives none in Mode-2 (only its time-tree term-ops do).  Fixed in the
   * engine; the refusal is lifted, and NOTHING is refused for this owner any more.
   *
   * The byte-identity gate lives in `native-cli-dated-bl-derive.test.ts` (which also pins the plain-Mode-2
   * regression and forces dated accepts + topology changes + realign traffic).  This stays here as the
   * cheap "the guard is gone and the engine does not panic" pin next to its lifted sibling.
   */
  test('--sample-raser × Mode-2 dated topology: runs clean (refusal LIFTED)', () => {
    const r = runNative(['--input', protIn, '-m', LG, '--seed', '7', '--iterations', '40',
      '--sample-raser', '--time-tree', '-o', path.join(dir, 'raser-dated.sto')]);
    expect(r.status).toBe(0);
    expect(r.stderr).not.toContain('panicked at');
    expect(r.stderr).not.toContain('deferred-by-name');
  });

  /** RASER × the Mode-1 topology movers IS supported, and is the path the three rewritten
   *  `prune_graft_align_forward` call sites feed — so this is the byte-neutrality gate for Cluster D. */
  test('--sample-raser × Mode-1 topology: native == TS byte-for-byte (Cluster D byte-neutrality)', () => {
    const flags = (o: string) => ['--input', protIn, '-m', LG, '--seed', '7', '--iterations', '30',
      '--sample-raser', '-o', o];
    const nOut = path.join(dir, 'raser-m1-n.sto');
    const tOut = path.join(dir, 'raser-m1-t.sto');
    const n = runNative(flags(nOut));
    const t = runTS(flags(tOut));
    if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[raser m1 native]', n.stderr); }
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
  });
});
