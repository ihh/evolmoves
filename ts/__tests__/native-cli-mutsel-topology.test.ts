/**
 * T2.9 — native `mcmc -m <codon.json> --sample-mutsel` (global mutation-selection) × the Mode-1 K=1 TOPOLOGY
 * movers must produce output BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc … --sample-mutsel …`.
 *
 * MutSel owns the substitution factor as a TS `factorOverride` (mutSelPrior's subOverride), so TS keeps
 * `useFastLogSub=false` — the engine already drops the carried-CLV weight fast path under `mutsel.is_some()`
 * (prune_graft_forward / prune_graft_align_forward lines 228/447) and uses the exact peel.  The Class-E
 * MutSel scalar prior (Σ logN(F;0,sd) [+ logΓ(κ)]) rides in T2.6's `MoveCtx.owner_prior_const`, folded into
 * each mover's `prior_prime`/`prior_hist` identically to the home weight (cancels at bl-prior-rate 0; present
 * on both sides under --bl-prior-rate).  T2.9 lifts the loud state.rs guard for the K=1 Mode-1 movers that
 * are byte-identical native-vs-TS:
 *   • `spr`   — `--weight-spr`   (K=1 non-realigning pruneGraft, prune_graft_forward)
 *   • `nni`   — `--weight-nni`   (K=1 non-realigning NNI,        prune_graft_forward)
 *   • `nnia`  — `--weight-nnia`  (K=1 realigning nniAlign,  prune_graft_align_forward, nn-attach)
 *   • `spra`  — `--weight-spra`  (K=1 realigning SPRA,      prune_graft_align_forward, likelihood-attach)
 *   • `slide-node`       — `--weight-slide-node`       (local prune-graft, non-realigning)
 *   • `slide-node-align` — `--weight-slide-node-align` (local prune-graft + realign)
 *
 * Each variant ISOLATES its mover (treeScale+branchSlide kept; reattachMtm and every other topology/align
 * zeroed) so the gate measures that one mover, not the default-reattachMtm path.  reattachMtm (the K=4 MTM)
 * has a KNOWN native-vs-TS divergence under investigation (surfaced separately — isolated to the K=4 ∝W
 * selection, a likely native-vs-wasm detgemm hole; not exercised here).
 *
 * ★ RETRACTION (2026-10-26): slideNode / slideNodeAlign used to be refused here for a "PRE-EXISTING
 * codon-model slideNode defect".  There is NO such defect — `slide_node_move` is alphabet-agnostic, and
 * the `codon slideNode coverage` describe below proves a plain codon (GY94) slideNode run is native==TS
 * byte-identical and non-vacuous.  The nonzero exit was the engine's OWN guard panicking plus the separate
 * bare-codon CLI refusal; an exit code cannot say WHICH guard fired, which is exactly why the claim
 * survived — so the remaining refusal test now pins the stderr MESSAGE, not just `status !== 0`.  The true,
 * narrower fact was a COVERAGE gap (slideNode had never been exercised at A=61 in any tier).
 *
 * KGH07 61-codon ecm-rest.json + a gapless 5-codon 4-taxon fixture; `--seed 42
 * --iterations 60`.  Native spawned with `--reproducible` (the Audit tier).  Skips if the binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

const NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');

// Every topology/align mover, so we can zero all but the one under test (keep treeScale/branchSlide on).
const ALL_MOVES = ['branch', 'node', 'align', 'spra-pendant-mtm', 'spr', 'spra', 'nni', 'nnia', 'slide-node', 'slide-node-align'];
const zeroAllBut = (keep: string): string[] =>
  ALL_MOVES.filter((m) => m !== keep).flatMap((m) => [`--weight-${m}`, '0']);
const base = ['--weight-scale', '1', '--weight-slide', '1'];
const nB_eq = (a: string, b: string) => fs.readFileSync(a, 'utf-8') === fs.readFileSync(b, 'utf-8');

const VARIANTS: Array<{ tag: string; keep: string; move: string }> = [
  { tag: 'spr (pruneGraft, K=1 non-realign)', keep: 'spr', move: 'pruneGraft' },
  { tag: 'nni (K=1 non-realign)', keep: 'nni', move: 'nni' },
  { tag: 'nnia (K=1 realign, nn-attach)', keep: 'nnia', move: 'nniAlign' },
  { tag: 'spra (K=1 realign, likelihood-attach)', keep: 'spra', move: 'pruneGraftAlign' },
  // T2.9-b: both were refused for a defect that does not exist (see the RETRACTION above).
  { tag: 'slideNode (local prune-graft, non-realign)', keep: 'slide-node', move: 'slideNode' },
  { tag: 'slideNodeAlign (local prune-graft + realign)', keep: 'slide-node-align', move: 'slideNodeAlign' },
];

/**
 * ⛔ **NON-VACUITY: read the mover's OWN acceptance counts, not "the output differs from a
 * 0-iteration run".**  This suite used to take its baseline from `--iterations 0`; the 2026-12-16
 * degenerate-parameter guard batch made `-n 0` a named refusal (`--iterations must be a positive
 * finite integer`), so every cell here had been RED since that day — the native-cli tier was last
 * fully measured 2026-12-07 and nobody re-ran it.  ✔ ATTRIBUTED by measurement: the PRE-change
 * binary refuses `-n 0` identically, so this is the guard batch's tail, not the increment that
 * found it.  (Same class as the FIVE pre-existing red tier-1 suites CLAUDE.md records: a guard
 * batch repaired the shipped fixtures and not the tests that depended on the old permissive form.)
 *
 * ★ The replacement is STRICTLY STRONGER, not a re-pointing to something weaker: `--move-stats`
 * reports the mover's own `accepted / proposed`, so the cell now asserts THE MOVE UNDER TEST ran
 * and was accepted — where the old baseline only said "the final file differs from the warm start",
 * which any co-active mover (treeScale/branchSlide are deliberately left on) could satisfy alone.
 */
const moveCounts = (statsPath: string, move: string): { accepted: number; proposed: number } => {
  const rows = fs.readFileSync(statsPath, 'utf-8').trim().split('\n').slice(1).map((l) => l.split('\t'));
  const r = rows.find((c) => c[0] === move);
  if (!r) throw new Error(`move-stats has no row for ${move}; rows: ${rows.map((c) => c[0]).join(',')}`);
  return { accepted: Number(r[1]), proposed: Number(r[2]) };
};

const ready = fs.existsSync(NATIVE) && fs.existsSync(ECM);
(ready ? describe : describe.skip)(`T2.9 MutSel × K=1 topology: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-mst-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${CODON_ROWS}\n//\n`);
  });

  for (const v of VARIANTS) {
    test(`${v.tag}: native == TS byte-for-byte (non-vacuous: topology co-sampled)`, () => {
      const tag = v.tag.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`);
      const tOut = path.join(dir, `t-${tag}.sto`);
      const stats = path.join(dir, `s-${tag}.tsv`);
      const flags = (o: string, extra: string[] = []) =>
        ['--input', stoIn, '-m', ECM, '--seed', '42', '--iterations', '60', '-o', o,
          '--sample-mutsel', ...base, ...zeroAllBut(v.keep), `--weight-${v.keep}`, '1', ...extra];
      const n = runNative(flags(nOut, ['--move-stats', stats]));
      const t = runTS(flags(tOut));
      if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[t2.9 native ${tag}]`, n.stderr); }
      if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[t2.9 TS ${tag}]`, t.stderr); }
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nB = fs.readFileSync(nOut, 'utf-8');
      const tB = fs.readFileSync(tOut, 'utf-8');
      expect(nB).toBe(tB);                 // primary: native == TS byte-for-byte
      // non-vacuity: THE MOVE UNDER TEST proposed and was accepted (see `moveCounts`' header).
      // ⚠ `--move-stats` is native-only, so it rides on the native leg alone and cannot perturb the
      // byte comparison above: the two legs are spawned with the SAME chain-defining argv.
      const c = moveCounts(stats, v.move);
      expect(c.proposed).toBeGreaterThan(0);
      expect(c.accepted).toBeGreaterThan(0);
    });
  }

  // The ONE remaining MutSel deferral.  Pins the stderr MESSAGE, not just `status !== 0`: an exit code
  // cannot say WHICH guard fired, and that circularity is how the retracted "codon-model slideNode defect"
  // survived (the nonzero exit came from a different guard entirely).
  test('MutSel × Mode-2 dated-topology is refused BY NAME (narrowed deferral)', () => {
    const r = runNative(['--input', stoIn, '-m', ECM, '--seed', '42', '--iterations', '20',
      '--sample-mutsel', '--time-tree', '--weight-timevalid-slide', '1', '-o', path.join(dir, 'm2.sto')]);
    expect(r.status).not.toBe(0);
    expect(r.stderr).toContain('MutSel × Mode-2 dated-topology');
    expect(r.stderr).toContain('deferred-by-name');
    // ...and it must NOT be refused for anything slideNode-related any more.
    expect(r.stderr).not.toContain('slideNode defect');
  });
});

/**
 * Cluster I (iii) — the COVERAGE gap the retracted "codon-model slideNode defect" was really pointing at:
 * `slideNode` had never been exercised at A=61 in ANY tier (`rust/src/engine/tests.rs` has zero
 * `slide_node`; every codon case in `engine-logsub-parity` sets `slideNode: 0`).  A plain codon run — GY94
 * as the required codon substitution factor, realigning moves at 0 to stay clear of the known
 * codon-realign kernel bug — must be native==TS byte-identical and must actually move the topology.
 */
(ready ? describe : describe.skip)(`codon slideNode coverage (A=61): native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-csn-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${CODON_ROWS}\n//\n`);
  });

  test('codon (GY94) × slideNode: native == TS byte-for-byte, non-vacuous', () => {
    const stats = path.join(dir, 's.tsv');
    const flags = (o: string, extra: string[] = []) =>
      ['--input', stoIn, '-m', ECM, '--seed', '42', '--iterations', '60', '-o', o,
        '--sample-gy-omega', ...base, ...zeroAllBut('slide-node'), '--weight-slide-node', '1', ...extra];
    const nOut = path.join(dir, 'n.sto');
    const tOut = path.join(dir, 't.sto');
    const n = runNative(flags(nOut, ['--move-stats', stats]));
    const t = runTS(flags(tOut));
    if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[codon slideNode native]', n.stderr); }
    if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[codon slideNode TS]', t.stderr); }
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(nB_eq(nOut, tOut)).toBe(true);
    // non-vacuity: slideNode itself proposed AND was accepted at A=61 (the coverage this cell exists for).
    const c = moveCounts(stats, 'slideNode');
    expect(c.proposed).toBeGreaterThan(0);
    expect(c.accepted).toBeGreaterThan(0);
  });
});
