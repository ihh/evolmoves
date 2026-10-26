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
 *
 * Each variant ISOLATES its mover (treeScale+branchSlide kept; reattachMtm and every other topology/align
 * zeroed) so the gate measures that one mover, not the default-reattachMtm path.  reattachMtm (the K=4 MTM)
 * has a KNOWN native-vs-TS divergence under investigation (surfaced separately — isolated to the K=4 ∝W
 * selection, a likely native-vs-wasm detgemm hole; not exercised here).  slideNode/slideNodeAlign are a
 * PRE-EXISTING codon-model slideNode defect (native errors on a bare codon model even without MutSel) and
 * stay refused.  KGH07 61-codon ecm-rest.json + a gapless 5-codon 4-taxon fixture; `--seed 42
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

const VARIANTS: Array<{ tag: string; keep: string }> = [
  { tag: 'spr (pruneGraft, K=1 non-realign)', keep: 'spr' },
  { tag: 'nni (K=1 non-realign)', keep: 'nni' },
  { tag: 'nnia (K=1 realign, nn-attach)', keep: 'nnia' },
  { tag: 'spra (K=1 realign, likelihood-attach)', keep: 'spra' },
];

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
      const baseOut = path.join(dir, `b-${tag}.sto`);
      const flags = (o: string, iters: string) =>
        ['--input', stoIn, '-m', ECM, '--seed', '42', '--iterations', iters, '-o', o,
          '--sample-mutsel', ...base, ...zeroAllBut(v.keep), `--weight-${v.keep}`, '1'];
      const n = runNative(flags(nOut, '60'));
      const t = runTS(flags(tOut, '60'));
      const b = runNative(flags(baseOut, '0')); // 0-iter warm-start for non-vacuity
      if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[t2.9 native ${tag}]`, n.stderr); }
      if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[t2.9 TS ${tag}]`, t.stderr); }
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      expect(b.status).toBe(0);
      const nB = fs.readFileSync(nOut, 'utf-8');
      const tB = fs.readFileSync(tOut, 'utf-8');
      const baseB = fs.readFileSync(baseOut, 'utf-8');
      expect(nB).toBe(tB);                 // primary: native == TS byte-for-byte
      expect(nB).not.toBe(baseB);          // non-vacuity: the mover changed the state
    });
  }

  test('MutSel × slideNode is refused (pre-existing codon-model slideNode defect, deferred)', () => {
    const r = runNative(['--input', stoIn, '-m', ECM, '--seed', '42', '--iterations', '20',
      '--sample-mutsel', ...base, ...zeroAllBut('slide-node'), '--weight-slide-node', '1', '-o', path.join(dir, 'sn.sto')]);
    expect(r.status).not.toBe(0);
  });

  test('MutSel × Mode-2 dated-topology is refused (narrowed deferral)', () => {
    const r = runNative(['--input', stoIn, '-m', ECM, '--seed', '42', '--iterations', '20',
      '--sample-mutsel', '--time-tree', '--weight-timevalid-slide', '1', '-o', path.join(dir, 'm2.sto')]);
    expect(r.status).not.toBe(0);
  });
});
