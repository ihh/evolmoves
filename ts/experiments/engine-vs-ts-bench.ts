/**
 * P2 perf benchmark — THREE-WAY (TS reference vs Rust-via-WASM vs the native Rust binary), on the full
 * mixed move set (align + topology + likelihood attach + NNI/NNIA + treeScale/branchSlide + indel slides).
 * The P2 thesis: moving the ENGINE (not just kernels) into Rust wins by crossing the boundary once/chain.
 *
 * Two framings, each internally fair (same fixture + model within a framing), clearly separated:
 *   Part A — IN-PROCESS ENGINE (pure kernel, no process startup), protGtr model, N iters in one call:
 *            TS `runMCMC` (per-move JS + per-kernel WASM crossings)  vs  Rust `engine_move_chain` (WASM,
 *            whole chain = ONE crossing).  → "the engine kernel is X× faster" (the headline wasm-vs-TS).
 *   Part B — CLI END-TO-END (includes process startup + I/O — the real user-facing cost), modelless
 *            `--alphabet protein` (LG08 + indel 0.01/0.011/0.5 on BOTH tiers — the only model invocation
 *            both CLIs accept identically), same fixtures written to Stockholm, each CLI spawned:
 *            `tsx ts/cli/evolmoves.ts mcmc` (TS CLI)  vs  `evolmoves mcmc` (native binary).
 *            → "the binary is Y× faster end-to-end" (binary-vs-TS; native's ~0 startup is a real win).
 *
 * Run (CPU-ISOLATED — nothing else on the box, per the timed-A/B discipline; build the native binary first
 * with `cargo build --release --features cli`, else Part B is skipped):
 *   npx tsx ts/experiments/engine-vs-ts-bench.ts
 * Measured 2026-10-22 (this box, CPU-isolated): Part A (wasm-Rust vs TS runMCMC) protein-6 5.4×, protein-8
 * 4.2×; Part B (native binary vs TS CLI, end-to-end incl startup) protein-6 5.8×, protein-8 4.9×.  Excluded
 * from jest (not a *.test.ts) + tsc (ts/experiments is tsconfig-excluded).  Diagnostic, not a gate.
 */
import '../wasm/node-preload'; // FIRST — WASM loadable under ESM on Node
import { runMCMC } from '../mcmc-runner';
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { parseTreeAndMSA, History } from '../history';
import { parseBranch } from '../tree';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params, TKF92IndelParams } from '../tkf';
import { indelRatesPrior } from '../substmodels/indel-rates';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url)); // ESM: no __dirname

const INDEL: TKF92IndelParams = { lambda: 0.08, mu: 0.1, r: 0.4 };
const protAlpha: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha));
  for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) { const v = 0.02 + ((i * 31 + j * 17) % 50) / 100; m.setRate(i, j, v); m.setRate(j, i, v); }
  m.setNegativeDiagonal();
  return m;
}

// Shared fixtures (newick + rows) so Part A (parse → History, in-process) and Part B (write → Stockholm,
// spawn the CLIs) run the SAME tree + alignment.
type Fixture = { name: string; newick: string; rows: [string, string][] };
const FIXTURES: Fixture[] = [
  {
    name: 'protein-6',
    newick: '(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;',
    rows: [['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'], ['E', '-KVALSTIC'], ['F', 'MKVA-STIC']],
  },
  {
    name: 'protein-8',
    newick: '((((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,(D:0.7,E:0.55)W:0.5)X:0.3,((F:0.5,G:0.6)Q:0.4,H:0.8)V:0.4)R;',
    rows: [['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'], ['E', '-KVALSTIC'], ['F', 'MKVA-STIC'], ['G', 'MKVALSTIC'], ['H', 'MK-ALSTIC']],
  },
];
// A REALISTIC-length protein fixture: 8 taxa × `len`-residue ungapped MSA (so the O(A²) Felsenstein
// peel + O(L²) align Forward actually DOMINATE per-iteration cost — the small len-9 fixtures above are
// orchestration-bound, where kernel SIMD can't show).  Deterministic residues; same 8-taxon tree shape.
function largeProteinFixture(len: number): Fixture {
  const rows: [string, string][] = [];
  for (let i = 0; i < 8; i++) {
    let s = '';
    for (let j = 0; j < len; j++) s += protAlpha[(i * 7 + j * 3 + ((i * j) % 5)) % 20];
    rows.push([String.fromCharCode(65 + i), s]);
  }
  return {
    name: `protein-8-len${len}`,
    newick: '((((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,(D:0.7,E:0.55)W:0.5)X:0.3,((F:0.5,G:0.6)Q:0.4,H:0.8)V:0.4)R;',
    rows,
  };
}
function fixtureHistory(f: Fixture): History {
  return parseTreeAndMSA(f.newick, new Map(f.rows), protAlpha).history;
}
function fixtureStockholm(f: Fixture): string {
  return `# STOCKHOLM 1.0\n#=GF NH ${f.newick}\n${f.rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`;
}
function serializeHistory(h: History): string {
  const edges: number[][] = []; const branchLength: [number, number, number][] = []; const pairwise: { lo: number; hi: number; pairs: number[][] }[] = [];
  for (const bk of h.tree) { const [lo, hi] = parseBranch(bk); edges.push([lo, hi]); branchLength.push([lo, hi, h.branchLength.get(bk)!]); const al = h.pairwise.get(lo, hi); pairwise.push({ lo, hi, pairs: al ? al.getPairs().map(([x, y]) => [x, y]) : [] }); }
  const seqLen: [number, number][] = []; for (const [n, l] of h.seqLen) seqLen.push([n, l]);
  const seqs: [number, number[]][] = []; for (const [n, s] of h.seqs) seqs.push([n, [...s]]);
  return JSON.stringify({ edges, branch_length: branchLength, seq_len: seqLen, seqs, pairwise });
}
function qFlatAndPi(m: DenseRateMatrix): { q: Float64Array; pi: Float64Array } {
  const A = m.getSize(); const arr = m.getMatrix().toArray() as number[][]; const q = new Float64Array(A * A);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = arr[i][j];
  return { q, pi: Float64Array.from(m.getEqmProbs()) };
}

const mod = getWasmModuleSync() as unknown as {
  engine_run_mcmc_native: (historyJson: string, q: Float64Array, pi: Float64Array, configJson: string) => string;
};
const NATIVE_BIN = join(HERE, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const TS_CLI = join(HERE, '..', 'cli', 'evolmoves.ts');

async function tsChain(h0: History, rm: DenseRateMatrix, seed: number, N: number): Promise<void> {
  await runMCMC(h0, {
    seed, numIterations: N, params: { sub: rm, indel: INDEL } as TKF92Params,
    moveWeights: { alignSubtree: 1, alignBranch: 1, alignNode: 1, pruneGraft: 1, nniAlign: 1, nni: 1, treeScale: 1, branchSlide: 1, reattachMtm: 1 },
    reattachAttach: 'likelihood', reattachAttachBeta: 0.1, realignOnlyWhenNecessary: true, minimalRealignEnvelope: false,
    subtreeExpansionProb: 0.5, priorTerms: [indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: 1 })],
    maxInternalSeqLenRatio: 2, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
  } as any);
}
// Part A uses the STABLE config-struct entry `engine_run_mcmc_native` (4 args) rather than the 54-positional
// `engine_move_chain` (which grows an arg per ported owner — trait/mixfrag/raser/… — and silently corrupts
// memory when a hand-built list drifts).  The §N7 gates prove this entry == runMCMC bit-identically, so it
// runs the IDENTICAL engine chain.  `Option` owner fields default to None when absent; band_width /
// max_seq_length / max_branch_length are OMITTED so serde supplies +Infinity (JSON can't encode it).
function rustConfig(seed: number, N: number): string {
  return JSON.stringify({
    lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r, seed, n: N,
    w_tree_scale: 1, w_branch_slide: 1,
    w_align_branch: 1, w_align_node: 1, w_align_subtree: 1, subtree_expansion_prob: 0.5,
    w_prune_graft: 1,
    w_reattach_mtm: 1, reattach_attach_beta: 0.1, pendant_tries: 4, pendant_sigma: 1,
    w_nni: 1, w_nni_align: 1, realign_only_when_necessary: true, minimal_realign_envelope: false,
    max_internal_seq_len_ratio: 2, scale_bound: 0.1,
    indel_prior_h: 1, w_indel_kappa: 1, w_indel_rate: 1, w_indel_r: 1, bl_prior_rate: 0,
    has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
    has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
  });
}
function rustChain(h0: History, rm: DenseRateMatrix, seed: number, N: number): void {
  const { q, pi } = qFlatAndPi(rm);
  mod.engine_run_mcmc_native(serializeHistory(h0), q, pi, rustConfig(seed, N));
}

async function median(fn: () => Promise<void> | void, reps: number): Promise<number> {
  const ts: number[] = [];
  for (let i = 0; i < reps; i++) { const t0 = performance.now(); await fn(); ts.push(performance.now() - t0); }
  ts.sort((a, b) => a - b); return ts[Math.floor(ts.length / 2)];
}

async function main() {
  const N = 500, REPS = 5, SEED = 12345;

  // ── Part A: in-process engine (wasm-Rust vs TS runMCMC), protGtr model.
  // eslint-disable-next-line no-console
  console.log(`=== Part A — IN-PROCESS engine (N=${N}, median of ${REPS}, protGtr): TS runMCMC vs Rust-via-WASM ===`);
  // EVM_BENCH_DUMP=<dir>: also write the EXACT (history, q, pi, config) JSON per fixture, so the native
  // criterion bench (`EVM_BENCH_DIR=<dir> cargo bench --bench engine_external`) can run run_mcmc_native on
  // BYTE-IDENTICAL inputs — the clean head-to-head native-vs-wasm (same deterministic trajectory, O0b-proven,
  // so the time gap is PURE codegen).  Printed so you can point the native bench at it.
  const dumpDir = process.env.EVM_BENCH_DUMP;
  for (const f of FIXTURES) {
    const h0 = fixtureHistory(f), rm = protGtr();
    if (dumpDir) {
      const fd = join(dumpDir, f.name); mkdirSync(fd, { recursive: true });
      const { q, pi } = qFlatAndPi(rm);
      writeFileSync(join(fd, 'history.json'), serializeHistory(h0));
      writeFileSync(join(fd, 'q.json'), JSON.stringify([...q]));
      writeFileSync(join(fd, 'pi.json'), JSON.stringify([...pi]));
      writeFileSync(join(fd, 'config.json'), rustConfig(SEED, N));
    }
    await tsChain(h0, rm, SEED, 50); rustChain(h0, rm, SEED, 50); // warm-up
    const tTs = await median(() => tsChain(h0, rm, SEED, N), REPS);
    const tRs = await median(() => { rustChain(h0, rm, SEED, N); }, REPS);
    // eslint-disable-next-line no-console
    console.log(`[${f.name}] TS=${tTs.toFixed(1)}ms (${(tTs / N).toFixed(3)} ms/it)  wasm-Rust=${tRs.toFixed(1)}ms (${(tRs / N).toFixed(3)} ms/it)  wasm speedup=${(tTs / tRs).toFixed(2)}x`);
  }
  if (dumpDir) console.log(`(dumped identical-workload inputs to ${dumpDir} — run \`EVM_BENCH_DIR=${dumpDir} cargo bench --bench engine_external\` for native ms)`);

  // ── Part A-large: REALISTIC-length protein (8 taxa × len-L).  At len-9 the engine is orchestration-bound,
  // so the O(A²) peel + O(L²) Forward SIMD can't show; here they dominate.  wasm-only timing + dump (the TS
  // runMCMC side is too slow at this length to time every rep); the native-vs-wasm ratio comes from the
  // dumped-input engine_external bench.
  const LARGE_N = Number(process.env.EVM_BENCH_LARGE_N ?? 150), LARGE_LEN = Number(process.env.EVM_BENCH_LARGE_LEN ?? 160);
  for (const f of [largeProteinFixture(LARGE_LEN)]) {
    const h0 = fixtureHistory(f), rm = protGtr();
    if (dumpDir) {
      const fd = join(dumpDir, f.name); mkdirSync(fd, { recursive: true });
      const { q, pi } = qFlatAndPi(rm);
      writeFileSync(join(fd, 'history.json'), serializeHistory(h0));
      writeFileSync(join(fd, 'q.json'), JSON.stringify([...q]));
      writeFileSync(join(fd, 'pi.json'), JSON.stringify([...pi]));
      writeFileSync(join(fd, 'config.json'), rustConfig(SEED, LARGE_N));
    }
    rustChain(h0, rm, SEED, 20); // warm-up
    const tRs = await median(() => { rustChain(h0, rm, SEED, LARGE_N); }, 3);
    // eslint-disable-next-line no-console
    console.log(`[${f.name}] wasm-Rust=${tRs.toFixed(1)}ms (${(tRs / LARGE_N).toFixed(3)} ms/it)  (TS side skipped — too slow at this length; native via engine_external on the dump)`);
  }

  // ── Part B: CLI end-to-end (native binary vs TS CLI), built-in lg model, spawned (incl process startup).
  if (!existsSync(NATIVE_BIN)) {
    // eslint-disable-next-line no-console
    console.log(`=== Part B — SKIPPED: native binary not built (cargo build --release --features cli) ===`);
    return;
  }
  const dir = mkdtempSync(join(tmpdir(), 'evm-bench-'));
  const CLI_N = N, CLI_REPS = 3;
  // eslint-disable-next-line no-console
  console.log(`=== Part B — CLI END-TO-END (N=${CLI_N}, median of ${CLI_REPS}, --alphabet protein / LG08, incl startup): TS CLI vs native binary ===`);
  for (const f of FIXTURES) {
    const sto = join(dir, `${f.name}.sto`);
    writeFileSync(sto, fixtureStockholm(f));
    // `--alphabet protein` (modelless LG08 + indel 0.01/0.011/0.5) is the ONE invocation both tiers accept
    // identically — the TS `-m` is a FILE path, native `-m lg` is a built-in NAME with DIFFERENT indel
    // defaults, and native lacks `--subst-model`.  --alphabet alone picks the SAME effective model on both.
    const tsArgs = ['tsx', TS_CLI, 'mcmc', '-i', sto, '--alphabet', 'protein', '-n', String(CLI_N), '--seed', String(SEED), '-o', join(dir, `${f.name}.ts.out`)];
    const binArgs = ['mcmc', '-i', sto, '--alphabet', 'protein', '-n', String(CLI_N), '--seed', String(SEED), '-o', join(dir, `${f.name}.bin.out`)];
    const spawnTs = () => { execFileSync('npx', tsArgs, { stdio: 'ignore', cwd: join(HERE, '..', '..') }); };
    const spawnBin = () => { execFileSync(NATIVE_BIN, binArgs, { stdio: 'ignore', cwd: join(HERE, '..', '..') }); };
    spawnTs(); spawnBin(); // warm-up (filesystem/compile cache)
    const tTs = await median(spawnTs, CLI_REPS);
    const tBin = await median(spawnBin, CLI_REPS);
    // eslint-disable-next-line no-console
    console.log(`[${f.name}] TS CLI=${tTs.toFixed(0)}ms  native binary=${tBin.toFixed(0)}ms  binary speedup=${(tTs / tBin).toFixed(2)}x (end-to-end, incl startup)`);
  }
}
main().catch((e) => { console.error(e); process.exit(1); });
