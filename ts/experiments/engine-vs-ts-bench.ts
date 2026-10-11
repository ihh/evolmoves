/**
 * P2 perf benchmark — the Rust engine chain (`engine_move_chain`, whole chain = ONE WASM crossing) vs
 * the TS reference `runMCMC` (per-move JS orchestration + per-kernel WASM crossings), on the full mixed
 * move set (align + topology + likelihood attach + NNI/NNIA + treeScale/branchSlide + indel slides).
 * The P2 thesis: moving the ENGINE (not just kernels) into Rust wins by crossing the boundary once/chain.
 *
 * Run (CPU-ISOLATED — nothing else on the box, per the timed-A/B discipline):
 *   npx tsx ts/experiments/engine-vs-ts-bench.ts
 * Measured 2026-09-25 (this box): protein-6 6.5×, protein-8 4.1× (median of 5, N=500).  Excluded from
 * jest (not a *.test.ts) + tsc (ts/experiments is tsconfig-excluded).  Diagnostic, not a gate.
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

const INDEL: TKF92IndelParams = { lambda: 0.08, mu: 0.1, r: 0.4 };
const protAlpha: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha));
  for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) { const v = 0.02 + ((i * 31 + j * 17) % 50) / 100; m.setRate(i, j, v); m.setRate(j, i, v); }
  m.setNegativeDiagonal();
  return m;
}
function gappedProt(): History {
  return parseTreeAndMSA('(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;', new Map([
    ['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'], ['E', '-KVALSTIC'], ['F', 'MKVA-STIC'],
  ]), protAlpha).history;
}
function gappedProt8(): History {
  return parseTreeAndMSA('((((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,(D:0.7,E:0.55)W:0.5)X:0.3,((F:0.5,G:0.6)Q:0.4,H:0.8)V:0.4)R;', new Map([
    ['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'], ['E', '-KVALSTIC'], ['F', 'MKVA-STIC'], ['G', 'MKVALSTIC'], ['H', 'MK-ALSTIC'],
  ]), protAlpha).history;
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

const mod = getWasmModuleSync() as unknown as { engine_move_chain: (...a: unknown[]) => string };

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
function rustChain(h0: History, rm: DenseRateMatrix, seed: number, N: number): void {
  const { q, pi } = qFlatAndPi(rm);
  mod.engine_move_chain(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, seed, N, 1, 1, 0.1, 0, 1, 1, 1, 1, 1, 1, 1, 0.5, 1, 2, Infinity, Infinity, 1, 4, 1, 0.1, 1, 1, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '');
}

async function median(fn: () => Promise<void> | void, reps: number): Promise<number> {
  const ts: number[] = [];
  for (let i = 0; i < reps; i++) { const t0 = performance.now(); await fn(); ts.push(performance.now() - t0); }
  ts.sort((a, b) => a - b); return ts[Math.floor(ts.length / 2)];
}

async function main() {
  const cases: Array<[string, () => History, () => DenseRateMatrix]> = [
    ['protein-6', gappedProt, protGtr], ['protein-8', gappedProt8, protGtr],
  ];
  const N = 500, REPS = 5, SEED = 12345;
  for (const [name, mkH, mkRm] of cases) {
    const h0 = mkH(), rm = mkRm();
    await tsChain(h0, rm, SEED, 50); rustChain(h0, rm, SEED, 50); // warm-up
    const tTs = await median(() => tsChain(h0, rm, SEED, N), REPS);
    const tRs = await median(() => { rustChain(h0, rm, SEED, N); }, REPS);
    // eslint-disable-next-line no-console
    console.log(`[${name}] N=${N}  TS runMCMC=${tTs.toFixed(1)}ms (${(tTs / N).toFixed(3)} ms/it)  Rust engine=${tRs.toFixed(1)}ms (${(tRs / N).toFixed(3)} ms/it)  speedup=${(tTs / tRs).toFixed(2)}x`);
  }
}
main().catch((e) => { console.error(e); process.exit(1); });
