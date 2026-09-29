// DIAG (Inc 18 pre-flight, landmine #7): does the RUST engine peel (engine_log_sub) score a
// degree-2 OBSERVED-INTERNAL node (an FBD sampled ancestor) the same as TS computeLogSub?
// A leaf→SA toggle creates such a node; if the Rust peel mis-handles it, Inc 18 is blocked until fixed.
// The SA fixture is the fbd-sa-likelihood.test.ts degree-2 fixture (R→F→C, R→D; F = observed-internal SA).
import { computeLogSub } from '../mcmc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet, NodeSeqMap, SeqLenMap } from '../sequence';
import { History } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { makeBranchKey, parseBranch, BranchKey, Node, Tree } from '../tree';
import { setBackend, resetBackend } from '../backend-policy';
import { getWasmModuleSync } from '../wasm/wasm-loader';

beforeAll(() => setBackend('ts'));
afterAll(() => resetBackend());

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(): TKF92Params {
  const mapping = createDummyAlphabetMapping(dnaAlphabet);
  const matrix = new DenseRateMatrix(mapping);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.07 + 0.01 * ((i + j) % 3));
  matrix.setNegativeDiagonal();
  return { sub: matrix, indel: { lambda: 0.03, mu: 0.035, r: 0.4 } };
}

const C = 0, F = 1, D = 2, R = 4;
const RES_C = 0, RES_F = 1, RES_D = 2;
const lRF = 0.15, lFC = 0.22, lRD = 0.3;
function saHistory(): History {
  const tree: Tree = new Set<BranchKey>([makeBranchKey(R, F), makeBranchKey(F, C), makeBranchKey(R, D)]);
  const seqs: NodeSeqMap = new Map<Node, number[]>([[C, [RES_C]], [F, [RES_F]], [D, [RES_D]]]);
  const seqLen: SeqLenMap = new Map<Node, number>([[C, 1], [F, 1], [R, 1], [D, 1]]);
  const branchLength = new Map<BranchKey, number>([
    [makeBranchKey(R, F), lRF], [makeBranchKey(F, C), lFC], [makeBranchKey(R, D), lRD],
  ]);
  const pairwise = new PairwiseAlignmentMap();
  pairwise.set(R, F, new PairwiseAlignment([[0, 0]], 1, 1));
  pairwise.set(F, C, new PairwiseAlignment([[0, 0]], 1, 1));
  pairwise.set(R, D, new PairwiseAlignment([[0, 0]], 1, 1));
  return { tree, seqs, seqLen, branchLength, pairwise, nodeName: { nodeToName: new Map(), nameToNode: new Map() } };
}

function serializeHistory(h: History): string {
  const edges: number[][] = [];
  const branchLength: [number, number, number][] = [];
  const pairwise: { lo: number; hi: number; pairs: number[][] }[] = [];
  for (const bk of h.tree) {
    const [lo, hi] = parseBranch(bk);
    edges.push([lo, hi]);
    branchLength.push([lo, hi, h.branchLength.get(bk)!]);
    const al = h.pairwise.get(lo, hi);
    pairwise.push({ lo, hi, pairs: al ? al.getPairs().map(([x, y]) => [x, y]) : [] });
  }
  const seqLen: [number, number][] = [];
  for (const [n, l] of h.seqLen) seqLen.push([n, l]);
  const seqs: [number, number[]][] = [];
  for (const [n, s] of h.seqs) seqs.push([n, [...s]]);
  return JSON.stringify({ edges, branch_length: branchLength, seq_len: seqLen, seqs, pairwise });
}
function qFlatAndPi(m: DenseRateMatrix): { q: Float64Array; pi: Float64Array } {
  const A = m.getSize();
  const arr = m.getMatrix().toArray() as number[][];
  const q = new Float64Array(A * A);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = arr[i][j];
  return { q, pi: Float64Array.from(m.getEqmProbs()) };
}

describe('DIAG (Inc 18): Rust engine peel on a degree-2 observed-internal (SA) node vs TS computeLogSub', () => {
  const mod = getWasmModuleSync() as unknown as { engine_log_sub?: (j: string, q: Float64Array, pi: Float64Array, o: Uint32Array, f: Uint32Array) => number } | null;
  if (!mod || typeof mod.engine_log_sub !== 'function') {
    test.skip('WASM engine_log_sub unavailable', () => {});
    return;
  }
  test('engine_log_sub == computeLogSub on the SA history (observed-internal degree-2 F)', () => {
    const h = saHistory();
    const params = dnaParams();
    const sub = params.sub as DenseRateMatrix;
    const tsLogSub = computeLogSub(h, sub);
    const { q, pi } = qFlatAndPi(sub);
    const engineLogSub = mod.engine_log_sub!(serializeHistory(h), q, pi, new Uint32Array(0), new Uint32Array(0));
    // eslint-disable-next-line no-console
    console.log(`[DIAG fbd-sa peel] TS computeLogSub=${tsLogSub} engine_log_sub=${engineLogSub} Δ=${Math.abs(tsLogSub - engineLogSub).toExponential(3)}`);
    expect(Number.isFinite(engineLogSub)).toBe(true);
    expect(Math.abs(tsLogSub - engineLogSub)).toBeLessThan(1e-9);
  });
});
