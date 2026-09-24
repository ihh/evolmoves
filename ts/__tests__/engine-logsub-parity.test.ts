/**
 * P2 slice 1a-i (doc/plans/rust-port.md §5): the ENGINE's substitution log-likelihood `logSub`
 * computed ENTIRELY in Rust — `engine_log_sub` does `BuildMSA` + the rescaled probability-space
 * Felsenstein over a whole History inside the crate — must match the TS reference `computeLogSub`
 * to ~1e-9.  This is the first step of moving the engine (not just the leaf kernels) into Rust so a
 * whole likelihood/move crosses the WASM boundary once.  Requires the WASM kernel.
 */
import { parseTreeAndMSA, History } from '../history';
import { GetTreeNodes, parseBranch, Anc, Desc, canonicalRootOf, Node } from '../tree';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { computeLogSub } from '../mcmc';
import { getWasmModuleSync } from '../wasm/wasm-loader';

function dnaGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']), [0.3, 0.2, 0.25, 0.25]);
  const r: [number, number, number][] = [
    [0, 1, 0.30], [0, 2, 0.50], [0, 3, 0.20], [1, 2, 0.25], [1, 3, 0.45], [2, 3, 0.35],
  ];
  // reversible w.r.t. pi: set Q_ij = exch_ij * pi_j, Q_ji = exch_ij * pi_i.
  const pi = [0.3, 0.2, 0.25, 0.25];
  for (const [i, j, e] of r) { m.setRate(i, j, e * pi[j]); m.setRate(j, i, e * pi[i]); }
  m.setNegativeDiagonal();
  return m;
}

const protAlpha: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha)); // uniform pi
  for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) {
    const v = 0.02 + ((i * 31 + j * 17) % 50) / 100;
    m.setRate(i, j, v); m.setRate(j, i, v);   // symmetric ⇒ reversible w.r.t. uniform pi
  }
  m.setNegativeDiagonal();
  return m;
}

function gappedDna(): History {
  return parseTreeAndMSA('((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;', new Map([
    ['A', 'ACG-TAC'], ['B', 'A-GTTAC'], ['C', 'ACGT-AC'], ['D', '-CGTAAC'],
  ]), ['A', 'C', 'G', 'T']).history;
}
function gappedProt(): History {
  return parseTreeAndMSA('(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;', new Map([
    ['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'],
    ['E', '-KVALSTIC'], ['F', 'MKVA-STIC'],
  ]), protAlpha).history;
}

/** Serialize a History into the Rust `engine::HistoryData` JSON shape. */
function serializeHistory(h: History): string {
  const nodes = [...GetTreeNodes(h.tree)];
  const root = canonicalRootOf(nodes);
  const edges: number[][] = [];
  const branchLength: [number, number, number][] = [];
  for (const bk of h.tree) {
    const [a, b] = parseBranch(bk);
    edges.push([a, b]);
    branchLength.push([a, b, h.branchLength.get(bk)!]);
  }
  const seqLen: [number, number][] = [];
  for (const [n, l] of h.seqLen) seqLen.push([n, l]);
  const seqs: [number, number[]][] = [];
  for (const [n, s] of h.seqs) seqs.push([n, [...s]]);
  const pairwise: { anc: number; desc: number; pairs: number[][] }[] = [];
  for (const bk of h.tree) {
    const [i, j] = parseBranch(bk);
    const anc = Anc([i, j], root, h.tree);
    const desc = Desc([i, j], root, h.tree);
    const al = h.pairwise.get(anc, desc);
    pairwise.push({ anc, desc, pairs: al ? al.getPairs().map(([x, y]) => [x, y]) : [] });
  }
  return JSON.stringify({ edges, branch_length: branchLength, seq_len: seqLen, seqs, pairwise });
}

function qFlatAndPi(m: DenseRateMatrix): { q: Float64Array; pi: Float64Array } {
  const A = m.getSize();
  const arr = m.getMatrix().toArray() as number[][];
  const q = new Float64Array(A * A);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = arr[i][j];
  return { q, pi: Float64Array.from(m.getEqmProbs()) };
}

const CASES: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
  { name: 'gapped DNA (non-uniform pi)', hist: gappedDna, rm: dnaGtr },
  { name: 'gapped protein (uniform pi)', hist: gappedProt, rm: protGtr },
];

describe('P2 — Rust engine_log_sub == TS computeLogSub', () => {
  const mod = getWasmModuleSync() as unknown as { engine_log_sub?: (j: string, q: Float64Array, pi: Float64Array) => number } | null;
  if (!mod || typeof mod.engine_log_sub !== 'function') {
    test.skip('WASM engine_log_sub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: full-history logSub matches to ~1e-9`, () => {
      const h = cse.hist();
      const rm = cse.rm();
      const tsLogSub = computeLogSub(h, rm);
      const { q, pi } = qFlatAndPi(rm);
      const rustLogSub = mod.engine_log_sub!(serializeHistory(h), q, pi);
      // eslint-disable-next-line no-console
      console.log(`[engine-logsub ${cse.name}] TS=${tsLogSub.toFixed(10)} Rust=${rustLogSub.toFixed(10)} Δ=${Math.abs(tsLogSub - rustLogSub).toExponential(2)}`);
      expect(Number.isFinite(rustLogSub)).toBe(true);
      expect(Math.abs(tsLogSub - rustLogSub)).toBeLessThan(1e-9);
    });
  }
});
