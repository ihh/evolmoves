/**
 * Issue #65 guard — the substitution likelihood (`computeLogSub` / the WASM `engine_log_sub`) must be a PURE
 * function of tree CONTENT, bitwise-equal across every edge-insertion order of the SAME tree.  Before the
 * child-order determinism fix (ts/tree.ts `computeDirectedTopology`, commit 29da68c0 / task #12), the
 * Felsenstein/CLV child-iteration order came from `history.tree` (a Set) in INSERTION order, so a history
 * rebuilt from its cigartree in a different Set order (replica/family workers, ledger replay) could shift the
 * logL by one rounding step.  The fix sorts the directed-topology adjacency by ascending node id (a
 * content-derived order), matching the Rust/WASM `directed_topology` BYTE-FOR-BYTE.  This guard pins both:
 *   (1) TS `computeLogSub` is Object.is-equal across all edge-insertion permutations;
 *   (2) WASM `engine_log_sub` is Object.is-equal across them AND == the TS value.
 * The DEGREE-3 star (A,B,C)R is the discriminating case: a 3-way CLV product at R is NOT commutative in f64
 * (a 2-child product would be, and wouldn't catch a revert).  Asymmetric branch lengths + varied columns make
 * the three CLV terms genuinely differ.
 */
import { computeLogSub } from '../mcmc';
import { parseTreeAndMSA, History } from '../history';
import { parseBranch } from '../tree';
import { createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { getWasmModuleSync } from '../wasm/wasm-loader';

function dnaGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']), [0.3, 0.2, 0.25, 0.25]);
  const pi = [0.3, 0.2, 0.25, 0.25];
  const r: [number, number, number][] = [[0, 1, 0.30], [0, 2, 0.50], [0, 3, 0.20], [1, 2, 0.25], [1, 3, 0.45], [2, 3, 0.35]];
  for (const [i, j, e] of r) { m.setRate(i, j, e * pi[j]); m.setRate(j, i, e * pi[i]); }
  m.setNegativeDiagonal();
  return m;
}
function serializeHistory(h: History): string {
  const edges: number[][] = [], branchLength: [number, number, number][] = [];
  const pairwise: { lo: number; hi: number; pairs: number[][] }[] = [];
  for (const bk of h.tree) {
    const [lo, hi] = parseBranch(bk);
    edges.push([lo, hi]);
    branchLength.push([lo, hi, h.branchLength.get(bk)!]);
    const al = h.pairwise.get(lo, hi);
    pairwise.push({ lo, hi, pairs: al ? al.getPairs().map(([x, y]) => [x, y]) : [] });
  }
  const seqLen: [number, number][] = [...h.seqLen].map(([n, l]) => [n, l]);
  const seqs: [number, number[]][] = [...h.seqs].map(([n, s]) => [n, [...s]]);
  return JSON.stringify({ edges, branch_length: branchLength, seq_len: seqLen, seqs, pairwise });
}
function qFlatAndPi(m: DenseRateMatrix): { q: Float64Array; pi: Float64Array } {
  const A = m.getSize();
  const arr = m.getMatrix().toArray() as number[][];
  const q = new Float64Array(A * A);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = arr[i][j];
  return { q, pi: Float64Array.from(m.getEqmProbs()) };
}
/** every ordering of an array (small — used on the 3 star edges). */
function permutations<T>(arr: T[]): T[][] {
  if (arr.length <= 1) return [arr];
  const out: T[][] = [];
  for (let i = 0; i < arr.length; i++) {
    for (const rest of permutations([...arr.slice(0, i), ...arr.slice(i + 1)])) out.push([arr[i], ...rest]);
  }
  return out;
}

describe('issue #65 — Felsenstein logL is permutation-invariant in tree edge-insertion order', () => {
  const rm = dnaGtr();
  // Degree-3 star: R (the internal node) has THREE children A,B,C.  Asymmetric branch lengths + varied columns.
  const base = parseTreeAndMSA('(A:0.3,B:0.7,C:1.1)R;', new Map([['A', 'ACGT'], ['B', 'ACTT'], ['C', 'AGGT']]), ['A', 'C', 'G', 'T']).history;
  const edgePerms = permutations([...base.tree]);
  const tsRef = computeLogSub(base, rm);

  test('the fixture is genuinely degree-3 (≥3-child node ⇒ the non-commutative case) + >1 permutation', () => {
    expect([...base.tree].length).toBe(3);
    expect(edgePerms.length).toBe(6);
    expect(Number.isFinite(tsRef)).toBe(true);
  });

  test('TS computeLogSub is BITWISE-equal across all 6 edge-insertion permutations', () => {
    for (const perm of edgePerms) {
      const hp: History = { ...base, tree: new Set(perm) };
      expect(computeLogSub(hp, rm)).toBe(tsRef);   // Object.is — the canonical child-order sort (#12 / #65)
    }
  });

  const mod = getWasmModuleSync() as unknown as { engine_log_sub?: (...a: unknown[]) => number } | null;
  (mod && typeof mod.engine_log_sub === 'function' ? test : test.skip)(
    'WASM engine_log_sub is BITWISE-equal across permutations AND == TS (the kernel sums in canonical order)', () => {
      const { q, pi } = qFlatAndPi(rm);
      const empty = new Uint32Array(0);
      for (const perm of edgePerms) {
        const hp: History = { ...base, tree: new Set(perm) };
        expect(mod!.engine_log_sub!(serializeHistory(hp), q, pi, empty, empty)).toBe(tsRef);
      }
    });
});
