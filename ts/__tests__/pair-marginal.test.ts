/**
 * DP-1 — class-marginal likelihoods (`ts/cluster/pair-marginal.ts`,
 * LaTeX \eqref{tkfdp-psingle-marg}/\eqref{tkfdp-ppair-marg}).
 *
 * Gates:
 *  1. p_smarg(c) == Σ_c w_c p_single(c; Q^(c)) — the blocky mixture marginal.
 *  2. FACTORABLE NULL AT THE MARGINAL LEVEL: at H ≡ 0,
 *       p_pmarg(c_i, c_j) == p_smarg(c_i) + p_smarg(c_j)
 *     — the K_c² pair sum factorises into two K_c singleton sums.
 *  3. Cache: cached == uncached value; a repeated query is all hits.
 *  4. Non-zero H changes the pair marginal (coupling is real).
 */
import { parseTreeAndMSA, BuildMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { logSumExp } from '../mathutil';
import { pSmarg, pPmarg, PairLikelihoodCache } from '../cluster/pair-marginal';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const zeros4 = () => Array.from({ length: 4 }, () => new Array(4).fill(0));

function countingCache() {
  const m = new Map<string, number>();
  let hits = 0, misses = 0;
  const c: PairLikelihoodCache & { hits: () => number; misses: () => number } = {
    get(k) { const v = m.get(k); if (v !== undefined) hits++; else misses++; return v; },
    set(k, v) { m.set(k, v); },
    hits: () => hits, misses: () => misses,
  };
  return c;
}

describe('pair-marginal (DP-1)', () => {
  const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
  const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
  const blocky = new BlockyRateMatrix([Q0, Q1], [0.4, 0.6]);   // K_c = 2

  const L = 24;
  const seqs = new Map<string, string>([
    ['A', 'ACGTACGTACGTACGTACGTACGT'], ['B', 'ACGTACGTACGTACGAACGTACGT'],
    ['C', 'ACGTTCGTACGTACGTACCTACGT'], ['D', 'ACGTACGAACGTACGTACGTAGGT'],
    ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
  ]);
  const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;
  const root = history.nodeName.nameToNode.get('Z')!;
  const msa = BuildMSA(history);

  test('p_smarg == Σ_c w_c p_single(c; Q^(c)) (blocky mixture marginal)', () => {
    for (const idx of [0, 3, 7, 11]) {
      const col = msa[idx];
      const direct = logSumExp([0, 1].map((c) => {
        const Qc = blocky.getClassDense(c);
        const params = precomputeFelsensteinParams(Qc, history.branchLength, history.tree, root);
        return Math.log(blocky.getClassWeight(c)) + ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, params, root);
      }));
      expect(pSmarg(history, root, col, blocky)).toBeCloseTo(direct, 9);
    }
  });

  test('factorable null at the marginal: p_pmarg(H=0) == p_smarg(i) + p_smarg(j)', () => {
    for (const [i, j] of [[0, 5], [1, 7], [3, 11], [2, 2]]) {
      const pp = pPmarg(history, root, msa[i], msa[j], blocky, zeros4());
      const expected = pSmarg(history, root, msa[i], blocky) + pSmarg(history, root, msa[j], blocky);
      expect(pp).toBeCloseTo(expected, 9);
      expect(Number.isFinite(pp)).toBe(true);
    }
  });

  test('cache: value-identical to uncached, and a repeated query is all hits', () => {
    const H = zeros4(); H[0][1] = -1.2; H[1][0] = -1.2; H[2][3] = 0.7; H[3][2] = 0.7;
    const [i, j] = [0, 5];
    const uncached = pPmarg(history, root, msa[i], msa[j], blocky, H);
    const cache = countingCache();
    const first = pPmarg(history, root, msa[i], msa[j], blocky, H, cache);
    expect(first).toBeCloseTo(uncached, 12);
    expect(cache.misses()).toBe(4);   // K_c² = 4 fresh pair-Felsensteins
    expect(cache.hits()).toBe(0);
    const second = pPmarg(history, root, msa[i], msa[j], blocky, H, cache);
    expect(second).toBe(first);       // identical
    expect(cache.hits()).toBe(4);     // all hits second time
    expect(cache.misses()).toBe(4);   // no new misses
  });

  test('non-zero H changes the pair marginal (coupling is real)', () => {
    const H = zeros4(); H[0][1] = -1.5; H[1][0] = -1.5;
    const [i, j] = [0, 5];
    const pH = pPmarg(history, root, msa[i], msa[j], blocky, H);
    const p0 = pPmarg(history, root, msa[i], msa[j], blocky, zeros4());
    expect(Math.abs(pH - p0)).toBeGreaterThan(1e-6);
    expect(Number.isFinite(pH)).toBe(true);
  });
});
