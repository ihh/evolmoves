/**
 * DP-0 — paired-column Felsenstein (`felsenstein-paired.ts`, LaTeX
 * `\secref{tkfdp-pair-ctmc}`).
 *
 * The gate is the factorable-null reduction (`\secref{tkfdp-reduction}`): at the
 * shared Potts matrix H ≡ 0 the pair CTMC is the Kronecker sum Q₁ ⊕ Q₂ with
 * stationary π_ab = π_a π_b, so the joint Felsenstein over the k²-state pair
 * alphabet factorises and
 *   log p_pair(c_i, c_j) = log p_single(c_i; Q₁) + log p_single(c_j; Q₂).
 * A non-zero H must change the score (the coupling is real) and keep it finite,
 * and the joint equilibrium must be a normalised k² simplex.
 */
import { parseTreeAndMSA, BuildMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildPairRateMatrix, pairColumnLogProb } from '../felsenstein-paired';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const zeros4 = () => Array.from({ length: 4 }, () => new Array(4).fill(0));

describe('felsenstein-paired (DP-0)', () => {
  const Q1 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
  const Q2 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
  const L = 24;
  const seqs = new Map<string, string>([
    ['A', 'ACGTACGTACGTACGTACGTACGT'], ['B', 'ACGTACGTACGTACGAACGTACGT'],
    ['C', 'ACGTTCGTACGTACGTACCTACGT'], ['D', 'ACGTACGAACGTACGTACGTAGGT'],
    ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
  ]);
  const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;
  const root = history.nodeName.nameToNode.get('Z')!;
  const msa = BuildMSA(history);

  const pSingle = (colIdx: number, Q: DenseRateMatrix): number => {
    const col = msa[colIdx];
    const params = precomputeFelsensteinParams(Q, history.branchLength, history.tree, root);
    return ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, params, root);
  };

  test('factorable null (H≡0): log p_pair == log p_single(Q1) + log p_single(Q2)', () => {
    const Qpair = buildPairRateMatrix(Q1, Q2, zeros4());
    // a few distinct column pairs (different residue patterns)
    for (const [i, j] of [[0, 5], [1, 7], [3, 11], [2, 2]]) {
      const pPair = pairColumnLogProb(history, root, msa[i], msa[j], Qpair);
      const expected = pSingle(i, Q1) + pSingle(j, Q2);
      expect(pPair).toBeCloseTo(expected, 9);
      expect(Number.isFinite(pPair)).toBe(true);
    }
  });

  test('joint equilibrium: π_ab = π_a π_b at H≡0; normalised simplex at H≠0', () => {
    const pi1 = Q1.getEqmProbs(), pi2 = Q2.getEqmProbs();
    const eqm0 = buildPairRateMatrix(Q1, Q2, zeros4()).getEqmProbs();
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) expect(eqm0[a * 4 + b]).toBeCloseTo(pi1[a] * pi2[b], 12);
    const H = zeros4(); H[0][1] = -1.5; H[1][0] = -1.5;   // favour (A,C)/(C,A)
    const eqmH = buildPairRateMatrix(Q1, Q2, H).getEqmProbs();
    expect(eqmH.reduce((s, p) => s + p, 0)).toBeCloseTo(1, 12);
    // exp(-H[0][1])>1 raises π_AC relative to the factorised value.
    expect(eqmH[0 * 4 + 1]).toBeGreaterThan(pi1[0] * pi2[1]);
  });

  test('non-zero H changes the pair score (coupling is real) and stays finite', () => {
    const H = zeros4(); H[0][1] = -1.5; H[1][0] = -1.5; H[2][3] = 0.8; H[3][2] = 0.8;
    const QpairH = buildPairRateMatrix(Q1, Q2, H);
    const Qpair0 = buildPairRateMatrix(Q1, Q2, zeros4());
    const i = 0, j = 5;
    const pH = pairColumnLogProb(history, root, msa[i], msa[j], QpairH);
    const p0 = pairColumnLogProb(history, root, msa[i], msa[j], Qpair0);
    expect(Number.isFinite(pH)).toBe(true);
    expect(Math.abs(pH - p0)).toBeGreaterThan(1e-6);
  });

  test('rejects column pairs with mismatched present-node sets (DP-0 scope)', () => {
    // a gappy history: B is shorter, so some columns drop B → presence differs
    const gappy = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', new Map<string, string>([
      ['A', 'ACGTAC'], ['B', 'AC-TAC'], ['C', 'ACGTAC'], ['D', 'ACGTAC'],
      ['X', '*'.repeat(6)], ['Y', '*'.repeat(6)], ['Z', '*'.repeat(6)],
    ]) as never, dna, '-').history;
    const gmsa = BuildMSA(gappy);
    const groot = gappy.nodeName.nameToNode.get('Z')!;
    const Qpair = buildPairRateMatrix(Q1, Q2, zeros4());
    // column 2 (the gap col, B absent) vs column 0 (all present) → mismatch
    const full = gmsa.find((c) => c.size === 7)!;
    const gap = gmsa.find((c) => c.size < 7)!;
    expect(() => pairColumnLogProb(gappy, groot, full, gap, Qpair)).toThrow(/present-node set/);
  });
});
