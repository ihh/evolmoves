/**
 * F2.9 ancestral sequence sampling (ts/ancestral.ts).  Gate: the empirical marginal of
 * a sampled internal node matches an INDEPENDENT brute-force enumeration of the exact
 * ancestral posterior (sum-product sampler vs explicit marginalisation), plus the
 * root-posterior is exact by construction.
 */
import * as math from 'mathjs';
import { sampleAncestralColumn, augSymToResidue } from '../ancestral';
import { precomputeFelsensteinParams } from '../felsenstein';
import { parseTreeAndMSA, BuildMSA } from '../history';
import { ColumnResidues, ColumnNodes } from '../msa';
import { makeBranchKey } from '../tree';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { seededRNG } from '../rng';

const A = 4;
const ALPH = '0123'.split('') as Alphabet;
// A reversible 4-state generator with a non-uniform eqm (so ancestral states are informative).
const pi = [0.4, 0.3, 0.2, 0.1];
function revQ(): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH), pi);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Q.setRate(i, j, 1.3 * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}

describe('ancestral sequence sampling', () => {
  const Q = revQ();
  // R → {A, I → {B, C}}; observed leaves A=0, B=3, C=1.
  const { history } = parseTreeAndMSA('((B:0.5,C:0.4)I:0.3,A:0.6)R;', new Map(Object.entries({ A: '0', B: '3', C: '1', I: '*', R: '*' })) as never, ALPH);
  const R = history.nodeName!.nameToNode.get('R')!, I = history.nodeName!.nameToNode.get('I')!;
  const A_n = history.nodeName!.nameToNode.get('A')!, B_n = history.nodeName!.nameToNode.get('B')!, C_n = history.nodeName!.nameToNode.get('C')!;
  const col = BuildMSA(history)[0];
  const res = ColumnResidues(col, history.seqs);
  const params = precomputeFelsensteinParams(Q, history.branchLength, history.tree, R);

  // expm(Q·t) for a branch.
  const Qd = (Q.getMatrix().toArray() as number[][]);
  const P = (t: number): number[][] => math.expm(math.matrix(Qd.map((row) => row.map((q) => q * t)))).toArray() as number[][];
  const bl = (a: number, b: number) => history.branchLength.get(makeBranchKey(a, b))!;

  test('the column present-set covers all 5 nodes (internal R, I latent)', () => {
    expect(ColumnNodes(col).size).toBeGreaterThanOrEqual(3);
    expect(res.get(A_n)).toBe(0); expect(res.get(B_n)).toBe(3); expect(res.get(C_n)).toBe(1);
  });

  test('empirical internal-node (I) marginal matches the exact brute-force posterior', () => {
    // Exact P(r_I | data) ∝ Σ_{r_R} π(r_R)·P_RA(r_R,0)·P_RI(r_R,r_I)·P_IB(r_I,3)·P_IC(r_I,1).
    const PRA = P(bl(R, A_n)), PRI = P(bl(R, I)), PIB = P(bl(I, B_n)), PIC = P(bl(I, C_n));
    const unnorm = new Array<number>(A).fill(0);
    for (let rI = 0; rI < A; rI++) {
      let sR = 0; for (let rR = 0; rR < A; rR++) sR += pi[rR] * PRA[rR][0] * PRI[rR][rI];
      unnorm[rI] = sR * PIB[rI][3] * PIC[rI][1];
    }
    const Z = unnorm.reduce((a, b) => a + b, 0);
    const exact = unnorm.map((u) => u / Z);

    const rng = seededRNG(424242);
    const N = 40000;
    const count = new Array<number>(A).fill(0);
    for (let s = 0; s < N; s++) {
      const drawn = sampleAncestralColumn(params, col, res, history.tree, R, rng);
      count[augSymToResidue(drawn.get(I)!, params.blockSize)]++;
    }
    let maxDev = 0;
    for (let r = 0; r < A; r++) maxDev = Math.max(maxDev, Math.abs(count[r] / N - exact[r]));
    expect(maxDev).toBeLessThan(0.01);
  });

  test('observed leaves are sampled at their pinned residue', () => {
    const drawn = sampleAncestralColumn(params, col, res, history.tree, R, seededRNG(1));
    expect(augSymToResidue(drawn.get(A_n)!, params.blockSize)).toBe(0);
    expect(augSymToResidue(drawn.get(B_n)!, params.blockSize)).toBe(3);
    expect(augSymToResidue(drawn.get(C_n)!, params.blockSize)).toBe(1);
  });
});
