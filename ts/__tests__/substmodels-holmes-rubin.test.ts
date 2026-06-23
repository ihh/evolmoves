/**
 * #161 — Holmes-Rubin E-step (`ts/substmodels/holmes-rubin.ts`, \secref{subparamgibbs}).
 * Fast regression: the E-step substitution log-likelihood must equal the production
 * oracle, the root occupancy must sum to the number of columns, and (for a full
 * no-gap alignment) the dwell times must sum to total-branch-length × columns.
 * The expected counts / dwell-time formulas themselves are validated against Monte
 * Carlo in ts/experiments/diag-hr-{branch,tree}.ts, and the block-Gibbs move using
 * these stats is detailed-balance-validated in ts/experiments/diag-hr-db.ts.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { makeTargetLogLikelihoodComponents } from '../mcmc';
import { holmesRubinEStep } from '../substmodels/holmes-rubin';

describe('holmesRubinEStep', () => {
  const dna: Alphabet = ['A', 'C', 'G', 'T'];
  const pi = [0.15, 0.30, 0.35, 0.20];
  const rho = [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]];
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  const base: TKF92Params = { sub: Q, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as any;

  // fixed full (no-gap) 4-leaf alignment, L = 24
  const L = 24;
  const seqA = 'ACGTACGTACGTACGTACGTACGT';
  const seqB = 'ACGTACGTACGTACGAACGTACGT';
  const seqC = 'ACGTTCGTACGTACGTACCTACGT';
  const seqD = 'ACGTACGAACGTACGTACGTAGGT';
  const newick = '((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;';
  const history = parseTreeAndMSA(newick,
    new Map([['A', seqA], ['B', seqB], ['C', seqC], ['D', seqD], ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)]] as any),
    dna).history;
  const totalBranchLen = 0.2 + 0.3 + 0.15 + 0.25 + 0.35 + 0.2;

  test('logL equals the oracle substitution log-likelihood', async () => {
    const hr = holmesRubinEStep(history, Q);
    const comp = await makeTargetLogLikelihoodComponents(base)(history);
    expect(hr.logL).toBeCloseTo(comp.logSub, 6);
  });

  test('root occupancy sums to the number of columns', () => {
    const hr = holmesRubinEStep(history, Q);
    expect(hr.rootOcc.reduce((a, b) => a + b, 0)).toBeCloseTo(L, 6);
  });

  test('dwell times sum to total branch length × columns (full alignment)', () => {
    const hr = holmesRubinEStep(history, Q);
    expect(hr.Ti.reduce((a, b) => a + b, 0)).toBeCloseTo(totalBranchLen * L, 4);
  });

  test('expected counts are non-negative and the matrix is hollow (no i→i)', () => {
    const hr = holmesRubinEStep(history, Q);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      if (i === j) expect(hr.Nij[i][j]).toBe(0);
      else expect(hr.Nij[i][j]).toBeGreaterThanOrEqual(-1e-9);
    }
  });
});
