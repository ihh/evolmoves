/**
 * HR-P1 — mixture-aware Holmes–Rubin E-step (`holmesRubinMixtureEStep`,
 * LaTeX \secref{subparamgibbsmix}).
 *
 * Validated by two EXACT reductions against the (MC-validated) single-class
 * `holmesRubinEStep`, plus a cross-check of the mixture log-likelihood:
 *   1. C=1 → the single-class statistics exactly;
 *   2. C identical classes with weights w_c → per-class stats = w_c × single-class,
 *      class masses = w_c × #columns (this exercises the responsibility weighting
 *      γ_c, which is w_c when the per-class likelihoods are identical);
 *   3. two DIFFERENT classes → mixture logL matches the production mixture
 *      Felsenstein likelihood; class masses sum to #columns; root occupancy per
 *      class sums to that class's mass.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { makeTargetLogLikelihoodComponents } from '../mcmc';
import { holmesRubinEStep, holmesRubinMixtureEStep, holmesRubinGtrMixtureEStep } from '../substmodels/holmes-rubin';

function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}

describe('holmesRubinMixtureEStep', () => {
  const dna: Alphabet = ['A', 'C', 'G', 'T'];
  const Q = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
  const Q2 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);

  const L = 24;
  const seqs = new Map<string, string>([
    ['A', 'ACGTACGTACGTACGTACGTACGT'], ['B', 'ACGTACGTACGTACGAACGTACGT'],
    ['C', 'ACGTTCGTACGTACGTACCTACGT'], ['D', 'ACGTACGAACGTACGTACGTAGGT'],
    ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
  ]);
  const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;

  test('C=1 reduces to the single-class E-step exactly', () => {
    const single = holmesRubinEStep(history, Q);
    const mix = holmesRubinMixtureEStep(history, new BlockyRateMatrix([Q], [1]));
    expect(mix.perClass.length).toBe(1);
    expect(mix.logL).toBeCloseTo(single.logL, 9);
    expect(mix.classMass[0]).toBeCloseTo(L, 9);
    for (let i = 0; i < 4; i++) {
      expect(mix.perClass[0].Ti[i]).toBeCloseTo(single.Ti[i], 9);
      expect(mix.perClass[0].rootOcc[i]).toBeCloseTo(single.rootOcc[i], 9);
      for (let j = 0; j < 4; j++) expect(mix.perClass[0].Nij[i][j]).toBeCloseTo(single.Nij[i][j], 9);
    }
  });

  test('identical classes ⇒ per-class stats = w_c × single-class (responsibility = w_c)', () => {
    const single = holmesRubinEStep(history, Q);
    const w = [0.3, 0.7];
    const mix = holmesRubinMixtureEStep(history, new BlockyRateMatrix([Q, Q], w));
    expect(mix.logL).toBeCloseTo(single.logL, 9);   // Z_mix = (w1+w2)·L = L
    for (let c = 0; c < 2; c++) {
      expect(mix.classMass[c]).toBeCloseTo(w[c] * L, 9);
      for (let i = 0; i < 4; i++) {
        expect(mix.perClass[c].Ti[i]).toBeCloseTo(w[c] * single.Ti[i], 9);
        expect(mix.perClass[c].rootOcc[i]).toBeCloseTo(w[c] * single.rootOcc[i], 9);
        for (let j = 0; j < 4; j++) expect(mix.perClass[c].Nij[i][j]).toBeCloseTo(w[c] * single.Nij[i][j], 9);
      }
    }
  });

  test('two different classes: mixture logL matches the production mixture Felsenstein', async () => {
    const blocky = new BlockyRateMatrix([Q, Q2], [0.4, 0.6]);
    const mix = holmesRubinMixtureEStep(history, blocky);
    const base: TKF92Params = { sub: blocky, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as never;
    const comp = await makeTargetLogLikelihoodComponents(base)(history);
    expect(mix.logL).toBeCloseTo(comp.logSub, 6);
  });

  test('two different classes: class masses sum to #columns; per-class root occ sums to its mass', () => {
    const mix = holmesRubinMixtureEStep(history, new BlockyRateMatrix([Q, Q2], [0.4, 0.6]));
    expect(mix.classMass.reduce((a, b) => a + b, 0)).toBeCloseTo(L, 6);   // Σ_c n_c = #scored columns
    for (let c = 0; c < 2; c++) {
      const rootSum = mix.perClass[c].rootOcc.reduce((a, b) => a + b, 0);
      expect(rootSum).toBeCloseTo(mix.classMass[c], 6);                   // Σ_a rootOcc_c = n_c
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        if (i === j) expect(mix.perClass[c].Nij[i][j]).toBe(0);
        else expect(mix.perClass[c].Nij[i][j]).toBeGreaterThanOrEqual(-1e-9);
      }
    }
  });
});

// The SHARED-ρ/π pooled aggregation of \secref{gtrmixgibbs} (GTR under a rate mixture):
// N_ij = Σ_c N^(c)_ij (plain sum), T̃_i = Σ_c s_c·T^(c)_i (rate-weighted dwell), r_x = Σ_c r^(c)_x.
describe('holmesRubinGtrMixtureEStep (shared-ρ/π pooled aggregation)', () => {
  const dna: Alphabet = ['A', 'C', 'G', 'T'];
  const pi = [0.15, 0.30, 0.35, 0.20];
  const rho = [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]];
  const Q = reversibleDNA(pi, rho);
  const Q2 = reversibleDNA(pi, rho.map(r => r.map(x => x * 2)));   // 2·Q: same equilibrium, rate scale s=2
  const L = 24;
  const seqs = new Map<string, string>([
    ['A', 'ACGTACGTACGTACGTACGTACGT'], ['B', 'ACGTACGTACGTACGAACGTACGT'],
    ['C', 'ACGTTCGTACGTACGTACCTACGT'], ['D', 'ACGTACGAACGTACGTACGTAGGT'],
    ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
  ]);
  const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;

  test('identical rate-1 classes pool back to the single-class statistics (Σ w_c=1, s_c≡1)', () => {
    const single = holmesRubinEStep(history, Q);
    // 3 identical copies of Q at weights summing to 1: each s_c=1, so N/T̃/r all reduce to single-class.
    const pooled = holmesRubinGtrMixtureEStep(history, new BlockyRateMatrix([Q, Q, Q], [0.2, 0.3, 0.5]), Q);
    for (let i = 0; i < 4; i++) {
      expect(pooled.Ti[i]).toBeCloseTo(single.Ti[i], 9);
      expect(pooled.rootOcc[i]).toBeCloseTo(single.rootOcc[i], 9);
      for (let j = 0; j < 4; j++) expect(pooled.Nij[i][j]).toBeCloseTo(single.Nij[i][j], 9);
    }
  });

  test('rate scale s_c recovered from the equilibrium-flux ratio; dwell is rate-weighted, counts summed', () => {
    const blocky = new BlockyRateMatrix([Q, Q2], [0.5, 0.5]);   // classes at rate s=1 and s=2
    const mix = holmesRubinMixtureEStep(history, blocky);
    const pooled = holmesRubinGtrMixtureEStep(history, blocky, Q);
    // s = [1, 2] (rate(2Q)/rate(Q) = 2); manual pooling of the per-class stats must match the aggregator.
    const s = [1, 2];
    for (let i = 0; i < 4; i++) {
      const tiRef = s[0] * mix.perClass[0].Ti[i] + s[1] * mix.perClass[1].Ti[i];
      const rootRef = mix.perClass[0].rootOcc[i] + mix.perClass[1].rootOcc[i];
      expect(pooled.Ti[i]).toBeCloseTo(tiRef, 9);
      expect(pooled.rootOcc[i]).toBeCloseTo(rootRef, 9);
      for (let j = 0; j < 4; j++) {
        const nijRef = mix.perClass[0].Nij[i][j] + mix.perClass[1].Nij[i][j];   // plain count sum (NOT rate-weighted)
        expect(pooled.Nij[i][j]).toBeCloseTo(nijRef, 9);
      }
    }
    // the rate-weighted dwell must DIFFER from a plain sum (non-vacuous: s≠1 for class 1).
    const plainTi0 = mix.perClass[0].Ti[0] + mix.perClass[1].Ti[0];
    expect(Math.abs(pooled.Ti[0] - plainTi0)).toBeGreaterThan(1e-6);
  });
});
