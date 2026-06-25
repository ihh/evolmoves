/**
 * HR-P2a — the data-informed block-conditional ENGINE (`ts/substmodels/block-gibbs.ts`:
 * the Gamma-block + Dirichlet-sub-simplex families of `\secref{subparamgibbs}` /
 * `\secref{subparamgibbsmix}`).  Two consumers now drive it — the GTR substitution
 * sampler and the site-class mixture sampler — so the conditional families are pinned
 * here.
 *
 * This file PINS the GTR refactor onto the engine as BYTE-IDENTICAL: the exact
 * proposed slot values + logHR for a fixed seed (captured from the pre-refactor
 * inline GTR operators) must be reproduced exactly.  Plus direct unit checks of the
 * engine functions' arithmetic.
 */
import { parseTreeAndMSA } from '../history';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { StateSlot } from '../priors';
import { gtrBlockGibbsPrior } from '../substmodels/gtr-blockgibbs';
import {
  uniformizationAlpha, subSimplexBlockAlpha, gammaBlockLogQ, logGammaPdf,
} from '../substmodels/block-gibbs';

const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
const mkRng = (s0: number) => { let s = s0; return () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; }; };

function fixture() {
  const mapping = createDummyAlphabetMapping(alphabet);
  const Q = new DenseRateMatrix(mapping);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 4);
  Q.setNegativeDiagonal();
  const params: TKF92Params = { sub: Q, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
  const seed = { exchangeabilities: [0.1, 0.2, 0.1, 0.2, 0.3, 0.1], frequencies: [0.3, 0.2, 0.2, 0.3] };
  const L = 12;
  const history = parseTreeAndMSA('((A:0.2,B:0.3)P:0.15,C:0.25)R;',
    new Map([['A', 'ACGTACGTACGT'], ['B', 'ACGTACGAACGT'], ['C', 'ACGTTCGTACGT'],
    ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as never), alphabet, '-').history;
  return { params, seed, history };
}

describe('GTR block-Gibbs onto the engine: byte-identical regression', () => {
  // Golden captured from the pre-refactor inline operators (fixed seed 7, exchWeight 1,
  // blockSize 3, freqBlockSize 3).  ANY drift in the engine arithmetic or rng draw order
  // breaks these — they pin the refactor as exact.
  const GOLDEN = {
    exchBlockGibbs: {
      logHR: -6.299978057685383,
      exch: [0.1, 0.2, 1.3029956921020778, 0.4117533060609805, 0.7110796149790496, 0.1],
      freq: [0.3, 0.2, 0.2, 0.3],
    },
    freqBlockGibbs: {
      logHR: -0.039467139166262655,
      exch: [0.1, 0.2, 0.1, 0.2, 0.3, 0.1],
      freq: [0.3, 0.21751349394363917, 0.19829843800222963, 0.2841880680541311],
    },
  };

  for (const opName of ['exchBlockGibbs', 'freqBlockGibbs'] as const) {
    test(`${opName} reproduces the pre-refactor proposal exactly`, () => {
      const { params, seed, history } = fixture();
      const term = gtrBlockGibbsPrior(params, { init: seed, exchWeight: 1, blockSize: 3, freqBlockSize: 3 });
      const rng = mkRng(7);
      const extra = term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() });
      const op = term.operators!.find(o => o.name === opName)!;
      const { proposed, logHR } = op.propose({ history, extra }, rng);
      const g = GOLDEN[opName];
      expect(logHR).toBe(g.logHR);
      expect(proposed.extra.get('gtr.exchangeabilities')!.value).toEqual(g.exch);
      expect(proposed.extra.get('gtr.frequencies')!.value).toEqual(g.freq);
    });
  }
});

describe('block-gibbs engine: direct arithmetic', () => {
  test('subSimplexBlockAlpha renormalises the block restriction to sum S', () => {
    const a = subSimplexBlockAlpha([2, 4, 6, 8], [1, 3], 10);   // block {1,3}: 4,8 → /12 ×10
    expect(a).toEqual([10 * 4 / 12, 10 * 8 / 12]);
    expect(a.reduce((x, y) => x + y, 0)).toBeCloseTo(10, 12);
  });

  test('gammaBlockLogQ sums per-element log Gamma densities over the block', () => {
    const cond = (e: number): [number, number] => [2 + e, 1 + e];
    const vals = [0.5, 1.5, 2.5, 3.5];
    const blk = [0, 2];
    const expected = logGammaPdf(vals[0], 2, 1) + logGammaPdf(vals[2], 4, 3);
    expect(gammaBlockLogQ(blk, vals, cond)).toBeCloseTo(expected, 14);
  });

  test('uniformizationAlpha matches the closed-form α_x for a tiny 2-state case', () => {
    // A=2, ρ_ij = Q_ij/π_j.  α_x = a_π + rootOcc_x + N_·x + π_x(M − G_x).
    const A = 2, aPi = 1;
    const pi = [0.4, 0.6];
    const Q = [[-0.6, 0.6], [0.4, -0.4]];   // Q_01=0.6, Q_10=0.4 ⇒ reversible (π_0 Q_01 = π_1 Q_10 = 0.24)
    const st = { Nij: [[0, 3], [2, 0]], Ti: [1.0, 2.0], rootOcc: [0.7, 0.3] };
    const rho01 = 0.6 / pi[1], rho10 = 0.4 / pi[0];
    const G = [st.Ti[1] * rho10, st.Ti[0] * rho01];          // G_x = Σ_i T_i ρ_ix
    const M = st.Ti[0] * rho01 + st.Ti[1] * rho10;            // M = Σ_i T_i Σ_j ρ_ij
    const exp0 = aPi + st.rootOcc[0] + (st.Nij[0][0] + st.Nij[1][0]) + pi[0] * (M - G[0]);
    const exp1 = aPi + st.rootOcc[1] + (st.Nij[0][1] + st.Nij[1][1]) + pi[1] * (M - G[1]);
    const got = uniformizationAlpha(A, aPi, st, (i, j) => Q[i][j], pi);
    expect(got[0]).toBeCloseTo(exp0, 12);
    expect(got[1]).toBeCloseTo(exp1, 12);
  });
});
