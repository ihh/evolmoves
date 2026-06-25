/**
 * DP-4 (fast) — mechanism of the Potts entry slide + CRP-concentration slice
 * (`ts/cluster/cluster-moves.ts`, LaTeX `\secref{tkfdp-other-moves}`).  The
 * rigorous chain-vs-exact DB gates (α_z 1-D + Potts k=2 marginals) are the
 * statistical `_stat_cluster_moves.test.ts`; here we keep the fast deterministic
 * mechanics in the per-commit suite.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';
import { ChainState, Operator } from '../priors';
import { columnCRPCap2Prior } from '../cluster/column-crp';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}

describe('Potts slide + α_z slice — mechanism (DP-4, fast)', () => {
  const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
  const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
  const blocky = new BlockyRateMatrix([Q0, Q1], [0.4, 0.6]);
  const base: TKF92Params = { sub: blocky, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
  const seqs = new Map<string, string>([
    ['A', 'ACGTA'], ['B', 'ACGAA'], ['C', 'ACGTT'], ['D', 'AGGTA'],
    ['X', '*****'], ['Y', '*****'], ['Z', '*****'],
  ]);
  const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;
  const opByName = (term: { operators: Operator[] }, name: string) => term.operators.find((o) => o.name === name)!;

  test('cluster.pottsSlide: changes exactly one slot entry, symmetric (logHR 0), finite logProb after, adapt runs', () => {
    const initH = [[0.0, -1.5, 0.4, 0.0], [-1.5, 0.0, 0.0, 0.9], [0.4, 0.0, 0.0, -0.7], [0.0, 0.9, -0.7, 0.0]];
    const term = columnCRPCap2Prior(base, { initH, alphaZ: 1.4 });
    const potts = opByName(term, 'cluster.pottsSlide');
    expect(potts.kind).toBeUndefined();   // MH (not gibbs)
    const rng = seededRNG(11);
    const st0: ChainState = { history, extra: term.sampleInitial(rng, { history, extra: new Map() }) };
    const before = (st0.extra.get('cluster.pottsMatrix')!.value as number[]).slice();
    let sawDistinctIndices = new Set<number>();
    for (let t = 0; t < 30; t++) {
      const { proposed, logHR } = potts.propose(st0, rng);
      expect(logHR).toBe(0);
      const after = proposed.extra.get('cluster.pottsMatrix')!.value as number[];
      const changed = after.map((v, i) => (v !== before[i] ? i : -1)).filter((i) => i >= 0);
      expect(changed.length).toBe(1);                              // exactly one entry moved
      sawDistinctIndices.add(changed[0]);
      expect(Number.isFinite(term.logProb(proposed))).toBe(true);  // prior finite under new H
    }
    expect(sawDistinctIndices.size).toBeGreaterThan(1);            // hits different entries
    expect(typeof potts.adapt).toBe('function');
    potts.adapt!({ acceptanceRate: 0.9, iter: 100, isBurnIn: true });   // does not throw
  });

  test('cluster.alphaZSlice: Gibbs op keeps α_z positive and finite, and moves it', () => {
    const term = columnCRPCap2Prior(base, { alphaZ: 1.4, alphaZWeight: 1 });
    const az = opByName(term, 'cluster.alphaZSlice');
    expect(az.kind).toBe('gibbs');
    const rng = seededRNG(22);
    let state: ChainState = { history, extra: term.sampleInitial(rng, { history, extra: new Map() }) };
    const seen = new Set<number>();
    for (let t = 0; t < 50; t++) {
      const { proposed, logHR } = az.propose(state, rng);
      expect(logHR).toBe(0);
      const a = (proposed.extra.get('cluster.alphaZ')!.value as number[])[0];
      expect(a).toBeGreaterThan(0);
      expect(Number.isFinite(a)).toBe(true);
      seen.add(a);
      state = proposed;
    }
    expect(seen.size).toBeGreaterThan(10);   // it actually explores
  });

  test('α_z is held fixed by default (alphaZWeight 0 ⇒ slice operator weight 0)', () => {
    const term = columnCRPCap2Prior(base);   // default
    expect(opByName(term, 'cluster.alphaZSlice').weight).toBe(0);
    expect(opByName(term, 'cluster.pottsSlide').weight).toBe(1);
  });
});
