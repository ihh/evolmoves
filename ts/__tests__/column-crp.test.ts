/**
 * DP-2b — the cap-2 TKF-DP column-clustering term (`ts/cluster/column-crp.ts`,
 * LaTeX `\secref{tkfdp}`).
 *
 * The GATE: at the term's initial all-singleton partition, its
 * `'substitution-felsenstein'` override reduces EXACTLY to the production
 * substitution factor `makeTargetLogLikelihoodComponents(base)(history).logSub`
 * (same root, same per-column Felsenstein on the blocky) — so installing the
 * term is a no-op on the likelihood.  Plus: a coevolving pair under a non-zero
 * Potts H moves the override (coupling is real), and the CRP partition prior
 * has the right α_z dependence.
 */
import { parseTreeAndMSA, BuildMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { makeTargetLogLikelihoodComponents } from '../mcmc';
import { ChainState, emptyExtraState } from '../priors';
import { seededRNG } from '../rng';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { buildClusterContext, pairClusterId } from '../cluster/cluster-likelihood';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}

describe('columnCRPCap2Prior (DP-2b)', () => {
  const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
  const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
  const blocky = new BlockyRateMatrix([Q0, Q1], [0.4, 0.6]);   // K_c = 2
  const base: TKF92Params = { sub: blocky, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };

  const L = 24;
  const seqs = new Map<string, string>([
    ['A', 'ACGTACGTACGTACGTACGTACGT'], ['B', 'ACGTACGTACGTACGAACGTACGT'],
    ['C', 'ACGTTCGTACGTACGTACCTACGT'], ['D', 'ACGTACGAACGTACGTACGTAGGT'],
    ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
  ]);
  const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;

  test('GATE: all-singletons override ≡ production logSub', async () => {
    const term = columnCRPCap2Prior(base);
    const extra = term.sampleInitial(seededRNG(1), { history, extra: emptyExtraState() });
    const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const got = await override(history, base, extra);
    const { logSub } = await makeTargetLogLikelihoodComponents(base)(history);
    expect(got).toBeCloseTo(logSub, 9);
    expect(Number.isFinite(got)).toBe(true);
  });

  test('a coevolving pair under non-zero H moves the override (coupling is real)', async () => {
    const initH = [
      [0, -1.5, 0, 0], [-1.5, 0, 0, 0], [0, 0, 0, 0.8], [0, 0, 0.8, 0],
    ];
    const term = columnCRPCap2Prior(base, { initH });
    const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const singletons = term.sampleInitial(seededRNG(2), { history, extra: emptyExtraState() });
    const single = await override(history, base, singletons);

    // Pair MSA columns 0 and 5 (full-presence in this gap-free fixture).
    const ctx = buildClusterContext(history);
    const h0 = ctx.colHash.get(ctx.msa[0])!;
    const h5 = ctx.colHash.get(ctx.msa[5])!;
    const cid = pairClusterId(h0, h5);
    const partition = new Map<string, string>([[h0, cid], [h5, cid]]);
    const paired = new Map(singletons);
    paired.set('column.partition', { kind: 'StringMap', value: partition });
    const pair = await override(history, base, paired);

    expect(Number.isFinite(pair)).toBe(true);
    expect(Math.abs(pair - single)).toBeGreaterThan(1e-6);
  });

  test('logProb is finite at all-singletons and has the right α_z dependence', () => {
    const alphaZ = 3;
    const term = columnCRPCap2Prior(base, { alphaZ });
    const singletons = term.sampleInitial(seededRNG(3), { history, extra: emptyExtraState() });
    const stSingle: ChainState = { history, extra: singletons };
    const lpSingle = term.logProb(stSingle);
    expect(Number.isFinite(lpSingle)).toBe(true);

    // One pair drops K by 1 ⇒ the CRP density changes by exactly −log α_z (the
    // Potts prior is identical across the two partitions, so it cancels).
    const ctx = buildClusterContext(history);
    const h0 = ctx.colHash.get(ctx.msa[0])!;
    const h5 = ctx.colHash.get(ctx.msa[5])!;
    const cid = pairClusterId(h0, h5);
    const paired = new Map(singletons);
    paired.set('column.partition', { kind: 'StringMap', value: new Map([[h0, cid], [h5, cid]]) });
    const lpPair = term.logProb({ history, extra: paired });
    expect(lpPair - lpSingle).toBeCloseTo(-Math.log(alphaZ), 9);
  });

  test('accepts a plain (non-blocky) dense substitution base as the C=1 case', () => {
    // The cap-2 coupling is the alphabet-dimensional Potts H, NOT a site-class mixture, so a
    // single-class dense generator is a valid base (the C=1 degenerate mixture).  This used to
    // throw 'requires a BlockyRateMatrix'; the RateMatrix class-accessor contract removed that wart.
    const dense = reversibleDNA([0.25, 0.25, 0.25, 0.25], [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]);
    expect(dense.getNumClasses()).toBe(1);
    expect(() => columnCRPCap2Prior({ sub: dense, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } }))
      .not.toThrow();
  });
});
