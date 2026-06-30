/**
 * LF-2 — the GENERAL (n-ary) block cluster-id codec + the n-ary generalisation of
 * `clusterFactorDecomposition` (`ts/cluster/cluster-likelihood.ts`).
 *
 * Gates: (a) codec round-trip (singleton/pair/triple; pairClusterId == size-2
 * blockClusterId); (b) cap-2 bit-identicality — a 2-block scores the same
 * couplingExcess as the cap-2 pair path, and `crpLogDensity(blockSizesFromSlot)`
 * == `crpCap2LogDensity(partitionSummaryFromSlot)`; (c) the new n-ary capability —
 * a size-3 block routes through the decomposition to the latent-field model's
 * 3-column couplingExcess (LF-2 codec + LF-3 likelihood end-to-end).
 */
import {
  blockClusterId, blockMembersOf, pairClusterId, partnerOf, blockSizesFromSlot,
  partitionSummaryFromSlot, clusterFactorDecomposition, buildClusterContext,
} from '../cluster/cluster-likelihood';
import { crpLogDensity, crpCap2LogDensity } from '../cluster/cap2-crp';
import { makeLatentFieldModel, makePottsCap2Model } from '../cluster/covariation-model';
import { parseTreeAndMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';

describe('LF-2 block cluster-id codec', () => {
  test('round-trips singleton / pair / triple; pairClusterId == size-2 blockClusterId', () => {
    expect(blockMembersOf(blockClusterId(['h1']))).toEqual(['h1']);          // singleton: own key
    expect(blockClusterId(['hb', 'ha'])).toBe('ha:hb');                       // sorted
    expect(blockClusterId(['hb', 'ha'])).toBe(pairClusterId('ha', 'hb'));     // == cap-2 pair id
    expect(blockMembersOf(blockClusterId(['hc', 'ha', 'hb']))).toEqual(['ha', 'hb', 'hc']);
    // partnerOf still works for a pair (cap-2 convenience).
    expect(partnerOf(pairClusterId('ha', 'hb'), 'ha')).toBe('hb');
  });
});

// Small A=4 deterministic field fixture (mirrors the dynfield parity fixture shape).
const A4 = 4, KC = 2, L = 2;
const RHO = [0.55, 0.45], RHO_CHAIN = 0.7, ETA = 1.0, PI_CLASS = [0.6, 0.4];
function fieldFixture() {
  const piField: number[][][] = [];
  for (let c = 0; c < KC; c++) {
    piField.push([]);
    for (let th = 0; th < L; th++) {
      const raw = Array.from({ length: A4 }, (_, a) => 1 + ((c * 53 + th * 17 + a * 7) % 11));
      const s = raw.reduce((u, v) => u + v, 0);
      piField[c].push(raw.map((v) => v / s));
    }
  }
  const S: number[][] = Array.from({ length: A4 }, () => new Array<number>(A4).fill(0));
  for (let i = 0; i < A4; i++) for (let j = 0; j < A4; j++) if (i !== j) { const mn = Math.min(i, j), mx = Math.max(i, j); S[i][j] = 1 + ((mn * 31 + mx * 13) % 17) * 0.2; }
  return { piField, S };
}

const ALPH4 = '0123'.split('') as Alphabet;
const NEWICK = '((B:0.22,C:0.30)I:0.18,A:0.25)R;';
function build3ColHistory() {
  // 3 fully-present, homologised columns (internal '***' placeholders).
  const { history } = parseTreeAndMSA(NEWICK, new Map(Object.entries({ A: '013', B: '120', C: '231', I: '***', R: '***' })) as never, ALPH4);
  const ctx = buildClusterContext(history);
  return { history, ctx, cols: ctx.msa };
}
// A proper reversible 4-state generator: Q[i][j] = π_j (Jukes-Cantor-like), unit-ish rate.
// The latent-field model IGNORES it (reads its own field params); the cap-2 Potts model uses it.
const dummySub = (() => {
  const pi = new Array(A4).fill(1 / A4);
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH4), pi);
  for (let i = 0; i < A4; i++) for (let j = 0; j < A4; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return Q;
})();
const H0 = Array.from({ length: A4 }, () => new Array<number>(A4).fill(0));

describe('LF-2 clusterFactorDecomposition — cap-2 bit-identicality + n-ary', () => {
  const { piField, S } = fieldFixture();
  const lfModel = makeLatentFieldModel({ rho: RHO, piField, S, piClass: PI_CLASS, eta: ETA, rhoChain: RHO_CHAIN });

  test('blockSizesFromSlot + crpLogDensity == crpCap2LogDensity on a cap-2 partition', () => {
    const { ctx, cols } = build3ColHistory();
    const hashes = cols.map((c) => ctx.colHash.get(c)!);
    // pair {col0,col1} + singleton col2.
    const partition = new Map<string, string>();
    const cid = pairClusterId(hashes[0], hashes[1]);
    partition.set(hashes[0], cid); partition.set(hashes[1], cid);
    const sizes = blockSizesFromSlot(partition, ctx).sort((a, b) => a - b);
    expect(sizes).toEqual([1, 2]);
    for (const alphaZ of [0.7, 2.3]) {
      expect(crpLogDensity(blockSizesFromSlot(partition, ctx), alphaZ))
        .toBeCloseTo(crpCap2LogDensity(partitionSummaryFromSlot(partition, ctx), alphaZ), 12);
    }
  });

  test('a 2-block fCoupExcess == the model couplingExcess over the pair (cap-2 path unchanged)', () => {
    const { history, ctx, cols } = build3ColHistory();
    const potts = makePottsCap2Model({ sub: dummySub });
    const hashes = cols.map((c) => ctx.colHash.get(c)!);
    const partition = new Map<string, string>();
    const cid = pairClusterId(hashes[0], hashes[1]);
    partition.set(hashes[0], cid); partition.set(hashes[1], cid);
    const { fCoupExcess } = clusterFactorDecomposition(history, partition, potts, dummySub, H0, ctx);
    const scorer = potts.prepare(history, ctx, { sub: dummySub, H: H0 });
    expect(fCoupExcess).toBeCloseTo(scorer.couplingExcess([cols[0], cols[1]]), 12);
  });

  test('a SIZE-3 block routes through the decomposition to the latent-field 3-column couplingExcess', () => {
    const { history, ctx, cols } = build3ColHistory();
    const hashes = cols.map((c) => ctx.colHash.get(c)!);
    // one block of all three columns.
    const cid = blockClusterId(hashes);
    const partition = new Map<string, string>(hashes.map((h) => [h, cid] as const));
    expect(blockSizesFromSlot(partition, ctx)).toEqual([3]);

    const { fSub, fCoupExcess } = clusterFactorDecomposition(history, partition, lfModel, dummySub, H0, ctx);
    const scorer = lfModel.prepare(history, ctx, { sub: dummySub, H: H0 });
    // fCoupExcess == couplingExcess over the 3 columns (order-invariant block).
    expect(fCoupExcess).toBeCloseTo(scorer.couplingExcess(cols), 10);
    // fSub == Σ singletonLogLik over every column (partition-independent).
    let expSub = 0; for (const c of cols) expSub += scorer.singletonLogLik(c);
    expect(fSub).toBeCloseTo(expSub, 12);
    // The size-3 block genuinely couples (non-trivial excess) under this field fixture.
    expect(Math.abs(fCoupExcess)).toBeGreaterThan(1e-6);
  });

  test('partitionSummaryFromSlot throws loud on an n-ary block (cap-2 footgun guard)', () => {
    const { ctx, cols } = build3ColHistory();
    const hashes = cols.map((c) => ctx.colHash.get(c)!);
    const cid = blockClusterId(hashes);
    const partition = new Map<string, string>(hashes.map((h) => [h, cid] as const));
    expect(() => partitionSummaryFromSlot(partition, ctx)).toThrow(/size > 2/);
  });
});
