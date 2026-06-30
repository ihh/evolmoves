/**
 * Dynfield site-class Gibbs sweep + field-selector (ts/cluster/dynfield-moves.ts).
 *
 * The site-class sweep is a single-coordinate Gibbs update from the exact full
 * conditional P(c_i | C^{-i}, partition, field, data) ∝ π_class(c_i)·exp(blockLogLik).
 * Gate: its per-column conditional matches the conditional derived from an INDEPENDENT
 * full-joint enumeration over all columns' classes (so the per-column Gibbs weights and
 * the joint posterior agree) ⇒ the sweep is π-invariant / DB-correct.
 */
import { stickBreakingToRho, siteClassLogWeights, DynfieldParams } from '../cluster/dynfield-moves';
import { buildClusterContext, blockClusterId, blockMembersOf } from '../cluster/cluster-likelihood';
import { dynfieldHistoryBlockLogLikMM } from '../cluster/dynfield-emission';
import { parseTreeAndMSA } from '../history';
import { Alphabet } from '../sequence';
import { logSumExp } from '../mathutil';

describe('stickBreakingToRho', () => {
  test('produces a valid distribution summing to 1; matches the stick-breaking recursion', () => {
    const rho = stickBreakingToRho([0.5, 0.5]);   // L = 3
    expect(rho.length).toBe(3);
    expect(rho[0]).toBeCloseTo(0.5, 12);          // β0·1
    expect(rho[1]).toBeCloseTo(0.25, 12);         // β1·(1−β0)
    expect(rho[2]).toBeCloseTo(0.25, 12);         // remaining
    expect(rho.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    const r2 = stickBreakingToRho([0.3, 0.7, 0.2]);
    expect(r2.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
});

const A4 = 4, KC = 2, L = 2;
function fieldFixture(): DynfieldParams {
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
  return { rho: [0.55, 0.45], piField, S, piClass: [0.6, 0.4], eta: 1, rhoChain: 0.7 };
}

describe('site-class Gibbs full conditional == the joint-enumeration conditional', () => {
  const params = fieldFixture();
  const ALPH4 = '0123'.split('') as Alphabet;
  const { history } = parseTreeAndMSA('((B:0.22,C:0.30)I:0.18,A:0.25)R;', new Map(Object.entries({ A: '013', B: '120', C: '231', I: '***', R: '***' })) as never, ALPH4);
  const ctx = buildClusterContext(history);
  const cols = ctx.msa, hashes = cols.map((c) => ctx.colHash.get(c)!);

  /** Exact log p(all column classes | partition) up to const = Σ_class-priors + Σ_blocks blockLogLik. */
  function jointLogProb(partition: Map<string, string>, classAssign: number[]): number {
    const siteClass = new Map<string, number>(hashes.map((h, k) => [h, classAssign[k]]));
    let lp = 0; for (const c of classAssign) lp += Math.log(params.piClass[c]);
    const done = new Set<string>();
    for (let k = 0; k < cols.length; k++) {
      const h = hashes[k]; if (done.has(h)) continue;
      const members = blockMembersOf(partition.get(h) ?? h);
      const blockCols = members.map((mh) => ctx.hashToCol.get(mh)!);
      const classes = members.map((mh) => siteClass.get(mh)!);
      lp += dynfieldHistoryBlockLogLikMM(history, ctx.root, blockCols, classes, params.rho, params.piField, params.S, params.eta, params.rhoChain);
      for (const mh of members) done.add(mh);
    }
    return lp;
  }

  // Configs: a pair block {0,1} + singleton 2; and a triple {0,1,2}.
  const pair01 = blockClusterId([hashes[0], hashes[1]]);
  const triple = blockClusterId(hashes);
  const partitions: { name: string; partition: Map<string, string> }[] = [
    { name: 'pair {0,1} + singleton 2', partition: new Map([[hashes[0], pair01], [hashes[1], pair01]]) },
    { name: 'triple {0,1,2}', partition: new Map(hashes.map((h) => [h, triple] as const)) },
  ];

  for (const { name, partition } of partitions) {
    test(`${name}: each column's Gibbs conditional == the joint-marginal conditional`, () => {
      // Fix a base class assignment for the "others".
      const base = [1, 0, 1];
      for (let i = 0; i < cols.length; i++) {
        const siteClass = new Map<string, number>(hashes.map((h, k) => [h, base[k]]));
        const members = blockMembersOf(partition.get(hashes[i]) ?? hashes[i]);
        const logW = siteClassLogWeights(siteClass, cols[i], members, history, ctx.root, ctx.hashToCol, ctx.colHash, params);
        // Independent: enumerate the joint over c_i ∈ {0,1} with others = base, take the conditional.
        const jointLW = [0, 1].map((c) => { const asg = base.slice(); asg[i] = c; return jointLogProb(partition, asg); });
        const Zg = logSumExp(logW), Zj = logSumExp(jointLW);
        for (let c = 0; c < KC; c++) expect(logW[c] - Zg).toBeCloseTo(jointLW[c] - Zj, 9);
      }
    });
  }
});
