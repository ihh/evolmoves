/**
 * DP-6b annealed column-changing repair (`ts/cluster/reassign.ts:annealedRepairBookkeeping`,
 * `\secref{tkfdp-column-changing}` "Annealed repair").  Fast structural gates:
 *
 *  - **n=0 equivalence** (the key correctness gate): with zero annealing rungs the construction
 *    is the DP-6a prior-draw repair — `annealedRepairBookkeeping(…, nRungs:0)` must return a
 *    BIT-IDENTICAL `logHR` + partition slot to `repairBookkeeping(…)` (same single apex rng draw),
 *    at both T_coup=1 (cold) and T_coup=5 (hot).
 *  - **β ladder**: `couplingBetaLadder` runs `1/T_coup → 0`, strictly decreasing.
 *  - **n>0 runs**: the annealed trajectory produces a valid cap-2 partition + finite (or −∞ on
 *    apex decline) logHR.  The end-to-end DB validation (n>0 still samples the exact π̂) is the
 *    across-chain exact oracle (`stat-tkfdp-column-changing-exact.ts`, STAT_ANNEAL_RUNGS).
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';
import { ChainState, StateSlot } from '../priors';
import { buildClusterContext, pairClusterId, pottsToSlot } from '../cluster/cluster-likelihood';
import { makePottsCap2Model } from '../cluster/covariation-model';
import { repairBookkeeping, annealedRepairBookkeeping, couplingBetaLadder } from '../cluster/reassign';

const bin: Alphabet = ['0', '1'];
function rev2(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal();
  return Q;
}
const Q0 = rev2([0.7, 0.3], 1.2);
const Q1 = rev2([0.3, 0.7], 2.5);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.5, 0.5]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.1, mu: 0.13, r: 0.4 } };
const k = 2;
const H = [[0.9, -0.6], [-0.6, 0.9]];
const alphaZ = 0.6;

// A=0101 vs B=01--,C=01-- → cols 0,1 present at B; cols 2,3 are A-only (NOT at B).
const history = parseTreeAndMSA('((A:0.30,B:0.30)P:0.20,C:0.30)R;',
  new Map([['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****']]) as never, bin).history;
const nodeB = history.nodeName.nameToNode.get('B')!;
const ctx = buildClusterContext(history);
const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);   // content hashes in MSA order

/** Build a `column.partition` slot pairing the two given column indices (cluster-id keyed). */
function partitionPairing(i: number, j: number): Map<string, string> {
  const m = new Map<string, string>();
  const cid = pairClusterId(hashes[i], hashes[j]);
  m.set(hashes[i], cid); m.set(hashes[j], cid);
  return m;
}
function makeExtra(partition: Map<string, string>): Map<string, StateSlot> {
  const extra = new Map<string, StateSlot>();
  extra.set('column.partition', { kind: 'StringMap', value: partition });
  extra.set('cluster.pottsMatrix', { kind: 'RealArray', value: pottsToSlot(H) });
  extra.set('cluster.alphaZ', { kind: 'RealArray', value: [alphaZ] });
  return extra;
}

describe('DP-6b annealedRepairBookkeeping', () => {
  // cols 2,3 are A-only (outside W when region={B}); pair them ⇒ a surviving C_red pair.
  // cols 0,1 are present at B (in W) ⇒ re-drawn by the apex.
  const oldState: ChainState = { history, extra: makeExtra(partitionPairing(2, 3)) };
  const region = new Set([nodeB]);
  const optsBase = { base: base.sub, model: makePottsCap2Model({ sub: blocky }), pairCache: undefined, k, alphaZ };

  for (const tCoup of [1, 5]) {
    test(`n=0 is bit-identical to repairBookkeeping (T_coup=${tCoup})`, () => {
      const r1 = repairBookkeeping(oldState, history, seededRNG(2026), { ...optsBase, tCoup }, region);
      const r2 = annealedRepairBookkeeping(oldState, history, seededRNG(2026), { ...optsBase, tCoup, nRungs: 0 }, region);
      expect(r2.logHR).toBe(r1.logHR);
      const p1 = r1.extraPatch.get('column.partition')!.value as Map<string, string>;
      const p2 = r2.extraPatch.get('column.partition')!.value as Map<string, string>;
      expect([...p2.entries()].sort()).toEqual([...p1.entries()].sort());
    });
  }

  test('couplingBetaLadder runs 1/T_coup → 0, strictly decreasing', () => {
    expect(couplingBetaLadder(1, 0)).toEqual([1]);
    const l = couplingBetaLadder(2, 4);
    expect(l[0]).toBeCloseTo(0.5, 12);
    expect(l[l.length - 1]).toBe(0);
    expect(l.length).toBe(5);
    for (let i = 1; i < l.length; i++) expect(l[i]).toBeLessThan(l[i - 1]);
  });

  test('n>0 produces a valid cap-2 partition + finite-or-(−∞) logHR', () => {
    for (const nRungs of [1, 3]) {
      const res = annealedRepairBookkeeping(oldState, history, seededRNG(7 + nRungs), { ...optsBase, tCoup: 1, nRungs }, region);
      expect(Number.isFinite(res.logHR) || res.logHR === -Infinity).toBe(true);
      const part = res.extraPatch.get('column.partition')!.value as Map<string, string>;
      // cap-2 validity: every non-singleton key has a reciprocal partner under the same cid.
      const cidCount = new Map<string, number>();
      for (const [h, cid] of part) if (cid !== h) cidCount.set(cid, (cidCount.get(cid) ?? 0) + 1);
      for (const [, c] of cidCount) expect(c).toBe(2);
    }
  });
});
