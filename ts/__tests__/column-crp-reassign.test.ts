/**
 * DP-3 (fast) — mechanism + bookkeeping for the `cluster.reassignColumns` Gibbs
 * sweep (`ts/cluster/reassign.ts`).  The GOLD empirical-vs-exact DB gate is the
 * statistical `_stat_column_crp_gibbs_invariance.test.ts` (140k-sweep MC, shelled
 * out); here we keep the fast, deterministic checks in the per-commit suite:
 *   - the sweep always produces VALID cap-2 partitions and actually explores;
 *   - the H≡0 coupling-off likelihood is exactly partition-invariant;
 *   - the post-move bookkeeping (drop dead / re-singleton orphan / add new / flag).
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';
import { ChainState, StateSlot } from '../priors';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { reassignBookkeeping, REASSIGN_SLOT } from '../cluster/reassign';
import {
  buildClusterContext, clusterAwareSubstitutionLogL, pairClusterId, partnerOf,
} from '../cluster/cluster-likelihood';
import { makePottsCap2Model } from '../cluster/covariation-model';
import { enumerateCap2Partitions, cap2Key } from '../cluster/cap2-crp';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const readPartition = (extra: Map<string, StateSlot>) => extra.get('column.partition')!.value as Map<string, string>;

const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.4, 0.6]);
const model = makePottsCap2Model({ sub: blocky });
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
const seqs = new Map<string, string>([
  ['A', 'ACGTA'], ['B', 'ACGAA'], ['C', 'ACGTT'], ['D', 'AGGTA'],
  ['X', '*****'], ['Y', '*****'], ['Z', '*****'],
]);
const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;
const ctx = buildClusterContext(history);
const hashes = ctx.msa.map((col) => ctx.colHash.get(col)!);
const M = hashes.length;
const idxOf = new Map(hashes.map((h, i) => [h, i] as const));
function partnerToMap(partner: number[]): Map<string, string> {
  const m = new Map<string, string>();
  for (let i = 0; i < M; i++) { const j = partner[i]; if (j > i) { const cid = pairClusterId(hashes[i], hashes[j]); m.set(hashes[i], cid); m.set(hashes[j], cid); } }
  return m;
}
function mapToKey(pm: Map<string, string>): string {
  const partner = hashes.map((_h, i) => i);
  for (let i = 0; i < M; i++) { const cid = pm.get(hashes[i]) ?? hashes[i]; if (cid !== hashes[i]) partner[i] = idxOf.get(partnerOf(cid, hashes[i]))!; }
  return cap2Key(partner);
}

describe('reassignColumns Gibbs sweep — mechanism (DP-3, fast)', () => {
  test('300 sweeps stay within the cap-2 partition set and explore it', () => {
    const H = [[0.0, -1.5, 0.4, 0.0], [-1.5, 0.0, 0.0, 0.9], [0.4, 0.0, 0.0, -0.7], [0.0, 0.9, -0.7, 0.0]];
    const valid = new Set(enumerateCap2Partitions(M).map(cap2Key));
    const term = columnCRPCap2Prior(base, { initH: H, alphaZ: 1.4, reassignSubsample: 1.0 });
    const op = term.operators[0];
    const rng = seededRNG(99);
    let state: ChainState = { history, extra: term.sampleInitial(rng, { history, extra: new Map() }) };
    const seen = new Set<string>();
    for (let s = 0; s < 300; s++) {
      state = op.propose(state, rng).proposed;
      const pm = readPartition(state.extra);
      // every entry maps to itself or to a reciprocal partner that is present:
      for (const [h, cid] of pm) {
        if (cid === h) continue;
        const ph = partnerOf(cid, h);
        expect(pm.get(ph)).toBe(cid);                 // reciprocal partner
        expect(ctx.hashToCol.has(ph)).toBe(true);     // partner is a present column
      }
      const key = mapToKey(pm);
      expect(valid.has(key)).toBe(true);              // a real cap-2 partition
      seen.add(key);
    }
    expect(seen.size).toBeGreaterThan(1);             // it actually moves
  });

  test('coupling-off: at H≡0 the cluster likelihood is exactly partition-invariant', () => {
    const zeros = Array.from({ length: 4 }, () => new Array(4).fill(0));
    const allS = clusterAwareSubstitutionLogL(history, new Map(), model, blocky, zeros);
    for (const partner of [[1, 0, 2, 3, 4], [1, 0, 3, 2, 4], [0, 1, 2, 4, 3]]) {
      expect(clusterAwareSubstitutionLogL(history, partnerToMap(partner), model, blocky, zeros)).toBeCloseTo(allS, 9);
    }
  });

  // DP-6c: the pPmarg memo is now MEMORY-BOUNDED (BoundedPairLikelihoodCache).  Eviction must be
  // correctness-neutral — the value is a deterministic function of the key, so a re-miss recomputes
  // the identical f64.  Decisive proof: the SAME seeded reassign chain under an UNBOUNDED cache and
  // under a deliberately tiny cap (maxEntries 2, forcing a rotation/eviction on almost every insert)
  // must visit a BIT-IDENTICAL partition trajectory.  If any evicted-then-recomputed pPmarg differed,
  // the drawCategoricalLog weights would diverge and the trajectories would split.
  test('memory-bounded pPmarg cache: tiny cap ⇒ bit-identical reassign trajectory (eviction is correctness-neutral)', () => {
    const H = [[0.0, -1.5, 0.4, 0.0], [-1.5, 0.0, 0.0, 0.9], [0.4, 0.0, 0.0, -0.7], [0.0, 0.9, -0.7, 0.0]];
    const runTrajectory = (pairCacheMaxEntries: number): string[] => {
      const term = columnCRPCap2Prior(base, { initH: H, alphaZ: 1.4, reassignSubsample: 1.0, pairCacheMaxEntries });
      const op = term.operators[0];
      const rng = seededRNG(99);
      let state: ChainState = { history, extra: term.sampleInitial(rng, { history, extra: new Map() }) };
      const traj: string[] = [];
      for (let s = 0; s < 120; s++) { state = op.propose(state, rng).proposed; traj.push(mapToKey(readPartition(state.extra))); }
      return traj;
    };
    const unbounded = runTrajectory(Infinity);    // ≡ the old `new Map`
    const tinyCap = runTrajectory(2);              // forces eviction on nearly every insert
    const disabled = runTrajectory(0);             // recompute-always (no cache at all)
    expect(tinyCap).toEqual(unbounded);
    expect(disabled).toEqual(unbounded);
  });
});

describe('reassignBookkeeping (DP-3 §4.1)', () => {
  test('drops dead columns, re-singletons orphans, adds new singletons, flags new+orphaned', () => {
    const real = hashes;
    const cidStale = pairClusterId(real[0], 'cafef00d');   // real[0] paired with a now-dead column
    const cidReal = pairClusterId(real[1], real[2]);        // a surviving real pair
    const oldPartition = new Map<string, string>([
      ['deadbeef', 'deadbeef'],
      [real[0], cidStale], ['cafef00d', cidStale],
      [real[1], cidReal], [real[2], cidReal],
      // real[3], real[4] absent → new singletons
    ]);
    const oldState: ChainState = { history, extra: new Map([['column.partition', { kind: 'StringMap', value: oldPartition }]]) };

    const { extraPatch, logHR } = reassignBookkeeping(oldState, history);
    expect(logHR).toBe(0);
    const pm = extraPatch.get('column.partition')!.value as Map<string, string>;
    const flagged = new Set((extraPatch.get(REASSIGN_SLOT)!.value as Map<string, string>).keys());

    expect(pm.has('deadbeef')).toBe(false);
    expect(pm.has('cafef00d')).toBe(false);
    expect(pm.get(real[0])).toBe(real[0]);                  // orphan re-singletoned
    expect(pm.get(real[1])).toBe(cidReal);                  // surviving pair preserved
    expect(pm.get(real[2])).toBe(cidReal);
    expect(pm.get(real[3])).toBe(real[3]);                  // new singleton
    expect(pm.get(real[4])).toBe(real[4]);
    expect(flagged).toEqual(new Set([real[0], real[3], real[4]]));
  });
});
