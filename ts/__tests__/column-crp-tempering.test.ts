/**
 * F2.5b DP-7 (fast) — the THIRD (coupling) replica-tempering axis T_coup for the
 * cap-2 TKF-DP coevolution model (LaTeX `\secref{tkfdp-tempering}`).
 *
 * The validations the spec/plan demand, all deterministic and per-commit-cheap:
 *   1. `getTempCoup` resolves the `'coup'` axis (temperatureCoup / temperatures map;
 *      default 1; NO model-wide `temperature` fallback).
 *   2. The separable decomposition: `fSub + fCoupExcess === clusterAwareSubstitutionLogL`
 *      (exactly), with `fCoupExcess = Σ_pairs Δ_coup` and `Δ_coup ≡ 0` at H ≡ 0.
 *   3. The components seam: with the cluster term active,
 *      `makeTargetLogLikelihoodComponents` reports `logSub = fSub` and
 *      `logCoup = fCoupExcess` (= f_coup = Σ Δ_coup; Amendment 3: the CRP prior is
 *      untempered, NOT part of f_coup).
 *   4. The coupling tempering in `makeTargetLogLikelihood`: changing only T_coup
 *      shifts the target by exactly `fCoupExcess·(1/T_coup − 1/T_sub)`, independent
 *      of T_sub.  At T_coup = 1 the change is 0 ⇒ the cold-chain target is IDENTICAL.
 *   5. The reassignment weights: at T_sub = T_coup = 1 the operator's draw trajectory
 *      is BIT-IDENTICAL to the no-params (pre-DP-7) form; as T_coup → ∞ the coupling
 *      pressure vanishes (pair-vs-singleton weighting collapses to the singleton-
 *      Felsenstein-only ratio α_z : 1 for an H ≡ 0-equivalent flattening).
 *   6. The three-axis swap criterion reduces to the two-axis form when the coupling
 *      ladder is all-1 (sCoup = 0): `logHR_coup = 0`.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params, getTempCoup, getTempSub, getTempIndel } from '../tkf';
import { seededRNG } from '../rng';
import { emptyExtraState, ChainState, StateSlot } from '../priors';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import {
  buildClusterContext, clusterFactorDecomposition, clusterAwareSubstitutionLogL, pairClusterId,
} from '../cluster/cluster-likelihood';
import { makePottsCap2Model } from '../cluster/covariation-model';
import { makeTargetLogLikelihood, makeTargetLogLikelihoodComponents } from '../mcmc';
import { buildTargetConfig } from '../mcmc-runner';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.4, 0.6]);
const model = makePottsCap2Model({ sub: blocky });
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
const seqs = new Map<string, string>([
  ['A', 'ACGTACGTACGTACGTACGTACGT'], ['B', 'ACGTACGTACGTACGAACGTACGT'],
  ['C', 'ACGTTCGTACGTACGTACCTACGT'], ['D', 'ACGTACGAACGTACGTACGTAGGT'],
  ['X', '*'.repeat(24)], ['Y', '*'.repeat(24)], ['Z', '*'.repeat(24)],
]);
const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;
const initH = [[0, -1.5, 0, 0], [-1.5, 0, 0, 0], [0, 0, 0, 0.8], [0, 0, 0.8, 0]];
const readPartition = (extra: Map<string, StateSlot>) => extra.get('column.partition')!.value as Map<string, string>;

describe('DP-7 coupling tempering axis (`\\secref{tkfdp-tempering}`)', () => {
  test('1. getTempCoup resolves the coup axis (default 1, no model-wide temperature fallback)', () => {
    expect(getTempCoup({})).toBe(1);
    expect(getTempCoup({ temperatureCoup: 5 })).toBe(5);
    expect(getTempCoup({ temperatures: new Map([['coup', 3]]) })).toBe(3);
    // `temperatures` map wins over the legacy field.
    expect(getTempCoup({ temperatureCoup: 5, temperatures: new Map([['coup', 3]]) })).toBe(3);
    // The model-wide `temperature` does NOT bleed into the coup axis (opt-in axis).
    expect(getTempCoup({ temperature: 7 } as TKF92Params)).toBe(1);
    // sub/indel still see the model-wide fallback (unchanged).
    expect(getTempSub({ temperature: 7 })).toBe(7);
    expect(getTempIndel({ temperature: 7 })).toBe(7);
  });

  test('2. fSub + fCoupExcess === clusterAwareSubstitutionLogL; Δ_coup ≡ 0 at H ≡ 0', () => {
    const ctx = buildClusterContext(history);
    const h0 = ctx.colHash.get(ctx.msa[0])!, h5 = ctx.colHash.get(ctx.msa[5])!;
    const partition = new Map([[h0, pairClusterId(h0, h5)], [h5, pairClusterId(h0, h5)]]);
    // H ≠ 0: a real coupling excess, and the sum reconstructs the full factor exactly.
    const d = clusterFactorDecomposition(history, partition, model, blocky, initH);
    expect(d.fSub + d.fCoupExcess).toBe(clusterAwareSubstitutionLogL(history, partition, model, blocky, initH));
    expect(Math.abs(d.fCoupExcess)).toBeGreaterThan(1e-6);   // coupling is real under H ≠ 0
    // H ≡ 0: the pair marginal factorises ⇒ Δ_coup ≡ 0 (to numerical precision).
    const zeros = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
    const d0 = clusterFactorDecomposition(history, partition, model, blocky, zeros);
    expect(d0.fCoupExcess).toBeCloseTo(0, 9);
  });

  test('3. components: with the cluster term, logSub === fSub and logCoup === fCoupExcess', async () => {
    const term = columnCRPCap2Prior(base, { initH, alphaZ: 1.4 });
    const ctx = buildClusterContext(history);
    const h0 = ctx.colHash.get(ctx.msa[0])!, h5 = ctx.colHash.get(ctx.msa[5])!;
    const extra = term.sampleInitial(seededRNG(1), { history, extra: emptyExtraState() });
    extra.set('column.partition', { kind: 'StringMap', value: new Map([[h0, pairClusterId(h0, h5)], [h5, pairClusterId(h0, h5)]]) });
    const { targetConfig } = buildTargetConfig([term], undefined);
    const comp = await makeTargetLogLikelihoodComponents(base, { ...targetConfig!, boundExtra: extra })(history);
    const d = clusterFactorDecomposition(history, readPartition(extra), model, blocky, initH);
    expect(comp.logSub).toBe(d.fSub);
    expect(comp.logCoup).toBe(d.fCoupExcess);
    // Without a cluster term (base TKF92) logCoup is identically 0 (additive, back-compat).
    const compBase = await makeTargetLogLikelihoodComponents(base)(history);
    expect(compBase.logCoup).toBe(0);
  });

  test('4. makeTargetLogLikelihood: changing only T_coup shifts the target by fCoupExcess·(1/T_coup − 1/T_sub)', async () => {
    const term = columnCRPCap2Prior(base, { initH, alphaZ: 1.4 });
    const ctx = buildClusterContext(history);
    const h0 = ctx.colHash.get(ctx.msa[0])!, h5 = ctx.colHash.get(ctx.msa[5])!;
    const extra = term.sampleInitial(seededRNG(1), { history, extra: emptyExtraState() });
    extra.set('column.partition', { kind: 'StringMap', value: new Map([[h0, pairClusterId(h0, h5)], [h5, pairClusterId(h0, h5)]]) });
    const { targetConfig } = buildTargetConfig([term], undefined);
    const cfg = { ...targetConfig!, boundExtra: extra };
    const fCoupExcess = clusterFactorDecomposition(history, readPartition(extra), model, blocky, initH).fCoupExcess;

    const llCold = await makeTargetLogLikelihood(base, cfg)(history);
    // T_coup = 1 ⇒ no change (the critical cold-chain invariant).
    const llCoup1 = await makeTargetLogLikelihood({ ...base, temperatureCoup: 1 }, cfg)(history);
    expect(llCoup1).toBe(llCold);
    // T_coup = 5 (T_sub = 1): delta is fCoupExcess·(1/5 − 1).
    const llHot = await makeTargetLogLikelihood({ ...base, temperatureSub: 1, temperatureCoup: 5 }, cfg)(history);
    expect(llHot - llCold).toBeCloseTo(fCoupExcess * (1 / 5 - 1), 9);
    // The correction is INDEPENDENT of T_sub: with T_sub = 2, the T_coup 1→5 delta
    // is the same fCoupExcess·(1/5 − 1) (the (1/T_coup − 1/T_sub) correction composes).
    const llA = await makeTargetLogLikelihood({ ...base, temperatureSub: 2, temperatureCoup: 1 }, cfg)(history);
    const llB = await makeTargetLogLikelihood({ ...base, temperatureSub: 2, temperatureCoup: 5 }, cfg)(history);
    expect(llB - llA).toBeCloseTo(fCoupExcess * (1 / 5 - 1), 9);
  });

  test('5. reassign weights: T=1 trajectory is bit-identical to no-params; T_coup→∞ flattens coupling', () => {
    const term = columnCRPCap2Prior(base, { initH, alphaZ: 1.4, reassignSubsample: 1.0 });
    const op = term.operators.find((o) => o.name === 'cluster.reassignColumns')!;
    const init = () => term.sampleInitial(seededRNG(7), { history, extra: emptyExtraState() });

    // (a) BIT-IDENTICAL: passing T_sub = T_coup = 1 params vs passing no params.
    const cold: TKF92Params = { ...base, temperatureSub: 1, temperatureCoup: 1 };
    let sNo: ChainState = { history, extra: init() };
    let sT1: ChainState = { history, extra: init() };
    const rngNo = seededRNG(123), rngT1 = seededRNG(123);
    for (let i = 0; i < 40; i++) {
      sNo = op.propose(sNo, rngNo).proposed;
      sT1 = op.propose(sT1, rngT1, cold).proposed;
    }
    // Identical partition maps after the same 40 sweeps + same seed.
    const pNo = readPartition(sNo.extra), pT1 = readPartition(sT1.extra);
    expect(pT1.size).toBe(pNo.size);
    for (const [h, cid] of pNo) expect(pT1.get(h)).toBe(cid);

    // (b) As T_coup → ∞ the coupling excess Δ_coup is the ONLY H-dependent term in
    //     the weights and it is scaled by 1/T_coup → 0.  So at huge T_coup the sweep
    //     under the real (H ≠ 0) coupling must produce the SAME draw trajectory as
    //     under H ≡ 0 (the pairing pressure is tempered away).  We assert this
    //     directly: H ≠ 0 @ T_coup = 1e9  ≡  H ≡ 0 @ T_coup = 1e9, same seed.  (Under
    //     T_coup = 1, by contrast, the two DIVERGE — H ≠ 0 actually couples.)
    const hot: TKF92Params = { ...base, temperatureSub: 1, temperatureCoup: 1e9 };
    const termH0 = columnCRPCap2Prior(base, { initH: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], alphaZ: 1.4, reassignSubsample: 1.0 });
    const opH0 = termH0.operators.find((o) => o.name === 'cluster.reassignColumns')!;
    const initH0 = () => termH0.sampleInitial(seededRNG(7), { history, extra: emptyExtraState() });
    let sHn: ChainState = { history, extra: init() };     // H ≠ 0, hot
    let s0n: ChainState = { history, extra: initH0() };   // H ≡ 0, hot
    const rHn = seededRNG(55), r0n = seededRNG(55);
    for (let i = 0; i < 60; i++) {
      sHn = op.propose(sHn, rHn, hot).proposed;
      s0n = opH0.propose(s0n, r0n, hot).proposed;
    }
    const pHn = readPartition(sHn.extra), p0n = readPartition(s0n.extra);
    expect(pHn.size).toBe(p0n.size);
    for (const [h, cid] of p0n) expect(pHn.get(h)).toBe(cid);  // coupling pressure tempered away
  });

  test('6. three-axis swap criterion reduces to two-axis when the coupling ladder is all-1', () => {
    // The swap log-α is logHR_ind + logHR_sub + logHR_coup, with
    //   logHR_coup = (1/T_coup[c] − 1/T_coup[c+1])·(fCoup[c+1] − fCoup[c]).
    // When T_coup ≡ 1 on every rung (sCoup = 0), the prefactor is 0 ⇒ the third term
    // vanishes for ANY fCoup, recovering the pre-DP-7 two-axis criterion exactly.
    const Tcoup = [1, 1, 1, 1];      // sCoup = 0 ⇒ 2^(0·c) = 1
    const fCoup = [-3.2, 1.7, 0.4, -9.9];
    for (let c = 0; c < Tcoup.length - 1; c++) {
      const logHR_coup = (1 / Tcoup[c] - 1 / Tcoup[c + 1]) * (fCoup[c + 1] - fCoup[c]);
      expect(logHR_coup === 0).toBe(true);   // ±0 both satisfy (additive identity in the swap sum)
    }
    // And a geometric ladder with sCoup > 0 is NON-trivial (so the axis can act).
    const sCoup = 0.5;
    const Tc = Array.from({ length: 4 }, (_u, c) => 2 ** (sCoup * c));
    expect(Tc[0]).toBe(1);
    const logHR_coup_01 = (1 / Tc[0] - 1 / Tc[1]) * (fCoup[1] - fCoup[0]);
    expect(logHR_coup_01).not.toBe(0);
  });
});
