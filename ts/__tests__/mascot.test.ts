/**
 * F3.6(b) MASCO / MASCOT structured-coalescent term (ts/timetree/mascot.ts).
 *
 * The load-bearing gate: at K=1 (one deme) MASCOT collapses EXACTLY to the Kingman coalescent
 * (coalescentLogDensity).  Plus: migration generator shape; ownsTreePrior single-ownership;
 * the term's logProb (K=1) = coalescent + Ne prior; K>1 finite + migration-sensitive.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot, validateTreePriorOwnership } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { coalescentLogDensity, neHyperLogPrior, constantCoalescentTerm } from '../timetree/coalescent';
import {
  mascotLogDensity, migrationGenerator, mascotTerm, MASCOT_NE_SLOT, MASCOT_MIG_SLOT,
} from '../timetree/mascot';
import { seededRNG } from '../rng';

// 3-leaf rooted timed tree: leaves 0,1,2 at age 0; node 3 = parent(0,1) at 0.5; root 4 at 1.0.
const tree: Tree = new Set<BranchKey>([makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4)]);
const root: Node = 4;
const nodeTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
const internalAges = [0.5, 1.0], N = 3;

function historyWithDemes(demeByLeaf: Record<number, string>): History {
  return {
    pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
    nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    leafAnnotations: new Map([['phylogeography.deme', new Map(Object.entries(demeByLeaf).map(([n, d]) => [Number(n), d])) as Map<Node, unknown>]]),
  };
}
function mode2Extra(extra: Map<string, StateSlot>): Map<string, StateSlot> {
  const m = new Map(extra);
  m.set('tree.nodeTimes', nodeTimesStateSlot(nodeTimes));
  const cr = new Map<BranchKey, number>(); for (const bk of tree) cr.set(bk, 1.0);
  m.set('tree.clockRates', clockRatesStateSlot(cr));
  m.set('tree.root', rootStateSlot(root));
  return m;
}

describe('MASCOT structured coalescent', () => {
  test('(1) single-deme MASCOT collapses EXACTLY to the Kingman coalescent', () => {
    const demeOf = new Map<Node, number>([[0, 0], [1, 0], [2, 0]]);
    for (const Ne of [0.5, 1.0, 2.0, 7.3]) {
      const masc = mascotLogDensity(tree, nodeTimes, demeOf, [Ne], [], 16);
      const king = coalescentLogDensity(internalAges, N, Ne);
      expect(masc).toBeCloseTo(king, 10);
    }
  });

  test('(2) migrationGenerator builds a rate matrix with rows summing to 0', () => {
    const G = migrationGenerator([0.3, 0.5], 2);   // K=2, off-diag [M_01, M_10]
    expect(G[0][1]).toBeCloseTo(0.3); expect(G[0][0]).toBeCloseTo(-0.3);
    expect(G[1][0]).toBeCloseTo(0.5); expect(G[1][1]).toBeCloseTo(-0.5);
  });

  test('(3) mascotTerm: ownsTreePrior + calibration + single-ownership; K=1 logProb = coalescent + Ne prior', () => {
    const term = mascotTerm({ demes: ['d0'] });
    expect(term.ownsTreePrior).toBe(true);
    expect(term.providesTimeCalibration).toBe(true);
    expect(() => validateTreePriorOwnership([term, constantCoalescentTerm()])).toThrow(/multiple terms own the tree prior/);

    const h = historyWithDemes({ 0: 'd0', 1: 'd0', 2: 'd0' });
    const extra = mode2Extra(term.sampleInitial!(seededRNG(1), { history: h, extra: new Map() }));   // Ne=[1], mig=[]
    const lp = term.logProb({ history: h, extra });
    expect(lp).toBeCloseTo(neHyperLogPrior(1, 1) + coalescentLogDensity(internalAges, N, 1), 9);
  });

  test('(4) K=2 MASCOT is finite + sensitive to the migration rate', () => {
    const demeOf = new Map<Node, number>([[0, 0], [1, 1], [2, 0]]);   // leaves split across 2 demes
    const Ne = [1.0, 1.5];
    const lowMig = mascotLogDensity(tree, nodeTimes, demeOf, Ne, [0.05, 0.05], 32);
    const highMig = mascotLogDensity(tree, nodeTimes, demeOf, Ne, [5.0, 5.0], 32);
    expect(Number.isFinite(lowMig)).toBe(true);
    expect(Number.isFinite(highMig)).toBe(true);
    expect(lowMig).not.toBeCloseTo(highMig, 3);   // migration rate moves the density
  });

  test('(5) two demes with identical Ne and HIGH migration approaches a panmictic coalescent', () => {
    // With huge migration the lineages equilibrate to uniform deme-probs; with equal Ne the
    // coalescent rate per pair → Σ_k (1/Ne)(1/K)(1/K) = (1/Ne)/K, i.e. an effective Ne_eff = K·Ne.
    const K = 2, Ne = 2.0;
    const demeOf = new Map<Node, number>([[0, 0], [1, 1], [2, 0]]);
    const masc = mascotLogDensity(tree, nodeTimes, demeOf, [Ne, Ne], [50, 50], 200);
    const panmictic = coalescentLogDensity(internalAges, N, K * Ne);
    expect(masc).toBeCloseTo(panmictic, 1);   // approaches (not exact — finite migration + integration)
  });

  test('(6) the Ne-slide leaves an analytic Gamma target invariant (DB)', () => {
    const term = mascotTerm({ demes: ['d0'] });
    const neSlide = term.operators!.find((o) => o.name === 'mascot.NeSlide')!;
    const h = historyWithDemes({ 0: 'd0', 1: 'd0', 2: 'd0' });
    let extra = term.sampleInitial!(seededRNG(1), { history: h, extra: new Map() });
    // analytic target: Gamma(3,2) on Ne[0] (mean 1.5); the slide's logHR=z must leave it invariant.
    const logGamma = (x: number) => (3 - 1) * Math.log(x) - 2 * x;   // ∝ Gamma(3,2)
    const target = (e: Map<string, StateSlot>) => logGamma((e.get(MASCOT_NE_SLOT)!.value as number[])[0]);
    let cur = target(extra); const rng = seededRNG(55);
    let sum = 0, cnt = 0; const Nit = 80000, burn = 10000;
    for (let i = 0; i < Nit; i++) {
      const { proposed, logHR } = neSlide.propose({ history: h, extra }, rng);
      const nt = target(proposed.extra);
      if (Math.log(rng()) < logHR + (nt - cur)) { extra = proposed.extra; cur = nt; }
      if (i >= burn) { sum += (extra.get(MASCOT_NE_SLOT)!.value as number[])[0]; cnt++; }
    }
    expect(Math.abs(sum / cnt - 1.5)).toBeLessThan(0.03);   // E[Gamma(3,2)] = 1.5
  });

  test('(7) the migration-slide leaves an analytic Gamma target invariant (DB)', () => {
    // K=2 ⇒ migration vector has K(K−1)=2 components; the slide picks one at a time, so use a
    // PRODUCT Gamma(3,2) target (each component independently Gamma(3,2)).  The slide's
    // logHR=z (multiplicative-slide Jacobian) must leave it invariant ⇒ each component's
    // marginal mean → 1.5.
    const term = mascotTerm({ demes: ['d0', 'd1'] });
    const migSlide = term.operators!.find((o) => o.name === 'mascot.migSlide')!;
    const h = historyWithDemes({ 0: 'd0', 1: 'd1', 2: 'd0' });
    let extra = term.sampleInitial!(seededRNG(2), { history: h, extra: new Map() });
    const logGamma = (x: number) => (3 - 1) * Math.log(x) - 2 * x;   // ∝ Gamma(3,2)
    const target = (e: Map<string, StateSlot>) => (e.get(MASCOT_MIG_SLOT)!.value as number[]).reduce((s, x) => s + logGamma(x), 0);
    let cur = target(extra); const rng = seededRNG(77);
    let sum0 = 0, sum1 = 0, cnt = 0; const Nit = 120000, burn = 12000;
    for (let i = 0; i < Nit; i++) {
      const { proposed, logHR } = migSlide.propose({ history: h, extra }, rng);
      const nt = target(proposed.extra);
      if (Math.log(rng()) < logHR + (nt - cur)) { extra = proposed.extra; cur = nt; }
      if (i >= burn) { const m = extra.get(MASCOT_MIG_SLOT)!.value as number[]; sum0 += m[0]; sum1 += m[1]; cnt++; }
    }
    expect(Math.abs(sum0 / cnt - 1.5)).toBeLessThan(0.04);   // both marginals → E[Gamma(3,2)] = 1.5
    expect(Math.abs(sum1 / cnt - 1.5)).toBeLessThan(0.04);
  });
});
