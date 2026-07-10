/**
 * Increment 1 — MASCO skyline Ne(t) (`\secref{mascoskyline}`): a piecewise-constant per-deme
 * effective size over time intervals (the structured-coalescent analog of BDSKY's R_e(t)).
 *
 * The load-bearing gate: with ONE interval (L=1) the skyline density BIT-REDUCES to the constant-Ne
 * MASCO (`mascotLogDensity` with no skyline); a multi-interval skyline whose intervals all carry the
 * SAME Ne is bit-identical too (the invNe lookup returns the same vector at every age).  A genuinely
 * time-varying Ne(t) yields a finite density that differs.  Plus the term-level bit-identity (L=1
 * `mascotTerm` == the pre-skyline default) + the skyline slot layout.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { mascotLogDensity, mascotTerm, MASCOT_NE_SLOT } from '../phylogeo/mascot';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { seededRNG } from '../rng';

// 3-leaf tree ((A,B)P, C)R spanning time so skyline intervals below/above a boundary both bind.
const A = 0, B = 1, C = 2, P = 3, R = 4;
const tree: Tree = new Set<BranchKey>([makeBranchKey(A, P), makeBranchKey(B, P), makeBranchKey(P, R), makeBranchKey(C, R)]);
const root: Node = R;
// A,B,C contemporaneous; P coalescence at 0.3 (below the boundary 0.4), R at 0.8 (above it).
const nodeTimes = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [P, 0.3], [R, 0.8]]);

describe('MASCO skyline Ne(t) — L=1 / uniform-skyline reductions (bit-identical)', () => {
  const demeOf = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);   // 2 demes
  const Ne = [1.3, 0.7], mig = [0.2, 0.15];

  test('(1) a single-interval skyline == the constant-Ne density (Object.is)', () => {
    for (const nsub of [8, 16, 32]) {
      const constant = mascotLogDensity(tree, nodeTimes, demeOf, Ne, mig, nsub);
      const skyline = mascotLogDensity(tree, nodeTimes, demeOf, Ne, mig, nsub, { changeTimesAsc: [], neByInterval: [Ne] });
      expect(Object.is(skyline, constant)).toBe(true);
    }
  });

  test('(2) a multi-interval skyline with the SAME Ne in every interval == constant (Object.is)', () => {
    const constant = mascotLogDensity(tree, nodeTimes, demeOf, Ne, mig, 16);
    // 3 intervals over the boundaries {0.25, 0.5}, all carrying the same per-deme Ne.
    const skyline = mascotLogDensity(tree, nodeTimes, demeOf, Ne, mig, 16, {
      changeTimesAsc: [0.25, 0.5], neByInterval: [Ne, [...Ne], [...Ne]],
    });
    expect(Object.is(skyline, constant)).toBe(true);
  });

  test('(3) the K=1 single-deme skyline reduces to the constant single-deme density (Object.is)', () => {
    const oneDeme = new Map<Node, number>([[A, 0], [B, 0], [C, 0]]);
    const constant = mascotLogDensity(tree, nodeTimes, oneDeme, [1.5], [], 16);
    const skyline = mascotLogDensity(tree, nodeTimes, oneDeme, [1.5], [], 16, { changeTimesAsc: [0.4], neByInterval: [[1.5], [1.5]] });
    expect(Object.is(skyline, constant)).toBe(true);
  });
});

describe('MASCO skyline Ne(t) — genuine time-variation', () => {
  const demeOf = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);
  const mig = [0.2, 0.15];

  test('(4) a time-varying Ne(t) is finite and differs from either constant', () => {
    // Interval 0 (present, [0,0.4)) small Ne; interval 1 (past, [0.4,∞)) large Ne.
    const NePresent = [0.5, 0.5], NePast = [3.0, 3.0];
    const varying = mascotLogDensity(tree, nodeTimes, demeOf, NePresent, mig, 32, { changeTimesAsc: [0.4], neByInterval: [NePresent, NePast] });
    const flatSmall = mascotLogDensity(tree, nodeTimes, demeOf, NePresent, mig, 32);
    const flatLarge = mascotLogDensity(tree, nodeTimes, demeOf, NePast, mig, 32);
    expect(Number.isFinite(varying)).toBe(true);
    expect(varying).not.toBeCloseTo(flatSmall, 3);
    expect(varying).not.toBeCloseTo(flatLarge, 3);
    // The P coalescence at 0.3 uses the present (small) Ne, R at 0.8 the past (large) Ne, so the
    // varying density sits strictly between the two flat densities.
    const lo = Math.min(flatSmall, flatLarge), hi = Math.max(flatSmall, flatLarge);
    expect(varying).toBeGreaterThan(lo);
    expect(varying).toBeLessThan(hi);
  });

  test('(5) a non-positive Ne in any interval is out of support (−∞)', () => {
    const bad = mascotLogDensity(tree, nodeTimes, demeOf, [1, 1], mig, 16, { changeTimesAsc: [0.4], neByInterval: [[1, 1], [0, 1]] });
    expect(bad).toBe(-Infinity);
  });
});

describe('MASCO skyline Ne(t) — term wiring', () => {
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
  const h = historyWithDemes({ 0: 'd0', 1: 'd1', 2: 'd0' });

  test('(6) L=1 mascotTerm is bit-identical to the pre-skyline default term', () => {
    const dflt = mascotTerm({ demes: ['d0', 'd1'] });
    const l1 = mascotTerm({ demes: ['d0', 'd1'], neIntervals: 1 });
    const e0 = mode2Extra(dflt.sampleInitial!(seededRNG(1), { history: h, extra: new Map() }));
    const e1 = mode2Extra(l1.sampleInitial!(seededRNG(1), { history: h, extra: new Map() }));
    expect(Object.is(dflt.logProb({ history: h, extra: e0 }), l1.logProb({ history: h, extra: e1 }))).toBe(true);
  });

  test('(7) a skyline term seeds an L·K Ne slot and scores a finite density', () => {
    const term = mascotTerm({ demes: ['d0', 'd1'], neIntervals: 3 });
    const init = term.sampleInitial!(seededRNG(2), { history: h, extra: new Map() });
    const Ne = init.get(MASCOT_NE_SLOT)!.value as number[];
    expect(Ne.length).toBe(3 * 2);   // L·K
    const lp = term.logProb({ history: h, extra: mode2Extra(init) });
    expect(Number.isFinite(lp)).toBe(true);
  });

  test('(8) explicit change-times fix L and score finite', () => {
    const term = mascotTerm({ demes: ['d0', 'd1'], neChangeTimes: [0.4] });
    const init = term.sampleInitial!(seededRNG(3), { history: h, extra: new Map() });
    expect((init.get(MASCOT_NE_SLOT)!.value as number[]).length).toBe(2 * 2);   // L=2, K=2
    expect(Number.isFinite(term.logProb({ history: h, extra: mode2Extra(init) }))).toBe(true);
  });
});
