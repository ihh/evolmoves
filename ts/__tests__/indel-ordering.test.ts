/**
 * The reusable indel-ordering plugin (`ts/indel-ordering.ts`, route B of
 * `doc/archive/proposals/indel-ordering-plugin.md`).  P0 coverage:
 *   - mechanics: the term seeds the `'indel.ordering'` slot with per-branch paths consistent with the
 *     sequence lengths; `logProb` is 0; the slot codec round-trips losslessly.
 *   - the `resampleOrdering` proposal Hastings ratio equals `log q(ψ_old) − log q(ψ_new)` exactly
 *     (it is an independence sampler whose proposal density is the standard TKF path posterior).
 *   - **exact detailed balance** of the resulting M-H kernel against a toy ORDER-SENSITIVE target,
 *     by enumerating the (tiny) ordering support of a mixed insertion+deletion gap — the analytic
 *     flux-symmetry check `π(a)·K(a→b) = π(b)·K(b→a)` (no Monte-Carlo error), plus a short empirical
 *     histogram confirming the chain's stationary matches the exact π.
 *
 * Fixture: a 2-leaf tree `(A,B)R` whose internal R has a gap, so the R→A branch's gap between two
 * flanking matches carries exactly one deletion (R-only residue) and one insertion (A-only residue)
 * ⇒ two orderings (S·M·D·I·M·E and S·M·I·D·M·E) with DISTINCT TKF path densities.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';
import { makeBranchKey, parseBranch, GetTreeNodes, Tree, BranchKey } from '../tree';
import { ChainState, StateSlot, serializeExtra, deserializeExtra } from '../priors';
import { BranchPaths, logSampledPathsProb, isBranchPathsConsistentWithSeqLen, makeTKFLogLikelihoodComponents } from '../mcmc';
import {
  indelOrderingTerm, proposeResampleBranch, orderingFromExtra, reconcileOrdering, withIndelOrdering,
  INDEL_ORDERING_SLOT, BRANCH_PATHS_KIND, sampleOrdering,
} from '../indel-ordering';

// SMIDE state indices (a `const enum`, erased under swc — use literals): S=0 M=1 I=2 D=3 E=4.
const D = 3, I = 2;

const bin: Alphabet = ['0', '1'];
function binParams(lambda: number, mu: number, r: number): TKF92Params {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), [0.5, 0.5]);
  Q.setRate(0, 1, 1.0); Q.setRate(1, 0, 1.0); Q.setNegativeDiagonal();
  return { sub: Q, indel: { lambda, mu, r } };
}
const params = binParams(0.2, 0.25, 0.4);

// (A,B)R with a mixed insertion+deletion gap on the R→A branch (see file header).
function buildFixture() {
  const seqs = new Map<string, string>([['A', '0-10'], ['B', '0110'], ['R', '**-*']]);
  const { history } = parseTreeAndMSA('(A:0.4,B:0.4)R;', seqs as never, bin);
  const R = history.nodeName.nameToNode.get('R')!;
  const A = history.nodeName.nameToNode.get('A')!;
  const raKey = makeBranchKey(R, A);
  return { history, R, A, raKey };
}

describe('indel-ordering plugin — mechanics', () => {
  test('sampleInitial seeds a consistent per-branch ordering; logProb is 0', () => {
    const { history } = buildFixture();
    const term = indelOrderingTerm(params);
    const extra = term.sampleInitial(seededRNG(7), { history, extra: new Map() });
    const bp = orderingFromExtra(extra)!;
    expect(bp).toBeInstanceOf(BranchPaths);
    expect(bp.size).toBe([...history.tree].length);                   // one path per branch
    expect(isBranchPathsConsistentWithSeqLen(bp, history.tree, history.seqLen)).toBe(true);
    expect(term.logProb({ history, extra })).toBe(0);
    expect(term.stateSchema).toEqual([{ slotName: INDEL_ORDERING_SLOT, kind: BRANCH_PATHS_KIND }]);
  });

  test('the slot codec round-trips losslessly', () => {
    const { history, R, A } = buildFixture();
    const bp = sampleOrdering(history, seededRNG(3), params);
    const extra = new Map<string, StateSlot>([[INDEL_ORDERING_SLOT, { kind: BRANCH_PATHS_KIND, value: bp }]]);
    const restored = orderingFromExtra(deserializeExtra(serializeExtra(extra)))!;
    expect(restored.size).toBe(bp.size);
    expect(restored.get(R, A)).toEqual(bp.get(R, A));
    const restoredEntries = new Map([...restored.entries()]);
    for (const [key, path] of bp.entries()) expect(restoredEntries.get(key)).toEqual(path);
  });
});

describe('indel-ordering plugin — reconcileOrdering carry/resample/drop (exact dimension-matching)', () => {
  // A second history with the SAME tree + SAME leaf sequences (A="010", B="0110") but a DIFFERENT
  // R→A homology (A's row re-gapped): R→A is realigned (now gapless), R→B is unchanged (carried).
  const h0 = buildFixture().history;
  const h1 = parseTreeAndMSA('(A:0.4,B:0.4)R;',
    new Map([['A', '01-0'], ['B', '0110'], ['R', '**-*']]) as never, bin).history;
  const R = h0.nodeName.nameToNode.get('R')!, A = h0.nodeName.nameToNode.get('A')!, B = h0.nodeName.nameToNode.get('B')!;
  const root = Math.max(...GetTreeNodes(h0.tree));
  const branchLogQ = (history: typeof h0, anc: number, desc: number, path: number[]) => {
    const bp = new BranchPaths(); bp.set(anc, desc, path);
    return logSampledPathsProb(new Set<BranchKey>([makeBranchKey(anc, desc)]), root, history, bp, params);
  };

  test('proposed === old: everything carried, logHR 0, ordering byte-identical', () => {
    const term = indelOrderingTerm(params);
    const state: ChainState = { history: h0, extra: term.sampleInitial(seededRNG(4), { history: h0, extra: new Map() }) };
    const { newOrdering, logHR } = reconcileOrdering(state, h0, seededRNG(123), params);
    expect(logHR).toBe(0);
    const oldBP = orderingFromExtra(state.extra)!;
    for (const [key, path] of oldBP.entries()) {
      const [lo, hi] = parseBranch(key);
      expect(newOrdering.get(lo, hi)).toEqual(path);
    }
  });

  test('one branch realigned: partner carried, realigned fresh, logHR = reverse(old) − forward(new)', () => {
    expect(h0.pairwise.get(R, A)!.getPairs()).not.toEqual(h1.pairwise.get(R, A)!.getPairs());  // R→A changed
    expect(h0.pairwise.get(R, B)!.getPairs()).toEqual(h1.pairwise.get(R, B)!.getPairs());       // R→B unchanged
    const term = indelOrderingTerm(params);
    const state: ChainState = { history: h0, extra: term.sampleInitial(seededRNG(8), { history: h0, extra: new Map() }) };
    const oldBP = orderingFromExtra(state.extra)!;
    const { newOrdering, logHR } = reconcileOrdering(state, h1, seededRNG(9), params);
    // R→B carried byte-identical; R→A is a fresh, valid path on h1.
    expect(newOrdering.get(R, B)).toEqual(oldBP.get(R, B));
    expect(isBranchPathsConsistentWithSeqLen(newOrdering, h1.tree, h1.seqLen)).toBe(true);
    // Independent dimension-matching: only R→A changed ⇒ logHR = log q(ψ_RA^old | h0) − log q(ψ_RA^new | h1).
    const expected = branchLogQ(h0, R, A, oldBP.get(R, A)!) - branchLogQ(h1, R, A, newOrdering.get(R, A)!);
    expect(logHR).toBeCloseTo(expected, 9);
  });

  test('no old slot ⇒ all branches fresh-created, logHR = −Σ forward densities', () => {
    const state: ChainState = { history: h0, extra: new Map() };           // no ordering slot
    const { newOrdering, logHR } = reconcileOrdering(state, h0, seededRNG(31), params);
    expect(isBranchPathsConsistentWithSeqLen(newOrdering, h0.tree, h0.seqLen)).toBe(true);
    let expected = 0;
    for (const [key, path] of newOrdering.entries()) {
      const [lo, hi] = parseBranch(key);
      expected -= branchLogQ(h0, lo, hi, path);
    }
    expect(logHR).toBeCloseTo(expected, 9);
  });
});

describe('indel-ordering plugin — withIndelOrdering composition', () => {
  const h0 = buildFixture().history;
  const h1 = parseTreeAndMSA('(A:0.4,B:0.4)R;',
    new Map([['A', '01-0'], ['B', '0110'], ['R', '**-*']]) as never, bin).history;
  // toy ORDER-SENSITIVE log-likelihood: reward each D-before-I adjacency in any branch's ordering.
  const THETA = 1.1;
  const orderedLogLik = (_h: typeof h0, ordering: BranchPaths) => {
    let s = 0;
    for (const [, path] of ordering.entries()) for (let i = 0; i + 1 < path.length; i++) if (path[i] === D && path[i + 1] === I) s += THETA;
    return s;
  };

  test('wires the override, strips its factor, and adds the resampleOrdering operator', () => {
    const term = withIndelOrdering(params, { name: 'toyOS', orderedFactorKey: 'indel-pairhmm', orderedLogLik, ownedZeroFactors: ['x-extra'] });
    expect(term.name).toBe('toyOS');
    expect(term.realignDecoupledFactors).toEqual(['indel-pairhmm', 'x-extra']);
    expect(term.likelihoodFactorOverrides!.has('indel-pairhmm')).toBe(true);
    expect(term.likelihoodFactorOverrides!.has('x-extra')).toBe(true);
    expect(term.operators.find((o) => o.name === 'resampleOrdering')).toBeDefined();
    expect(term.stateSchema).toEqual([{ slotName: INDEL_ORDERING_SLOT, kind: BRANCH_PATHS_KIND }]);
  });

  test('the derived async override scores ℓ(H,ψ) by reading ψ from extra', async () => {
    const term = withIndelOrdering(params, { name: 'toyOS', orderedFactorKey: 'indel-pairhmm', orderedLogLik });
    const extra = term.sampleInitial(seededRNG(2), { history: h0, extra: new Map() });
    const ov = term.likelihoodFactorOverrides!.get('indel-pairhmm')!;
    expect(await ov(h0, params, extra)).toBe(orderedLogLik(h0, orderingFromExtra(extra)!));
  });

  test('onHistoryProposed logHR == reconcile dimension-matching + Δ(ℓ − base TKF92 of owned factors)', () => {
    // The order-sensitive ℓ is added to the accept as an EXCESS over the base TKF92 contribution of
    // the OWNED factors (here just 'indel-pairhmm', so its base = logIndel), because the realign was
    // scored DECOUPLED — base TKF92 restored on the stripped factor — and that base is already in
    // `logHR_align(base)` at both H and H'.  Subtracting it makes ℓ REPLACE (not stack on) the owned
    // base in the joint steady state (the joint-(H,ψ) DB fix; see `withIndelOrdering` docstring and
    // `ts/experiments/diag-indel-ordering-joint-db.ts`).
    const term = withIndelOrdering(params, { name: 'toyOS', orderedFactorKey: 'indel-pairhmm', orderedLogLik });
    const state: ChainState = { history: h0, extra: term.sampleInitial(seededRNG(6), { history: h0, extra: new Map() }) };
    const baseIndel = (h: typeof h0) => makeTKFLogLikelihoodComponents(params)(h).logIndel;   // owned factor's base
    const losOld = orderedLogLik(h0, orderingFromExtra(state.extra)!) - baseIndel(h0);
    // Independent reconcile with a fixed seed; the hook uses the SAME seed ⇒ identical fresh draws.
    const indep = reconcileOrdering(state, h1, seededRNG(77), params);
    const losNew = orderedLogLik(h1, indep.newOrdering) - baseIndel(h1);
    const hook = term.onHistoryProposed!(state, h1, seededRNG(77), undefined, params);
    expect(hook.logHR).toBeCloseTo(indep.logHR + (losNew - losOld), 9);
    const patched = hook.extraPatch.get(INDEL_ORDERING_SLOT)!.value as BranchPaths;
    for (const [key, path] of indep.newOrdering.entries()) {
      const [lo, hi] = parseBranch(key);
      expect(patched.get(lo, hi)).toEqual(path);
    }
  });
});

describe('indel-ordering plugin — resampleOrdering detailed balance (exact)', () => {
  const { history, R, A, raKey } = buildFixture();
  const root = Math.max(...GetTreeNodes(history.tree));
  const single: Tree = new Set<BranchKey>([raKey]);

  // q(ψ): the standard TKF path posterior density of the R→A ordering ψ (= the operator's proposal).
  const logQ = (pathRA: number[]): number => {
    const bp = new BranchPaths();
    bp.set(R, A, pathRA);
    return logSampledPathsProb(single, root, history, bp, params);
  };
  const stateWith = (pathRA: number[]): ChainState => {
    const bp = new BranchPaths();
    bp.set(R, A, pathRA);
    return { history, extra: new Map([[INDEL_ORDERING_SLOT, { kind: BRANCH_PATHS_KIND, value: bp }]]) };
  };
  const keyOf = (p: number[]) => p.join(',');

  // Enumerate the (tiny) ordering support by repeated resampling.
  const support = new Map<string, number[]>();
  {
    const rng = seededRNG(11);
    let st = stateWith(sampleOrdering(history, rng, params).get(R, A)!);
    for (let i = 0; i < 5000; i++) {
      const { proposed } = proposeResampleBranch(st, raKey, rng, params);
      const p = orderingFromExtra(proposed.extra)!.get(R, A)!;
      support.set(keyOf(p), p);
      st = proposed;
    }
  }

  test('the mixed gap has exactly two orderings, and q sums to 1 over them', () => {
    expect(support.size).toBe(2);
    const Z = [...support.values()].reduce((s, p) => s + Math.exp(logQ(p)), 0);
    expect(Z).toBeCloseTo(1, 9);                                       // q is a proper distribution over paths
  });

  test('opLogHR equals log q(ψ_old) − log q(ψ_new) for every proposed transition', () => {
    const rng = seededRNG(21);
    let st = stateWith([...support.values()][0]);
    for (let i = 0; i < 2000; i++) {
      const oldPath = orderingFromExtra(st.extra)!.get(R, A)!;
      const { proposed, logHR } = proposeResampleBranch(st, raKey, rng, params);
      const newPath = orderingFromExtra(proposed.extra)!.get(R, A)!;
      expect(logHR).toBeCloseTo(logQ(oldPath) - logQ(newPath), 9);
      st = proposed;                                                   // independence sampler: always advance the proposal
    }
  });

  // Toy ORDER-SENSITIVE target: reward the ordering whose gap is D-before-I.
  const THETA = 1.3;
  const hasDI = (p: number[]) => p.some((s, i) => s === D && p[i + 1] === I);
  const toyTarget = (st: ChainState) => (hasDI(orderingFromExtra(st.extra)!.get(R, A)!) ? THETA : 0);

  test('analytic flux symmetry: π(a)·K(a→b) = π(b)·K(b→a) under the toy order-sensitive target', () => {
    const paths = [...support.values()];
    const lq = new Map(paths.map((p) => [keyOf(p), logQ(p)] as const));
    const tt = new Map(paths.map((p) => [keyOf(p), (hasDI(p) ? THETA : 0)] as const));
    const Zpi = paths.reduce((s, p) => s + Math.exp(tt.get(keyOf(p))!), 0);
    const pi = (p: number[]) => Math.exp(tt.get(keyOf(p))!) / Zpi;

    // Independence sampler: from a, propose b w.p. q(b); accept w.p. min(1, exp(Δtarget + opLogHR)),
    // opLogHR(a→b) = log q(a) − log q(b).
    const K = (a: number[], b: number[]) => {
      const logAccept = (tt.get(keyOf(b))! - tt.get(keyOf(a))!) + (lq.get(keyOf(a))! - lq.get(keyOf(b))!);
      return Math.exp(lq.get(keyOf(b))!) * Math.min(1, Math.exp(logAccept));
    };
    const [a, b] = paths;
    expect(pi(a) * K(a, b)).toBeCloseTo(pi(b) * K(b, a), 12);          // detailed balance, exact
  });

  test('empirical stationary matches exact π (toy order-sensitive target)', () => {
    const paths = [...support.values()];
    const Zpi = paths.reduce((s, p) => s + (hasDI(p) ? Math.exp(THETA) : 1), 0);
    const exact = new Map(paths.map((p) => [keyOf(p), (hasDI(p) ? Math.exp(THETA) : 1) / Zpi] as const));

    const rng = seededRNG(2026);
    let st = stateWith(paths[0]);
    const counts = new Map<string, number>(paths.map((p) => [keyOf(p), 0]));
    const N = 20000;
    for (let i = 0; i < N; i++) {
      const { proposed, logHR } = proposeResampleBranch(st, raKey, rng, params);
      const dT = toyTarget(proposed) - toyTarget(st);
      if (Math.log(rng()) < logHR + dT) st = proposed;
      counts.set(keyOf(orderingFromExtra(st.extra)!.get(R, A)!), counts.get(keyOf(orderingFromExtra(st.extra)!.get(R, A)!))! + 1);
    }
    let maxDev = 0;
    for (const p of paths) maxDev = Math.max(maxDev, Math.abs(counts.get(keyOf(p))! / N - exact.get(keyOf(p))!));
    expect(maxDev).toBeLessThan(0.01);
  });

  test('the term operator (random branch pick) only ever yields valid orderings', () => {
    const term = indelOrderingTerm(params);
    const op = term.operators.find((o) => o.name === 'resampleOrdering')!;
    const rng = seededRNG(99);
    let st: ChainState = { history, extra: term.sampleInitial(rng, { history, extra: new Map() }) };
    for (let i = 0; i < 500; i++) {
      const { proposed, logHR } = op.propose(st, rng, params);
      expect(Number.isFinite(logHR)).toBe(true);
      const bp = orderingFromExtra(proposed.extra)!;
      expect(isBranchPathsConsistentWithSeqLen(bp, history.tree, history.seqLen)).toBe(true);
      st = proposed;
    }
  });
});
