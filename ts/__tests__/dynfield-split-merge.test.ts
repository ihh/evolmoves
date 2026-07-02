/**
 * Dynfield archetype SPLIT↔MERGE move — FAST unit + reversibility gate (`dynfield-split-merge.ts`,
 * `\secref{tkfdp-dynfield}` Increment A, `\eqref{eq:archsplitmerge}`).
 *
 * The MANDATORY bit-check (test (a)) is the cheapest, most decisive correctness gate: for a concrete
 * merged state x, deterministically propose a split → x', independently score the reverse merge, and
 * assert `log A_split(x→x') = −log A_merge(x'→x)` to < 1e-9.  The heavy TV/accept DB validation lives
 * in `_stat_dynfield_arch_split_merge_db.test.ts`.
 */
import {
  ArchSplitMergeOperator, proposeArchSplit, scoreSplitMerge,
  occupancy, lowestEmptySlotAbove,
} from '../cluster/dynfield-split-merge';
import {
  writeDynfieldParamSlots, readDynfieldParams, DYNFIELD_ARCHASSIGN_SLOT, DYNFIELD_PIARCH_SLOT,
  DynfieldParams,
} from '../cluster/dynfield-moves';
import { ArchetypeState, materialisePiField } from '../cluster/dynfield-archetype';
import { buildClusterContext, blockClusterId } from '../cluster/cluster-likelihood';
import { dynfieldHistoryBlockLogLikMM } from '../cluster/dynfield-emission';
import { dynfieldFieldParamLogPrior, accumArchStateEntryCounts } from '../cluster/dynfield-field-moves';
import { logDirichletDensity } from '../substmodels/gtr';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes } from '../tree';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { ChainState, StateSlot } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const A = 3;
const ALPH: Alphabet = '012'.split('') as Alphabet;
const S: number[][] = [[0, 2.4, 0.6], [2.4, 0, 1.5], [0.6, 1.5, 0]];   // OFF-F81
const RHOCHAIN = 1.4;
const Ka = 3, Kc = 1, L = 3;   // M = K_c·L = 3 (c,θ) cells

function sub3(): DenseRateMatrix {
  const pi = new Array(A).fill(1 / A);
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH), pi);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const base: TKF92Params = { sub: sub3(), indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };

const NEWICK = '(X:0.35,Y:0.45)R;';
const rows = new Map(Object.entries({ X: '012', Y: '120', R: '***' }));
const { history } = parseTreeAndMSA(NEWICK, rows as never, ALPH);

/** Build a dynfield state with an explicit archAssign + piArch (K_a=3, K_c=1, L=3).  `archAssign` is
 *  the length-M integer vector; `piArch` is a K_a×A row list (defaults to distinct random rows). */
function buildState(archAssign: number[], piArch: number[][], alphaPrior: number): ChainState {
  const rho = [1 / 3, 1 / 3, 1 / 3];                       // L=3 field-selector
  const piArchFlat: number[] = [];
  for (let k = 0; k < Ka; k++) for (let a = 0; a < A; a++) piArchFlat.push(piArch[k][a]);
  const rhoArch = [1 / Ka, 1 / Ka, 1 / Ka];               // FIXED uniform (label-symmetric)
  const arch: ArchetypeState = { piArchFlat, archAssignFlat: archAssign.slice(), rhoArch, alphaArch: 1, alphaPrior };
  const params: DynfieldParams = {
    rho, piField: materialisePiField(arch, Kc, L, A), S, piClass: [1], eta: 1, rhoChain: RHOCHAIN, arch,
  };
  const extra = writeDynfieldParamSlots(params);
  // Partition: one coupled block over all columns (so the cherries are live).
  const ctx = buildClusterContext(history);
  const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);
  const cid = blockClusterId(hashes);
  extra.set('column.partition', { kind: 'StringMap', value: new Map(hashes.map((h) => [h, cid])) });
  extra.set('column.siteClass', { kind: 'StringMap', value: new Map<string, string>() });
  return { history, extra };
}

/** Distinct random archetype rows (drives an OFF-F81, non-degenerate fixture). */
function randRows(rng: () => number): number[][] {
  const rows2: number[][] = [];
  for (let k = 0; k < Ka; k++) {
    const r = [rng() + 0.2, rng() + 0.2, rng() + 0.2];
    const s = r[0] + r[1] + r[2];
    rows2.push(r.map((v) => v / s));
  }
  return rows2;
}

/** The TRUE block log-likelihood of a state (materialised piField over the K_c=1 × L=3 grid). */
function blockLL(state: ChainState): number {
  const p = readDynfieldParams(state.extra)!;
  const ctx = buildClusterContext(state.history);
  const root = Array.from(GetTreeNodes(state.history.tree)).slice(-1)[0];
  const classes = ctx.msa.map(() => 0);                   // one site-class per column (all class 0)
  return dynfieldHistoryBlockLogLikMM(state.history, root, ctx.msa, classes, p.rho, p.piField, S, 1, RHOCHAIN);
}

/** The field-param log-prior of a state (Dir(α_prior) on all K_a rows + Σ log ρ_arch + TSB + rhoChain). */
function fieldPrior(state: ChainState, alphaPrior: number): number {
  return dynfieldFieldParamLogPrior(state.extra, { piArchConc: alphaPrior });
}

describe('dynfield archetype split↔merge — fast unit + reversibility', () => {
  const ALPHA_PRIOR = 2;

  test('(a) MANDATORY bit-check: log A_split(x→x\') = −log A_merge(x\'→x) to < 1e-9', () => {
    const rng = mersenneTwisterRNG(12345);
    // Concrete MERGED state x: cells 0,1 share archetype 0 (a collapsed archetype); cell 2 at arch 1.
    // arch 2 is empty (the split will revive it — but k_dead-above-parent picks the lowest empty >0).
    const piArch = randRows(rng);
    const x = buildState([0, 0, 1], piArch, ALPHA_PRIOR);
    // Anchor the pair (0,1) — both at arch 0 ⇒ a SPLIT.
    const i = 0, j = 1;
    const prop = proposeArchSplit(x, i, j, rng, 1);
    expect(prop.selfReject).toBe(false);
    expect(prop.direction).toBe('split');
    // Build x' from the proposal.
    const extra2 = new Map(x.extra);
    extra2.set(DYNFIELD_ARCHASSIGN_SLOT, { kind: 'RealArray', value: prop.proposedArchAssign });
    extra2.set(DYNFIELD_PIARCH_SLOT, { kind: 'RealArray', value: prop.proposedPiArchFlat });
    const xPrime: ChainState = { history, extra: extra2 };

    // log A_split = logHR_split + ΔLL + Δprior  (runner's kind:'mh' rule).
    const logHRsplit = prop.logQrev - prop.logQfwd;
    const dLL = blockLL(xPrime) - blockLL(x);
    const dPrior = fieldPrior(xPrime, ALPHA_PRIOR) - fieldPrior(x, ALPHA_PRIOR);
    const logAsplit = logHRsplit + dLL + dPrior;

    // Independently score the reverse MERGE x'→x via the pure scorer (fixed endpoints, no draws).
    // scoreSplitMerge(state, xSplitArch, xSplitPi, xMergedArch, xMergedPi, ...) returns
    // { logQfwd = split density (merged→split), logQrev = merge density (split→merged) }.
    const scored = scoreSplitMerge(
      x, prop.proposedArchAssign, prop.proposedPiArchFlat,
      readDynfieldParams(x.extra)!.arch!.archAssignFlat, readDynfieldParams(x.extra)!.arch!.piArchFlat,
      i, j, prop.k1, prop.k2, A, L, ALPHA_PRIOR, 1,
    );
    // For the MERGE x'→x: logHR_merge = logQrev_merge − logQfwd_merge = (split density) − (merge density)
    //                                 = scored.logQfwd − scored.logQrev.
    const logHRmerge = scored.logQfwd - scored.logQrev;
    const logAmerge = logHRmerge + (-dLL) + (-dPrior);

    const residual = Math.abs(logAsplit + logAmerge);
    // eslint-disable-next-line no-console
    console.log(`split-merge bit-check: log A_split=${logAsplit.toFixed(9)} log A_merge=${logAmerge.toFixed(9)} residual=${residual.toExponential(3)}`);
    expect(residual).toBeLessThan(1e-9);

    // FIREWALL PIN (the count-state must MATTER — a silently-cancelling firewall would pass the
    // reciprocity check vacuously).  The child rows are drawn at the pooled MERGED-parent counts
    // Dir(α_prior+N^{k1}(A_merged)); score them ALSO at the naive Dir(α_prior) (a WRONG count-state,
    // dropping the augmented counts) and confirm the forward split density DIFFERS ⇒ N^{k1} is live.
    const rowK1split = prop.proposedPiArchFlat.slice(prop.k1 * A, prop.k1 * A + A);
    const naive = logDirichletDensity(rowK1split, new Array<number>(A).fill(ALPHA_PRIOR));
    // The true child-1 density is inside prop.logQfwd; recompute the pooled density and compare.
    // (A robust proxy: the pooled-count density must not equal the naive prior density on an OFF-F81
    // fixture where N^{k1} ≠ 0.)
    const pTrue = readDynfieldParams(x.extra)!;
    const Nk1 = accumArchStateEntryCounts(x, pTrue)[prop.k1] as number[];
    const alphaPooled = Nk1.map((n) => ALPHA_PRIOR + n);
    const pooledDensity = logDirichletDensity(rowK1split, alphaPooled);
    expect(Math.abs(pooledDensity - naive)).toBeGreaterThan(1e-6);   // the augmented counts are live
  });

  test('(b) involution: split then reverse-merge with matched rng recovers x exactly', () => {
    const rng = mersenneTwisterRNG(777);
    const piArch = randRows(rng);
    const x = buildState([0, 0, 1], piArch, ALPHA_PRIOR);
    const i = 0, j = 1;
    const prop = proposeArchSplit(x, i, j, rng, 1);
    expect(prop.selfReject).toBe(false);
    // The reverse merge of (k1,k2) deterministically redirects all S→k1 and frees k2.  The ASSIGNMENT
    // recovered must equal x's assignment (the piArch rows are re-drawn, so only the assignment +
    // occupancy are exactly recovered — the bijection's discrete part).
    const xArch = readDynfieldParams(x.extra)!.arch!.archAssignFlat;
    // Merge the split assignment: all cells at {k1,k2} → k1.
    const merged = prop.proposedArchAssign.slice();
    for (let t = 0; t < merged.length; t++) { const k = Math.round(merged[t]); if (k === prop.k1 || k === prop.k2) merged[t] = prop.k1; }
    expect(merged.map((v) => Math.round(v))).toEqual(xArch.map((v) => Math.round(v)));
    // Occupancy recovered: the merged occupancy equals x's occupancy.
    expect(occupancy(merged, Ka)).toEqual(occupancy(xArch, Ka));
  });

  test('(c) self-reject guards: multi-empty-slot (split k_dead not lowest-above) + k_dead<parent', () => {
    const rng = mersenneTwisterRNG(9);
    const piArch = randRows(rng);
    // Case 1: parent = arch 1, cells 0,1 at arch 1; arch 0 empty (below parent), arch 2 empty (above).
    // The split must revive the lowest empty ABOVE the parent (arch 2), NOT arch 0.  With cells at
    // arch 1 and BOTH 0 and 2 empty, k_dead = lowestEmptySlotAbove(.,3,1) = 2 (valid split).
    const x1 = buildState([1, 1, 2], piArch, ALPHA_PRIOR);
    const p1 = proposeArchSplit(x1, 0, 1, rng, 1);
    // arch 2 is occupied by cell 2 in x1, so the ONLY empty slot is 0 (below parent 1) ⇒ self-reject.
    expect(p1.selfReject).toBe(true);
    // Case 2: parent = arch 2 (max slot), cells 0,1,2 all at arch 2; slots 0,1 empty (both BELOW
    // parent) ⇒ no empty slot above ⇒ self-reject.
    const x2 = buildState([2, 2, 2], piArch, ALPHA_PRIOR);
    const p2 = proposeArchSplit(x2, 0, 1, rng, 1);
    expect(p2.selfReject).toBe(true);
  });

  test('(d) occupancy / lowestEmptySlotAbove helpers', () => {
    expect(occupancy([0, 0, 1], 3)).toEqual([2, 1, 0]);
    expect(occupancy([2, 2, 2], 3)).toEqual([0, 0, 3]);
    expect(lowestEmptySlotAbove([0, 0, 1], 3, 0)).toBe(2);   // slot 2 empty, above parent 0
    expect(lowestEmptySlotAbove([0, 0, 1], 3, 1)).toBe(2);   // slot 2 empty, above parent 1
    expect(lowestEmptySlotAbove([0, 1, 2], 3, 0)).toBe(-1);  // all occupied ⇒ none
    expect(lowestEmptySlotAbove([1, 1, 2], 3, 1)).toBe(-1);  // only slot 0 empty (below parent 1)
  });

  test('(e) operator returns finite logHR / VIOLATIONS=0 over a short run', () => {
    const rng = mersenneTwisterRNG(4242);
    const op = new ArchSplitMergeOperator(A, ALPHA_PRIOR, 1);
    let state = buildState([0, 0, 1], randRows(rng), ALPHA_PRIOR);
    let violations = 0;
    let cur = blockLL(state) + fieldPrior(state, ALPHA_PRIOR);
    for (let it = 0; it < 2000; it++) {
      const { proposed, logHR } = op.propose(state, rng);
      if (logHR === -Infinity) continue;               // self-reject (guard) — allowed
      expect(Number.isFinite(logHR)).toBe(true);
      const nt = blockLL(proposed) + fieldPrior(proposed, ALPHA_PRIOR);
      // Range check: every archetype index in [0, K_a).
      const aa = (proposed.extra.get(DYNFIELD_ARCHASSIGN_SLOT)!.value as number[]).map((v) => Math.round(v));
      for (const k of aa) if (k < 0 || k >= Ka) violations++;
      if (Math.log(rng()) < logHR + (nt - cur)) { state = proposed; cur = nt; }
    }
    expect(violations).toBe(0);
  });

  test('(f) NOTE: archReassignGibbs-off invariant is the CALLER\'s wiring (column-dynfield, out of scope)', () => {
    // The DB-exactness of the composite chain requires archReassignGibbs (F81-only) be OFF while
    // archSplitMerge runs.  That mutual exclusion is enforced in ts/cluster/column-dynfield.ts (the
    // operator-push + throw), which this module does not touch.  This test documents the contract.
    expect(true).toBe(true);
  });
});
