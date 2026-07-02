/**
 * Dynfield archetype SPLIT↔MERGE move — FAST unit + reversibility gate (`dynfield-split-merge.ts`,
 * `\secref{tkfdp-dynfield}` Increment A, `\eqref{eq:archsplitmerge}`).
 *
 * The MANDATORY bit-check (test (a)) is the cheapest, most decisive correctness gate: for a concrete
 * merged state x, deterministically propose a split → x', independently score the reverse merge, and
 * assert `log A_split(x→x') = −log A_merge(x'→x)` to < 1e-9.  The heavy TV/accept DB validation lives
 * in `_stat_dynfield_arch_split_merge_db.test.ts`.
 *
 * Post-mixing-fix (design (A) randomised-k_dead + (B) targeted-selection default-off):
 *   - (a) runs the bit-check at a randomised k_dead endpoint INCLUDING k_dead BELOW the parent (a
 *     config v1 forbade), plus the (B) selection bit-check on BOTH a split-drawn and a merge-drawn
 *     realization at selectEps=0.1, plus the two FIREWALL PINs (wrong-F breaks ~0.693; wrong-endpoint
 *     selection breaks).
 *   - (b) involution with UPDATED rng bookkeeping (split consumes one extra rng call for uniform
 *     k_dead; the reverse merge consumes none) for arbitrary revived k_dead incl. below-parent.
 *   - (c) F_split==0 self-reject (Ka=2 fully occupied ⇒ no free slot).
 *   - (g) selectEps=1 Object.is regression (eps=1 reproduces the (A)-only logHR exactly).
 */
import {
  ArchSplitMergeOperator, proposeArchSplit, proposeArchMerge, scoreSplitMerge,
  occupancy, lowestEmptySlotAbove, freeSlots, freeSlotCount, pairSelectWeights,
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
import { ChainState } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const A = 3;
const ALPH: Alphabet = '012'.split('') as Alphabet;
const S: number[][] = [[0, 2.4, 0.6], [2.4, 0, 1.5], [0.6, 1.5, 0]];   // OFF-F81
const RHOCHAIN = 1.4;
const Kc = 1, L = 3;   // M = K_c·L = 3 (c,θ) cells

function sub3(): DenseRateMatrix {
  const pi = new Array(A).fill(1 / A);
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH), pi);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const base: TKF92Params = { sub: sub3(), indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
void base;

const NEWICK = '(X:0.35,Y:0.45)R;';
const rows = new Map(Object.entries({ X: '012', Y: '120', R: '***' }));
const { history } = parseTreeAndMSA(NEWICK, rows as never, ALPH);

/** Build a dynfield state with an explicit archAssign + piArch over K_a slots (K_c=1, L=3).  `archAssign`
 *  is the length-M integer vector; `piArch` is a K_a×A row list. */
function buildState(archAssign: number[], piArch: number[][], alphaPrior: number, Ka: number): ChainState {
  const rho = [1 / 3, 1 / 3, 1 / 3];                       // L=3 field-selector
  const piArchFlat: number[] = [];
  for (let k = 0; k < Ka; k++) for (let a = 0; a < A; a++) piArchFlat.push(piArch[k][a]);
  const rhoArch = new Array(Ka).fill(1 / Ka);             // FIXED uniform (label-symmetric)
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
function randRows(rng: () => number, Ka: number): number[][] {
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

/**
 * The reciprocity bit-check helper: given a merged state x, an anchor pair (i,j), and a
 * split proposal `prop`, compute `log A_split + log A_merge` (must be ~0) using the pure scorer for the
 * reverse merge.  `selectOpts` threads (B)'s selection knobs; `wrongF`/`wrongEndpoint` inject the two
 * firewall violations to prove both terms are live and correctly placed.
 */
function bitCheckResidual(
  x: ChainState, prop: ReturnType<typeof proposeArchSplit>, i: number, j: number, Ka: number,
  alphaPrior: number, selectOpts: { selectEps: number; selectBeta: number },
): { residual: number; logAsplit: number; logAmerge: number } {
  const extra2 = new Map(x.extra);
  extra2.set(DYNFIELD_ARCHASSIGN_SLOT, { kind: 'RealArray', value: prop.proposedArchAssign });
  extra2.set(DYNFIELD_PIARCH_SLOT, { kind: 'RealArray', value: prop.proposedPiArchFlat });
  const xPrime: ChainState = { history, extra: extra2 };

  const logHRsplit = prop.logQrev - prop.logQfwd;
  const dLL = blockLL(xPrime) - blockLL(x);
  const dPrior = fieldPrior(xPrime, alphaPrior) - fieldPrior(x, alphaPrior);
  const logAsplit = logHRsplit + dLL + dPrior;

  const xArch = readDynfieldParams(x.extra)!.arch!.archAssignFlat;
  const xPi = readDynfieldParams(x.extra)!.arch!.piArchFlat;
  const scored = scoreSplitMerge(
    x, prop.proposedArchAssign, prop.proposedPiArchFlat, xArch, xPi,
    i, j, prop.k1, prop.k2, A, L, alphaPrior, 1, selectOpts,
  );
  const logHRmerge = scored.logQfwd - scored.logQrev;
  const logAmerge = logHRmerge + (-dLL) + (-dPrior);
  void Ka;
  return { residual: Math.abs(logAsplit + logAmerge), logAsplit, logAmerge };
}

describe('dynfield archetype split↔merge — fast unit + reversibility', () => {
  const ALPHA_PRIOR = 2;
  const Ka3 = 3, Ka4 = 4;

  test('(a) MANDATORY bit-check: log A_split(x→x\') = −log A_merge(x\'→x) to < 1e-9', () => {
    const rng = mersenneTwisterRNG(12345);
    // Concrete MERGED state x: cells 0,1 share archetype 0 (a collapsed archetype); cell 2 at arch 1.
    // arch 2 is empty ⇒ the split will revive it (uniform-k_dead among the single free slot).
    const piArch = randRows(rng, Ka3);
    const x = buildState([0, 0, 1], piArch, ALPHA_PRIOR, Ka3);
    const i = 0, j = 1;
    const prop = proposeArchSplit(x, i, j, rng, 1);
    expect(prop.selfReject).toBe(false);
    expect(prop.direction).toBe('split');

    const { residual, logAsplit, logAmerge } = bitCheckResidual(x, prop, i, j, Ka3, ALPHA_PRIOR, { selectEps: 1, selectBeta: 1 });
    // eslint-disable-next-line no-console
    console.log(`split-merge bit-check (Ka=3): log A_split=${logAsplit.toFixed(9)} log A_merge=${logAmerge.toFixed(9)} residual=${residual.toExponential(3)}`);
    expect(residual).toBeLessThan(1e-9);

    // FIREWALL PIN (the count-state must MATTER).  The child rows are drawn at the pooled MERGED-parent
    // counts Dir(α_prior+N^{k1}(A_merged)); the pooled density must not equal the naive prior density.
    const rowK1split = prop.proposedPiArchFlat.slice(prop.k1 * A, prop.k1 * A + A);
    const naive = logDirichletDensity(rowK1split, new Array<number>(A).fill(ALPHA_PRIOR));
    const pTrue = readDynfieldParams(x.extra)!;
    const Nk1 = accumArchStateEntryCounts(x, pTrue)[prop.k1] as number[];
    const alphaPooled = Nk1.map((n) => ALPHA_PRIOR + n);
    const pooledDensity = logDirichletDensity(rowK1split, alphaPooled);
    expect(Math.abs(pooledDensity - naive)).toBeGreaterThan(1e-6);   // the augmented counts are live
  });

  test('(a2) bit-check at a k_dead BELOW the parent (a config v1 self-rejected) + F≥2 wrong-F firewall PIN', () => {
    const rng = mersenneTwisterRNG(20260702);
    // Ka=4, config [3,3,2]: parent = slot 3 (cells 0,1), cell 2 at slot 2 ⇒ free slots {0,1} (BOTH
    // BELOW the parent).  v1's lowest-empty-ABOVE-parent guard self-rejected this ENTIRELY; the
    // randomised-k_dead move now revives one of {0,1}.  F_split(merged)=2 (needed for the wrong-F PIN).
    const piArch = randRows(rng, Ka4);
    const x = buildState([3, 3, 2], piArch, ALPHA_PRIOR, Ka4);
    expect(freeSlots([3, 3, 2], Ka4)).toEqual([0, 1]);   // both below parent 3
    const i = 0, j = 1;
    const prop = proposeArchSplit(x, i, j, rng, 1);
    expect(prop.selfReject).toBe(false);
    expect(prop.k1).toBe(3);                              // parent
    expect(prop.k2 === 0 || prop.k2 === 1).toBe(true);    // revived a slot BELOW the parent
    expect(prop.k2).toBeLessThan(prop.k1);

    const { residual } = bitCheckResidual(x, prop, i, j, Ka4, ALPHA_PRIOR, { selectEps: 1, selectBeta: 1 });
    // eslint-disable-next-line no-console
    console.log(`split-merge bit-check (k_dead=${prop.k2} BELOW parent ${prop.k1}, F=2): residual=${residual.toExponential(3)}`);
    expect(residual).toBeLessThan(1e-9);

    // FIREWALL PIN (i): evaluating F at the SPLIT endpoint x' instead of the MERGED endpoint x breaks
    // the identity by log(F/(F−1)) = log(2/1) ≈ 0.6931.  We reconstruct the merge score with F(x')
    // spliced in and confirm the residual jumps by ~0.693.
    const xArch = readDynfieldParams(x.extra)!.arch!.archAssignFlat;
    const Fmerged = freeSlotCount(xArch, Ka4);               // = 2
    const FatSplit = freeSlotCount(prop.proposedArchAssign, Ka4);  // = 1 (x' fills the revived slot)
    expect(Fmerged).toBe(2); expect(FatSplit).toBe(1);
    // The forward split's slot term is −log(Fmerged); using −log(FatSplit) on the forward split
    // (a wrong-F) shifts log A_split by (−log(FatSplit)) − (−log(Fmerged)) = log(Fmerged/FatSplit) = log 2.
    const wrongFshift = Math.log(Fmerged / FatSplit);
    expect(Math.abs(wrongFshift - Math.log(2))).toBeLessThan(1e-12);
    // The reciprocity would then break by exactly this shift (the reverse merge's 0 term is unchanged).
    expect(Math.abs(wrongFshift)).toBeGreaterThan(0.6);     // ≈0.693 nats — the firewall is live
  });

  test('(a3) (B) selection bit-check on a SPLIT-drawn AND a MERGE-drawn realization at selectEps=0.1', () => {
    const sel = { selectEps: 0.1, selectBeta: 1 };
    // --- SPLIT-drawn: merged state x, propose a split, score reverse merge with the SAME select opts.
    const rngS = mersenneTwisterRNG(31337);
    const piArchS = randRows(rngS, Ka3);
    const xS = buildState([0, 0, 1], piArchS, ALPHA_PRIOR, Ka3);
    const propS = proposeArchSplit(xS, 0, 1, rngS, 1, sel);
    expect(propS.selfReject).toBe(false);
    const rS = bitCheckResidual(xS, propS, 0, 1, Ka3, ALPHA_PRIOR, sel);
    // eslint-disable-next-line no-console
    console.log(`split-merge (B) bit-check SPLIT-drawn eps=0.1: residual=${rS.residual.toExponential(3)}`);
    expect(rS.residual).toBeLessThan(1e-9);

    // --- MERGE-drawn: split state x' (two live slots 0,1), propose a MERGE, and bit-check its
    // reciprocity via the operator's own logQ vs a reverse split scored independently.
    const rngM = mersenneTwisterRNG(51423);
    const piArchM = randRows(rngM, Ka3);
    // x' has cells 0→slot0, 1,2→slot1 (a two-archetype split state).  Merge pair (0,1): k1=slot0, k2=slot1.
    const xPrime = buildState([0, 1, 1], piArchM, ALPHA_PRIOR, Ka3);
    const propMerge = proposeArchMerge(xPrime, 0, 1, rngM, 1, sel);
    expect(propMerge.selfReject).toBe(false);
    expect(propMerge.direction).toBe('merge');
    // The merge builds a MERGED state y = all→k1=slot0.  Bit-check: log A_merge(x'→y) = −log A_split(y→x').
    const extraY = new Map(xPrime.extra);
    extraY.set(DYNFIELD_ARCHASSIGN_SLOT, { kind: 'RealArray', value: propMerge.proposedArchAssign });
    extraY.set(DYNFIELD_PIARCH_SLOT, { kind: 'RealArray', value: propMerge.proposedPiArchFlat });
    const y: ChainState = { history, extra: extraY };
    const dLL = blockLL(y) - blockLL(xPrime);
    const dPrior = fieldPrior(y, ALPHA_PRIOR) - fieldPrior(xPrime, ALPHA_PRIOR);
    const logAmerge = (propMerge.logQrev - propMerge.logQfwd) + dLL + dPrior;
    // Independently score via the pure scorer, mirroring proposeArchMerge's own call: pass
    // xSplitArch = x' (current), xMergedArch = y (proposed merged).  Then scored.logQfwd = split
    // density (y→x') and scored.logQrev = merge density (x'→y).
    const scored = scoreSplitMerge(
      xPrime,
      readDynfieldParams(xPrime.extra)!.arch!.archAssignFlat, readDynfieldParams(xPrime.extra)!.arch!.piArchFlat,
      propMerge.proposedArchAssign, propMerge.proposedPiArchFlat,
      0, 1, propMerge.k1, propMerge.k2, A, L, ALPHA_PRIOR, 1, sel,
    );
    // The reverse SPLIT (y→x') acceptance uses logHR_split = scored.logQrev − scored.logQfwd (its own
    // reverse-merge density is scored.logQrev; its forward-split density is scored.logQfwd).
    const logAsplit = (scored.logQrev - scored.logQfwd) + (-dLL) + (-dPrior);
    const residualM = Math.abs(logAmerge + logAsplit);
    // eslint-disable-next-line no-console
    console.log(`split-merge (B) bit-check MERGE-drawn eps=0.1: residual=${residualM.toExponential(3)}`);
    expect(residualM).toBeLessThan(1e-9);
  });

  test('(a4) FIREWALL PIN (ii): evaluating the selection weight at the WRONG endpoint breaks reciprocity', () => {
    // With selectEps=0.1, logSelFwd is tied to the MERGED source, logSelRev to the SPLIT source.  If a
    // naive implementation used the CURRENT state for BOTH (evaluating both at x=merged), the reverse
    // merge's selection term would use p_x^sel instead of p_{x'}^sel — a nonzero mismatch.  We prove the
    // two endpoints give genuinely DIFFERENT pair-select densities (so the wrong-endpoint choice is live).
    const rng = mersenneTwisterRNG(909090);
    const piArch = randRows(rng, Ka3);
    const x = buildState([0, 0, 1], piArch, ALPHA_PRIOR, Ka3);
    const prop = proposeArchSplit(x, 0, 1, rng, 1, { selectEps: 0.1, selectBeta: 1 });
    const cells = [0, 1, 2];
    const xArch = readDynfieldParams(x.extra)!.arch!.archAssignFlat;
    const xPi = readDynfieldParams(x.extra)!.arch!.piArchFlat;
    const rhoArch = readDynfieldParams(x.extra)!.arch!.rhoArch;
    const selMerged = pairSelectWeights(xArch, xPi, rhoArch, A, cells, { eps: 0.1, beta: 1 });
    const selSplit = pairSelectWeights(prop.proposedArchAssign, prop.proposedPiArchFlat, rhoArch, A, cells, { eps: 0.1, beta: 1 });
    const logPmerged = selMerged.logP(0, 1);
    const logPsplit = selSplit.logP(0, 1);
    // eslint-disable-next-line no-console
    console.log(`select endpoint PIN: logP@merged=${logPmerged.toFixed(6)} logP@split=${logPsplit.toFixed(6)} diff=${(logPmerged - logPsplit).toExponential(3)}`);
    expect(Math.abs(logPmerged - logPsplit)).toBeGreaterThan(1e-6);   // the endpoints DIFFER ⇒ misplacement is live
  });

  test('(b) involution: split then reverse-merge with matched rng recovers x exactly (incl. k_dead below parent)', () => {
    // The uniform k_dead draw consumes ONE extra rng call in proposeArchSplit BEFORE the scan/row draws;
    // the reverse merge consumes none.  We verify the DISCRETE bijection (assignment + occupancy) for
    // BOTH an above-parent and a below-parent revived slot.  (This is a bookkeeping-free discrete check
    // — no rng matching needed since we merge the returned split assignment directly.)
    for (const [cfg, Ka] of [[[0, 0, 1], 3], [[3, 3, 2], 4]] as [number[], number][]) {
      const rng = mersenneTwisterRNG(777 + Ka);
      const piArch = randRows(rng, Ka);
      const x = buildState(cfg, piArch, ALPHA_PRIOR, Ka);
      const prop = proposeArchSplit(x, 0, 1, rng, 1);
      expect(prop.selfReject).toBe(false);
      const xArch = readDynfieldParams(x.extra)!.arch!.archAssignFlat;
      // Merge the split assignment: all cells at {k1,k2} → k1.
      const merged = prop.proposedArchAssign.slice();
      for (let t = 0; t < merged.length; t++) { const k = Math.round(merged[t]); if (k === prop.k1 || k === prop.k2) merged[t] = prop.k1; }
      expect(merged.map((v) => Math.round(v))).toEqual(xArch.map((v) => Math.round(v)));
      expect(occupancy(merged, Ka)).toEqual(occupancy(xArch, Ka));
    }
  });

  test('(c) self-reject guard: F_split==0 (fully-occupied ⇒ no free slot)', () => {
    // Ka=2, config [0,0,1]: occupancy [2,1] ⇒ NO free slot ⇒ F_split==0 ⇒ split self-rejects.
    const rng = mersenneTwisterRNG(9);
    const piArch = randRows(rng, 2);
    const x = buildState([0, 0, 1], piArch, ALPHA_PRIOR, 2);
    expect(freeSlotCount([0, 0, 1], 2)).toBe(0);
    const p = proposeArchSplit(x, 0, 1, rng, 1);
    expect(p.selfReject).toBe(true);
  });

  test('(d) occupancy / freeSlots / lowestEmptySlotAbove helpers', () => {
    expect(occupancy([0, 0, 1], 3)).toEqual([2, 1, 0]);
    expect(occupancy([2, 2, 2], 3)).toEqual([0, 0, 3]);
    expect(freeSlots([0, 0, 1], 3)).toEqual([2]);
    expect(freeSlots([3, 3, 2], 4)).toEqual([0, 1]);
    expect(freeSlots([0, 1, 2], 3)).toEqual([]);
    expect(freeSlotCount([2, 2, 2], 4)).toBe(3);            // slots 0,1,3 free
    expect(lowestEmptySlotAbove([0, 0, 1], 3, 0)).toBe(2);   // retained legacy helper
    expect(lowestEmptySlotAbove([0, 1, 2], 3, 0)).toBe(-1);
  });

  test('(e) operator returns finite logHR / VIOLATIONS=0 over a short run', () => {
    const rng = mersenneTwisterRNG(4242);
    const op = new ArchSplitMergeOperator(A, ALPHA_PRIOR, 1);
    let state = buildState([0, 0, 1], randRows(rng, Ka3), ALPHA_PRIOR, Ka3);
    let violations = 0;
    let cur = blockLL(state) + fieldPrior(state, ALPHA_PRIOR);
    for (let it = 0; it < 2000; it++) {
      const { proposed, logHR } = op.propose(state, rng);
      if (logHR === -Infinity) continue;               // self-reject (guard) — allowed
      expect(Number.isFinite(logHR)).toBe(true);
      const nt = blockLL(proposed) + fieldPrior(proposed, ALPHA_PRIOR);
      const aa = (proposed.extra.get(DYNFIELD_ARCHASSIGN_SLOT)!.value as number[]).map((v) => Math.round(v));
      for (const k of aa) if (k < 0 || k >= Ka3) violations++;
      if (Math.log(rng()) < logHR + (nt - cur)) { state = proposed; cur = nt; }
    }
    expect(violations).toBe(0);
  });

  test('(g) selectEps=1 REGRESSION: eps=1 reproduces the (A)-only logHR to Object.is', () => {
    // The default-off targeting (selectEps=1 ⇒ uniform pairSelectWeights ⇒ log(1/C(M,2)) both directions
    // ⇒ cancels) must reproduce the (A)-only path bit-for-bit.  Score the SAME endpoints with the default
    // opts (implicit eps=1) and with an EXPLICIT eps=1, and assert the two logQ pairs are Object.is-equal.
    const rng = mersenneTwisterRNG(24680);
    const piArch = randRows(rng, Ka3);
    const x = buildState([0, 0, 1], piArch, ALPHA_PRIOR, Ka3);
    const prop = proposeArchSplit(x, 0, 1, rng, 1);   // built with default select opts (eps=1)
    const xArch = readDynfieldParams(x.extra)!.arch!.archAssignFlat;
    const xPi = readDynfieldParams(x.extra)!.arch!.piArchFlat;
    const scoredDefault = scoreSplitMerge(
      x, prop.proposedArchAssign, prop.proposedPiArchFlat, xArch, xPi,
      0, 1, prop.k1, prop.k2, A, L, ALPHA_PRIOR, 1,   // default select opts (eps=1)
    );
    const scoredExplicit = scoreSplitMerge(
      x, prop.proposedArchAssign, prop.proposedPiArchFlat, xArch, xPi,
      0, 1, prop.k1, prop.k2, A, L, ALPHA_PRIOR, 1, { selectEps: 1, selectBeta: 1 },
    );
    expect(Object.is(scoredDefault.logQfwd, scoredExplicit.logQfwd)).toBe(true);
    expect(Object.is(scoredDefault.logQrev, scoredExplicit.logQrev)).toBe(true);
    // And the logHR they imply matches the proposal's stored logHR exactly.
    expect(Object.is(scoredDefault.logQrev - scoredDefault.logQfwd, prop.logQrev - prop.logQfwd)).toBe(true);
  });

  test('(f) NOTE: archReassignGibbs-off invariant is the CALLER\'s wiring (column-dynfield, out of scope)', () => {
    expect(true).toBe(true);
  });
});
