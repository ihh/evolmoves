/**
 * F3.6(a) Lemey discrete-trait phylogeography (ts/phylogeo/trait-ctmc.ts).  FAST gates:
 *  (1) buildTraitRateMatrix is reversible (π_i Λ_ij = π_j Λ_ji), unit expected rate, rows sum 0;
 *  (2) the term's trait log-likelihood equals an INDEPENDENT brute-force Felsenstein over the tree;
 *  (3) the term composes (slots, finite logProb, operators) and the likelihood responds to params.
 * The param-move DB gate (chain vs IS-from-prior) is the heavier `_stat_trait_ctmc_db.test.ts`.
 */
import * as math from 'mathjs';
import {
  traitCTMCTerm, buildTraitRateMatrix, traitLogLikelihood, traitColumnAndResidues, sampleAncestralTrait,
  TRAIT_EXCH_SLOT, TRAIT_FREQ_SLOT, TRAIT_RATE_SLOT,
} from '../phylogeo/trait-ctmc';
import { parseTreeAndMSA } from '../history';
import { History } from '../history';
import { Node, makeBranchKey, GetTreeNodes } from '../tree';
import { Alphabet } from '../sequence';
import { ChainState, StateSlot, Operator } from '../priors';
import { seededRNG } from '../rng';
import { logDirichletDensity } from '../substmodels/gtr';
import { logGammaPdf } from '../substmodels/block-gibbs';

/** Drive `op` against an ANALYTIC log-target (no Felsenstein): an exact, fast detailed-balance
 *  check of the move's Hastings ratio — a correct MH move leaves ANY target invariant. */
function dbMean(op: Operator, hist: ChainState['history'], init: Map<string, StateSlot>,
                logTarget: (e: Map<string, StateSlot>) => number, readX: (e: Map<string, StateSlot>) => number,
                N: number, seed: number): number {
  let extra = new Map(init);
  let cur = logTarget(extra);
  const rng = seededRNG(seed);
  let sum = 0, cnt = 0; const burn = Math.floor(N / 6);
  for (let i = 0; i < N; i++) {
    const { proposed, logHR } = op.propose({ history: hist, extra }, rng);
    const nt = logTarget(proposed.extra);
    if (Math.log(rng()) < logHR + (nt - cur)) { extra = proposed.extra; cur = nt; }
    if (i >= burn) { sum += readX(extra); cnt++; }
  }
  return sum / cnt;
}

const ALPH = '01' .split('') as Alphabet;
// 3-leaf fixture (R → {A, I → {B, C}}); the MSA is irrelevant to the trait CTMC (it builds its own
// one-column trait alignment), so a trivial single-column MSA suffices.
function fixture(): { history: History; A: Node; B: Node; C: Node; R: Node; I: Node } {
  const { history } = parseTreeAndMSA('((B:0.5,C:0.4)I:0.3,A:0.6)R;', new Map(Object.entries({ A: '0', B: '1', C: '0', I: '*', R: '*' })) as never, ALPH);
  const nm = history.nodeName!.nameToNode;
  const A = nm.get('A')!, B = nm.get('B')!, C = nm.get('C')!, R = nm.get('R')!, I = nm.get('I')!;
  return { history, A, B, C, R, I };
}

const STATES = ['s0', 's1', 's2'];      // D = 3 trait states
const D = STATES.length;

describe('Lemey trait CTMC', () => {
  const exch = [0.2, 0.5, 0.3];          // length D(D−1)/2 = 3, on the simplex
  const freq = [0.5, 0.3, 0.2];
  const Q = buildTraitRateMatrix(STATES, exch, freq);

  test('(1) buildTraitRateMatrix is reversible, unit-rate, rows sum to 0', () => {
    const m = Q.getMatrix().toArray() as number[][];
    for (let i = 0; i < D; i++) {
      let row = 0; for (let j = 0; j < D; j++) row += m[i][j];
      expect(Math.abs(row)).toBeLessThan(1e-9);                              // rows sum 0
      for (let j = 0; j < D; j++) if (i !== j) expect(Math.abs(freq[i] * m[i][j] - freq[j] * m[j][i])).toBeLessThan(1e-9);   // reversible
    }
    let rate = 0; for (let i = 0; i < D; i++) rate += freq[i] * (-m[i][i]);
    expect(Math.abs(rate - 1)).toBeLessThan(1e-9);                          // unit expected rate
  });

  test('(2) term trait log-likelihood == brute-force Felsenstein over the tree', () => {
    const { history, A, B, C, R, I } = fixture();
    const traits = new Map<Node, string>([[A, 's0'], [B, 's1'], [C, 's2']]);
    const h2: History = { ...history, leafAnnotations: new Map([['phylogeography.deme', traits as Map<Node, unknown>]]) };
    const rate = 1.3;
    const ll = traitLogLikelihood(h2, 'phylogeography.deme', STATES, exch, freq, rate);

    // brute force: Σ_{rR,rI} π(rR)·P_RA(rR,A)·P_RI(rR,rI)·P_IB(rI,B)·P_IC(rI,C), branch lengths × rate.
    const Qd = Q.getMatrix().toArray() as number[][];
    const P = (t: number): number[][] => math.expm(math.matrix(Qd.map((row) => row.map((q) => q * t * rate)))).toArray() as number[][];
    const bl = (a: number, b: number) => history.branchLength.get(makeBranchKey(a, b))!;
    const PRA = P(bl(R, A)), PRI = P(bl(R, I)), PIB = P(bl(I, B)), PIC = P(bl(I, C));
    const tA = 0, tB = 1, tC = 2;
    let Z = 0;
    for (let rR = 0; rR < D; rR++) for (let rI = 0; rI < D; rI++) {
      Z += freq[rR] * PRA[rR][tA] * PRI[rR][rI] * PIB[rI][tB] * PIC[rI][tC];
    }
    expect(ll).toBeCloseTo(Math.log(Z), 8);
  });

  test('(3) the term composes (slots, finite logProb, operators) + likelihood moves with params', () => {
    const { history, A, B, C } = fixture();
    const traits = new Map<Node, string>([[A, 's0'], [B, 's1'], [C, 's2']]);
    const h2: History = { ...history, leafAnnotations: new Map([['phylogeography.deme', traits as Map<Node, unknown>]]) };
    const term = traitCTMCTerm({ states: STATES });
    expect(term.stateSchema!.map((s) => s.slotName).sort()).toEqual([TRAIT_EXCH_SLOT, TRAIT_FREQ_SLOT, TRAIT_RATE_SLOT].sort());
    expect(term.operators!.map((o) => o.name).sort()).toEqual(['trait.exchMove', 'trait.freqMove', 'trait.rateSlide']);
    const extra = term.sampleInitial!(seededRNG(1), { history: h2, extra: new Map() });
    expect(Number.isFinite(term.logProb({ history: h2, extra }))).toBe(true);
    // doubling the rate changes the likelihood.
    const e2 = new Map(extra); e2.set(TRAIT_RATE_SLOT, { kind: 'RealArray', value: [2] });
    expect(term.logProb({ history: h2, extra })).not.toBeCloseTo(term.logProb({ history: h2, extra: e2 }), 4);
    // present-set + residue mapping: the column spans the WHOLE tree (5 nodes), only the 3 leaves
    // are OBSERVED (in residues).
    const { col, residues } = traitColumnAndResidues(h2, 'phylogeography.deme', STATES);
    expect(col.size).toBe([...GetTreeNodes(h2.tree)].length);
    expect(residues.size).toBe(3);
    expect(residues.get(A)).toBe(0); expect(residues.get(B)).toBe(1); expect(residues.get(C)).toBe(2);
  });

  // (4) DETAILED BALANCE: each param move leaves an ANALYTIC target invariant (no Felsenstein) —
  // the exact, fast Hastings check.  A wrong Jacobian shifts the sampled mean off the analytic mean.
  test('(4) param moves leave analytic targets invariant (DB)', () => {
    const { history } = fixture();
    const traits = new Map<Node, string>([[history.nodeName!.nameToNode.get('A')!, 's0']]);
    const h2: History = { ...history, leafAnnotations: new Map([['phylogeography.deme', traits as Map<Node, unknown>]]) };
    const term = traitCTMCTerm({ states: STATES, exchKappa: 30, freqKappa: 30, rateSigma: 0.5 });
    const init = term.sampleInitial!(seededRNG(2), { history: h2, extra: new Map() });
    const rateOp = term.operators!.find((o) => o.name === 'trait.rateSlide')!;
    const exchOp = term.operators!.find((o) => o.name === 'trait.exchMove')!;
    const freqOp = term.operators!.find((o) => o.name === 'trait.freqMove')!;
    // rate ↔ Gamma(3,2): mean → 1.5.
    const mRate = dbMean(rateOp, h2, init,
      (e) => logGammaPdf((e.get(TRAIT_RATE_SLOT)!.value as number[])[0], 3, 2),
      (e) => (e.get(TRAIT_RATE_SLOT)!.value as number[])[0], 80000, 11);
    expect(Math.abs(mRate - 1.5)).toBeLessThan(0.03);
    // exch ↔ Dirichlet([2,3,4]) (D=3 ⇒ 3 exch): mean[0] → 2/9.
    const mExch = dbMean(exchOp, h2, init,
      (e) => logDirichletDensity(e.get(TRAIT_EXCH_SLOT)!.value as number[], [2, 3, 4]),
      (e) => (e.get(TRAIT_EXCH_SLOT)!.value as number[])[0], 100000, 22);
    expect(Math.abs(mExch - 2 / 9)).toBeLessThan(0.012);
    // freq ↔ Dirichlet([3,2,1]): mean[0] → 3/6 = 0.5.
    const mFreq = dbMean(freqOp, h2, init,
      (e) => logDirichletDensity(e.get(TRAIT_FREQ_SLOT)!.value as number[], [3, 2, 1]),
      (e) => (e.get(TRAIT_FREQ_SLOT)!.value as number[])[0], 100000, 33);
    expect(Math.abs(mFreq - 0.5)).toBeLessThan(0.012);
  });

  test('(5) sampleAncestralTrait: leaves pinned + internal-node marginal matches brute force', () => {
    const { history, A, B, C, R, I } = fixture();
    const traits = new Map<Node, string>([[A, 's0'], [B, 's1'], [C, 's2']]);
    const h2: History = { ...history, leafAnnotations: new Map([['phylogeography.deme', traits as Map<Node, unknown>]]) };
    const rate = 1.1;
    // Exact P(r_I | data) ∝ [Σ_rR π(rR)·P_RA(rR,s0)·P_RI(rR,r_I)]·P_IB(r_I,s1)·P_IC(r_I,s2).
    const Qd = buildTraitRateMatrix(STATES, exch, freq).getMatrix().toArray() as number[][];
    const P = (t: number): number[][] => math.expm(math.matrix(Qd.map((r) => r.map((q) => q * t * rate)))).toArray() as number[][];
    const bl = (a: number, b: number) => history.branchLength.get(makeBranchKey(a, b))!;
    const PRA = P(bl(R, A)), PRI = P(bl(R, I)), PIB = P(bl(I, B)), PIC = P(bl(I, C));
    const un = new Array<number>(D).fill(0);
    for (let rI = 0; rI < D; rI++) { let sR = 0; for (let rR = 0; rR < D; rR++) sR += freq[rR] * PRA[rR][0] * PRI[rR][rI]; un[rI] = sR * PIB[rI][1] * PIC[rI][2]; }
    const Z = un.reduce((a, b) => a + b, 0); const exact = un.map((u) => u / Z);

    const rng = seededRNG(7777);
    const N = 30000; const count = new Array<number>(D).fill(0);   // 30k: bin SE ~0.0026 vs the 0.01 gate
    for (let s = 0; s < N; s++) {
      const drawn = sampleAncestralTrait(h2, 'phylogeography.deme', STATES, exch, freq, rate, rng);
      expect(drawn.get(A)).toBe('s0'); expect(drawn.get(B)).toBe('s1'); expect(drawn.get(C)).toBe('s2');   // leaves pinned
      count[STATES.indexOf(drawn.get(I)!)]++;
    }
    let maxDev = 0; for (let r = 0; r < D; r++) maxDev = Math.max(maxDev, Math.abs(count[r] / N - exact[r]));
    expect(maxDev).toBeLessThan(0.01);
  });
});
