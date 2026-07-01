/**
 * F2.9 — Gibbs-invariance / exactness gate for the WIRED ancestral-sequence move.
 *
 * `ts/ancestral.ts`'s `sampleAncestralColumn` is already validated against the exact
 * brute-force posterior (`ancestral.test.ts`).  THIS test validates the WIRING: the
 * `resampleAncestral` Gibbs operator + the `'ancestral.sequences'` slot round-trip
 * (including the codec serialize/deserialize) + `sampleInitial` reproduce that exact
 * per-column ancestral posterior.  Because the draw is exact, a SINGLE application of
 * the operator from ANY state yields the posterior; we aggregate over many seeds and
 * assert the empirical internal-residue marginal == the exact posterior to sampling
 * tolerance (a proof the slot path preserves the exact conditional).
 *
 * Also checks the `onHistoryProposed` reconcile is a full exact redraw (its slot is
 * distributed as the exact conditional too), the `historyWithAncestralSeqs` view is
 * length-consistent with the alignment, and the term contributes 0 to the additive
 * target (the residues are read only by the summed-out likelihood factors).
 */
import * as fs from 'fs';
import * as path from 'path';
import * as math from 'mathjs';
import { parseTreeAndMSA, BuildMSA, parseStockholm, suppressDegree2Nodes } from '../history';
import { ColumnResidues } from '../msa';
import { makeBranchKey, GetTreeNodes, degree } from '../tree';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { seededRNG } from '../rng';
import { TKF92Params } from '../tkf';
import {
  ChainState, StateSlot, getSlotCodec,
} from '../priors';
import {
  ancestralSequencesTerm, ANCESTRAL_SEQS_SLOT, ANCESTRAL_SEQS_KIND,
  ancestralSeqsFromExtra, historyWithAncestralSeqs, canonicalRoot,
} from '../ancestral-sampling';
import { tkf92IdentityAncestralTarget } from '../summed-out-examples';
import { runMCMC } from '../mcmc-runner';

const A = 4;
const ALPH = '0123'.split('') as Alphabet;
const pi = [0.4, 0.3, 0.2, 0.1];
function revQ(): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH), pi);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Q.setRate(i, j, 1.3 * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}

describe('F2.9 wired ancestral-sequence Gibbs move (slot + operator + reconcile)', () => {
  const Q = revQ();
  // R → {A, I → {B, C}}; observed leaves A=0, B=3, C=1 (a single MSA column, all present).
  const { history } = parseTreeAndMSA(
    '((B:0.5,C:0.4)I:0.3,A:0.6)R;',
    new Map(Object.entries({ A: '0', B: '3', C: '1', I: '*', R: '*' })) as never, ALPH,
  );
  const R = history.nodeName!.nameToNode.get('R')!, I = history.nodeName!.nameToNode.get('I')!;
  const A_n = history.nodeName!.nameToNode.get('A')!, B_n = history.nodeName!.nameToNode.get('B')!,
    C_n = history.nodeName!.nameToNode.get('C')!;

  const indel = { lambda: 0.01, mu: 0.011, r: 0.5 };
  const params: TKF92Params = { sub: Q, indel };
  const term = ancestralSequencesTerm(Q);
  const op = term.operators[0];

  // Exact P(r_I | data) ∝ Σ_{r_R} π(r_R)·P_RA(r_R,0)·P_RI(r_R,r_I)·P_IB(r_I,3)·P_IC(r_I,1).
  const Qd = (Q.getMatrix().toArray() as number[][]);
  const P = (t: number): number[][] => math.expm(math.matrix(Qd.map((row) => row.map((q) => q * t)))).toArray() as number[][];
  const bl = (a: number, b: number) => history.branchLength.get(makeBranchKey(a, b))!;
  const PRA = P(bl(R, A_n)), PRI = P(bl(R, I)), PIB = P(bl(I, B_n)), PIC = P(bl(I, C_n));
  const unnorm = new Array<number>(A).fill(0);
  for (let rI = 0; rI < A; rI++) {
    let sR = 0; for (let rR = 0; rR < A; rR++) sR += pi[rR] * PRA[rR][0] * PRI[rR][rI];
    unnorm[rI] = sR * PIB[rI][3] * PIC[rI][1];
  }
  const Z = unnorm.reduce((a, b) => a + b, 0);
  const exact = unnorm.map((u) => u / Z);

  /** Read internal-node I's residue at column 0 from an `extra` after a round-trip
   *  through the slot CODEC (serialize→deserialize) — proving the whole persisted
   *  state path preserves the draw, not just the in-memory operator return. */
  function readIroundtrip(extra: Map<string, StateSlot>): number {
    const slot = extra.get(ANCESTRAL_SEQS_SLOT)!;
    const codec = getSlotCodec(slot.kind);
    const roundtripped = codec.deserialize(codec.serialize(slot.value));
    const m = roundtripped as Map<number, number[]>;
    return m.get(I)![0];
  }

  test('the operator is a kind:gibbs op on the ancestral.sequences slot', () => {
    expect(op.kind).toBe('gibbs');
    expect(op.name).toBe('resampleAncestral');
    expect(term.stateSchema).toEqual([{ slotName: ANCESTRAL_SEQS_SLOT, kind: ANCESTRAL_SEQS_KIND }]);
    expect(term.logProb({ history, extra: new Map() })).toBe(0);
    expect(term.realignDecoupledFactors).toBeUndefined();   // base term; the CLI assembly adds it
  });

  test('operator draw matches the exact per-column ancestral posterior (Gibbs-invariance gate)', () => {
    const rng = seededRNG(20260630);
    const N = 40000;
    const count = new Array<number>(A).fill(0);
    // Start from an ARBITRARY state (empty slot); the exact-conditional draw makes a
    // single application land on the posterior regardless of the start.
    const start: ChainState = { history, extra: new Map() };
    for (let s = 0; s < N; s++) {
      const { proposed } = op.propose(start, rng, params);
      count[readIroundtrip(proposed.extra)]++;
    }
    let maxDev = 0;
    for (let r = 0; r < A; r++) maxDev = Math.max(maxDev, Math.abs(count[r] / N - exact[r]));
    // ~1/(2√N) ≈ 0.0025 sd per bin; 0.01 floor matches ancestral.test.ts.
    expect(maxDev).toBeLessThan(0.01);
  });

  test('sampleInitial seeds the slot from the same exact conditional', () => {
    const rng = seededRNG(777);
    const N = 40000;
    const count = new Array<number>(A).fill(0);
    for (let s = 0; s < N; s++) {
      const slots = term.sampleInitial(rng, { history, extra: new Map() });
      count[readIroundtrip(slots)]++;
    }
    let maxDev = 0;
    for (let r = 0; r < A; r++) maxDev = Math.max(maxDev, Math.abs(count[r] / N - exact[r]));
    expect(maxDev).toBeLessThan(0.01);
  });

  test('onHistoryProposed reconcile is an exact full redraw on the proposed history', () => {
    const rng = seededRNG(31337);
    const N = 40000;
    const count = new Array<number>(A).fill(0);
    // oldState carries a (deliberately wrong) all-zero slot; the reconcile must IGNORE
    // it and redraw the exact conditional on the proposed history (here == history).
    const wrong = new Map<number, number[]>([[R, [0]], [I, [0]]]);
    const oldState: ChainState = { history, extra: new Map([[ANCESTRAL_SEQS_SLOT, { kind: ANCESTRAL_SEQS_KIND, value: wrong }]]) };
    for (let s = 0; s < N; s++) {
      const { extraPatch, logHR } = term.onHistoryProposed!(oldState, history, rng, undefined, params);
      expect(logHR).toBe(0);
      count[readIroundtrip(extraPatch)]++;
    }
    let maxDev = 0;
    for (let r = 0; r < A; r++) maxDev = Math.max(maxDev, Math.abs(count[r] / N - exact[r]));
    expect(maxDev).toBeLessThan(0.01);
  });

  test('historyWithAncestralSeqs is length-consistent with the alignment (present-column counts)', () => {
    const rng = seededRNG(5);
    const slots = term.sampleInitial(rng, { history, extra: new Map() });
    const extra = new Map(slots);
    const full = historyWithAncestralSeqs(history, extra);
    // Every internal node's ancestral residue array length == its present-column count (seqLen).
    for (const node of [R, I]) {
      expect(full.seqs.get(node)!.length).toBe(full.seqLen.get(node));
    }
    // Leaves are unchanged (still the observed residues).
    for (const [leaf, r] of [[A_n, 0], [B_n, 3], [C_n, 1]] as const) {
      expect(full.seqs.get(leaf)).toEqual([r]);
    }
    // The full view exposes ALL nodes; the raw history.seqs is leaves-only.
    expect(history.seqs.has(R)).toBe(false);
    expect(ancestralSeqsFromExtra(extra)!.has(R)).toBe(true);
  });

  test('canonicalRoot is max(node) (matches isValidHistory / the summed-out target)', () => {
    const all = [R, I, A_n, B_n, C_n];
    expect(canonicalRoot(history.tree)).toBe(Math.max(...all));
  });

  test('drawn internal sequences cover exactly the internal (non-leaf) nodes, one residue per present column', () => {
    const rng = seededRNG(9);
    const drawn = ancestralSeqsFromExtra(term.sampleInitial(rng, { history, extra: new Map() }))!;
    // Internal nodes R and I present; no leaf entries.
    expect(new Set(drawn.keys())).toEqual(new Set([R, I]));
    const nCols = BuildMSA(history).length;
    for (const [, seq] of drawn) expect(seq.length).toBeLessThanOrEqual(nCols);
    // Sanity: the fixture is a single fully-present column.
    void ColumnResidues;
  });
});

describe('F2.9 runner integration: the reconcile keeps the ancestral slot length-valid across alignment moves', () => {
  // A real multi-sequence chain with alignment moves ON: after ~200 iters, the
  // onHistoryProposed reconcile must have re-drawn the ancestral residues to match the
  // (changed) internal-node column counts of the FINAL history.  If the reconcile did
  // NOT fire, an internal node whose column count changed would carry a stale-length
  // residue array.  This proves realignDecoupledFactors activates the hook for the
  // alignment moves AND that the redraw is length-consistent.
  test('final ancestral slot lengths == final internal-node present-column counts', async () => {
    const model = JSON.parse(fs.readFileSync(path.resolve(__dirname, '__data__', 'lg.json'), 'utf-8'));
    const alph = (model.alphabet as string).split('') as Alphabet;
    const sub = denseRateMatrixFromJSON(model);
    const params: TKF92Params = { sub, indel: { lambda: model.insrate, mu: model.delrate + 0.001, r: 0.5 } };
    let { history } = parseStockholm(fs.readFileSync(path.resolve(__dirname, '__data__', 'test.stk'), 'utf-8'), alph, '-');
    history = suppressDegree2Nodes(history);
    const ancTerm = tkf92IdentityAncestralTarget(params, { alignAux: 'tkf92' });

    const result = await runMCMC(history, {
      seed: 7, numIterations: 200, params,
      // alignment + branch-length + ancestral-Gibbs only (topology disabled under this mode).
      moveWeights: { alignSubtree: 4, alignBranch: 3, alignNode: 3, treeScale: 1, branchSlide: 1 },
      priorTerms: [ancTerm],
    } as never);

    const finalHistory = result.finalHistory;
    const anc = ancestralSeqsFromExtra(result.finalExtra);
    expect(anc).toBeDefined();
    const internal = [...GetTreeNodes(finalHistory.tree)].filter((n) => degree(n, finalHistory.tree) > 1);
    expect(internal.length).toBeGreaterThan(0);
    for (const n of internal) {
      // The slot holds every internal node, and each length == the present-column count.
      expect(anc!.get(n)).toBeDefined();
      expect(anc!.get(n)!.length).toBe(finalHistory.seqLen.get(n));
    }
    // The full-seqs view is buildable + length-consistent (would throw on a stale slot).
    const full = historyWithAncestralSeqs(finalHistory, result.finalExtra);
    for (const n of internal) expect(full.seqs.get(n)!.length).toBe(full.seqLen.get(n));
    // The ancestral Gibbs operator actually ran.
    const ops = result.termOpAcceptanceCounts;
    expect(ops.get('summedOutTKF92Identity.resampleAncestral')?.proposed ?? 0).toBeGreaterThan(0);
  }, 60000);
});
