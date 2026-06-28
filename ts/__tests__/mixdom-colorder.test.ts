/**
 * MixDom canonical column order composer (`ts/substmodels/mixdom-colorder.ts`,
 * `\secref{mixdom-colorder}`).  The decisive property (Ian's DIDDD/DDDID): the within-gap ψ ordering
 * places an inserted column on a chosen side of a concurrent deletion, so ψ drives the column order
 * (and hence which domain an inserted column lands in).  Also checks: the column SET equals BuildMSA's
 * (order is the only thing ψ changes), and the order is invariant under newick sibling-swap (the
 * leaf-label cross-branch tie-break is renumber/reorder-stable).
 */
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { Alphabet } from '../sequence';
import { GetTreeNodes, parseBranch, Anc, Desc } from '../tree';
import { MSAColumn } from '../msa';
import { BranchPaths } from '../mcmc';
import { MostProbableStatePath } from '../smide';
import { mixdomColumnOrder } from '../substmodels/mixdom-colorder';

// SMIDE: S=0 M=1 I=2 D=3 E=4 (const enum erased under swc).
const S = 0, M = 1, I = 2, D = 3, E = 4;
const bin: Alphabet = ['0', '1'];

/** Per-column set of present node NAMES, as the order signature. */
function orderSig(history: History, cols: MSAColumn[]): string[] {
  const nm = history.nodeName.nodeToName;
  return cols.map((c) => [...c.keys()].map((n) => nm.get(n)!).sort().join(''));
}

/** Deterministic ψ seed = MostProbableStatePath per branch (the order BuildMSA itself uses), so a test
 *  isolates the leaf-label cross-branch tie-break from within-gap ψ differences. */
function deterministicOrdering(history: History): BranchPaths {
  const bp = new BranchPaths();
  const root = Math.max(...GetTreeNodes(history.tree));
  for (const key of history.tree) {
    const br = parseBranch(key);
    const m = Anc(br, root, history.tree), n = Desc(br, root, history.tree);
    bp.set(m, n, MostProbableStatePath(history.pairwise.get(m, n)!, history.seqLen.get(m)!, history.seqLen.get(n)!));
  }
  return bp;
}

describe('mixdomColumnOrder — ψ drives the within-gap column order', () => {
  // (A,B)R with a mixed gap on R→A: R's 2nd residue (matched to B) is deleted in A, and A inserts a
  // residue of its own.  The order of {R,B} (deletion column) vs {A} (insertion column) is ψ's choice.
  const seqs = new Map([['A', '0-1'], ['B', '01-'], ['R', '01-']]);
  const { history } = parseTreeAndMSA('(A:0.3,B:0.4)R;', seqs as never, bin);
  const R = history.nodeName.nameToNode.get('R')!;
  const A = history.nodeName.nameToNode.get('A')!;
  const Bn = history.nodeName.nameToNode.get('B')!;

  const orderingWith = (raPath: number[]): BranchPaths => {
    const bp = new BranchPaths();
    bp.set(R, A, raPath);          // R→A
    bp.set(R, Bn, [S, M, M, E]);   // R→B: both residues matched
    return bp;
  };

  test('D-before-I puts the A-insertion AFTER the {R,B} deletion column', () => {
    const cols = mixdomColumnOrder(history, orderingWith([S, M, D, I, E]));
    expect(orderSig(history, cols)).toEqual(['ABR', 'BR', 'A']);
  });

  test('I-before-D puts the A-insertion BEFORE the {R,B} deletion column', () => {
    const cols = mixdomColumnOrder(history, orderingWith([S, M, I, D, E]));
    expect(orderSig(history, cols)).toEqual(['ABR', 'A', 'BR']);
  });

  test('column SET is identical to BuildMSA (only the order differs)', () => {
    const setOf = (cols: MSAColumn[]) => new Set(orderSig(history, cols));
    const built = setOf(BuildMSA(history));
    expect(setOf(mixdomColumnOrder(history, orderingWith([S, M, D, I, E])))).toEqual(built);
    expect(setOf(mixdomColumnOrder(history, orderingWith([S, M, I, D, E])))).toEqual(built);
  });
});

describe('mixdomColumnOrder — cross-branch tie-break is leaf-label-stable', () => {
  // Two concurrent leaf insertions (A-only at col1, B-only at col2) under sibling A,B of P; their
  // relative order is the cross-branch freedom, resolved by least-leaf-label preorder (A before B).
  // Building the SAME rooted topology from a sibling-swapped newick (different node numbering / Set
  // order) must give the SAME column order.
  const rows = new Map([['A', '01-'], ['B', '0-1'], ['C', '0--'], ['P', '0--'], ['R', '0--']]);
  const h1 = parseTreeAndMSA('((A:0.2,B:0.2)P:0.2,C:0.3)R;', rows as never, bin).history;
  const h2 = parseTreeAndMSA('(C:0.3,(B:0.2,A:0.2)P:0.2)R;', rows as never, bin).history;

  test('sibling-swapped newick gives the identical column order (A-insertion before B-insertion)', () => {
    const c1 = orderSig(h1, mixdomColumnOrder(h1, deterministicOrdering(h1)));
    const c2 = orderSig(h2, mixdomColumnOrder(h2, deterministicOrdering(h2)));
    expect(c1).toEqual(c2);
    expect(c1).toEqual(['ABCPR', 'A', 'B']);
  });
});
