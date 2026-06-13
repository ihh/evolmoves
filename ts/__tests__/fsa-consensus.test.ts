/**
 * FSA-on-trace consensus (`fsaConsensusFromTrace`) — basic correctness.
 *
 * Runs the FSA sequence-annealing aligner on the empirical pairwise residue
 * co-alignment marginals implied by a posterior trace, instead of per-pair
 * Forward-Backward.  These tests pin: a peaked (all-agree) trace anneals to the
 * agreed alignment, the output is always a valid MSA (every residue placed once,
 * ascending per sequence), and the decode is deterministic.
 */
import { fsaConsensusFromTrace } from '../fsa-consensus';
import { MSA, MSAColumn } from '../msa';
import { Node } from '../tree';

function col(o: Record<number, number>): MSAColumn {
  return new Map(Object.entries(o).map(([n, p]) => [parseInt(n, 10) as Node, p]));
}
function posPerLeaf(res: { consensus: MSA }, leaf: number): number[] {
  const out: number[] = [];
  for (const c of res.consensus) { const p = c.get(leaf as Node); if (p !== undefined) out.push(p); }
  return out;
}

describe('fsaConsensusFromTrace', () => {
  test('peaked 2-seq trace (all samples agree) anneals to the aligned consensus', () => {
    const aligned: MSA = [col({ 0: 0, 1: 0 }), col({ 0: 1, 1: 1 }), col({ 0: 2, 1: 2 })];
    const res = fsaConsensusFromTrace([aligned, aligned, aligned], [3, 3]);
    // valid MSA: every residue placed once, ascending per leaf
    expect(posPerLeaf(res, 0)).toEqual([0, 1, 2]);
    expect(posPerLeaf(res, 1)).toEqual([0, 1, 2]);
    // P=1 marginals → residue k of leaf 0 shares a column with residue k of leaf 1
    for (let k = 0; k < 3; k++) {
      const c = res.consensus.find(cc => cc.get(0 as Node) === k);
      expect(c?.get(1 as Node)).toBe(k);
    }
    expect(res.columnReliabilities.length).toBe(res.consensus.length);
  });

  test('output is a valid MSA on a mixed (disagreeing) trace', () => {
    const N = 4, L = 5;
    // three different valid alignments of the same 4 sequences of length 5
    const s1: MSA = []; for (let j = 0; j < L; j++) s1.push(col({ 0: j, 1: j, 2: j, 3: j }));
    const s2: MSA = []; for (let i = 0; i < N; i++) for (let j = 0; j < L; j++) s2.push(col({ [i]: j }));
    const s3: MSA = []; for (let j = 0; j < L; j++) s3.push(col({ 0: j, 1: j }));
    for (let j = 0; j < L; j++) s3.push(col({ 2: j, 3: j }));
    const res = fsaConsensusFromTrace([s1, s2, s3], [L, L, L, L]);
    for (let i = 0; i < N; i++) expect(posPerLeaf(res, i)).toEqual([0, 1, 2, 3, 4]);
  });

  test('deterministic (same trace → identical consensus)', () => {
    const m: MSA = [col({ 0: 0, 1: 0 }), col({ 0: 1 }), col({ 1: 1 })];
    const key = (r: { consensus: MSA }) =>
      r.consensus.map(c => [...c.entries()].sort((x, y) => x[0] - y[0]).map(([n, p]) => `${n}:${p}`).join('|')).join(',');
    expect(key(fsaConsensusFromTrace([m, m], [2, 2]))).toBe(key(fsaConsensusFromTrace([m, m], [2, 2])));
  });
});
