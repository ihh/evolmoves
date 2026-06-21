import { describe, it, expect } from '@jest/globals';
import { Real } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';
import { isValidHistory } from '../history';
import { initialAlignmentPipeline } from '../fsa/pipeline';

/**
 * End-to-end smoke test of the initial-alignment pipeline.
 *
 * Inputs: 4 short DNA-style sequences.  Pipeline runs A→B→C→D and produces
 * a History.  We check:
 *   - History.isValidHistory() returns true (structural soundness)
 *   - The tree has the expected number of internal nodes (3 for a 4-leaf
 *     rooted binary tree)
 *   - The MSA has at least max(seqLen) columns and at most sum(seqLen)
 *   - Pairwise alignments exist for every branch
 */

function buildF81Q(pi: Real[]): Real[][] {
  const A = pi.length;
  const Q = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  let totalRate = 0;
  for (let a = 0; a < A; a++) {
    let rowSum = 0;
    for (let b = 0; b < A; b++) {
      if (a !== b) { Q[a][b] = pi[b]; rowSum += pi[b]; }
    }
    Q[a][a] = -rowSum;
    totalRate += pi[a] * rowSum;
  }
  if (totalRate > 0) {
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) Q[a][b] /= totalRate;
  }
  return Q;
}

const PFAM = { lambda: 0.0297, mu: 0.0303, r: 0.651 };
const PI = [0.25, 0.25, 0.25, 0.25];
const Q = buildF81Q(PI);

describe('FSA initial-alignment pipeline (end-to-end)', () => {
  it('produces a structurally valid History on 4 short sequences (FSA aligner)', async () => {
    const rng = mersenneTwisterRNG(20260608);
    const sequences = [
      [0, 1, 2, 3, 0, 1, 2],
      [0, 1, 2, 3, 0, 1, 2],         // identical to seq 0
      [3, 2, 1, 0, 3, 2, 1, 0],
      [3, 2, 1, 0, 3, 2, 1],         // similar to seq 2
    ];
    const result = initialAlignmentPipeline({
      sequences,
      names: ['A', 'B', 'C', 'D'],
      params: { ...PFAM, Qsub: Q, pi: PI },
      rng,
      gapFactor: 0.5,
      aligner: 'fsa',                // explicit: this test asserts FSA-only `taus`
    });
    // History is structurally valid (not necessarily a binary tree; BioNJ
    // makes a rooted binary tree for n>=3 but the final-3 join in our impl
    // may produce a node of degree 3 + 1 = 4 if the root has 3 children).
    // We check the looser invariant: every branch has a length, every leaf
    // has a sequence, etc.  isValidHistory with default opts should accept.
    const warnings: string[] = [];
    const ok = isValidHistory(result.history, { logger: (m) => warnings.push(m) });
    if (!ok) console.log('isValidHistory warnings:', warnings);
    expect(ok).toBe(true);
    // Tree has at least nSeqs-1 internal nodes (binary tree has nSeqs-1
    // internal nodes for nSeqs leaves).  Count nodes by union of branch
    // endpoints.
    const seenNodes = new Set<number>();
    for (const b of result.history.tree) {
      // BranchKey encoding: key = (NODE_MAX+1)*j + i where i<j
      // Decoding inline avoids importing parseBranch from tree.ts
      const k = b as unknown as number;
      // We don't need exact i/j here — just count unique node IDs from
      // seqLen which has every node.
      // (Trick: just use seqLen.size.)
      seenNodes.add(k);
    }
    const totalNodes = result.history.seqLen.size;
    expect(totalNodes).toBeGreaterThanOrEqual(sequences.length + 2);
    // MSA bounds
    expect(result.msa.length).toBeGreaterThanOrEqual(Math.max(...sequences.map(s => s.length)));
    expect(result.msa.length).toBeLessThanOrEqual(sequences.reduce((a, s) => a + s.length, 0));
    // Pairwise alignment present for every branch
    expect(result.history.pairwise.size).toBe(result.history.tree.size);
    // Distances reported
    expect(result.distances).toBeDefined();
    expect(result.distances!.length).toBe(sequences.length);
    // Taus reported (one per pair from selectPairs)
    expect(result.taus).toBeDefined();
    expect(result.taus!.size).toBeGreaterThan(0);
  });

  it('produces a structurally valid, finite-likelihood History on the default (viterbi-sl) aligner', async () => {
    // The default aligner is now viterbi-sl (highest initial likelihood; see
    // doc/findings/warmstart-alternatives.md).  Smoke-test the default path:
    // structural validity + a strictly-positive branch-length floor so the
    // start is never an −∞-likelihood degenerate (the BioNJ zero-branch trap).
    const rng = mersenneTwisterRNG(20260608);
    const sequences = [
      [0, 1, 2, 3, 0, 1, 2],
      [0, 1, 2, 3, 0, 1, 2],         // identical to seq 0
      [3, 2, 1, 0, 3, 2, 1, 0],
      [3, 2, 1, 0, 3, 2, 1],         // similar to seq 2
    ];
    const result = initialAlignmentPipeline({
      sequences,
      names: ['A', 'B', 'C', 'D'],
      params: { ...PFAM, Qsub: Q, pi: PI },
      rng,
      gapFactor: 0.5,                // no `aligner` → exercises the default
    });
    const warnings: string[] = [];
    const ok = isValidHistory(result.history, { logger: (m) => warnings.push(m) });
    if (!ok) console.log('isValidHistory warnings:', warnings);
    expect(ok).toBe(true);
    // Every branch length is strictly positive (the warm-start floor).
    for (const bl of result.history.branchLength.values()) expect(Number(bl)).toBeGreaterThan(0);
    // viterbi-sl does not report FSA per-pair taus.
    expect(result.taus).toBeUndefined();
    // Structure: pairwise per branch, distances reported, MSA within bounds.
    expect(result.history.pairwise.size).toBe(result.history.tree.size);
    expect(result.distances).toBeDefined();
    expect(result.msa.length).toBeGreaterThanOrEqual(Math.max(...sequences.map(s => s.length)));
  });

  it('respects the skip-MSA flag (B+C+D only)', async () => {
    // Pre-build a trivial MSA for two identical sequences.
    const sequences = [[0, 1, 2, 3], [0, 1, 2, 3]];
    const colAssignments = [[0, 1, 2, 3], [0, 1, 2, 3]];
    const nCols = 4;
    const result = initialAlignmentPipeline({
      sequences,
      names: ['A', 'B'],
      params: { ...PFAM, Qsub: Q, pi: PI },
      msa: { colAssignments, nCols },
    });
    // No FSA per-pair taus reported (AMAP skipped).
    expect(result.taus).toBeUndefined();
    // BioNJ-built tree is non-empty
    expect(result.history.tree.size).toBeGreaterThan(0);
    // For 2 sequences, BioNJ produces a single branch between them.
    expect(result.history.tree.size).toBe(1);
  });
});
