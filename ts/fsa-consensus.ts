/**
 * FSA-as-consensus: run the FSA sequence-annealing aligner (AMAP) on the
 * **empirical pairwise residue-alignment marginals implied by an MCMC trace**,
 * rather than on per-pair Forward-Backward posteriors.
 *
 * The warm-start init (`ts/fsa/`) feeds AMAP posteriors P(xᵢ ~ yⱼ) computed by
 * Forward-Backward on each selected sequence pair under the TKF92 pair HMM.  Here
 * we replace that source with the posterior the *sampler itself* induces: over the
 * K sampled alignments, P(xᵢ ~ yⱼ) is simply the fraction of samples in which
 * residue i of leaf x and residue j of leaf y share a column.  Annealing those
 * marginals yields a consensus MSA — an alternative to the column-DAG MEA
 * consensus (`decodeMEA`).  (Equivalently: "use FSA as a consensus on MCMC".)
 *
 * Input `samples` are MSAs over leaf ids 0..N−1 (already relabelled to the
 * canonical per-name leaf id, as the consensus-alignment CLI does); `seqLengths`
 * is the residue count per leaf.  Output matches {@link ConsensusResult} so the
 * same FASTA renderer is reused.
 */
import { MSA } from './msa';
import { Node } from './tree';
import { Real } from './mathutil';
import { sequenceAnnealing, PairPosterior } from './fsa/amap';
import { ConsensusResult } from './consensus';

export function fsaConsensusFromTrace(
  samples: MSA[],
  seqLengths: number[],
  opts?: { gapFactor?: Real; matchProbThreshold?: Real },
): ConsensusResult {
  const N = seqLengths.length;
  const K = samples.length;
  if (N === 0 || K === 0) return { consensus: [], columnReliabilities: [], meaScore: 0 };

  // Empirical pairwise co-alignment counts from the trace.  counts["i,j"] (i<j,
  // leaf ids) maps a 1-indexed residue-pair key "a,b" → # samples in which leaf-i
  // residue (a−1) and leaf-j residue (b−1) sit in the same column.
  const counts = new Map<string, Map<string, number>>();
  for (const msa of samples) {
    for (const col of msa) {
      // residues present in this column, sorted by leaf id so pairs are (i<j)
      const ents = Array.from(col.entries()).sort((x, y) => x[0] - y[0]);
      for (let a = 0; a < ents.length; a++) {
        const [i, pi] = ents[a];
        for (let b = a + 1; b < ents.length; b++) {
          const [j, pj] = ents[b];
          const pairKey = `${i},${j}`;
          let m = counts.get(pairKey);
          if (!m) { m = new Map(); counts.set(pairKey, m); }
          const rk = `${pi + 1},${pj + 1}`;          // amap uses 1-indexed residue keys
          m.set(rk, (m.get(rk) ?? 0) + 1);
        }
      }
    }
  }

  // Normalise to posteriors P(xᵢ ~ yⱼ) = count / K.
  const pairPosteriors = new Map<string, PairPosterior>();
  for (const [pairKey, m] of counts) {
    const [i, j] = pairKey.split(',').map(Number);
    const matches = new Map<string, Real>();
    for (const [rk, c] of m) matches.set(rk, c / K);
    pairPosteriors.set(pairKey, { Li: seqLengths[i], Lj: seqLengths[j], matches });
  }

  const annealed = sequenceAnnealing({
    seqLengths,
    pairPosteriors,
    gapFactor: opts?.gapFactor ?? 1.0,
    matchProbThreshold: opts?.matchProbThreshold ?? 0.01,
  });

  // colAssignments[i][k] = column of residue k of leaf i  →  MSAColumn[].
  const consensus: MSA = Array.from({ length: annealed.nCols }, () => new Map<Node, number>());
  for (let i = 0; i < annealed.colAssignments.length; i++) {
    const ca = annealed.colAssignments[i];
    for (let k = 0; k < ca.length; k++) consensus[ca[k]].set(i as Node, k);
  }

  // Per-column reliability: occupancy fraction (#residues / N).  Cosmetic — the
  // FASTA scoring uses only the alignment, not the reliabilities.
  const columnReliabilities = consensus.map(c => c.size / N);
  const meaScore = columnReliabilities.reduce((a, b) => a + b, 0);
  return { consensus, columnReliabilities, meaScore };
}
