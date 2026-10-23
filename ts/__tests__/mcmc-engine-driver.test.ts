/**
 * INC-O0d-2: `runMCMCViaEngine` (the direct-config Rust-engine driver) is equivalent to `runMCMC` while
 * the engine is still bit-identical (the pre-reordering baseline).  This proves the driver's marshalling +
 * reverse-deserialization are correct: same config+seed ⇒ the engine-driven chain's sampled histories,
 * thinned logL, and iteration count match `runMCMC`'s.  Once an INC-O3 throughput reordering moves the
 * engine off bit-identity, this driver is what the DB/SBC tests use to re-prove sampling correctness.
 */
import '../wasm/node-preload';
import { describe, test, expect } from '@jest/globals';
import { parseTreeAndMSA, serializeHistoryData, History } from '../history';
import { runMCMC } from '../mcmc-runner';
import { runMCMCViaEngine, engineBackendAvailable } from '../mcmc-engine-driver';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import type { TKF92Params } from '../tkf';

const DNA: Alphabet = ['A', 'C', 'G', 'T'];
function jc69(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(DNA));
  for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) { m.setRate(i, j, 1); m.setRate(j, i, 1); }
  m.setNegativeDiagonal();
  return m;
}
const NEWICK = '((A:0.3,B:0.4)X:0.2,(C:0.5,D:0.6)Y:0.25)Z;';
const ROWS: [string, string][] = [
  ['A', 'ACGTACGTAC'], ['B', 'ACGTTCGTAC'], ['C', 'ACGAACGTAC'], ['D', 'TCGTACGTAC'],
  ['X', '**********'], ['Y', '**********'], ['Z', '**********'],
];
const INDEL = { lambda: 0.08, mu: 0.1, r: 0.4 };

function qFlatAndPi(rm: DenseRateMatrix): { q: Float64Array; pi: Float64Array } {
  const A = rm.getSize();
  const arr = rm.getMatrix().toArray() as number[][];
  const q = new Float64Array(A * A);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = arr[i][j];
  return { q, pi: new Float64Array(rm.getEqmProbs()) };
}
function canon(h: History): string {
  const o = JSON.parse(serializeHistoryData(h)) as {
    edges: number[][]; branch_length: number[][]; seq_len: number[][]; seqs: [number, number[]][];
    pairwise: { lo: number; hi: number; pairs: number[][] }[];
  };
  o.edges.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
  o.branch_length.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
  o.pairwise.sort((a, b) => (a.lo - b.lo) || (a.hi - b.hi));
  o.seq_len.sort((a, b) => a[0] - b[0]);
  o.seqs.sort((a, b) => a[0] - b[0]);
  return JSON.stringify(o);
}

(engineBackendAvailable() ? describe : describe.skip)('INC-O0d-2: runMCMCViaEngine == runMCMC (pre-reordering baseline)', () => {
  test('sampled histories + thinned logL + iterations match runMCMC', async () => {
    const rm = jc69();
    const h0 = parseTreeAndMSA(NEWICK, new Map(ROWS), DNA).history;
    const base: TKF92Params = { sub: rm, indel: INDEL };
    const SEED = 777, N = 40;

    const ts = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: base,
      moveWeights: { treeScale: 1, branchSlide: 1, alignBranch: 1 },
      subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
      recordSampledHistories: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);

    const { q, pi } = qFlatAndPi(rm);
    const eng = runMCMCViaEngine(h0, {
      lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r, seed: SEED, n: N,
      w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 1,
      w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
      subtree_expansion_prob: 0.5, scale_bound: 0.1,
      indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
      has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
      has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
      thinning: 1, burn_in: 0,
    }, q, pi);

    expect(eng.iterations).toBe(ts.iterations);
    expect(eng.sampledHistories.length).toBe(ts.sampledHistories.length);
    let mismatches = 0;
    for (let i = 0; i < ts.sampledHistories.length; i++) {
      if (canon(eng.sampledHistories[i]) !== canon(ts.sampledHistories[i])) mismatches++;
    }
    let maxLLd = 0;
    for (let i = 0; i < Math.min(eng.logLikelihoodThinned.length, ts.logLikelihoodThinned.length); i++) {
      maxLLd = Math.max(maxLLd, Math.abs(eng.logLikelihoodThinned[i] - ts.logLikelihoodThinned[i]));
    }
    // eslint-disable-next-line no-console
    console.log(`[o0d-2 driver] iters=${eng.iterations} sampleMismatches=${mismatches} maxThinnedLLΔ=${maxLLd.toExponential(2)} acceptKeys=${[...eng.acceptanceRates.keys()].join(',')}`);
    expect(mismatches).toBe(0);
    expect(eng.logLikelihoodThinned.length).toBe(ts.logLikelihoodThinned.length);
    expect(maxLLd).toBe(0);                           // engine==TS bit-identical (pre-reordering)
    expect(eng.acceptanceRates.size).toBeGreaterThan(0);
    expect(canon(eng.finalHistory)).toBe(canon(ts.finalHistory));
  });
});
