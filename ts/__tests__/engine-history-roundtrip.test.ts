/**
 * INC-O0d-1: the reverse history deserializer `historyFromRecord` (engine `HistoryRecord` JSON → TS
 * `History`) round-trips faithfully.  This is the new primitive the DB/SBC backend-switch needs — the
 * stat harness consumes `sampledHistories` as real `History` objects (for `stateKey`/`topologyKey`/flux),
 * but the engine only emits the serialized `HistoryRecord` form.
 *
 * Proof: drive BOTH `runMCMC` and `engine_run_mcmc_native` on a MATCHED base-TKF92 config (treeScale +
 * branchSlide + alignBranch — varies branch lengths, internal seq lengths, and pairwise alignments, the
 * hard parts of the reconstruction).  Since the engine chain is bit-identical to `runMCMC` (§N7), the two
 * tiers' per-sample histories are the SAME state; so `historyFromRecord(engine.sampled_histories[i])` must
 * canonically equal `runMCMC`'s `sampledHistories[i]`.  If the deserializer drops/mis-wires any field
 * (tree, branchLength, seqLen, seqs, pairwise) the canonical projections diverge.
 */
import '../wasm/node-preload';
import { describe, test, expect } from '@jest/globals';
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { parseTreeAndMSA, serializeHistoryData, historyFromRecord, History, EngineHistoryRecord } from '../history';
import { runMCMC } from '../mcmc-runner';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import type { TKF92Params } from '../tkf';

const mod = getWasmModuleSync() as unknown as {
  engine_run_mcmc_native?: (historyJson: string, q: Float64Array, pi: Float64Array, configJson: string) => string;
} | null;

const DNA: Alphabet = ['A', 'C', 'G', 'T'];
// A JC69-style reversible DNA generator (uniform exchange, uniform π) — unit-rate-normalised by the ctor.
function jc69(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(DNA));
  for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) { m.setRate(i, j, 1); m.setRate(j, i, 1); }
  m.setNegativeDiagonal();
  return m;
}
// A PROPER aligned MSA: internal nodes X/Y/Z carry `*`-placeholder rows aligned to the leaf columns, so
// every node is present in every column (the join-prune path the engine exercises).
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

/** Order-insensitive canonical projection of a History (the two tiers build their Sets/Maps in different
 *  orders, so compare by a sorted JSON, not the raw `serializeHistoryData` string). */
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

const ready = !!mod && typeof mod.engine_run_mcmc_native === 'function';
(ready ? describe : describe.skip)('INC-O0d-1: historyFromRecord round-trips the engine HistoryRecord', () => {
  test('engine sampled_histories + final_history reconstruct canonically == runMCMC (treeScale+branchSlide+alignBranch)', async () => {
    const rm = jc69();
    const h0 = parseTreeAndMSA(NEWICK, new Map(ROWS), DNA).history;
    const base: TKF92Params = { sub: rm, indel: INDEL };
    const SEED = 123, N = 30;

    const result = await runMCMC(h0, {
      seed: SEED,
      numIterations: N,
      params: base,
      moveWeights: { treeScale: 1, branchSlide: 1, alignBranch: 1 },
      subtreeExpansionProb: 0.5,
      bandWidth: Infinity,
      thinning: 1,
      burnIn: 0,
      logScaleBound: 0.1,
      recordSampledHistories: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);

    const { q, pi } = qFlatAndPi(rm);
    const cfg = {
      lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r, seed: SEED, n: N,
      w_tree_scale: 1, w_branch_slide: 1, w_align_branch: 1,
      w_align_node: 0, w_align_subtree: 0, w_prune_graft: 0, w_reattach_mtm: 0,
      subtree_expansion_prob: 0.5, scale_bound: 0.1,
      indel_prior_h: 0, w_indel_kappa: 0, w_indel_rate: 0, w_indel_r: 0, bl_prior_rate: 0,
      has_gamma: false, gamma_k: 0, w_gamma_alpha: 0, gamma_alpha_sigma: 0, gamma_alpha_prior_rate: 0,
      has_invariable: false, w_pinv: 0, p_inv_sigma: 0, beta_a: 0, beta_b: 0,
      record_trace: true, thinning: 1, burn_in: 0,
    };
    const out = JSON.parse(mod!.engine_run_mcmc_native!(serializeHistoryData(h0), q, pi, JSON.stringify(cfg))) as {
      sampled_histories: EngineHistoryRecord[];
      final_history: EngineHistoryRecord;
    } | { err: string };
    if ('err' in out) throw new Error(`engine returned error: ${out.err}`);

    expect(result.sampledHistories.length).toBe(N);
    expect(out.sampled_histories.length).toBe(result.sampledHistories.length);

    // Reconstruct each engine-emitted history and compare canonically to runMCMC's (engine==TS by §N7,
    // so a mismatch is a deserializer bug).
    let mismatches = 0, distinctStates = 0;
    const seen = new Set<string>();
    for (let i = 0; i < result.sampledHistories.length; i++) {
      const recon = historyFromRecord(out.sampled_histories[i], h0.nodeName);
      const cRecon = canon(recon);
      const cTs = canon(result.sampledHistories[i]);
      if (cRecon !== cTs) mismatches++;
      if (!seen.has(cTs)) { seen.add(cTs); distinctStates++; }
    }
    // Final history too.
    const finalRecon = canon(historyFromRecord(out.final_history, h0.nodeName));
    const finalMismatch = finalRecon !== canon(result.finalHistory) ? 1 : 0;

    // eslint-disable-next-line no-console
    console.log(`[o0d-1 roundtrip] N=${N} sampleMismatches=${mismatches} finalMismatch=${finalMismatch} distinctStates=${distinctStates}`);
    expect(mismatches).toBe(0);
    expect(finalMismatch).toBe(0);
    // Non-vacuity: the chain actually moved through >1 distinct state (bl/align varied), so the
    // reconstruction was exercised on non-trivial histories, not a frozen chain.
    expect(distinctStates).toBeGreaterThan(1);
  });
});
