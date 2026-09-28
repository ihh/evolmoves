/**
 * REGRESSION GUARD (KEEP): the engine's logSub/logIndel stay bit-identical to TS's computeLogSub/
 * computeLogIndel on EVOLVED + REALIGNED histories (not just the 3 static parity fixtures).  This is the
 * `logLHPrime` term the reattachMtm/pruneGraft weight is built from — proving it `0.00e+0` here isolates
 * the residual topology-move logHR ULP (~1e-14) to the MTM proposal machinery (the log_sum_exp over K
 * trial weights + per-trial proposal densities), NOT the substitute likelihood, so it cannot mask a
 * likelihood divergence.  Runs a short alignBranch+reattachMtm+treeScale+branchSlide chain (realigning ⇒
 * the sampled histories have different-column pairwise) and compares the two components on each sample.
 * Original localization write-up: doc/findings/rust-port-loghr-exact-zero-diagnosis-2026-09-26.md.
 */
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { parseTreeAndMSA } from '../history';
import { History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { computeLogSub, computeLogIndel } from '../mcmc';
import { tkf92ParamsFromState } from '../tkf';
import { runMCMC } from '../mcmc-runner';
import { exponentialBranchLengthPrior } from '../priors';
import { parseBranch } from '../tree';
import type { TKF92Params } from '../tkf';

const INDEL = { lambda: 0.03, mu: 0.035, r: 0.4 };

function dnaGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']), [0.3, 0.2, 0.25, 0.25]);
  const r: [number, number, number][] = [[0, 1, 0.30], [0, 2, 0.50], [0, 3, 0.20], [1, 2, 0.25], [1, 3, 0.45], [2, 3, 0.35]];
  const pi = [0.3, 0.2, 0.25, 0.25];
  for (const [i, j, e] of r) { m.setRate(i, j, e * pi[j]); m.setRate(j, i, e * pi[i]); }
  m.setNegativeDiagonal();
  return m;
}
const protAlpha = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha));
  for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) { const v = 0.02 + ((i * 31 + j * 17) % 50) / 100; m.setRate(i, j, v); m.setRate(j, i, v); }
  m.setNegativeDiagonal();
  return m;
}
function gappedDna(): History {
  return parseTreeAndMSA('((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;', new Map([
    ['A', 'ACG-TAC'], ['B', 'A-GTTAC'], ['C', 'ACGT-AC'], ['D', '-CGTAAC'],
  ]), ['A', 'C', 'G', 'T']).history;
}
function gappedProt(): History {
  return parseTreeAndMSA('(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;', new Map([
    ['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'], ['E', '-KVALSTIC'], ['F', 'MKVA-STIC'],
  ]), protAlpha).history;
}
function serializeHistory(h: History): string {
  const edges: number[][] = []; const branchLength: [number, number, number][] = [];
  const pairwise: { lo: number; hi: number; pairs: number[][] }[] = [];
  for (const bk of h.tree) {
    const [lo, hi] = parseBranch(bk); edges.push([lo, hi]); branchLength.push([lo, hi, h.branchLength.get(bk)!]);
    const al = h.pairwise.get(lo, hi); pairwise.push({ lo, hi, pairs: al ? al.getPairs().map(([x, y]) => [x, y]) : [] });
  }
  const seqLen: [number, number][] = []; for (const [n, l] of h.seqLen) seqLen.push([n, l]);
  const seqs: [number, number[]][] = []; for (const [n, s] of h.seqs) seqs.push([n, [...s]]);
  return JSON.stringify({ edges, branch_length: branchLength, seq_len: seqLen, seqs, pairwise });
}
function qFlatAndPi(m: DenseRateMatrix): { q: Float64Array; pi: Float64Array } {
  const A = m.getSize(); const arr = m.getMatrix().toArray() as number[][]; const q = new Float64Array(A * A);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = arr[i][j];
  return { q, pi: Float64Array.from(m.getEqmProbs()) };
}

const mod = getWasmModuleSync() as unknown as {
  engine_log_sub?: (j: string, q: Float64Array, pi: Float64Array, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
  engine_log_indel?: (j: string, l: number, m: number, r: number) => number;
  engine_log_sub_gamma?: (j: string, q: Float64Array, pi: Float64Array, alpha: number, k: number, pInv: number, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
} | null;

describe('DIAG — evolved-history logSub/logIndel component ULP', () => {
  if (!mod?.engine_log_sub || !mod?.engine_log_indel) { test.skip('WASM unavailable', () => {}); return; }
  const cases = [
    { name: 'DNA-4', hist: gappedDna, rm: dnaGtr },
    { name: 'protein-6', hist: gappedProt, rm: protGtr },
  ];
  for (const cse of cases) {
    test(`${cse.name}: components on evolved histories`, async () => {
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const { q, pi } = qFlatAndPi(rm);
      const evolved: History[] = [];
      await runMCMC(cse.hist(), {
        seed: 90210, numIterations: 60, params,
        // realigning moves ⇒ the sampled histories have REALIGNED (different-column) pairwise, exactly what
        // the reattach weight's logLHPrime is computed on.
        moveWeights: { alignBranch: 1, reattachMtm: 1, treeScale: 1, branchSlide: 1 },
        priorTerms: [exponentialBranchLengthPrior(10)],
        bandWidth: Infinity, thinning: 8, burnIn: 0, logScaleBound: 0.1,
        onSample: (h: History) => { evolved.push(h); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      let maxSub = 0, maxIndel = 0, argSub = -1, argIndel = -1, maxTotSeq = 0;
      let sampleSub = 0, sampleRust = 0, maxMix = 0, argMix = -1, mixTs = 0, mixRu = 0;
      // +Γ mixture logSub on the same evolved histories (source-A probe): alpha=0.5, K=4.
      const mixExtra = new Map<string, { kind: string; value: unknown }>([
        ['rates.gammaK', { kind: 'RealArray', value: [4] }],
        ['rates.gammaAlpha', { kind: 'RealArray', value: [0.5] }],
      ]);
      const mixSub = tkf92ParamsFromState(mixExtra, params).sub;
      evolved.forEach((h, idx) => {
        const hj = serializeHistory(h);
        const ts = computeLogSub(h, rm), ru = mod.engine_log_sub!(hj, q, pi, new Uint32Array(0), new Uint32Array(0));
        const dSub = Math.abs(ts - ru);
        const dIndel = Math.abs(computeLogIndel(h, params) - mod.engine_log_indel!(hj, INDEL.lambda, INDEL.mu, INDEL.r));
        if (dSub >= maxSub) { maxSub = dSub; argSub = idx; sampleSub = ts; sampleRust = ru; }
        if (dIndel > maxIndel) { maxIndel = dIndel; argIndel = idx; }
        // mixture logSub
        const mTs = computeLogSub(h, mixSub), mRu = mod.engine_log_sub_gamma!(hj, q, pi, 0.5, 4, 0, new Uint32Array(0), new Uint32Array(0));
        const dMix = Math.abs(mTs - mRu);
        if (dMix >= maxMix) { maxMix = dMix; argMix = idx; mixTs = mTs; mixRu = mRu; }
        let tot = 0; for (const [, l] of h.seqLen) tot += l; maxTotSeq = Math.max(maxTotSeq, tot);
      });
      // eslint-disable-next-line no-console
      console.log(`[diag ${cse.name}] evolvedStates=${evolved.length} maxTotSeqLen=${maxTotSeq} | logSub maxΔ=${maxSub.toExponential(2)} @${argSub} (TS=${sampleSub.toFixed(9)} Rust=${sampleRust.toFixed(9)}) | logIndel maxΔ=${maxIndel.toExponential(2)} @${argIndel} | +Γ logSub maxΔ=${maxMix.toExponential(2)} @${argMix} (TS=${mixTs.toFixed(12)} Rust=${mixRu.toFixed(12)})`);
      expect(evolved.length).toBeGreaterThan(0);
      expect(maxTotSeq).toBeGreaterThan(0);   // non-vacuous: real sequences scored
      // Bit-identity: the engine's logSub/logIndel EXACTLY equal TS's on every evolved+realigned history.
      expect(maxSub).toBe(0);
      expect(maxIndel).toBe(0);
    });
  }
});
