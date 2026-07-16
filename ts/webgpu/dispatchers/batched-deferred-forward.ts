/**
 * M3b Phase B — the WASM/GPU batched pendant Forward for the deferred reattachment move
 * (\secref{deferredpendant}).  A {@link BatchForwardImpl} that computes the N candidates' pendant
 * marginals `getLogForward` in ONE batched linear-space dispatch (reusing the inc-5
 * `smideForwardScalarBatchedWebGPU`), instead of the TS-reference loop.
 *
 * The descendant `seqx` (the pruned subtree x) is SHARED across all N candidates; only the ancestor
 * `seqm` (the midpoint PSWM) and the branch length `l_mx` vary.  Per the batched-Forward guidance:
 *  - the ancestor lengths differ ⇒ the candidates are LENGTH-BUCKETED (sorted by Lx) before packing so
 *    each bin-padded dispatch wastes minimal padding;
 *  - the substitution premultiply (`makeSmideLinSpaceCtx`'s `xOdds`) reuses the diagonalise-once exp
 *    cache (reversible-Q symmetric eigendecomposition);
 *  - `l_mx` shared (the `pendant:'inherited'` default) ⇒ ONE `exp(Q·ℓ_mx)`, else per-candidate.
 *
 * Falls back to the caller's TS impl when no GPU host is available (bare node ⇒ WASM/TS).  Parity vs
 * the TS reference is `run-batched-deferred-forward-parity.ts` (in `npm run test:webgpu`).
 */
import { Real, logSumExp } from '../../mathutil';
import { LogProfile } from '../../felsenstein';
import { TKF92Params, TKF92JointPairHMM } from '../../tkf';
import { SmideForwardMatrix, SmideStateIndex } from '../../smide';
import { FullEnvelope } from '../../envelope';
import { tryGetHost } from '../host';
import { smideForwardScalarBatchedRawChunked, RawForwardCandidate } from './smide-batched';
import { computeBatchCapacity } from '../probe-batch-capacity';

/** Below this trial-set size the single-dispatch setup + read-back overhead isn't worth batching;
 *  fall back to the TS reference loop (also the N=0/1 corner — the deferPendant N=1 reduction path). */
const BMTR_GPU_BATCH_MIN = 2;

/** TS reference (loop) — the parity oracle; also the fallback when no GPU host / small N. */
export const tsBatchDeferredForward = async (
  seqms: LogProfile[], seqx: LogProfile, l_mxs: Real[], params: TKF92Params,
): Promise<Real[]> => seqms.map((seqm, k) => {
  const hmm = new TKF92JointPairHMM(params, l_mxs[k]);
  const nStates = hmm.getLogTransitionMatrix().length;
  return new SmideForwardMatrix(hmm, seqm, seqx, FullEnvelope(seqm.length, seqx.length, nStates)).getLogForward();
});

/**
 * GPU/WASM batched pendant Forward.  Length-buckets the varying ancestors, builds one
 * {@link SmideLinSpaceCtx} per candidate (shared descendant `seqx`), dispatches them batched
 * (CHUNKED so no single dispatch exceeds the device's linear-space `probe-batch-capacity`
 * footprint), and scatters back to the input order.  f32 + log-rescale (the ledger `gpu-f32`
 * statistical tier).
 *
 * Falls back to {@link tsBatchDeferredForward} (bit-identical f64 reference) when there is no GPU
 * host or the batch is below {@link BMTR_GPU_BATCH_MIN}.  On CPU/WASM this is ALWAYS the taken path
 * (`tryGetHost()` ⇒ null), so the audit tier is untouched by the batched dispatch.
 */
export const gpuBatchDeferredForward = async (
  seqms: LogProfile[], seqx: LogProfile, l_mxs: Real[], params: TKF92Params,
): Promise<Real[]> => {
  const N = seqms.length;
  const host = await tryGetHost();
  if (host === null || N < BMTR_GPU_BATCH_MIN) return tsBatchDeferredForward(seqms, seqx, l_mxs, params);

  // Stage 1 (ctxBuild-on-GPU): pass RAW per-candidate ancestor profiles + per-candidate match
  // emission `logEm` (= exp(Q·ℓ_mx) in log space) + 5×5 transitions; the O(Lx·A²) xOdds premultiply
  // and the per-row logExD background are computed on-device (smide_xodds_batched.wgsl), NOT via a
  // CPU makeSmideLinSpaceCtx per candidate.  The descendant `seqx` is SHARED (deferred move) ⇒ its
  // I-emission fold (yFolded, logInsTotal) and D/I emissions (branch-independent) are computed ONCE.
  const refHmm = new TKF92JointPairHMM(params, l_mxs[0]);
  const A = refHmm.getAlphabet().length;
  const emit = refHmm.getLogEmissionFunction();
  const logDel = Array.from({ length: A }, (_, a) => emit(SmideStateIndex.SmideStateD, a, null));
  const logIns = Array.from({ length: A }, (_, a) => emit(SmideStateIndex.SmideStateI, null, a));
  const Ly = seqx.length;
  const logEyI = seqx.map(yi => logSumExp(yi.map((v, k) => v + logIns[k])));
  const logInsTotal = logEyI.reduce((s, v) => s + v, 0);
  const yFolded = new Float32Array(Ly * A);
  for (let j = 0; j < Ly; j++) for (let k = 0; k < A; k++) yFolded[j * A + k] = seqx[j][k] === -Infinity ? seqx[j][k] : seqx[j][k] - logEyI[j];

  // Length-bucket by ancestor length to minimise bin padding across the batch (and to make the
  // capacity-chunk slices length-homogeneous).
  const order = Array.from({ length: N }, (_, k) => k).sort((a, b) => seqms[a].length - seqms[b].length);
  const raws: RawForwardCandidate[] = order.map(k => {
    const hmm = new TKF92JointPairHMM(params, l_mxs[k]);
    return { xRaw: seqms[k], logEm: hmm.getSubLogBlocks()[0], lt: hmm.getLogTransitionMatrix(), Lx: seqms[k].length, Ly };
  });

  // Bound the per-dispatch batch by the device's LINEAR-space capacity (probe-batch-capacity), sized
  // from the batch's worst-case dims (max ancestor Lx = shared descendant Ly).
  let binLx = 0;
  for (const c of raws) binLx = Math.max(binLx, c.Lx);
  const L = host.device.limits;
  const cap = computeBatchCapacity({
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxBufferSize: L.maxBufferSize,
    maxComputeWorkgroupsPerDimension: L.maxComputeWorkgroupsPerDimension,
    maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
  }).suggestedBatchN(binLx, Ly, binLx, A);
  const packed = await smideForwardScalarBatchedRawChunked(host, raws, logDel, yFolded, Ly, logInsTotal, cap);
  const out = new Array<Real>(N);
  order.forEach((k, idx) => { out[k] = packed[idx]; });
  return out;
};
