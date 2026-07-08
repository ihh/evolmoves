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
import { Real } from '../../mathutil';
import { LogProfile } from '../../felsenstein';
import { TKF92Params, TKF92JointPairHMM } from '../../tkf';
import { makeSmideLinSpaceCtx, SmideForwardMatrix } from '../../smide';
import { FullEnvelope } from '../../envelope';
import { tryGetHost } from '../host';
import { smideForwardScalarBatchedChunked } from './smide-batched';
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
  // Length-bucket by ancestor length to minimise bin padding across the batch (and to make the
  // capacity-chunk slices length-homogeneous).
  const order = Array.from({ length: N }, (_, k) => k).sort((a, b) => seqms[a].length - seqms[b].length);
  const ctxs = order.map(k => {
    const hmm = new TKF92JointPairHMM(params, l_mxs[k]);
    const nStates = hmm.getLogTransitionMatrix().length;
    return makeSmideLinSpaceCtx(hmm, seqms[k], seqx, FullEnvelope(seqms[k].length, seqx.length, nStates));
  });
  // Bound the per-dispatch batch by the device's LINEAR-space capacity (probe-batch-capacity).  The
  // footprint is sized from the batch's WORST-case dims (max ancestor Lx = shared descendant Ly),
  // conservatively — the packed dispatch pads every candidate to the chunk max, so a per-chunk bound
  // from the global max never over-packs.  cols=binLx folds in the x-odds buffer the linear footprint
  // omits (binLx·(A+1) ≈ the LX·A x-strip), keeping the estimate safe.
  const A = ctxs[0].A;
  let binLx = 0, binLy = 0;
  for (const c of ctxs) { binLx = Math.max(binLx, c.Lx); binLy = Math.max(binLy, c.Ly); }
  const L = host.device.limits;
  const cap = computeBatchCapacity({
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxBufferSize: L.maxBufferSize,
    maxComputeWorkgroupsPerDimension: L.maxComputeWorkgroupsPerDimension,
    maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
  }).suggestedBatchN(binLx, binLy, binLx, A);
  const packed = await smideForwardScalarBatchedChunked(host, ctxs, cap);
  const out = new Array<Real>(N);
  order.forEach((k, idx) => { out[k] = packed[idx]; });
  return out;
};
