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
import { smideForwardScalarBatchedWebGPU } from './smide-batched';

/** TS reference (loop) — the parity oracle; also the fallback when no GPU host. */
export const tsBatchDeferredForward = async (
  seqms: LogProfile[], seqx: LogProfile, l_mxs: Real[], params: TKF92Params,
): Promise<Real[]> => seqms.map((seqm, k) => {
  const hmm = new TKF92JointPairHMM(params, l_mxs[k]);
  const nStates = hmm.getLogTransitionMatrix().length;
  return new SmideForwardMatrix(hmm, seqm, seqx, FullEnvelope(seqm.length, seqx.length, nStates)).getLogForward();
});

/**
 * GPU/WASM batched pendant Forward.  Length-buckets the varying ancestors, builds one
 * {@link SmideLinSpaceCtx} per candidate (shared descendant `seqx`), dispatches them batched, and
 * scatters back to the input order.  f32 + log-rescale (the ledger `gpu-f32` statistical tier).
 */
export const gpuBatchDeferredForward = async (
  seqms: LogProfile[], seqx: LogProfile, l_mxs: Real[], params: TKF92Params,
): Promise<Real[]> => {
  const host = await tryGetHost();
  if (host === null) return tsBatchDeferredForward(seqms, seqx, l_mxs, params);
  const N = seqms.length;
  // Length-bucket by ancestor length to minimise bin padding across the batch.
  const order = Array.from({ length: N }, (_, k) => k).sort((a, b) => seqms[a].length - seqms[b].length);
  const ctxs = order.map(k => {
    const hmm = new TKF92JointPairHMM(params, l_mxs[k]);
    const nStates = hmm.getLogTransitionMatrix().length;
    return makeSmideLinSpaceCtx(hmm, seqms[k], seqx, FullEnvelope(seqms[k].length, seqx.length, nStates));
  });
  const packed = await smideForwardScalarBatchedWebGPU(host, ctxs);
  const out = new Array<Real>(N);
  order.forEach((k, idx) => { out[k] = packed[idx]; });
  return out;
};
