/**
 * BMTR inc-6 hot-loop wiring (GPU-only optimisation) — CPU-side guardrail.
 *
 * `gpuBatchDeferredForward` is the production `deferBatchImpl` wired into `moves/core-moves.ts`
 * (`batchReattach`, deferPendant): it routes the N candidates' realign-marginal scalar Forwards
 * through ONE batched (probe-capacity-CHUNKED) WGSL dispatch on the GPU, and falls back to the
 * `tsBatchDeferredForward` f64 reference when there is no GPU host OR the batch is below the small-N
 * threshold.  This test pins the audit-tier invariant WITHOUT needing a GPU:
 *
 *   - N=1 (below the threshold) ⇒ ALWAYS the TS reference ⇒ BIT-IDENTICAL (the deferPendant N=1
 *     reduction path — the same bit-identity the reduction anchors rely on);
 *   - N≥2 ⇒ the batched dispatch must produce the SAME per-candidate weights as the sequential
 *     reference (bit-identical on CPU where the fallback is taken; f32-close if a GPU is present).
 *
 * The GPU f32 parity of the batched dispatch itself is `run-bmtr-batched-weights-parity.ts` /
 * `run-smide-batched-parity.ts` (in `npm run test:webgpu`).
 */
import { gpuBatchDeferredForward, tsBatchDeferredForward } from '../webgpu/dispatchers/batched-deferred-forward';
import { LogProfile } from '../felsenstein';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { tryGetHost } from '../webgpu/host';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.12);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.06, mu: 0.065, r: 0.4 } };
}
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
function softProfile(L: number, rng: () => number): LogProfile {
    return Array.from({ length: L }, () => {
        const r = [rng() + 0.05, rng() + 0.05, rng() + 0.05, rng() + 0.05];
        const z = Math.log(r.reduce((a, b) => a + b, 0));
        return r.map(v => Math.log(v) - z);
    });
}

test('N=1 (below GPU-batch threshold) ⇒ gpuBatchDeferredForward is bit-identical to the TS reference', async () => {
    const p = params(); const rng = mkLCG(11);
    const seqx = softProfile(7, rng);
    const seqms = [softProfile(6, rng)];
    const l_mxs = [0.5];
    const seq = await tsBatchDeferredForward(seqms, seqx, l_mxs, p);
    const wired = await gpuBatchDeferredForward(seqms, seqx, l_mxs, p);
    expect(wired[0]).toBe(seq[0]);   // TS fallback below threshold — bit-identical regardless of GPU presence
});

test('N≥2 ⇒ batched wiring weights match the sequential reference (bit-identical on CPU, f32-close on GPU)', async () => {
    const p = params(); const rng = mkLCG(23);
    const N = 8;
    const seqx = softProfile(9, rng);                                                       // SHARED descendant
    const seqms = Array.from({ length: N }, () => softProfile(3 + Math.floor(rng() * 8), rng));  // varying ancestor lengths
    const l_mxs = Array.from({ length: N }, () => 0.2 + rng() * 0.8);

    const seq = await tsBatchDeferredForward(seqms, seqx, l_mxs, p);
    const wired = await gpuBatchDeferredForward(seqms, seqx, l_mxs, p);
    const onGpu = (await tryGetHost()) !== null;
    let maxAbs = 0;
    for (let k = 0; k < N; k++) {
        if (Number.isFinite(seq[k]) || Number.isFinite(wired[k])) maxAbs = Math.max(maxAbs, Math.abs(seq[k] - wired[k]));
    }
    // On CPU (no GPU host) the wiring takes the exact TS fallback ⇒ bit-identical; on a GPU host the
    // batched f32 dispatch is within the statistical tolerance.  Either way the weights agree.
    expect(maxAbs).toBeLessThan(onGpu ? 1e-3 : 1e-12);
    if (!onGpu) for (let k = 0; k < N; k++) expect(wired[k]).toBe(seq[k]);
});
