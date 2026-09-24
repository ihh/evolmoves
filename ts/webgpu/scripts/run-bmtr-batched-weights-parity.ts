/**
 * BMTR inc-6 hot-loop parity — the per-candidate deferred-pendant REALIGN-MARGINAL weights, computed
 * two ways on a REAL move's candidate batch:
 *   (seq) `batchedDeferredWeights(..., tsBatchDeferredForward)`  — N sequential f64 Forwards (the
 *          audit-tier reference; identical to the CPU/WASM `deferPendant` path);
 *   (gpu) `batchedDeferredWeights(..., gpuBatchDeferredForward)` — the N Forwards in ONE (chunked)
 *          batched WGSL dispatch — EXACTLY the production hot-loop wiring in
 *          `moves/core-moves.ts:batchReattach` (`deferBatchImpl: gpuBatchDeferredForward`).
 *
 * These must agree to the f32 statistical tolerance (< 1e-3), proving the GPU-only optimisation feeds
 * the SAME weights into the MTM selection/accept algebra as the sequential path.  The candidate batch
 * is built like `__tests__/batched-deferred-weights.test.ts` (real sampled midpoints on a gappy tree).
 *
 * Run:  node --import tsx ts/webgpu/scripts/run-bmtr-batched-weights-parity.ts
 * SKIPs cleanly (exit 0) when no GPU host is present.  process.exit(0) sidesteps the Dawn teardown hang.
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { pruneGraftDeferredForward } from '../../mcmc';
import { batchedDeferredWeights } from '../../reattach-marginal';
import { enumerateAttachmentCandidates, neighboursOf } from '../../mcmc-runner';
import { forkRng } from '../../rng';
import { parseTreeAndMSA, History, DeleteBranch } from '../../history';
import { GetTreeNodes, degree, makeBranchKey } from '../../tree';
import { Alphabet, createDummyAlphabetMapping } from '../../sequence';
import { DenseRateMatrix } from '../../submat';
import { TKF92Params } from '../../tkf';
import { tryGetHost } from '../host';
import { tsBatchDeferredForward, gpuBatchDeferredForward } from '../dispatchers/batched-deferred-forward';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.12);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.06, mu: 0.065, r: 0.4 } };
}
function gappy(): History {
    return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)m:1,f:1)k:1)g;', new Map([
        ['a', 'AC-GTA'], ['b', 'A-CGTA'], ['c', 'ACG-TA'], ['d', 'A-CGAT'], ['e', 'AC-GAT'], ['f', 'ACGT-A'],
        ['h', '******'], ['i', '******'], ['m', '******'], ['k', '******'], ['g', '******'],
    ]), dna).history;
}
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }

async function main() {
    const host = await tryGetHost();
    if (host === null) { console.log('SKIP run-bmtr-batched-weights-parity: no GPU host (bare node ⇒ WASM/TS).'); process.exit(0); }
    console.log('GPU host OK:', host.device.label);

    const p = params(); const h = gappy();
    const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);
    const j = internal[0];
    const nbrs = neighboursOf(j, h.tree);
    const x = nbrs.find(nb => degree(nb, h.tree) === 1)!;
    const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
    const splits: { h_m: History; l_mx: number }[] = []; let hx!: History; let seed = 1;
    for (const c of cands) {
        const rng = forkRng(mkLCG(seed++ * 2654435761));
        const lTarget = h.branchLength.get(makeBranchKey(c.l, c.n))!;
        const l_mx = h.branchLength.get(makeBranchKey(j, x))!;
        const bd = await pruneGraftDeferredForward(rng, c.i, j, x, c.l, c.n, h, 0.4 * lTarget, l_mx, p);
        if (!bd.valid) continue;
        const [h_m, hxk] = DeleteBranch(j, x, bd.h_prime);
        splits.push({ h_m, l_mx }); hx = hxk;
    }
    console.log(`candidate batch N=${splits.length}`);

    const seq = await batchedDeferredWeights(splits, hx, j, x, p, tsBatchDeferredForward);
    const gpu = await batchedDeferredWeights(splits, hx, j, x, p, gpuBatchDeferredForward);

    let maxAbsW = 0, maxAbsF = 0, fails = 0;
    for (let k = 0; k < splits.length; k++) {
        const dW = Math.abs(seq[k].deferredWeight - gpu[k].deferredWeight);
        const dF = Math.abs(seq[k].getLogForward - gpu[k].getLogForward);
        maxAbsW = Math.max(maxAbsW, dW); maxAbsF = Math.max(maxAbsF, dF);
        const ok = dW < 1e-3 || (!Number.isFinite(seq[k].deferredWeight) && !Number.isFinite(gpu[k].deferredWeight));
        if (!ok) { fails++; console.log(`  FAIL k=${k}: seq=${seq[k].deferredWeight.toFixed(6)} gpu=${gpu[k].deferredWeight.toFixed(6)} |Δ|=${dW.toExponential(3)}`); }
        else console.log(`  ok   k=${k}: W seq=${seq[k].deferredWeight.toFixed(5)} gpu=${gpu[k].deferredWeight.toFixed(5)} |ΔW|=${dW.toExponential(2)} |ΔFwd|=${dF.toExponential(2)}`);
    }
    console.log(fails === 0
        ? `PASS run-bmtr-batched-weights-parity: ${splits.length} candidates, maxAbs(ΔW)=${maxAbsW.toExponential(3)} maxAbs(ΔFwd)=${maxAbsF.toExponential(3)} < 1e-3`
        : `FAIL run-bmtr-batched-weights-parity: ${fails}/${splits.length}, maxAbs(ΔW)=${maxAbsW.toExponential(3)}`);
    process.exit(fails === 0 ? 0 : 1);
}
main().catch(e => { console.error('THREW', e); process.exit(1); });
