/**
 * WebGPU parity check for the triad transfer-build kernel (#162).  Dispatches
 * `triad_transfer_build.wgsl` over a set of (ellY, ellZ) positions and compares
 * each per-position 13×13 log matrix to the in-process TS `TriadHMM.tLog`
 * reference at atol = 1e-3 (f32).  This is the GPU side of the #175 Rust port.
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-triad-transfer-parity.ts
 * Judge by the printed PASS/FAIL sentinel.
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { tryGetHost, storageBuffer, emptyStorageBuffer, uniformBuffer, readBufferF32, loadShader } from '../host';
import { triadTransferScanWebGPU, packTriadBuildParams } from '../dispatchers/triad';
import { TriadHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';

function logsumexp2(a: number, b: number): number {
    if (a === -Infinity) return b;
    if (b === -Infinity) return a;
    const m = Math.max(a, b);
    return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

// Log-semiring matmul C[i][k] = ⊕_j A[i][j] ⊗ B[j][k].
function compose(A: number[][], B: number[][]): number[][] {
    const C = Array.from({ length: 13 }, () => new Array(13).fill(-Infinity));
    for (let i = 0; i < 13; i++) {
        for (let k = 0; k < 13; k++) {
            let acc = -Infinity;
            for (let j = 0; j < 13; j++) acc = logsumexp2(acc, A[i][j] + B[j][k]);
            C[i][k] = acc;
        }
    }
    return C;
}

// Validate the full GPU chain (transfer-build → prefix-scan) against the CPU
// inclusive log-semiring prefix product of the per-position TS TriadHMM.tLog.
async function runChainCase(
    host: NonNullable<Awaited<ReturnType<typeof tryGetHost>>>,
    label: string, lambda: number, mu: number, r: number, tempIndel: number,
    positions: [number, number][],
): Promise<boolean> {
    const L = positions.length;
    const ell = new Float32Array(L * 2);
    for (let p = 0; p < L; p++) { ell[2 * p] = positions[p][0]; ell[2 * p + 1] = positions[p][1]; }
    const gpu = await triadTransferScanWebGPU(host, ell, lambda, mu, r, tempIndel);

    const params = makeParams(lambda, mu, r, tempIndel);
    let comp = new TriadHMM(params, positions[0][0], positions[0][1]).tLog;
    for (let p = 1; p < L; p++) comp = compose(comp, new TriadHMM(params, positions[p][0], positions[p][1]).tLog);
    // Compare the final composed matrix (the triad path likelihood [SS][EE] and all entries).
    let maxAbs = 0, nMismatch = 0, firstMsg = '';
    for (let i = 0; i < 13; i++) {
        for (let k = 0; k < 13; k++) {
            const c = comp[i][k];
            const g = gpuFloat(gpu[(L - 1) * 169 + i * 13 + k]);
            const cFin = Number.isFinite(c), gFin = Number.isFinite(g);
            if (cFin !== gFin) { nMismatch++; if (!firstMsg) firstMsg = `finiteness(${i},${k}) cpu=${c} gpu=${g}`; continue; }
            if (cFin && gFin) {
                if (Math.max(c, g) < -15) continue;
                const d = Math.abs(c - g);
                if (d > maxAbs) maxAbs = d;
                // Composing L matrices amplifies the per-matrix f32 error; allow 1e-2.
                if (d > 1e-2) { nMismatch++; if (!firstMsg) firstMsg = `(${i},${k}) cpu=${c.toFixed(6)} gpu=${g.toFixed(6)} d=${d.toExponential(2)}`; }
            }
        }
    }
    const fwd = gpuFloat(gpu[(L - 1) * 169 + 0 * 13 + 12]); // composed[L-1][SS][EE]
    if (nMismatch === 0) { console.log(`  ${label} (chain L=${L}): OK (maxAbs=${maxAbs.toExponential(2)}, fwd[SS→EE]=${fwd.toFixed(4)})`); return true; }
    console.log(`  ${label} (chain L=${L}): MISMATCH (${nMismatch}, maxAbs=${maxAbs.toExponential(2)}) ${firstMsg}`);
    return false;
}

function gpuFloat(v: number): number {
    return v < -1e30 ? -Infinity : v;
}

function makeParams(lambda: number, mu: number, r: number, tempIndel: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
    const sub = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) sub.setRate(i, j, 0.1);
    sub.setNegativeDiagonal();
    return { sub, indel: { lambda, mu, r }, temperatureIndel: tempIndel } as TKF92Params;
}

async function runCase(
    host: NonNullable<Awaited<ReturnType<typeof tryGetHost>>>,
    label: string, lambda: number, mu: number, r: number, tempIndel: number,
    positions: [number, number][],
): Promise<boolean> {
    const NPOS = positions.length;
    const ell = new Float32Array(NPOS * 2);
    for (let p = 0; p < NPOS; p++) { ell[2 * p] = positions[p][0]; ell[2 * p + 1] = positions[p][1]; }

    const ellBuf = storageBuffer(host, 'ell', ell);
    const outBuf = emptyStorageBuffer(host, 'out-mats', NPOS * 169 * 4);
    const paramsBuf = uniformBuffer(host, 'build-params', packTriadBuildParams(lambda, mu, r, tempIndel));

    const module = host.device.createShaderModule({ label: 'triad-transfer', code: loadShader('triad_transfer_build.wgsl') });
    const pipeline = host.device.createComputePipeline({
        label: 'triad-transfer-pipeline', layout: 'auto',
        compute: { module, entryPoint: 'main', constants: { NPOS } },
    });
    const bg = host.device.createBindGroup({
        label: 'triad-transfer-bg', layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: ellBuf } },
            { binding: 1, resource: { buffer: outBuf } },
            { binding: 2, resource: { buffer: paramsBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder();
    { const pass = enc.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(NPOS / 64), 1, 1); pass.end(); }
    host.queue.submit([enc.finish()]);
    const gpu = await readBufferF32(host, outBuf, NPOS * 169);

    const params = makeParams(lambda, mu, r, tempIndel);
    let maxAbs = 0, nMismatch = 0, firstMsg = '';
    // STRUCTURAL check, independent of the atol: every entry is a log-probability,
    // so none may exceed 0.  This is the #196 signature (`log γ = +∞` from
    // `log(S)` with S overflowed) and it is NOT caught by an abs-tolerance on
    // probabilistically-appreciable entries — the corrupted entry is one whose
    // true value sits far below the −15 skip floor.  Asserted on BOTH tiers so
    // it cannot pass vacuously (if the f64 reference ever violates it, that is
    // reported too rather than silently defining the bar).
    let maxCpuEntry = -Infinity, maxGpuEntry = -Infinity;
    for (let p = 0; p < NPOS; p++) {
        const cpu = new TriadHMM(params, positions[p][0], positions[p][1]).tLog; // 13×13
        for (let i = 0; i < 13; i++) {
            for (let j = 0; j < 13; j++) {
                const c = cpu[i][j];
                const g = gpuFloat(gpu[p * 169 + i * 13 + j]);
                if (Number.isFinite(c) && c > maxCpuEntry) maxCpuEntry = c;
                if (Number.isFinite(g) && g > maxGpuEntry) maxGpuEntry = g;
                if (Number.isNaN(g)) { nMismatch++; if (!firstMsg) firstMsg = `NaN p${p}(${i},${j}) cpu=${c}`; continue; }
                if (g > 1e-3) { nMismatch++; if (!firstMsg) firstMsg = `log-prob above zero p${p}(${i},${j}) gpu=${g.toExponential(3)} cpu=${c}`; continue; }
                const cFin = Number.isFinite(c), gFin = Number.isFinite(g);
                if (cFin !== gFin) { nMismatch++; if (!firstMsg) firstMsg = `finiteness p${p}(${i},${j}) cpu=${c} gpu=${g}`; continue; }
                if (cFin && gFin) {
                    // Skip probabilistically-negligible entries (log < -15 ⇒ prob < 3e-7):
                    // a large abs-log error there is irrelevant to the transition prob, and
                    // f32 has no resolution to spare on them.
                    if (Math.max(c, g) < -15) continue;
                    const d = Math.abs(c - g);
                    if (d > maxAbs) maxAbs = d;
                    // f32 tier tol 1e-3 (same as the SMIDE kernel); the stable expm1-based
                    // β/(1−α) keeps the transcendental TKF math to ~3e-5 on appreciable entries.
                    if (d > 1e-3) { nMismatch++; if (!firstMsg) firstMsg = `p${p}(${i},${j}) cpu=${c.toFixed(6)} gpu=${g.toFixed(6)} d=${d.toExponential(2)}`; }
                }
            }
        }
    }
    const tops = `maxEntry cpu=${maxCpuEntry.toExponential(2)} gpu=${maxGpuEntry.toExponential(2)}`;
    if (nMismatch === 0) { console.log(`  ${label}: OK (maxAbs=${maxAbs.toExponential(2)}, ${tops})`); return true; }
    console.log(`  ${label}: MISMATCH (${nMismatch} entries, maxAbs=${maxAbs.toExponential(2)}, ${tops}) ${firstMsg}`);
    return false;
}

async function main() {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter available'); return; }
    // A realistic spread of branch-length pairs (incl. short + long + asymmetric).
    const positions: [number, number][] = [[0.4, 0.5], [0.3, 0.7], [0.6, 0.2], [1.0, 0.1], [0.1, 0.1], [2.0, 1.5], [0.05, 0.9]];
    let ok = true;
    ok = (await runCase(host, 'basic    λ=0.1 μ=0.12 r=0.4', 0.1, 0.12, 0.4, 1.0, positions)) && ok;
    ok = (await runCase(host, 'r=0      λ=0.1 μ=0.105 r=0', 0.1, 0.105, 0.0, 1.0, positions)) && ok;
    ok = (await runCase(host, 'high-r   λ=0.2 μ=0.25 r=0.8', 0.2, 0.25, 0.8, 1.0, positions)) && ok;
    ok = (await runCase(host, 'tempered T_ind=1.5', 0.1, 0.12, 0.4, 1.5, positions)) && ok;
    // --- DOMAIN-EDGE cells for the γ identity (added with the #193/#196 port) ---
    // Every case above sits at (μ−λ)t ≥ 2.5e-4 and λt ≤ 0.4, i.e. in the ORDINARY
    // interior, so none of them exercises either edge of the γ computation.  The
    // two below do, and each FAILS against the pre-port kernel (measured):
    //
    //  * near-equal rates (κ = λ/μ → 1, reachable by the indel κ slide) with λt
    //    APPRECIABLE.  This is the region the retired `(μ−λ)t < 1e-6` Taylor
    //    branch covered, and where its O(t²) two-term series moved the ANSWER:
    //    pre-port it is off by 5.0e-2 in log γ at ~50× the 1e-3 tolerance, while
    //    γ ≈ 0.08 is a thoroughly appreciable transition probability.
    //  * long branch, λt past f32's own exp range (e^x overflows at x > 88.72,
    //    8× earlier than f64's 709.78).  Pre-port the closed form
    //    `1 − μβ/(λ(1−α))` cancels to EXACTLY 0 here (1 − 1.0), so log γ collapses
    //    to the −∞ sentinel where the truth is −25.8 — a finiteness mismatch.
    ok = (await runCase(host, 'near-equal κ→1 λ=0.2 μ=0.2000002', 0.2, 0.2000002, 0.4, 1.0,
        [[1.0, 0.5], [0.5, 1.0], [2.0, 0.2], [0.2, 2.0]])) && ok;
    ok = (await runCase(host, 'long branch λt≫ln(f32 max) λ=1 μ=1.2', 1.0, 1.2, 0.4, 1.0,
        [[120.0, 0.5], [200.0, 1.0], [0.5, 120.0]])) && ok;
    //  * the PRODUCTION indel defaults (λ=0.01, μ=0.011) at short branch lengths
    //    STRADDLING (μ−λ)t = 1e-6, i.e. t ≈ 1e-3.  Taken from the independent
    //    mpmath measurement in
    //    doc/findings/tkf91-gamma-reformulation-2026-11-20.md, which transcribed
    //    this kernel's pre-port f32 arithmetic and found worst
    //    |Δ log γ| = 2.390e-02 at t = 1.001e-3 — 24× this kernel's atol — while
    //    t = 9.99e-4 (one ulp-ish to the other side, on the retired Taylor arm)
    //    was fine at 2.4e-08.  So the discriminating point is the CLOSED-FORM
    //    side of the retired threshold, and it is reachable at the shipped
    //    default rates, not only at the κ → 1 extreme above.
    ok = (await runCase(host, 'production λ=0.01 μ=0.011 across (μ−λ)t=1e-6', 0.01, 0.011, 0.4, 1.0,
        [[1.001e-3, 1.001e-3], [9.99e-4, 9.99e-4], [1.0e-3, 2.0e-3], [1.0e-2, 1.0e-3]])) && ok;
    // Full GPU chain (transfer-build → prefix-scan) vs CPU log-semiring composition.
    ok = (await runChainCase(host, 'chain basic', 0.1, 0.12, 0.4, 1.0, positions)) && ok;
    ok = (await runChainCase(host, 'chain high-r', 0.2, 0.25, 0.8, 1.0, positions)) && ok;
    if (ok) console.log('PASS: WebGPU triad transfer-build + prefix-scan chain matches the TS reference (per-matrix atol 1e-3, composed 1e-2; f32 tier)');
    else { console.log('FAIL: WebGPU triad transfer-build parity mismatch'); process.exitCode = 1; }
}

main().then(() => process.exit(process.exitCode ?? 0)).catch((e) => { console.error('FAIL:', e); process.exit(1); });
