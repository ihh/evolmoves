/**
 * WebGPU parity for the FSA pair-HMM linear-space FORWARD strip (#16).
 *
 * Compares `pairFbLogZWgsl` (single-strip Forward → logZ) against the
 * f64 reference `forwardBackward(...).logZ` from ts/fsa/pair_fb.ts.
 * f32 + log-rescale tolerance: atol = 1e-3 for logZ.
 *
 * First-cut scope: validates that the Forward-strip kernel correctly
 * propagates row 0 through to row Lx and the host reads off the
 * absorbing-state mass.  Adding Backward strip, base-case
 * materialisation, and D&C orchestration are subsequent commits.
 *
 * Run: npm run test:webgpu:fsa-fb   (or:
 *      node --import tsx ts/webgpu/scripts/run-fsa-pair-fb-parity.ts )
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { buildPairHMMParams, forwardBackward } from '../../fsa/pair_fb';
import {
    pairFbLogZWgsl, pairFbLogZWgslViaBackward,
    forwardBackwardLinearSpaceWgsl,
} from '../dispatchers/fsa-pair-fb';
import { tryGetHost, releaseHost } from '../host';

function buildF81Q(pi: number[]): number[][] {
    const A = pi.length;
    const Q: number[][] = Array.from({ length: A }, () => Array(A).fill(0));
    let totalRate = 0;
    for (let a = 0; a < A; a++) {
        let rowSum = 0;
        for (let b = 0; b < A; b++) if (a !== b) { Q[a][b] = pi[b]; rowSum += pi[b]; }
        Q[a][a] = -rowSum;
        totalRate += pi[a] * rowSum;
    }
    if (totalRate > 0) for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) Q[a][b] /= totalRate;
    return Q;
}

interface Case { name: string; X: number[]; Y: number[]; tau: number; pi: number[]; }

const CASES: Case[] = [
    {
        name: 'small_dna_identical',
        X: [0, 1, 2, 3, 0, 2, 1, 3],
        Y: [0, 1, 2, 3, 0, 2, 1, 3],
        tau: 0.3,
        pi: [0.25, 0.25, 0.25, 0.25],
    },
    {
        name: 'small_dna_diverged',
        X: [0, 1, 2, 3, 0, 2, 1, 3, 0, 2],
        Y: [3, 0, 2, 1, 0, 2, 3, 1, 0],
        tau: 1.0,
        pi: [0.25, 0.25, 0.25, 0.25],
    },
    {
        name: 'medium_dna',
        X: [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
        Y: [0, 1, 2, 0, 1, 3, 2, 0, 3, 1, 2, 0, 3, 1, 2, 0, 3, 1],
        tau: 0.5,
        pi: [0.27, 0.23, 0.28, 0.22],
    },
];

const ATOL = 1e-3;
const LAMBDA = 0.03, MU = 0.032, R = 0.65;

async function main(): Promise<void> {
    const host = await tryGetHost();
    if (!host) {
        console.log('[fsa-pair-fb parity] no WebGPU adapter — skipping');
        process.exitCode = 0;
        return;
    }
    let failed = 0;
    for (const c of CASES) {
        const Q = buildF81Q(c.pi);
        const params = buildPairHMMParams({
            lambda: LAMBDA, mu: MU, r: R, tau: c.tau,
            Qsub: Q, pi: c.pi,
        });
        const cpuLogZ = forwardBackward(c.X, c.Y, params, 1e-6).logZ;
        const gpuFwd = await pairFbLogZWgsl(c.X, c.Y, params);
        const gpuRev = await pairFbLogZWgslViaBackward(c.X, c.Y, params);
        if (gpuFwd === null || gpuRev === null) {
            console.error(`[${c.name}] GPU returned null`);
            failed++;
            continue;
        }
        const dF = Math.abs(gpuFwd - cpuLogZ);
        const dR = Math.abs(gpuRev - cpuLogZ);
        const dFR = Math.abs(gpuFwd - gpuRev);
        const okF = dF < ATOL, okR = dR < ATOL, okFR = dFR < ATOL;
        const lab = (okF && okR && okFR) ? 'OK ' : 'FAIL';
        console.log(`[${lab}] ${c.name.padEnd(24)} cpu=${cpuLogZ.toFixed(6)}  fwd=${gpuFwd.toFixed(6)} (|Δcpu|=${dF.toExponential(1)})  bwd=${gpuRev.toFixed(6)} (|Δcpu|=${dR.toExponential(1)})  |fwd-bwd|=${dFR.toExponential(1)}`);
        if (!okF || !okR || !okFR) failed++;
    }
    console.log('\n--- full FB (linear-space D&C, GPU strips + CPU base) ---');
    const ATOL_FULL = 5e-3;   // strict for f32: |Δ logZ| + per-cell N/W deltas
    for (const c of CASES) {
        const Q = buildF81Q(c.pi);
        const params = buildPairHMMParams({
            lambda: LAMBDA, mu: MU, r: R, tau: c.tau,
            Qsub: Q, pi: c.pi,
        });
        const cpu = forwardBackward(c.X, c.Y, params, 1e-2);
        // budgetCells small enough to force the D&C recursion (otherwise
        // the test degenerates to a single leaf == essentially the dense FB).
        const gpu = await forwardBackwardLinearSpaceWgsl(c.X, c.Y, params, 1e-2,
            { budgetCells: 4 * (c.Y.length + 1) });
        if (!gpu) {
            console.error(`[${c.name}] full-FB GPU returned null`); failed++; continue;
        }
        const dZ = Math.abs(gpu.logZ - cpu.logZ);
        let maxDN = 0;
        for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) {
            const d = Math.abs(gpu.N[s][t] - cpu.N[s][t]);
            if (d > maxDN) maxDN = d;
        }
        let maxDW = 0;
        for (let a = 0; a < c.pi.length; a++) for (let b = 0; b < c.pi.length; b++) {
            const d = Math.abs(gpu.W[a][b] - cpu.W[a][b]);
            if (d > maxDW) maxDW = d;
        }
        const keysCpu = Array.from(cpu.matchPost.keys()).sort();
        const keysGpu = Array.from(gpu.matchPost.keys()).sort();
        let keyAgree = keysCpu.length === keysGpu.length;
        let maxDP = 0;
        for (const k of keysCpu) {
            const v = gpu.matchPost.get(k);
            if (v === undefined) { keyAgree = false; break; }
            const d = Math.abs(v - cpu.matchPost.get(k)!);
            if (d > maxDP) maxDP = d;
        }
        const ok = dZ < ATOL_FULL && maxDN < ATOL_FULL && maxDW < ATOL_FULL && keyAgree && maxDP < ATOL_FULL;
        const lab = ok ? 'OK ' : 'FAIL';
        console.log(`[${lab}] ${c.name.padEnd(24)} |Δ logZ|=${dZ.toExponential(1)}  max|ΔN|=${maxDN.toExponential(1)}  max|ΔW|=${maxDW.toExponential(1)}  matchPost: ${keysCpu.length} keys ${keyAgree ? 'agree' : 'DIFFER'}, max|Δp|=${maxDP.toExponential(1)}`);
        if (!ok) failed++;
    }

    releaseHost();
    if (failed > 0) {
        console.error(`\n${failed} case(s) failed`);
        process.exitCode = 1;
    } else {
        // ⚠ `scripts/test-gpu.sh` judges a Dawn check by the printed PASS/FAIL SENTINEL, not the
        //    exit code (Dawn teardown can SIGSEGV after success).  Without this line the script
        //    could not be wired into that runner at all — which is why it sat orphaned (W2-8).
        console.log(`\nPASS run-fsa-pair-fb-parity: all cases pass`);
        process.exitCode = 0;
    }
}

main().catch(e => { console.error(e); process.exitCode = 2; });
