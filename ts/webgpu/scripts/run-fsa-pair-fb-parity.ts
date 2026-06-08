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
import { buildPairHMMParams, forwardBackward } from '../../fsa/pair_fb';
import { pairFbLogZWgsl } from '../dispatchers/fsa-pair-fb';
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
        const gpuLogZ = await pairFbLogZWgsl(c.X, c.Y, params);
        if (gpuLogZ === null) {
            console.error(`[${c.name}] GPU returned null (no host?)`);
            failed++;
            continue;
        }
        const diff = Math.abs(gpuLogZ - cpuLogZ);
        const ok = diff < ATOL;
        const label = ok ? 'OK ' : 'FAIL';
        console.log(`[${label}] ${c.name.padEnd(24)} cpu=${cpuLogZ.toFixed(6)}  gpu=${gpuLogZ.toFixed(6)}  |Δ|=${diff.toExponential(2)}`);
        if (!ok) failed++;
    }
    releaseHost();
    if (failed > 0) {
        console.error(`\n${failed} case(s) failed at atol ${ATOL}`);
        process.exitCode = 1;
    } else {
        console.log(`\nall ${CASES.length} cases pass at atol ${ATOL}`);
        process.exitCode = 0;
    }
}

main().catch(e => { console.error(e); process.exitCode = 2; });
