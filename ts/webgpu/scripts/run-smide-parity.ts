/**
 * Standalone TS WebGPU parity check for the SMIDE Pattern B kernel.
 *
 * Run with:
 *   node --import tsx ts/webgpu/scripts/run-smide-parity.ts
 * or via the `test:webgpu` npm script.
 *
 * Loads the same `webgpu/kernels/wgsl/smide_forward_rowscan.wgsl`
 * source that the Rust dispatcher uses, runs it via the `webgpu` npm
 * package (Dawn-on-Node), and compares the final cell against the
 * in-process TS `SmideForwardMatrix` reference at atol=1e-3.
 *
 * Skip-on-no-GPU: prints "SKIP" and exits 0 if `tryGetHost()` is null.
 * Otherwise exits 0 on PASS, 1 on FAIL.
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import {
    tryGetHost,
    storageBuffer,
    readBufferF32,
    loadShader,
} from '../host';
import { SmideForwardMatrix } from '../../smide';

const NEG_INF = -3.402823466e+38; // matches f32 NEG_INF in WGSL

async function main() {
    const host = await tryGetHost();
    if (!host) {
        console.log('SKIP: no WebGPU adapter available');
        process.exit(0);
    }

    // Test fixture (same as rust/tests/wgpu_smide_parity.rs).
    const alphabetSize = 2;
    const lx = 3;
    const ly = 2;
    const logTrans: number[][] = [];
    for (let i = 0; i < 5; i++) {
        logTrans.push(new Array(5).fill(-Infinity));
    }
    logTrans[0][1] = Math.log(0.7); // S → M
    logTrans[0][2] = Math.log(0.1); // S → I
    logTrans[0][3] = Math.log(0.1); // S → D
    logTrans[0][4] = Math.log(0.1); // S → E
    logTrans[1][1] = Math.log(0.7);
    logTrans[1][2] = Math.log(0.1);
    logTrans[1][3] = Math.log(0.1);
    logTrans[1][4] = Math.log(0.1);
    logTrans[2][1] = Math.log(0.5);
    logTrans[2][2] = Math.log(0.3);
    logTrans[2][3] = Math.log(0.1);
    logTrans[2][4] = Math.log(0.1);
    logTrans[3][1] = Math.log(0.5);
    logTrans[3][2] = Math.log(0.1);
    logTrans[3][3] = Math.log(0.3);
    logTrans[3][4] = Math.log(0.1);

    const logSub = new Array<number[]>(alphabetSize);
    for (let i = 0; i < alphabetSize; i++) {
        logSub[i] = new Array(alphabetSize).fill(Math.log(0.5));
    }
    const logIns = new Array(alphabetSize).fill(Math.log(0.5));
    const logDel = new Array(alphabetSize).fill(Math.log(0.5));

    const x = [
        [0, -Infinity],
        [-Infinity, 0],
        [0, -Infinity],
    ];
    const y = [
        [0, -Infinity],
        [-Infinity, 0],
    ];

    // CPU reference.  Construct a minimal SmidePairHMM-like wrapper
    // matching the rust f64 reference behavior — actually we use
    // SmideForwardMatrix directly via TS, with the same odds-ratio
    // emission convention.
    const tsLogTrans = logTrans;
    const tsLogSub = logSub;
    const tsLogIns = logIns;
    const tsLogDel = logDel;
    // Build a minimal HMM-like shim that exposes
    // transition, emission and substitution-block accessors used by the CPU reference.
    const hmm = {
        getAlphabet: () => ['A', 'C'],
        getSubBlockSize: () => alphabetSize,
        getSubLogBlocks: () => [tsLogSub],
        getNumStates: () => 5,
        getStateTypeFunction: () => (_state: number) => 0,
        getLogTransitionMatrix: () => tsLogTrans,
        getLogEmissionFunction: () => (state: number, i: number | null, j: number | null) => {
            if (state === 1 /* M */ && i !== null && j !== null) return tsLogSub[i][j];
            if (state === 2 /* I */ && j !== null) return tsLogIns[j];
            if (state === 3 /* D */ && i !== null) return tsLogDel[i];
            return -Infinity;
        },
    };
    const env = { visits: (xi: number, yj: number, _s: number) => xi <= lx && yj <= ly };
    const cpu = new SmideForwardMatrix(hmm as any, x as any, y as any, env as any);
    const cpuM = cpu.getLogF(lx, ly, 1);
    const cpuI = cpu.getLogF(lx, ly, 2);
    const cpuD = cpu.getLogF(lx, ly, 3);
    console.log(`CPU TS: F[Lx,Ly,M/I/D] = (${cpuM}, ${cpuI}, ${cpuD})`);

    // Build GPU inputs (host-side log_match and flat log_trans).
    const logTransFlat = new Float32Array(25);
    for (let i = 0; i < 5; i++) {
        for (let j = 0; j < 5; j++) {
            logTransFlat[i * 5 + j] = logTrans[i][j];
        }
    }
    // Profile-level odds[E] match emission (matches the fixed SmideForwardMatrix):
    // xOdds premultiplies the ancestral PSWM by the substitution matrix, and the
    // logExD/logEyI single-sequence backgrounds are subtracted in logMatch.  The
    // per-residue E[odds] this replaced (logOdds = sub − del − ins, then summed
    // over the profile) was wrong for soft profiles at non-uniform π.
    const addexp = (acc: number, v: number): number => {
        if (v === -Infinity) return acc;
        if (acc === -Infinity) return v;
        const m = Math.max(acc, v);
        return m + Math.log(Math.exp(acc - m) + Math.exp(v - m));
    };
    // xOdds[i][k] = logsumexp_b (x[i][b] + logSub[b][k])  (premultiply by sub)
    const xOdds: number[][] = [];
    for (let i = 0; i < lx; i++) {
        const row: number[] = [];
        for (let k = 0; k < alphabetSize; k++) {
            let acc = -Infinity;
            for (let b = 0; b < alphabetSize; b++) acc = addexp(acc, x[i][b] + logSub[b][k]);
            row.push(acc);
        }
        xOdds.push(row);
    }
    // logExD[i] = logsumexp_b (x[i][b] + logDel[b]); logEyI[j] = logsumexp_k (y[j][k] + logIns[k])
    const logExD: number[] = [];
    for (let i = 0; i < lx; i++) {
        let acc = -Infinity;
        for (let b = 0; b < alphabetSize; b++) acc = addexp(acc, x[i][b] + logDel[b]);
        logExD.push(acc);
    }
    const logEyI: number[] = [];
    for (let j = 0; j < ly; j++) {
        let acc = -Infinity;
        for (let k = 0; k < alphabetSize; k++) acc = addexp(acc, y[j][k] + logIns[k]);
        logEyI.push(acc);
    }
    const logMatch = new Float32Array(lx * ly);
    for (let i = 0; i < lx; i++) {
        for (let j = 0; j < ly; j++) {
            let acc = -Infinity;
            for (let k = 0; k < alphabetSize; k++) acc = addexp(acc, xOdds[i][k] + y[j][k]);
            logMatch[i * ly + j] = acc - logExD[i] - logEyI[j];
        }
    }

    // GPU dispatch.
    const dpSize = (lx + 1) * (ly + 1) * 3;
    const dpInit = new Float32Array(dpSize);
    dpInit.fill(NEG_INF);
    const dpBuf = storageBuffer(host, 'smide-dp', dpInit);
    const logTransBuf = storageBuffer(host, 'smide-log-trans', logTransFlat);
    const logMatchBuf = storageBuffer(host, 'smide-log-match', logMatch);

    const shaderCode = loadShader('smide_forward_rowscan.wgsl');
    const module = host.device.createShaderModule({ label: 'smide-rowscan', code: shaderCode });
    const pipeline = host.device.createComputePipeline({
        label: 'smide-rowscan-pipeline',
        layout: 'auto',
        compute: {
            module,
            entryPoint: 'main',
            constants: {
                LX: lx,
                LY: ly,
            },
        },
    });

    // Single dispatch: the kernel sweeps all rows internally.  Full-envelope
    // only ⇒ three bindings (log_trans, log_match, dp).
    const bg = host.device.createBindGroup({
        label: 'smide-bg',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: logTransBuf } },
            { binding: 1, resource: { buffer: logMatchBuf } },
            { binding: 2, resource: { buffer: dpBuf } },
        ],
    });
    const enc = host.device.createCommandEncoder({ label: 'smide-enc' });
    {
        const pass = enc.beginComputePass({ label: 'smide-pass' });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(1, 1, 1);
        pass.end();
    }
    host.queue.submit([enc.finish()]);

    const dp = await readBufferF32(host, dpBuf, dpSize);
    const last = lx * (ly + 1) * 3 + ly * 3;
    const gpuM = dp[last];
    const gpuI = dp[last + 1];
    const gpuD = dp[last + 2];
    console.log(`GPU TS: F[Lx,Ly,M/I/D] = (${gpuM}, ${gpuI}, ${gpuD})`);

    const dm = Math.abs(gpuM - cpuM);
    const di = Math.abs(gpuI - cpuI);
    const dd = Math.abs(gpuD - cpuD);
    console.log(`Diffs (TS-GPU vs TS-CPU): M=${dm.toExponential(2)}, I=${di.toExponential(2)}, D=${dd.toExponential(2)}`);

    const tol = 1e-3;
    let ok = true;
    if (!Number.isFinite(dm) || dm > tol) { console.error(`FAIL: M diff ${dm} exceeds ${tol}`); ok = false; }
    if (!Number.isFinite(di) || di > tol) { console.error(`FAIL: I diff ${di} exceeds ${tol}`); ok = false; }
    if (!Number.isFinite(dd) || dd > tol) { console.error(`FAIL: D diff ${dd} exceeds ${tol}`); ok = false; }
    if (ok) {
        console.log('PASS: TS-in-Node WebGPU SMIDE Pattern B matches TS CPU reference at atol=1e-3');
        process.exit(0);
    } else {
        process.exit(1);
    }
}

main().catch((e) => {
    console.error('FAIL: unhandled exception:', e);
    process.exit(1);
});
