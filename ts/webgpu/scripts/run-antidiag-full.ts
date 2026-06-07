/**
 * PROTOTYPE: anti-diagonal SMIDE Forward (full envelope) — validate vs the TS
 * oracle + bench vs the single-workgroup rowscan, to quantify the multi-SM
 * gain.  Each anti-diagonal d=i+j is one compute pass dispatched across many
 * workgroups (→ many SMs); diagonals are sequential via the compute-pass
 * boundary; per-pass d via a dynamic-offset uniform (one submit, one pipeline).
 *
 * log_match is host-computed + uploaded here (prototype): the timed anti-diag
 * value excludes it (precomputed once) so we isolate the TRAVERSAL+readback;
 * the host-log_match cost is reported separately (it would move on-GPU, which
 * is cheap/parallel, exactly as the rowscan already does).
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-antidiag-full.ts
 */
import { tryGetHost, storageBuffer, emptyStorageBuffer, readBufferF32, loadShaderAsync, WebGPUHost } from '../host';
import { smideForwardWebGPU } from '../dispatchers/smide';
import { makeSmideForward, setForceTsFallback } from '../../wasm/smide-wasm';
import { SmideForwardMatrix, SmideStateIndex } from '../../smide';
import { FullEnvelope } from '../../envelope';
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { LogProfile } from '../../hmm';

const NEG_INF_F32 = -3.402823466e+38;
const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD,
    S = SmideStateIndex.SmideStateS, E = SmideStateIndex.SmideStateE;

function makeParams(A: number): TKF92Params {
    const alphabet = Array.from({ length: A }, (_, i) => String.fromCharCode(65 + i));
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) rate.setRate(i, j, 1 / A);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.4 } };
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}
function lse(arr: number[]): number {
    let mx = -Infinity; for (const v of arr) if (v > mx) mx = v;
    if (mx === -Infinity) return -Infinity;
    let s = 0; for (const v of arr) s += Math.exp(v - mx); return mx + Math.log(s);
}
const now = () => Number(process.hrtime.bigint()) / 1e6;
const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };

interface Precomp {
    logTransFlat: Float32Array; logMatch: Float32Array; logDelTotal: number; logInsTotal: number; logTrans: number[][];
    hostLogMatchMs: number;
}
function precompute(jointHMM: TKF92JointPairHMM, x: LogProfile, y: LogProfile): Precomp {
    const A = jointHMM.getAlphabet().length, Lx = x.length, Ly = y.length;
    const logTrans = jointHMM.getLogTransitionMatrix();
    const logEmit = jointHMM.getLogEmissionFunction();
    const logSub: number[][] = [], logIns = new Array<number>(A), logDel = new Array<number>(A);
    for (let a = 0; a < A; a++) { logSub.push(new Array(A)); for (let b = 0; b < A; b++) logSub[a][b] = logEmit(M, a, b); logIns[a] = logEmit(I, null, a); logDel[a] = logEmit(D, a, null); }
    const logOdds: number[][] = [];
    for (let a = 0; a < A; a++) { logOdds.push(new Array(A)); for (let b = 0; b < A; b++) logOdds[a][b] = logSub[a][b] - logDel[a] - logIns[b]; }
    let logDelTotal = 0; for (let a = 0; a < Lx; a++) logDelTotal += lse(x[a].map((v, k) => v + logDel[k]));
    let logInsTotal = 0; for (let b = 0; b < Ly; b++) logInsTotal += lse(y[b].map((v, k) => v + logIns[k]));
    const xOdds: number[][] = [];
    for (let a = 0; a < Lx; a++) { xOdds.push(new Array(A)); for (let k = 0; k < A; k++) xOdds[a][k] = lse(x[a].map((v, b) => v + logOdds[b][k])); }
    const t0 = now();
    const logMatch = new Float32Array(Math.max(1, Lx * Ly));
    for (let a = 0; a < Lx; a++) for (let b = 0; b < Ly; b++) logMatch[a * Ly + b] = lse(xOdds[a].map((xo, k) => xo + y[b][k]));
    const hostLogMatchMs = now() - t0;
    const logTransFlat = new Float32Array(25);
    for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) logTransFlat[a * 5 + b] = logTrans[a][b];
    return { logTransFlat, logMatch, logDelTotal, logInsTotal, logTrans, hostLogMatchMs };
}

const ALIGN = 256; // dynamic uniform offset alignment

function buildDiagParams(Lx: number, Ly: number): Uint32Array {
    const nd = Lx + Ly + 1;
    const u = new Uint32Array(nd * (ALIGN / 4));
    for (let d = 0; d < nd; d++) {
        const iLo = Math.max(0, d - Ly);
        const iHi = Math.min(Lx, d);
        const count = Math.max(0, iHi - iLo + 1);
        const base = d * (ALIGN / 4);
        u[base + 0] = d; u[base + 1] = iLo; u[base + 2] = count; u[base + 3] = 0;
    }
    return u;
}

function makeAntidiagRunner(host: WebGPUHost, pc: Precomp, Lx: number, Ly: number, pipeline: GPUComputePipeline, layout: GPUBindGroupLayout) {
    const dpSize = (Lx + 1) * (Ly + 1) * 3;
    const logTransBuf = storageBuffer(host, 'ad-lt', pc.logTransFlat);
    const logMatchBuf = storageBuffer(host, 'ad-lm', pc.logMatch);
    const paramsU = buildDiagParams(Lx, Ly);
    const paramsBuf = host.device.createBuffer({ label: 'ad-params', size: paramsU.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    host.queue.writeBuffer(paramsBuf, 0, paramsU.buffer, paramsU.byteOffset, paramsU.byteLength);
    const dpInit = new Float32Array(dpSize).fill(NEG_INF_F32);
    const dpBuf = emptyStorageBuffer(host, 'ad-dp', dpSize * 4);
    const bg = host.device.createBindGroup({
        layout,
        entries: [
            { binding: 0, resource: { buffer: paramsBuf, offset: 0, size: 16 } },
            { binding: 1, resource: { buffer: logTransBuf } },
            { binding: 2, resource: { buffer: logMatchBuf } },
            { binding: 3, resource: { buffer: dpBuf } },
        ],
    });
    const nd = Lx + Ly + 1;
    const lastCellBase = (Lx * (Ly + 1) + Ly) * 3;
    return {
        async run(): Promise<{ fm: number; fi: number; fd: number }> {
            host.queue.writeBuffer(dpBuf, 0, dpInit.buffer, dpInit.byteOffset, dpInit.byteLength); // re-init
            const enc = host.device.createCommandEncoder();
            for (let d = 0; d < nd; d++) {
                const iLo = Math.max(0, d - Ly), iHi = Math.min(Lx, d), count = Math.max(0, iHi - iLo + 1);
                if (count === 0) continue;
                const pass = enc.beginComputePass();
                pass.setPipeline(pipeline);
                pass.setBindGroup(0, bg, [d * ALIGN]);
                pass.dispatchWorkgroups(Math.ceil(count / 256), 1, 1);
                pass.end();
            }
            host.queue.submit([enc.finish()]);
            const out = await readBufferF32(host, dpBuf, 3, lastCellBase);
            const g = (v: number) => (v < -1e30 ? -Infinity : v);
            return { fm: g(out[0]), fi: g(out[1]), fd: g(out[2]) };
        },
        getLogForward(fm: number, fi: number, fd: number): number {
            const t = pc.logTrans;
            const terms = [fm + t[M][E], fi + t[I][E], fd + t[D][E]];
            if (Lx === 0 && Ly === 0) terms.push(t[S][E]);
            return lse(terms) + pc.logDelTotal + pc.logInsTotal;
        },
        destroy() { for (const b of [logTransBuf, logMatchBuf, paramsBuf, dpBuf]) b.destroy(); },
    };
}

async function main() {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter'); return; }
    const code = await loadShaderAsync('smide_forward_antidiag.wgsl');
    const module = host.device.createShaderModule({ label: 'antidiag', code });
    const layout = host.device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
    });
    const pipelineLayoutFor = (Lx: number, Ly: number) => host.device.createComputePipeline({
        layout: host.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module, entryPoint: 'main', constants: { LX: Lx, LY: Ly } },
    });

    const A = 20;
    // ---- correctness vs oracle (small full envelopes) ----
    console.log('=== correctness (anti-diag full vs TS oracle) ===');
    for (const [Lx, Ly] of [[1, 1], [5, 7], [40, 38], [60, 50], [0, 4], [4, 0], [0, 0]] as Array<[number, number]>) {
        const hmm = new TKF92JointPairHMM(makeParams(A), 0.35);
        let s = 11; const r = () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; };
        const x = deltaPSWM(Array.from({ length: Lx }, () => Math.floor(r() * A)), A);
        const y = deltaPSWM(Array.from({ length: Ly }, () => Math.floor(r() * A)), A);
        const env = FullEnvelope(Lx, Ly, hmm.getNumStates());
        const oracle = new SmideForwardMatrix(hmm, x, y, env);
        const pc = precompute(hmm, x, y);
        const pipe = pipelineLayoutFor(Lx, Ly);
        const runner = makeAntidiagRunner(host, pc, Lx, Ly, pipe, layout);
        const { fm, fi, fd } = await runner.run();
        const lz = runner.getLogForward(fm, fi, fd);
        const d = Math.abs(lz - oracle.getLogForward());
        console.log(`  ${Lx}x${Ly}: lz=${lz.toFixed(6)} oracle=${oracle.getLogForward().toFixed(6)} d=${d.toExponential(2)} ${d < 1e-3 ? 'OK' : 'MISMATCH'}`);
        runner.destroy();
    }

    // ---- bench (full envelope): anti-diag traversal vs rowscan vs WASM ----
    console.log('\n=== bench (full envelope) ===');
    for (const L of [200, 400, 600, 800]) {
        const hmm = new TKF92JointPairHMM(makeParams(A), 0.3);
        let s = 11; const r = () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; };
        const x = deltaPSWM(Array.from({ length: L }, () => Math.floor(r() * A)), A);
        const y = deltaPSWM(Array.from({ length: L }, () => Math.floor(r() * A)), A);
        const g = new PairwiseAlignment([], L, L);
        const pc = precompute(hmm, x, y);
        const pipe = pipelineLayoutFor(L, L);
        const runner = makeAntidiagRunner(host, pc, L, L, pipe, layout);
        const N = L >= 600 ? 6 : 12;
        await runner.run();
        const tad: number[] = [];
        for (let n = 0; n < N; n++) { const t = now(); const o = await runner.run(); o.fm; tad.push(now() - t); }
        runner.destroy();
        setForceTsFallback(false);
        await smideForwardWebGPU(hmm, x, y, g, Infinity, null, 0);
        const trs: number[] = [], tw: number[] = [];
        for (let n = 0; n < N; n++) {
            let t = now(); const f = await smideForwardWebGPU(hmm, x, y, g, Infinity, null, 0); f!.getLogForward(); trs.push(now() - t);
            t = now(); const f3 = makeSmideForward(hmm, x, y, g, Infinity, null); f3.getLogForward(); (f3 as unknown as { free?: () => void }).free?.(); tw.push(now() - t);
        }
        console.log(`  ${L}x${L} FULL: antidiag(traversal+readback)=${med(tad).toFixed(2)} rowscan=${med(trs).toFixed(2)} WASM=${med(tw).toFixed(2)}ms | ad/rowscan=${(med(tad) / med(trs)).toFixed(2)}x  (host-logMatch≈${pc.hostLogMatchMs.toFixed(1)}ms, would move on-GPU)`);
    }
    process.exit(0);
}
main().then(() => process.exit(process.exitCode ?? 0)).catch((e) => { console.error('FAIL:', e); process.exit(1); });
