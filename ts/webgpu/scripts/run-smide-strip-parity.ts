/**
 * WebGPU parity for the SMIDE linear-space FORWARD strip kernel (#172).
 *
 * smide_forward_strip.wgsl rolls two rows in workgroup memory and returns the
 * cut row of a (seeded) Forward DP over a subrectangle.  Validated two ways at
 * atol=1e-3 (f32):
 *   1. Top-level (s0=S, i0=0, j0=0, j1=Ly): the strip's row `iCut` must equal
 *      the full SmideForwardMatrix's M/I/D values at (iCut, j).
 *   2. Seeded (s0=M at an interior (i0,j0)): vs a CPU subrectangle Forward
 *      replicated here (mass 1 in s0 at (i0,j0), odds-ratio recurrence).
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-smide-strip-parity.ts
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { tryGetHost, storageBuffer, emptyStorageBuffer, uniformBuffer, readBufferF32, loadShader, WebGPUHost } from '../host';
import { SmidePairHMM, SmideForwardMatrix, SmideStateIndex } from '../../smide';
import { FullEnvelope } from '../../envelope';
import { LogProfile } from '../../felsenstein';

// True -Infinity for the CPU reference (the GPU's f32 sentinel is mapped to
// -Infinity by gpuF on readback, so the CPU side must use -Infinity too — not
// the literal -3.4e38, which is a *finite* f64 and breaks the finiteness check).
const NEG_INF = -Infinity;
const gpuF = (v: number): number => (v < -1e30 ? -Infinity : v);

function lse(a: number[]): number {
    let m = -Infinity; for (const v of a) if (v > m) m = v;
    if (m === -Infinity) return -Infinity;
    let s = 0; for (const v of a) s += Math.exp(v - m); return m + Math.log(s);
}

function makeHMM(): SmidePairHMM {
    const alphabet = ['A', 'C', 'G', 'T'];
    const h = new SmidePairHMM(alphabet);
    const lp = (p: number) => (p > 0 ? Math.log(p) : -Infinity);
    const set = (f: SmideStateIndex, t: SmideStateIndex, p: number) => h.setLogTransitionMatrixEntry(f, t, lp(p));
    const S = SmideStateIndex.SmideStateS, M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD, E = SmideStateIndex.SmideStateE;
    const tp = 0.05, st = 1 - 3 * tp;
    set(S, M, st); set(S, I, tp); set(S, D, tp); set(S, E, tp);
    set(M, M, st); set(M, I, tp); set(M, D, tp); set(M, E, tp);
    set(I, M, tp); set(I, I, st); set(I, D, tp); set(I, E, tp);
    set(D, M, tp); set(D, I, 0); set(D, D, st + tp); set(D, E, tp);
    h.setLogSubstitutionMatrix([
        [0.1, 0.0, 0.15, 0.0], [0.0, 0.175, 0.0, 0.075], [0.15, 0.0, 0.1, 0.0], [0.0, 0.075, 0.0, 0.175],
    ].map((r) => r.map(lp)));
    h.setLogInsertionProbabilities([0.25, 0.25, 0.25, 0.25].map(lp));
    h.setLogDeletionProbabilities([0.25, 0.25, 0.25, 0.25].map(lp));
    return h;
}

function deltaProfile(syms: number[]): LogProfile {
    return syms.map((s) => { const r = new Array(4).fill(-Infinity); r[s] = 0; return r; });
}

// log_match[i*Ly + j] = profile-level odds[E] match emission of M at (i+1, j+1)
// (matches the fixed SmideForwardMatrix): premultiply x by the substitution
// matrix, then divide by the per-position deletion/insertion backgrounds.
function buildLogMatch(h: SmidePairHMM, x: LogProfile, y: LogProfile): Float32Array {
    const A = 4, Lx = x.length, Ly = y.length;
    const emit = h.getLogEmissionFunction();
    const sub: number[][] = [], ins: number[] = [], del: number[] = [];
    for (let a = 0; a < A; a++) { const row: number[] = []; for (let b = 0; b < A; b++) row.push(emit(SmideStateIndex.SmideStateM, a, b)); sub.push(row); ins.push(emit(SmideStateIndex.SmideStateI, null, a)); del.push(emit(SmideStateIndex.SmideStateD, a, null)); }
    const xOdds = x.map((xi) => Array.from({ length: A }, (_, b) => lse(xi.map((xv, k) => xv + sub[k][b]))));
    const logExD = x.map((xi) => lse(xi.map((xv, k) => xv + del[k])));
    const logEyI = y.map((yj) => lse(yj.map((yv, k) => yv + ins[k])));
    const lm = new Float32Array(Math.max(1, Lx * Ly));
    for (let i = 0; i < Lx; i++) for (let j = 0; j < Ly; j++) lm[i * Ly + j] = lse(xOdds[i].map((xv, k) => xv + y[j][k])) - logExD[i] - logEyI[j];
    return lm;
}

// On-the-fly emission inputs for the strip kernels, profile-level odds[E].  The
// kernel computes lm(i,j) = lse_k(xOdds[i][k] + y[j][k]); to get odds[E] the host
// premultiplies x by the substitution matrix and folds the −logExD[i]/−logEyI[j]
// single-sequence backgrounds into xOdds/yProf (each constant across the reduced
// letter ⇒ passes straight through the kernel's lse).
const ALPH = 4;
function buildXOddsF32(h: SmidePairHMM, x: LogProfile): Float32Array {
    const emit = h.getLogEmissionFunction();
    const sub: number[][] = [], del: number[] = [];
    for (let a = 0; a < ALPH; a++) { const row: number[] = []; for (let b = 0; b < ALPH; b++) row.push(emit(SmideStateIndex.SmideStateM, a, b)); sub.push(row); del.push(emit(SmideStateIndex.SmideStateD, a, null)); }
    const out = new Float32Array(Math.max(1, x.length * ALPH));
    for (let i = 0; i < x.length; i++) {
        const logExD = lse(x[i].map((xv, k) => xv + del[k]));
        for (let b = 0; b < ALPH; b++) {
            const xo = lse(x[i].map((xv, k) => xv + sub[k][b]));
            out[i * ALPH + b] = xo === -Infinity ? xo : xo - logExD;
        }
    }
    return out;
}
function yProfF32(h: SmidePairHMM, y: LogProfile): Float32Array {
    const emit = h.getLogEmissionFunction();
    const ins: number[] = [];
    for (let a = 0; a < ALPH; a++) ins.push(emit(SmideStateIndex.SmideStateI, null, a));
    const out = new Float32Array(Math.max(1, y.length * ALPH));
    for (let j = 0; j < y.length; j++) {
        const logEyI = lse(y[j].map((yv, k) => yv + ins[k]));
        for (let k = 0; k < ALPH; k++) {
            const yv = y[j][k];
            out[j * ALPH + k] = yv === -Infinity ? yv : yv - logEyI;
        }
    }
    return out;
}

async function gpuStrip(host: WebGPUHost, h: SmidePairHMM, x: LogProfile, y: LogProfile, i0: number, i1: number, j0: number, j1: number, s0: number): Promise<number[][]> {
    const Ly = y.length;
    const ltFlat = new Float32Array(25);
    const lt = h.getLogTransitionMatrix();
    for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) ltFlat[a * 5 + b] = lt[a][b];
    const paramsBuf = uniformBuffer(host, 'strip-params', new Uint32Array([i0, i1, j0, j1, s0]));
    const ltBuf = storageBuffer(host, 'strip-lt', ltFlat);
    const xBuf = storageBuffer(host, 'strip-xodds', buildXOddsF32(h, x));
    const yBuf = storageBuffer(host, 'strip-y', yProfF32(h, y));
    const rowsBuf = emptyStorageBuffer(host, 'strip-rows', 2 * (Ly + 1) * 3 * 4);
    const outBuf = emptyStorageBuffer(host, 'strip-out', Math.max(Ly + 1, 256) * 3 * 4);
    const module = host.device.createShaderModule({ label: 'smide-strip', code: loadShader('smide_forward_strip.wgsl') });
    const pipeline = host.device.createComputePipeline({ label: 'smide-strip-pipe', layout: 'auto', compute: { module, entryPoint: 'main', constants: { LY: Ly, A: ALPH } } });
    const bg = host.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: ltBuf } }, { binding: 2, resource: { buffer: xBuf } }, { binding: 3, resource: { buffer: yBuf } }, { binding: 4, resource: { buffer: rowsBuf } }, { binding: 5, resource: { buffer: outBuf } },
    ] });
    const enc = host.device.createCommandEncoder();
    { const p = enc.beginComputePass(); p.setPipeline(pipeline); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1); p.end(); }
    host.queue.submit([enc.finish()]);
    const flat = await readBufferF32(host, outBuf, (Ly + 1) * 3);
    const row: number[][] = [];
    for (let j = 0; j <= Ly; j++) row.push([gpuF(flat[j * 3 + 0]), gpuF(flat[j * 3 + 1]), gpuF(flat[j * 3 + 2])]);
    return row; // row[j] = [M, I, D]
}

// CPU subrectangle Forward seeded s0@(i0,j0); returns row i1 as [j][M,I,D].
function cpuSubrectRow(h: SmidePairHMM, x: LogProfile, y: LogProfile, i0: number, i1: number, j0: number, j1: number, s0: number): number[][] {
    const lt = h.getLogTransitionMatrix();
    const lm = buildLogMatch(h, x, y);
    const Ly = y.length;
    const M = 0, I = 1, D = 2; const Sm = SmideStateIndex.SmideStateM, Si = SmideStateIndex.SmideStateI, Sd = SmideStateIndex.SmideStateD, Ss = SmideStateIndex.SmideStateS;
    const lmv = (i: number, j: number) => lm[i * Ly + j];
    let prev: number[][] = [], cur: number[][] = [];
    const mk = () => Array.from({ length: j1 + 1 }, () => [NEG_INF, NEG_INF, NEG_INF]);
    prev = mk();
    for (let i = i0; i <= i1; i++) {
        cur = mk();
        for (let j = j0; j <= j1; j++) {
            if (i > i0 && j > j0) { const ps = (s0 === Ss && i === i0 + 1 && j === j0 + 1) ? lt[Ss][Sm] : NEG_INF; cur[j][M] = lse([ps, prev[j - 1][M] + lt[Sm][Sm], prev[j - 1][I] + lt[Si][Sm], prev[j - 1][D] + lt[Sd][Sm]]) + lmv(i - 1, j - 1); }
            if (i > i0) { const ps = (s0 === Ss && i === i0 + 1 && j === j0) ? lt[Ss][Sd] : NEG_INF; cur[j][D] = lse([ps, prev[j][M] + lt[Sm][Sd], prev[j][I] + lt[Si][Sd], prev[j][D] + lt[Sd][Sd]]); }
            if (j > j0) { const ps = (s0 === Ss && i === i0 && j === j0 + 1) ? lt[Ss][Si] : NEG_INF; cur[j][I] = lse([ps, cur[j - 1][M] + lt[Sm][Si], cur[j - 1][I] + lt[Si][Si], cur[j - 1][D] + lt[Sd][Si]]); }
            if (i === i0 && j === j0 && s0 !== Ss) { const si = s0 - 1; cur[j][si] = lse([cur[j][si], 0]); }
        }
        prev = cur;
    }
    return prev;
}

async function gpuReverseStrip(host: WebGPUHost, h: SmidePairHMM, x: LogProfile, y: LogProfile, icut: number, i1: number, j0: number, j1: number, s1: number): Promise<number[][]> {
    const Lx = x.length, Ly = y.length;
    const ltFlat = new Float32Array(25);
    const lt = h.getLogTransitionMatrix();
    for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) ltFlat[a * 5 + b] = lt[a][b];
    const paramsBuf = uniformBuffer(host, 'rstrip-params', new Uint32Array([icut, i1, j0, j1, s1, Lx, Ly, 0]));
    const ltBuf = storageBuffer(host, 'rstrip-lt', ltFlat);
    const xBuf = storageBuffer(host, 'rstrip-xodds', buildXOddsF32(h, x));
    const yBuf = storageBuffer(host, 'rstrip-y', yProfF32(h, y));
    const rowsBuf = emptyStorageBuffer(host, 'rstrip-rows', 2 * (Ly + 1) * 3 * 4);
    const outBuf = emptyStorageBuffer(host, 'rstrip-out', Math.max(Ly + 1, 256) * 3 * 4);
    const module = host.device.createShaderModule({ label: 'smide-rstrip', code: loadShader('smide_reverse_strip.wgsl') });
    const pipeline = host.device.createComputePipeline({ label: 'smide-rstrip-pipe', layout: 'auto', compute: { module, entryPoint: 'main', constants: { LY: Ly, A: ALPH } } });
    const bg = host.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: ltBuf } }, { binding: 2, resource: { buffer: xBuf } }, { binding: 3, resource: { buffer: yBuf } }, { binding: 4, resource: { buffer: rowsBuf } }, { binding: 5, resource: { buffer: outBuf } },
    ] });
    const enc = host.device.createCommandEncoder();
    { const p = enc.beginComputePass(); p.setPipeline(pipeline); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1); p.end(); }
    host.queue.submit([enc.finish()]);
    const flat = await readBufferF32(host, outBuf, (Ly + 1) * 3);
    const row: number[][] = [];
    for (let j = 0; j <= Ly; j++) row.push([gpuF(flat[j * 3 + 0]), gpuF(flat[j * 3 + 1]), gpuF(flat[j * 3 + 2])]);
    return row;
}

// CPU backward strip seeded s1@(i1,j1); returns row icut as [j][M,I,D].  Mirrors
// ts/smide.ts smideReverseStripLastRow.
function cpuReverseRow(h: SmidePairHMM, x: LogProfile, y: LogProfile, icut: number, i1: number, j0: number, j1: number, s1: number): number[][] {
    const lt = h.getLogTransitionMatrix();
    const lm = buildLogMatch(h, x, y);
    const Lx = x.length, Ly = y.length;
    const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD, E = SmideStateIndex.SmideStateE;
    const lmv = (i: number, j: number) => lm[i * Ly + j];
    const mk = () => Array.from({ length: j1 + 1 }, () => [NEG_INF, NEG_INF, NEG_INF]);
    const calc = (i: number, j: number, s: number, cur: number[][], next: number[][]): number => {
        const t: number[] = [];
        if (i === i1 && j === j1 && s === s1) t.push(0);
        if (s1 === E && i === Lx && j === Ly) t.push(lt[s][E]);
        if (i < i1 && j < j1) t.push(lt[s][M] + lmv(i, j) + next[j + 1][0]);
        if (j < j1) t.push(lt[s][I] + cur[j + 1][1]);
        if (i < i1) t.push(lt[s][D] + next[j][2]);
        return lse(t);
    };
    let next = mk();
    for (let i = i1; i >= icut; i--) {
        const cur = mk();
        for (let j = j1; j >= j0; j--) { cur[j][0] = calc(i, j, M, cur, next); cur[j][1] = calc(i, j, I, cur, next); cur[j][2] = calc(i, j, D, cur, next); }
        next = cur;
    }
    return next;
}

function cmp(label: string, gpu: number[][], cpu: number[][], j0: number, j1: number): boolean {
    let maxAbs = 0, bad = 0, msg = '';
    for (let j = j0; j <= j1; j++) for (let s = 0; s < 3; s++) {
        const c = cpu[j][s], g = gpu[j][s];
        const cF = Number.isFinite(c), gF = Number.isFinite(g);
        if (cF !== gF) { bad++; if (!msg) msg = `finiteness j=${j} s=${s} cpu=${c} gpu=${g}`; continue; }
        if (cF && gF) { if (Math.max(c, g) < -15) continue; const d = Math.abs(c - g); if (d > maxAbs) maxAbs = d; if (d > 1e-3) { bad++; if (!msg) msg = `j=${j} s=${s} cpu=${c.toFixed(6)} gpu=${g.toFixed(6)} d=${d.toExponential(2)}`; } }
    }
    if (bad === 0) { console.log(`  ${label}: OK (maxAbs=${maxAbs.toExponential(2)})`); return true; }
    console.log(`  ${label}: MISMATCH (${bad}, maxAbs=${maxAbs.toExponential(2)}) ${msg}`); return false;
}

async function main() {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter'); return; }
    const h = makeHMM();
    const x = deltaProfile([0, 2, 1, 3, 0, 2]);
    const y = deltaProfile([0, 1, 2, 0, 3]);
    const Lx = x.length, Ly = y.length;
    let ok = true;

    // (1) Top-level S-seeded strip: row iCut == full forward's row iCut.
    const fwd = new SmideForwardMatrix(h, x, y, FullEnvelope(Lx, Ly, h.getNumStates()));
    for (const iCut of [1, 3, Lx]) {
        const gpu = await gpuStrip(host, h, x, y, 0, iCut, 0, Ly, SmideStateIndex.SmideStateS);
        const cpu: number[][] = [];
        for (let j = 0; j <= Ly; j++) cpu.push([fwd.getLogF(iCut, j, SmideStateIndex.SmideStateM), fwd.getLogF(iCut, j, SmideStateIndex.SmideStateI), fwd.getLogF(iCut, j, SmideStateIndex.SmideStateD)]);
        ok = cmp(`top-level S, iCut=${iCut}`, gpu, cpu, 0, Ly) && ok;
    }

    // (2) Seeded M-strip over an interior subrectangle, vs CPU subrect Forward.
    for (const [i0, i1, j0, j1, s0] of [[1, 4, 1, 4, SmideStateIndex.SmideStateM], [2, 5, 0, 3, SmideStateIndex.SmideStateD]] as number[][]) {
        const gpu = await gpuStrip(host, h, x, y, i0, i1, j0, j1, s0);
        const cpu = cpuSubrectRow(h, x, y, i0, i1, j0, j1, s0);
        ok = cmp(`seeded s0=${s0} [${i0},${i1}]×[${j0},${j1}]`, gpu, cpu, j0, j1) && ok;
    }

    // (2b) NO Ly CAP: top-level forward strip with Ly > 255 (multi-chunk column
    // sweep + on-the-fly emission) must equal the full-matrix row Lx.
    {
        const xb = deltaProfile([0, 2, 1, 3, 0]);                                  // Lx = 5
        const yb = deltaProfile(Array.from({ length: 300 }, (_, k) => k % 4));     // Ly = 300 > 255
        const Lxb = xb.length, Lyb = yb.length;
        const gpu = await gpuStrip(host, h, xb, yb, 0, Lxb, 0, Lyb, SmideStateIndex.SmideStateS);
        const fwdb = new SmideForwardMatrix(h, xb, yb, FullEnvelope(Lxb, Lyb, h.getNumStates()));
        const cpu: number[][] = [];
        for (let j = 0; j <= Lyb; j++) cpu.push([fwdb.getLogF(Lxb, j, SmideStateIndex.SmideStateM), fwdb.getLogF(Lxb, j, SmideStateIndex.SmideStateI), fwdb.getLogF(Lxb, j, SmideStateIndex.SmideStateD)]);
        ok = cmp(`no-cap forward Ly=${Lyb}`, gpu, cpu, 0, Lyb) && ok;
    }

    // (3) REVERSE strip: top-level (s1=E at the global end) + seeded M/D sub-strips.
    for (const iCut of [Lx - 1, 3, 0]) {
        const gpu = await gpuReverseStrip(host, h, x, y, iCut, Lx, 0, Ly, SmideStateIndex.SmideStateE);
        const cpu = cpuReverseRow(h, x, y, iCut, Lx, 0, Ly, SmideStateIndex.SmideStateE);
        ok = cmp(`reverse top-level E, iCut=${iCut}`, gpu, cpu, 0, Ly) && ok;
    }
    for (const [icut, i1, j0, j1, s1] of [[1, 4, 1, 4, SmideStateIndex.SmideStateM], [2, 5, 0, 3, SmideStateIndex.SmideStateD]] as number[][]) {
        const gpu = await gpuReverseStrip(host, h, x, y, icut, i1, j0, j1, s1);
        const cpu = cpuReverseRow(h, x, y, icut, i1, j0, j1, s1);
        ok = cmp(`reverse seeded s1=${s1} [${icut},${i1}]×[${j0},${j1}]`, gpu, cpu, j0, j1) && ok;
    }

    // (3b) NO Ly CAP: reverse top-level strip with Ly > 255 (multi-chunk reverse sweep).
    {
        const xb = deltaProfile([0, 2, 1, 3, 0]);
        const yb = deltaProfile(Array.from({ length: 300 }, (_, k) => k % 4));
        const Lxb = xb.length, Lyb = yb.length;
        for (const iCut of [Lxb - 1, 0]) {
            const gpu = await gpuReverseStrip(host, h, xb, yb, iCut, Lxb, 0, Lyb, SmideStateIndex.SmideStateE);
            const cpu = cpuReverseRow(h, xb, yb, iCut, Lxb, 0, Lyb, SmideStateIndex.SmideStateE);
            ok = cmp(`no-cap reverse Ly=${Lyb}, iCut=${iCut}`, gpu, cpu, 0, Lyb) && ok;
        }
    }

    if (ok) console.log('PASS: WebGPU SMIDE forward+reverse strips match the TS reference at atol=1e-3');
    else { console.log('FAIL: WebGPU SMIDE strip parity mismatch'); process.exitCode = 1; }
}

main().then(() => process.exit(process.exitCode ?? 0)).catch((e) => { console.error('FAIL:', e); process.exit(1); });
