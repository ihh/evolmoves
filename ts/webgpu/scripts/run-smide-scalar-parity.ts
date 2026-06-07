/**
 * Parity check for the SMIDE WGSL `scalarOnly` readback (Stage 2).
 *
 * scalarOnly=true reads back ONLY the 3-float final DP cell instead of the
 * whole (Lx+1)(Ly+1)×3 matrix — the dominant cost of prob-only callers
 * (logAlignNodesProb reads just getLogF(Lx,Ly,E)).  It runs the SAME
 * logMatch + row-scan kernels as scalarOnly=false, so getLogForward() and
 * getLogF(Lx,Ly,E) must agree to f32 precision with both the full-matrix
 * GPU read AND the TS CPU reference.  This script drives the production
 * dispatcher across full / banded / local envelopes at DNA (A=4) and
 * protein (A=20) scale.
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-smide-scalar-parity.ts
 * Judge by the printed PASS/FAIL sentinel (teardown may SIGSEGV post-success).
 */
import { tryGetHost } from '../host';
import { smideForwardWebGPU } from '../dispatchers/smide';
import { SmideForwardMatrix, SmideStateIndex } from '../../smide';
import { MakeEnvelope, PairwiseEnvelopeCoordinates } from '../../history';
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { LogProfile } from '../../hmm';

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
function seq(n: number, A: number, sd: number): number[] {
    const out: number[] = []; let s = sd >>> 0;
    for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; out.push(s % A); }
    return out;
}
// Multi-residue (soft) log-profiles: every letter gets nonzero mass, so
// xOdds[i,k] = lse_b(x[i,b]+logOdds[b,k]) is a genuine A-term reduction —
// this is what stresses the f32 on-GPU xOdds vs the f64 host/TS reference
// (delta-PSWMs make that reduction a single exact term).  Models the
// Felsenstein root PSWMs the MCMC actually feeds the Forward.
function softPSWM(symbols: number[], A: number, sd: number): LogProfile {
    let s = sd >>> 0;
    return symbols.map((dom) => {
        const probs = new Array<number>(A);
        let tot = 0;
        for (let k = 0; k < A; k++) {
            s = (s * 1103515245 + 12345) & 0x7fffffff;
            const w = (k === dom ? 4 : 0) + 0.05 + (s % 1000) / 1000; // dominant + spread
            probs[k] = w; tot += w;
        }
        return probs.map((w) => Math.log(w / tot));
    });
}

async function runCase(
    label: string, A: number, Lx: number, Ly: number, K: number,
    envCoords: PairwiseEnvelopeCoordinates, soft = false,
): Promise<boolean> {
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.3);
    const x = soft ? softPSWM(seq(Lx, A, 11), A, 7) : deltaPSWM(seq(Lx, A, 11), A);
    const y = soft ? softPSWM(seq(Ly, A, 29), A, 13) : deltaPSWM(seq(Ly, A, 29), A);
    const pairs: [number, number][] = [];
    for (let k = 0; k < Math.min(Lx, Ly); k++) pairs.push([k, k]);
    const guide = new PairwiseAlignment(pairs, Lx, Ly);

    const env = MakeEnvelope(Lx, Ly, hmm, guide, K, envCoords);
    const cpu = new SmideForwardMatrix(hmm, x, y, env);
    const gpuFull = await smideForwardWebGPU(hmm, x, y, guide, K, envCoords, 0, false);
    const gpuScalar = await smideForwardWebGPU(hmm, x, y, guide, K, envCoords, 0, true);
    if (!gpuFull || !gpuScalar) { console.log(`SKIP ${label}: dispatcher returned null`); return true; }

    const E = SmideStateIndex.SmideStateE;
    const lzCpu = cpu.getLogForward();
    const lzFull = gpuFull.getLogForward();
    const lzScalar = gpuScalar.getLogForward();
    const eFull = gpuFull.getLogF(Lx, Ly, E);
    const eScalar = gpuScalar.getLogF(Lx, Ly, E);

    // scalar vs full GPU: same kernels, same final cell ⇒ bit-tight.
    const dScalarVsFull = Math.abs(lzScalar - lzFull);
    const dEScalarVsFull = Math.abs(eScalar - eFull);
    // scalar vs CPU: f32 forward drift.
    const dScalarVsCpu = Math.abs(lzScalar - lzCpu);

    // traceback must throw in scalarOnly mode (it has no interior cells).
    let threw = false;
    try { gpuScalar.traceback({ next: () => 0.5 } as never); } catch { threw = true; }

    const ok = dScalarVsFull < 1e-4 && dEScalarVsFull < 1e-4 && dScalarVsCpu < 1e-3 && threw;
    const tag = ok ? 'OK' : 'MISMATCH';
    console.log(`  ${label}: ${tag} (scalar-vs-fullGPU logZ d=${dScalarVsFull.toExponential(2)}, E d=${dEScalarVsFull.toExponential(2)}; scalar-vs-CPU d=${dScalarVsCpu.toExponential(2)}; tracebackThrew=${threw})`);
    return ok;
}

async function main() {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter available'); return; }
    let ok = true;
    // DNA (A=4)
    ok = (await runCase('DNA full   100²', 4, 100, 100, Infinity, null)) && ok;
    ok = (await runCase('DNA banded 100² K=8', 4, 100, 96, 8, null)) && ok;
    ok = (await runCase('DNA local  100² [10,10]-[80,76] K=6', 4, 100, 96, 6, [[10, 10], [80, 76]])) && ok;
    // protein (A=20)
    ok = (await runCase('PRO full   150²', 20, 150, 150, Infinity, null)) && ok;
    ok = (await runCase('PRO banded 300² K=20', 20, 300, 300, 20, null)) && ok;
    ok = (await runCase('PRO full   300²', 20, 300, 300, Infinity, null)) && ok;
    // Multi-residue (soft) profiles — stress the f32 on-GPU xOdds reduction
    // (delta-PSWMs above make that reduction a single exact term).
    ok = (await runCase('PRO soft full   150²', 20, 150, 150, Infinity, null, true)) && ok;
    ok = (await runCase('PRO soft banded 200² K=16', 20, 200, 200, 16, null, true)) && ok;
    ok = (await runCase('DNA soft full   100²', 4, 100, 100, Infinity, null, true)) && ok;

    if (ok) {
        console.log('PASS: WGSL SMIDE scalarOnly readback matches full-matrix GPU + TS CPU (atol 1e-4 GPU, 1e-3 CPU) and traceback guards');
    } else {
        console.log('FAIL: WGSL SMIDE scalarOnly parity mismatch');
        process.exitCode = 1;
    }
}

main()
    .then(() => process.exit(process.exitCode ?? 0))
    .catch((e) => { console.error('FAIL: unhandled exception:', e); process.exit(1); });
