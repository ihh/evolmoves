/**
 * Parity check for the WGSL anti-diagonal SMIDE Forward dispatcher
 * (`smideForwardAntidiagWebGPU`), FULL envelope only.
 *
 * The anti-diagonal traversal spreads each diagonal d=i+j across many SMs (one
 * compute pass per diagonal); it shares the on-GPU emission precompute (xOdds →
 * logMatch) and the SmideForwardLike wrapper with the row-scan dispatcher via
 * smideForwardWebGPUCore, so a mismatch isolates the traversal itself.  Three
 * checks per case:
 *   1. full-matrix cell-by-cell agreement with the ROW-SCAN GPU path (both f32,
 *      different reassociation ⇒ tiny drift) over every (i,j,M/I/D) cell;
 *   2. log-Forward agreement with the TS CPU oracle (f32 drift, atol 1e-3);
 *   3. scalarOnly logZ/E == full-matrix logZ/E, and scalar traceback throws.
 * Plus a large case (1000²) that the anti-diagonal path actually wins, checked
 * logZ-only against both rowscan and the oracle.
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-smide-antidiag-parity.ts
 * Judge by the printed PASS/FAIL sentinel (teardown may SIGSEGV post-success).
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { tryGetHost } from '../host';
import { smideForwardWebGPU, smideForwardAntidiagWebGPU } from '../dispatchers/smide';
import { SmideForwardMatrix, SmideStateIndex } from '../../smide';
import { MakeEnvelope } from '../../history';
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { LogProfile } from '../../hmm';
import { seededRNG } from '../../rng';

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
// Site-class mixture: C classes of Ablk letters → augmented alphabet C·Ablk, a
// block-diagonal Q.  Each class gets a DISTINCT rate so the blocks differ — this
// exercises the block-packed xOdds path (the (C·Ablk)²→C·Ablk² refactor): a wrong
// block index or stride would cross-contaminate classes and break parity.
function makeBlockyParams(C: number, Ablk: number): TKF92Params {
    const alphabet = Array.from({ length: Ablk }, (_, i) => String.fromCharCode(65 + i));
    const blocks: DenseRateMatrix[] = [];
    for (let c = 0; c < C; c++) {
        const rate = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
        const scale = (c + 1) / Ablk; // per-class rate, distinct across blocks
        for (let i = 0; i < Ablk; i++) for (let j = 0; j < Ablk; j++) if (i !== j) rate.setRate(i, j, scale);
        rate.setNegativeDiagonal();
        blocks.push(rate);
    }
    const weights = Array.from({ length: C }, () => 1 / C);
    return { sub: new BlockyRateMatrix(blocks, weights), indel: { lambda: 0.05, mu: 0.07, r: 0.4 } };
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}
function seq(n: number, A: number, sd: number): number[] {
    const out: number[] = []; let s = sd >>> 0;
    for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; out.push(s % A); }
    return out;
}
function softPSWM(symbols: number[], A: number, sd: number): LogProfile {
    let s = sd >>> 0;
    return symbols.map((dom) => {
        const probs = new Array<number>(A); let tot = 0;
        for (let k = 0; k < A; k++) {
            s = (s * 1103515245 + 12345) & 0x7fffffff;
            const w = (k === dom ? 4 : 0) + 0.05 + (s % 1000) / 1000; probs[k] = w; tot += w;
        }
        return probs.map((w) => Math.log(w / tot));
    });
}

// Max abs diff of two finite values; treat (−∞,−∞) as 0 and (−∞,finite) as ∞.
function cellDiff(a: number, b: number): number {
    const aInf = !isFinite(a), bInf = !isFinite(b);
    if (aInf && bInf) return 0;
    if (aInf !== bInf) return Infinity;
    return Math.abs(a - b);
}

async function runCase(
    label: string, A: number, Lx: number, Ly: number, soft = false,
    params?: TKF92Params,
): Promise<boolean> {
    const hmm = new TKF92JointPairHMM(params ?? makeParams(A), 0.3);
    const x = soft ? softPSWM(seq(Lx, A, 11), A, 7) : deltaPSWM(seq(Lx, A, 11), A);
    const y = soft ? softPSWM(seq(Ly, A, 29), A, 13) : deltaPSWM(seq(Ly, A, 29), A);

    const env = MakeEnvelope(Lx, Ly, hmm, new PairwiseAlignment([], Lx, Ly), Infinity, null);
    const cpu = new SmideForwardMatrix(hmm, x, y, env);
    const rs = await smideForwardWebGPU(hmm, x, y, 0, false);
    const adFull = await smideForwardAntidiagWebGPU(hmm, x, y, 0, false);
    const adScalar = await smideForwardAntidiagWebGPU(hmm, x, y, 0, true);
    if (!rs || !adFull || !adScalar) { console.log(`SKIP ${label}: dispatcher returned null`); return true; }

    // (1) full-matrix cell-by-cell: anti-diag vs row-scan.
    let maxCell = 0;
    for (let i = 0; i <= Lx; i++) {
        for (let j = 0; j <= Ly; j++) {
            for (const st of [M, I, D]) {
                maxCell = Math.max(maxCell, cellDiff(adFull.getLogF(i, j, st), rs.getLogF(i, j, st)));
            }
        }
    }
    // (2) logZ vs CPU oracle.
    const dZcpu = Math.abs(adFull.getLogForward() - cpu.getLogForward());
    // (3) scalar vs full (same kernels) + traceback guard.
    const dZscalar = Math.abs(adScalar.getLogForward() - adFull.getLogForward());
    const dEscalar = Math.abs(adScalar.getLogF(Lx, Ly, E) - adFull.getLogF(Lx, Ly, E));
    let threw = false;
    try { adScalar.traceback({ next: () => 0.5 } as never); } catch { threw = true; }

    const ok = maxCell < 1e-3 && dZcpu < 1e-3 && dZscalar < 1e-4 && dEscalar < 1e-4 && threw;
    console.log(`  ${label}: ${ok ? 'OK' : 'MISMATCH'} (cell|ad-rs|=${maxCell.toExponential(2)}, logZ|ad-cpu|=${dZcpu.toExponential(2)}, scalar|s-f|=${dZscalar.toExponential(2)}, tbThrew=${threw})`);
    return ok;
}

// Large regime the anti-diagonal is FOR: logZ-only vs rowscan + oracle.
async function runLarge(label: string, A: number, L: number): Promise<boolean> {
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.3);
    const x = deltaPSWM(seq(L, A, 11), A);
    const y = deltaPSWM(seq(L, A, 29), A);
    const env = MakeEnvelope(L, L, hmm, new PairwiseAlignment([], L, L), Infinity, null);
    const cpu = new SmideForwardMatrix(hmm, x, y, env);
    const rs = await smideForwardWebGPU(hmm, x, y, 0, true);
    const ad = await smideForwardAntidiagWebGPU(hmm, x, y, 0, true);
    if (!rs || !ad) { console.log(`SKIP ${label}: dispatcher returned null`); return true; }
    const dRs = Math.abs(ad.getLogForward() - rs.getLogForward());
    const dCpu = Math.abs(ad.getLogForward() - cpu.getLogForward());
    // f32 forward drift grows with L; 1000² needs a looser absolute tol vs f64.
    const ok = dRs < 5e-3 && dCpu < 5e-1;
    console.log(`  ${label}: ${ok ? 'OK' : 'MISMATCH'} (logZ|ad-rs|=${dRs.toExponential(2)}, logZ|ad-cpu|=${dCpu.toExponential(2)})`);
    return ok;
}

// traceback (full) yields a valid S..E path with finite density.
async function runTraceback(label: string, A: number, Lx: number, Ly: number): Promise<boolean> {
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.3);
    const x = deltaPSWM(seq(Lx, A, 5), A);
    const y = deltaPSWM(seq(Ly, A, 17), A);
    const ad = await smideForwardAntidiagWebGPU(hmm, x, y, 0, false);
    if (!ad) { console.log(`SKIP ${label}: null`); return true; }
    const { path, logProb } = ad.traceback(seededRNG(123));
    const ok = path.length >= 2 && path[0] === S && path[path.length - 1] === E && isFinite(logProb);
    console.log(`  ${label}: ${ok ? 'OK' : 'MISMATCH'} (|path|=${path.length}, S..E=${path[0] === S && path[path.length - 1] === E}, logProb=${logProb.toFixed(3)})`);
    return ok;
}

async function main() {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter available'); return; }
    let ok = true;
    // Correctness (full-matrix anti-diag vs rowscan + logZ vs oracle).
    for (const [Lx, Ly] of [[1, 1], [5, 7], [40, 38], [60, 50], [0, 4], [4, 0], [0, 0]] as Array<[number, number]>) {
        ok = (await runCase(`DNA ${Lx}×${Ly}`, 4, Lx, Ly)) && ok;
    }
    ok = (await runCase('DNA full 100²', 4, 100, 100)) && ok;
    ok = (await runCase('PRO full 150²', 20, 150, 150)) && ok;
    ok = (await runCase('PRO full 300²', 20, 300, 300)) && ok;
    ok = (await runCase('PRO soft full 200²', 20, 200, 200, true)) && ok;
    // Site-class mixtures: block-packed xOdds path (the (C·A)²→C·A² refactor).
    // Augmented alphabet = C·Ablk; both delta and soft profiles, small + protein.
    ok = (await runCase('BLOCKY C2×A4 delta 5×7', 8, 5, 7, false, makeBlockyParams(2, 4))) && ok;
    ok = (await runCase('BLOCKY C2×A4 soft 40×38', 8, 40, 38, true, makeBlockyParams(2, 4))) && ok;
    ok = (await runCase('BLOCKY C4×A4 delta 30×26', 16, 30, 26, false, makeBlockyParams(4, 4))) && ok;
    ok = (await runCase('BLOCKY C10×A20 soft 60×50', 200, 60, 50, true, makeBlockyParams(10, 20))) && ok;
    // traceback validity.
    ok = (await runTraceback('PRO traceback 80×72', 20, 80, 72)) && ok;
    // large regime (the anti-diagonal's purpose).
    ok = (await runLarge('PRO large 1000²', 20, 1000)) && ok;

    if (ok) {
        console.log('PASS: WGSL anti-diagonal SMIDE Forward matches row-scan GPU (cell-for-cell) + TS CPU oracle (logZ)');
    } else {
        console.log('FAIL: WGSL anti-diagonal SMIDE Forward parity mismatch');
        process.exitCode = 1;
    }
}

main()
    .then(() => process.exit(process.exitCode ?? 0))
    .catch((e) => { console.error('FAIL: unhandled exception:', e); process.exit(1); });
