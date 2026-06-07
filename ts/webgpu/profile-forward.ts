/**
 * Platform calibration for the SMIDE Forward dispatch thresholds.
 *
 * `profileForwardThresholds()` runs quick warm benchmarks of the three
 * full-envelope backends — WASM (CPU), the GPU row-scan kernel, and the GPU
 * anti-diagonal kernel — across a geometric size series, and reports the two
 * speed crossovers as recommended {@link ForwardThresholds}:
 *   - gpuMinGeoMean        = smallest √(Lx·Ly) where the faster GPU kernel beats
 *                            WASM (below it, stay on the CPU);
 *   - rowscanAntidiagGeoMean = smallest √(Lx·Ly) where anti-diag beats row-scan.
 * It also reports the device's max storage-buffer size as guidance for the
 * VRAM-bound `gpuQuadraticCellLimit`.
 *
 * It does NOT mutate the live thresholds — it returns a recommendation; the
 * caller applies it via `setForwardThresholds(result.recommended)` (or an MCMC
 * config).  Returns null if no WebGPU adapter is available.
 *
 * The crossover depends on the alphabet size (more work per cell ⇒ the GPU wins
 * sooner), so profile with the alphabet you run (default A=20, protein).
 */
import { tryGetHost } from './host';
import { smideForwardWebGPU, smideForwardAntidiagWebGPU } from './dispatchers/smide';
import { makeSmideForward, setForceTsFallback, SmideForwardLike } from '../wasm/smide-wasm';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { LogProfile } from '../hmm';
import { ForwardThresholds } from '../forward-thresholds';

export interface ForwardProfileRow {
    geoMean: number;
    /** median ms per call, or null (not measured / backend unavailable). */
    wasmMs: number | null;
    rowscanMs: number | null;
    antidiagMs: number | null;
}

export interface ForwardProfileResult {
    alphabetSize: number;
    rows: ForwardProfileRow[];
    /** Recommended overrides to pass to setForwardThresholds(). */
    recommended: Partial<ForwardThresholds>;
    /** device.limits.maxStorageBufferBindingSize (bytes), for VRAM guidance. */
    deviceMaxStorageBytes: number | null;
    /** Suggested gpuQuadraticCellLimit from the above (cells; 80% safety). */
    suggestedGpuCellLimit: number | null;
}

function makeParams(A: number): TKF92Params {
    const alphabet = Array.from({ length: A }, (_, i) => String.fromCharCode(65 + i));
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) rate.setRate(i, j, 1 / A);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.4 } };
}
function seq(n: number, A: number, sd: number): number[] {
    const out: number[] = []; let s = sd >>> 0;
    for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; out.push(s % A); }
    return out;
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}
const now = (): number => Number(process.hrtime.bigint()) / 1e6;
function median(a: number[]): number { const s = [...a].sort((p, q) => p - q); return s[s.length >> 1]; }

async function timeForward(
    build: () => Promise<SmideForwardLike | null> | SmideForwardLike | null,
    reps: number,
): Promise<number | null> {
    const warm = await build();
    if (!warm) return null;
    warm.getLogForward();
    warm.free?.();
    const ts: number[] = [];
    for (let n = 0; n < reps; n++) {
        const t0 = now();
        const f = await build();
        if (!f) return null;
        f.getLogForward();
        f.free?.();
        ts.push(now() - t0);
    }
    return median(ts);
}

export async function profileForwardThresholds(opts?: {
    alphabetSize?: number;
    sizes?: number[];
    /** Cap above which WASM is skipped (it has clearly lost by then; keeps the
     *  profiler quick).  Default 1000. */
    wasmMaxGeoMean?: number;
}): Promise<ForwardProfileResult | null> {
    const host = await tryGetHost();
    if (!host) return null;
    const A = opts?.alphabetSize ?? 20;
    const sizes = opts?.sizes ?? [64, 100, 150, 200, 300, 500, 800, 1200, 1600, 2000];
    const wasmMax = opts?.wasmMaxGeoMean ?? 1000;
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.3);
    setForceTsFallback(false);

    const rows: ForwardProfileRow[] = [];
    for (const L of sizes) {
        const reps = L >= 1200 ? 3 : L >= 400 ? 6 : 12;
        const x = deltaPSWM(seq(L, A, 11), A);
        const y = deltaPSWM(seq(L, A, 29), A);
        const guide = new PairwiseAlignment([], L, L);
        const wasmMs = L <= wasmMax
            ? await timeForward(() => makeSmideForward(hmm, x, y, guide, Infinity, null), reps)
            : null;
        const rowscanMs = await timeForward(() => smideForwardWebGPU(hmm, x, y, 0, true), reps);
        const antidiagMs = await timeForward(() => smideForwardAntidiagWebGPU(hmm, x, y, 0, true), reps);
        rows.push({ geoMean: L, wasmMs, rowscanMs, antidiagMs });
    }

    // gpuMinGeoMean: smallest geo-mean where the faster GPU kernel beats WASM.
    let gpuMin: number | undefined;
    for (const r of rows) {
        if (r.wasmMs == null) continue;
        const g = Math.min(r.rowscanMs ?? Infinity, r.antidiagMs ?? Infinity);
        if (g < r.wasmMs) { gpuMin = r.geoMean; break; }
    }
    // rowscanAntidiagGeoMean: smallest geo-mean where anti-diag beats row-scan.
    let raMin: number | undefined;
    for (const r of rows) {
        if (r.antidiagMs != null && r.rowscanMs != null && r.antidiagMs < r.rowscanMs) { raMin = r.geoMean; break; }
    }

    const maxStore = (host.device.limits?.maxStorageBufferBindingSize ?? null) as number | null;
    // dp is (Lx+1)(Ly+1)*3 f32; keep it within 80% of the max binding.
    const suggestedGpuCellLimit = maxStore != null ? Math.floor((maxStore * 0.8) / (3 * 4)) : null;

    const recommended: Partial<ForwardThresholds> = {};
    if (gpuMin != null) recommended.gpuMinGeoMean = gpuMin;
    if (raMin != null) recommended.rowscanAntidiagGeoMean = raMin;
    if (suggestedGpuCellLimit != null) recommended.gpuQuadraticCellLimit = suggestedGpuCellLimit;

    return { alphabetSize: A, rows, recommended, deviceMaxStorageBytes: maxStore, suggestedGpuCellLimit };
}
