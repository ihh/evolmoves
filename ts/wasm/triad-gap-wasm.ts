/**
 * WASM-accelerated Triad gap-block 2D Forward DP, with TS fallback.
 *
 * Used by `TriadGapBlockMatrix` in `ts/tkf.ts`: when the rust/pkg WASM
 * artifact is present, the inner 2D DP runs in Rust+WASM; otherwise the
 * caller falls back to the in-process TS implementation.  Opt out at
 * runtime with `EVOLMOVES_DISABLE_WASM=1`.
 */
import { createRequire } from 'module';
import * as path from 'path';
import * as fs from 'fs';

import { Real } from '../mathutil';
import { PairHMMStateType } from '../hmm';
import { triadGapGpuEnabled } from '../gpu-policy';

const nodeRequire = createRequire(import.meta.url);

interface WasmTriadGapBlockMatrix {
    get_log_prob(d: number, s: number): number;
    free?: () => void;
}

interface WasmModule {
    triad_gap_block_matrix_wasm(
        log_t: Float64Array,
        state_type_codes: Uint8Array,
        d_max: number,
        s_max: number,
    ): WasmTriadGapBlockMatrix | undefined;
}

let wasmModule: WasmModule | null = null;
let wasmTriedLoad = false;

function tryLoadWasm(): WasmModule | null {
    if (wasmTriedLoad) return wasmModule;
    wasmTriedLoad = true;
    try {
        const here = path.dirname(new URL(import.meta.url).pathname);
        const pkg = path.resolve(here, '../../rust/pkg/evolmoves.js');
        if (!fs.existsSync(pkg)) return null;
        wasmModule = nodeRequire(pkg) as WasmModule;
    } catch {
        wasmModule = null;
    }
    return wasmModule;
}

let forceTsFallback = false;
export function setForceTsFallback(v: boolean): void {
    forceTsFallback = v;
}

export function wasmAvailable(): boolean {
    if (forceTsFallback) return false;
    if (typeof process !== 'undefined' && process.env.EVOLMOVES_DISABLE_WASM === '1') return false;
    return tryLoadWasm() !== null;
}

/** Map TS PairHMMStateType to the Rust GapStateType code (matches
 *  `wasm_api.rs` decoding):
 *  Rust codes: 0=Start, 1=End, 2=D, 3=I, 4=M, 5=N. */
function stateTypeCode(t: PairHMMStateType): number {
    switch (t) {
        case PairHMMStateType.StateTypeS: return 0;
        case PairHMMStateType.StateTypeE: return 1;
        case PairHMMStateType.StateTypeD: return 2;
        case PairHMMStateType.StateTypeI: return 3;
        case PairHMMStateType.StateTypeM: return 4;
        case PairHMMStateType.StateTypeN: return 5;
        default: return 5;
    }
}

/** Construct a WASM-backed gap-block matrix; returns null if WASM is
 *  unavailable or rejects the inputs. */
export function makeTriadGapBlockMatrixWasm(
    tLog: Real[][],
    stateTypes: PairHMMStateType[],
    dMax: number,
    sMax: number,
): WasmTriadGapBlockMatrix | null {
    if (!wasmAvailable()) return null;
    const mod = tryLoadWasm()!;
    const N = stateTypes.length;
    const logTFlat = new Float64Array(N * N);
    for (let i = 0; i < N; i++) {
        for (let j = 0; j < N; j++) {
            logTFlat[i * N + j] = tLog[i][j];
        }
    }
    const codes = new Uint8Array(N);
    for (let i = 0; i < N; i++) codes[i] = stateTypeCode(stateTypes[i]);
    const m = mod.triad_gap_block_matrix_wasm(logTFlat, codes, dMax, sMax);
    return m ?? null;
}

/**
 * Async variant of `makeTriadGapBlockMatrixWasm` (#157 + #160).
 * Tries WGSL > WASM > TS.  WGSL fires only when the program-wide GPU policy
 * enables it (`triadGapGpuEnabled()`, grouped with Felsenstein: `'felsenstein'`
 * or `'both'`); the per-call workload heuristic (`(dMax+1) × (sMax+1) ≥ 256`)
 * then lives in `gapBlockForwardWebGPU`.  `EVOLMOVES_DISABLE_WGSL=1` is the
 * global kill (see gpu-policy).
 */
export async function makeTriadGapBlockMatrixWasmAsync(
    tLog: Real[][],
    stateTypes: PairHMMStateType[],
    dMax: number,
    sMax: number,
): Promise<WasmTriadGapBlockMatrix | null> {
    if (triadGapGpuEnabled()) {
        try {
            const { gapBlockForwardWebGPU } = await import('../webgpu/dispatchers/gap-block');
            const wgslResult = await gapBlockForwardWebGPU(tLog, stateTypes, dMax, sMax);
            if (wgslResult !== null) return wgslResult;
        } catch (e) {
            if (typeof process !== 'undefined' && process.env.EVOLMOVES_DEBUG_WGSL === '1') {
                console.error('[gap-block async] WGSL dispatch failed, falling through:', e);
            }
        }
    }
    return makeTriadGapBlockMatrixWasm(tLog, stateTypes, dMax, sMax);
}
