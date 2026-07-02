/**
 * WASM-accelerated dynfield moment-matching field-pruning block log-likelihood (LF-6), with TS
 * fallback.
 *
 * The DP unit is `dynfieldMMKernel` (`ts/cluster/dynfield-kernel.ts`): a pure function over the
 * host-precomputed flat tables ({@link DynfieldKernelInputs}) — the per-(class,field) matrix
 * exponentials `branchP` are built host-side by `dynfieldTreePrecompute` (mathjs `expm`), and this
 * wrapper forwards the already-flat typed arrays to the Rust kernel
 * ({@link dynfield_mm_block_log_lik_wasm}), returning its f64 result or `null` when the WASM artifact
 * is missing (fresh checkout without `npm run build:wasm`, or browser without init).
 *
 * f64 throughout — bit-for-bit vs the TS reference modulo `exp`/`ln` ULP differences between the JS
 * `Math` and Rust `std` libms (the parity test allows 1e-9, the repo's TS↔WASM convention).
 */
import { getWasmModuleSync } from './wasm-loader';
import { Real } from '../mathutil';
import { DynfieldKernelInputs } from '../cluster/dynfield-kernel';

interface WasmModule {
    dynfield_mm_block_log_lik_wasm(
        l: number,
        a: number,
        m: number,
        n_nodes: number,
        root_node: number,
        is_leaf: Uint8Array,
        residue: Int32Array,
        child_offsets: Int32Array,
        child_count: Int32Array,
        child_ids: Int32Array,
        child_edge: Int32Array,
        branch_p: Float64Array,
        beta: Float64Array,
        pf_row: Float64Array,
        rho: Float64Array,
        pi_field: Float64Array,
        classes: Int32Array,
    ): number;
}

/** The shared loader, narrowed to this shim's kernel surface.  Node: lazily
 *  requires rust/pkg on first call.  Browser: returns the module initialised by
 *  initBrowserWasm() (throws if called pre-init — see wasm-loader). */
function tryLoadWasm(): WasmModule | null {
    return getWasmModuleSync() as unknown as WasmModule | null;
}

/** Whether the WASM dynfield kernel is loadable in this environment. */
export function dynfieldWasmAvailable(): boolean {
    return tryLoadWasm() !== null;
}

/** Run the dynfield MM field-pruning kernel over precomputed flat inputs via WASM, or `null` if WASM
 *  is unavailable.  The caller composes this with `dynfieldTreePrecompute` and falls back to the TS
 *  `dynfieldMMKernel` on `null`. */
export function dynfieldMMKernelWasmOrNull(inp: DynfieldKernelInputs): Real | null {
    const wasm = tryLoadWasm();
    if (!wasm) return null;
    return wasm.dynfield_mm_block_log_lik_wasm(
        inp.L, inp.A, inp.m, inp.nNodes, inp.rootNode,
        inp.isLeaf, inp.residue, inp.childOffsets, inp.childCount, inp.childIds, inp.childEdge,
        inp.branchP, inp.beta, inp.pfRow, inp.rho, inp.piField, inp.classes,
    );
}
