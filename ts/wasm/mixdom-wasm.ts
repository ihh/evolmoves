/**
 * WASM-accelerated MixDom O(L^2) partition Forward DP (#239), with TS fallback.
 *
 * The DP unit is `mixdomForwardDP` (`ts/substmodels/mixdom.ts`): a pure function over the precomputed
 * per-domain tables ({@link MixDomDPInputs}).  This wrapper flattens those tables to the typed arrays
 * the Rust kernel ({@link mixdom_forward_log_z_wasm}) expects and returns its f64 result, or `null`
 * when the WASM artifact is missing OR the model has a NON-UNIFORM per-domain fragtype count `F`
 * (the kernel assumes a single `F`; the TS DP handles per-domain `F`, so the caller falls back).
 *
 * Detection is at first call: the `require` fails silently where `rust/pkg/evolmoves.js` is absent
 * (fresh checkout without `npm run build:wasm`, browser without init), and the wrapper returns `null`.
 *
 * f64 throughout — bit-for-bit vs the TS reference modulo `exp`/`ln` ULP differences between the JS
 * `Math` and Rust `std` libms (the parity test allows 1e-9, the repo's TS↔WASM convention).
 */
import { createRequire } from 'module';
import * as path from 'path';
import * as fs from 'fs';
import { Real } from '../mathutil';
import { MixDomDPInputs } from '../substmodels/mixdom';

const nodeRequire = createRequire(import.meta.url);

interface WasmModule {
    mixdom_forward_log_z_wasm(
        l_cols: number,
        ndom: number,
        nb: number,
        f_frag: number,
        log_u: Float64Array,
        log_breal: Float64Array,
        log_broot: Float64Array,
        log_ext: Float64Array,
        log_notext: Float64Array,
        log_frag: Float64Array,
        type_real: Int32Array,
        type_root: Int32Array,
        profile_id: Int32Array,
        log_v: Float64Array,
        log_kappa: number,
        log_1m_kappa: number,
    ): number;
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

/** Whether the WASM MixDom kernel is loadable in this environment. */
export function mixdomWasmAvailable(): boolean {
    return tryLoadWasm() !== null;
}

/** Flatten {@link MixDomDPInputs} into the kernel's row-major typed arrays; returns `null` if the
 *  per-domain fragtype count `F` is non-uniform (the kernel requires a single `F`). */
function flatten(inp: MixDomDPInputs): {
    F: number;
    log_u: Float64Array; log_breal: Float64Array; log_broot: Float64Array;
    log_ext: Float64Array; log_notext: Float64Array; log_frag: Float64Array;
    type_real: Int32Array; type_root: Int32Array; profile_id: Int32Array; log_v: Float64Array;
} | null {
    const { L, ndom, nb, logU, logBreal, logBroot, logExt, logNotext, logFrag, typeReal, typeRoot, profileId, logV } = inp;
    const F = ndom > 0 ? logFrag[0].length : 0;
    for (let d = 0; d < ndom; d++) if (logFrag[d].length !== F) return null;   // non-uniform F → TS fallback

    const log_u = new Float64Array(L * ndom);
    for (let l = 0; l < L; l++) for (let d = 0; d < ndom; d++) log_u[l * ndom + d] = logU[l][d];

    const log_breal = new Float64Array(nb * ndom * 25);
    for (let r = 0; r < nb; r++) for (let d = 0; d < ndom; d++)
        for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++)
            log_breal[((r * ndom + d) * 5 + i) * 5 + j] = logBreal[r][d][i][j];

    const log_broot = new Float64Array(ndom * 25);
    for (let d = 0; d < ndom; d++) for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++)
        log_broot[(d * 5 + i) * 5 + j] = logBroot[d][i][j];

    const log_ext = new Float64Array(ndom * F * F);
    for (let d = 0; d < ndom; d++) for (let f = 0; f < F; f++) for (let g = 0; g < F; g++)
        log_ext[(d * F + f) * F + g] = logExt[d][f][g];

    const log_notext = new Float64Array(ndom * F);
    for (let d = 0; d < ndom; d++) for (let f = 0; f < F; f++) log_notext[d * F + f] = logNotext[d][f];

    const log_frag = new Float64Array(ndom * F);
    for (let d = 0; d < ndom; d++) for (let g = 0; g < F; g++) log_frag[d * F + g] = logFrag[d][g];

    const type_real = new Int32Array(nb * L);
    for (let r = 0; r < nb; r++) for (let l = 0; l < L; l++) type_real[r * L + l] = typeReal[r][l];

    return {
        F,
        log_u, log_breal, log_broot, log_ext, log_notext, log_frag,
        type_real, type_root: Int32Array.from(typeRoot), profile_id: Int32Array.from(profileId), log_v: Float64Array.from(logV),
    };
}

/** Run the MixDom Forward DP over precomputed inputs via WASM, or `null` if WASM is unavailable or
 *  the model's per-domain fragtype count is non-uniform.  The caller composes this with
 *  `mixdomPrecompute` and falls back to the TS `mixdomForwardDP` on `null`. */
export function mixdomForwardDPWasmOrNull(inp: MixDomDPInputs): Real | null {
    const wasm = tryLoadWasm();
    if (!wasm) return null;
    const f = flatten(inp);
    if (!f) return null;
    return wasm.mixdom_forward_log_z_wasm(
        inp.L, inp.ndom, inp.nb, f.F,
        f.log_u, f.log_breal, f.log_broot, f.log_ext, f.log_notext, f.log_frag,
        f.type_real, f.type_root, f.profile_id, f.log_v, inp.logKappa, inp.log1mKappa,
    );
}
