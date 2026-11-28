/**
 * WebGPU host module — works in BOTH Node and browser.
 *
 * In the browser: uses `navigator.gpu` directly.
 * In Node: dynamically imports the `webgpu` npm package (wraps Dawn)
 * and assembles a navigator-shim.
 *
 * Skip-on-no-GPU: `tryGetHost()` returns `null` when no adapter is
 * available.  Callers should match on `null` and skip gracefully.
 *
 * The per-kernel dispatchers in `ts/webgpu/<kernel>.ts` (and the
 * standalone parity scripts in `ts/webgpu/scripts/`) consume the
 * resulting `{device, queue}` plus the buffer/dispatch helpers below.
 */

import { debugFlag, DEBUG_CHANNELS } from '../debug-flags';
import { gpuExplicitlyRequested } from '../gpu-policy';

// Lazy ESM imports used only on the Node side.  Resolved in the Node
// branch of loadShader().  Skipped at module-init in browser via the
// `isBrowser()` guard inside the function.
let _fs: typeof import('fs') | null = null;
let _path: typeof import('path') | null = null;
let _url: typeof import('url') | null = null;
async function loadNodeImports(): Promise<void> {
    if (!_fs) _fs = await import('fs');
    if (!_path) _path = await import('path');
    if (!_url) _url = await import('url');
}

export interface WebGPUHost {
    device: GPUDevice;
    queue: GPUQueue;
}

let cachedHost: WebGPUHost | null | undefined; // undefined = not yet probed

// Retain the Dawn instance (the `create([])` result) and the adapter for
// the lifetime of the process.  The Node Dawn binding ties the native
// instance's lifetime to this JS wrapper object: if it is left
// unreferenced (we only cache `{device, queue}`), a V8 garbage collection
// — readily triggered by heavy synchronous host-side work such as the
// SMIDE odds-ratio precompute — collects the wrapper, its finaliser
// destroys the native instance, and the still-scheduled
// `dawn::native::InstanceBase::ProcessEvents()` (driven on the Node event
// loop by `AsyncRunner::ScheduleProcessEvents`) then dereferences freed
// memory and SIGSEGVs in `pthread_mutex_lock`.  Holding a live reference
// here eliminates that use-after-free.  Verified: forced GC + a 60 ms
// event-loop block crashes 0/5 without this, 5/5 with it.
const _gpuKeepAlive: unknown[] = [];

/**
 * Release the GPU: destroy the cached device and drop the retained Dawn
 * instance/adapter references.  Once no reference to the `create([])`
 * instance remains and there is no pending GPU work, the Dawn-Node
 * `AsyncRunner` stops scheduling `InstanceBase::ProcessEvents()`, the
 * native instance is finalised cleanly, and Node can exit naturally —
 * avoiding the post-success teardown SIGSEGV that an abrupt
 * `process.exit()` (which frees the instance mid-teardown) provokes.
 *
 * For a clean exit code from a one-shot GPU script: `await` all GPU work,
 * call `releaseHost()`, then return / set `process.exitCode` rather than
 * calling `process.exit()`.
 */
export function releaseHost(): void {
    if (cachedHost) {
        try { cachedHost.device.destroy(); } catch { /* already gone */ }
    }
    cachedHost = undefined;
    _gpuKeepAlive.length = 0;
}

let _exitPatched = false;
/**
 * Make `process.exit()` tear the GPU down cleanly (Node only).  An abrupt
 * `process.exit()` frees the retained Dawn instance during V8 teardown,
 * racing the scheduled `ProcessEvents()` → a post-success SIGSEGV (exit
 * 139, flaky) even though the computed results are already correct.  This
 * shim runs {@link releaseHost} (destroy the device, drop the instance +
 * adapter references) immediately *before* the real exit, so the instance
 * is already quiescent and unreferenced when the process tears down.
 * Verified 10/10 clean exits with the shim vs flaky 139 without (and it
 * needs no `--expose-gc`).  Installed once, when the first device is
 * created, so GPU scripts get clean exit codes with no per-script change.
 * Only patched for GPU processes (after a device exists), so non-GPU
 * tooling — e.g. Jest workers — is unaffected.
 */
function patchProcessExitForCleanGpuTeardown(): void {
    if (_exitPatched) return;
    if (typeof process === 'undefined' || typeof process.exit !== 'function') return;
    _exitPatched = true;
    const realExit = process.exit.bind(process) as (code?: number) => never;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (process as any).exit = (code?: number): never => {
        try { releaseHost(); } catch { /* best-effort cleanup */ }
        return realExit(code);
    };
}

/** Detect whether we're running in a browser (window + navigator.gpu present). */
function isBrowser(): boolean {
    return typeof globalThis !== 'undefined'
        && (globalThis as unknown as { navigator?: { gpu?: unknown } }).navigator !== undefined
        && (globalThis as unknown as { navigator: { gpu?: unknown } }).navigator.gpu !== undefined;
}

/**
 * Resolve a WebGPU host.  Returns `null` once and caches that.
 *
 * Node: loads `webgpu` npm package (Dawn).
 * Browser: uses `navigator.gpu` directly.
 */
export async function tryGetHost(): Promise<WebGPUHost | null> {
    if (cachedHost !== undefined) return cachedHost;
    const debug = debugFlag(DEBUG_CHANNELS.wgsl);
    try {
        let gpu: GPU;
        if (isBrowser()) {
            if (debug) console.error('[wgpu host] using navigator.gpu (browser)');
            gpu = (globalThis as unknown as { navigator: { gpu: GPU } }).navigator.gpu;
        } else {
            if (debug) console.error('[wgpu host] importing webgpu npm (Node)...');
            // Initialise fs/path/url too — synchronous loadShader() calls
            // need them populated before they run.
            await loadNodeImports();
            const m = await import('webgpu');
            if (debug) console.error('[wgpu host] webgpu npm keys:', Object.keys(m));
            Object.assign(globalThis, m.globals);
            gpu = m.create([]);
            _gpuKeepAlive.push(gpu); // see _gpuKeepAlive docstring (Dawn UAF)
        }
        const adapter = await gpu.requestAdapter({
            powerPreference: 'high-performance',
        });
        if (debug) console.error('[wgpu host] adapter:', adapter ? 'OK' : 'null');
        if (!adapter) {
            warnGpuUnavailable('no GPU adapter');
            cachedHost = null;
            return null;
        }
        _gpuKeepAlive.push(adapter); // retain the adapter too (see above)
        // Default device limits suffice: the SMIDE kernel uses a fixed
        // 256-thread workgroup (the default maxComputeInvocationsPerWorkgroup)
        // and sweeps arbitrary-length rows in 256-column chunks.
        // Request the 'subgroups' feature when the adapter exposes it: the
        // SMIDE row-scan has a subgroup fast path (smide_forward_rowscan_sg.wgsl)
        // that replaces the barrier-synced Hillis-Steele I-recurrence scan with
        // register-based subgroup shuffles.  Falls back to the portable
        // barrier kernel when absent (browser/other GPUs).  Detected downstream
        // via `device.features.has('subgroups')`.
        const requiredFeatures: GPUFeatureName[] = [];
        if (adapter.features.has('subgroups')) requiredFeatures.push('subgroups' as GPUFeatureName);
        // ⛔⛔ **RAISE `maxStorageBuffersPerShaderStage` TO WHAT THE ADAPTER OFFERS.**
        //
        // WebGPU's DEFAULT limit is 8 storage buffers per stage, and a device gets the default unless
        // `requiredLimits` asks for more — even when the hardware supports more.  The dynfield
        // field-pruning kernel binds **14**, so on every adapter this host has ever created,
        // `dynfield-mm-prune-pipeline` failed validation and the dispatch silently produced `0.0`.
        //
        // ✔ MEASURED (2026-11-28, RTX 2080 Ti / Dawn-Vulkan): the adapter advertises
        // `maxStorageBuffersPerShaderStage = 16`; Dawn's own diagnostic says so in as many words —
        // *"This adapter supports a higher maxStorageBuffersPerShaderStage of 16, which can be
        // specified in requiredLimits when calling requestDevice."*  Before this, `run-dynfield-parity`
        // reported `gpu=0.000000` on all 120 trials, i.e. **max |diff| 37.88 against a 1e-3 tolerance**.
        //
        // ⚠ Requested from `adapter.limits`, never hardcoded: asking for more than the adapter offers
        // makes `requestDevice` REJECT, which would turn a working GPU into no GPU at all.  Asking for
        // exactly what is advertised cannot fail and cannot lower anything.
        const requiredLimits: Record<string, number> = {};
        const wantStorage = adapter.limits?.maxStorageBuffersPerShaderStage;
        if (typeof wantStorage === 'number' && wantStorage > 0) {
            requiredLimits.maxStorageBuffersPerShaderStage = wantStorage;
        }
        const device = await adapter.requestDevice({
            label: 'evolmoves-ts-wgpu',
            requiredFeatures,
            ...(Object.keys(requiredLimits).length > 0 ? { requiredLimits } : {}),
        });
        if (debug) console.error('[wgpu host] device label:', device.label);
        cachedHost = { device, queue: device.queue };
        if (!isBrowser()) patchProcessExitForCleanGpuTeardown();
        return cachedHost;
    } catch (e) {
        if (debug) console.error('[wgpu host] failed:', e);
        warnGpuUnavailable(`WebGPU init failed (${e instanceof Error ? e.message : String(e)})`);
        cachedHost = null;
        return null;
    }
}

let _warnedNoGpu = false;
/** Loud, ONE-TIME stderr warning when the GPU was EXPLICITLY requested (`EVOLMOVES_GPU=1`, set by
 *  `npm run gpu`) but WebGPU is unavailable — so a run never *silently* falls back to CPU when the user asked
 *  for the GPU.  Stays quiet under the graceful default (no explicit request ⇒ CPU fallback is expected), so it
 *  adds no noise to jest/plain runs.  Browser never warns (navigator.gpu is the norm there). */
function warnGpuUnavailable(reason: string): void {
    if (_warnedNoGpu || isBrowser()) return;
    const requested = gpuExplicitlyRequested();
    if (!requested) return;
    _warnedNoGpu = true;
    console.error(
        `\n[evolmoves] ⚠ GPU was requested (EVOLMOVES_GPU=1) but WebGPU is UNAVAILABLE (${reason}).\n` +
        `           Running on CPU/WASM.  Plain 'node'/'npx tsx' has no WebGPU in Node — launch via\n` +
        `           'npm run gpu -- <cmd>' (the node-gpu/Dawn wrapper).  'npm run gpu:check' diagnoses.\n`,
    );
}

/** Path to the shared WGSL source directory in Node (resolved relative
 *  to this file).  Throws in browser. */
export async function wgslDir(): Promise<string> {
    if (isBrowser()) {
        throw new Error('wgslDir() is Node-only; the browser should fetch() shaders directly.');
    }
    await loadNodeImports();
    const here = _path!.dirname(_url!.fileURLToPath(import.meta.url));
    return _path!.resolve(here, '../../webgpu/kernels/wgsl');
}

/**
 * Browser-side WGSL source registry.  In the browser there is no filesystem
 * and a runtime `fetch('./wgsl/<name>')` is fragile: it resolves relative to
 * the *worker/bundle* location, which under a GitHub-Pages project base path
 * (`/evolmoves/`) points at a directory that does not exist — the `.wgsl`
 * files are not emitted as static assets.  Instead, a Vite-compiled entry
 * eagerly imports every kernel as a raw string (via `import.meta.glob(...,
 * { query: '?raw', eager: true })`) and injects the resulting
 * `basename -> source` map here ONCE at startup, before any GPU dispatch.
 *
 * `host.ts` is shared Node+browser and therefore cannot itself contain
 * `import.meta.glob` (Node has no such transform), so this mirrors the
 * set-once `setGpuPolicy`/`setBackend` injection pattern.  Node is unaffected:
 * its `loadShaderAsync`/`loadShader` read from disk as before.
 */
let _browserShaderSources: Record<string, string> | null = null;

/**
 * Inject the bundled WGSL sources for the browser (set-once).  MUST be called
 * from a Vite-compiled entry (the app + the sampler Worker are SEPARATE module
 * graphs — inject in each that will dispatch on the GPU) before the first
 * `loadShaderAsync`.  No-op semantics on Node (never called there).
 */
export function setBrowserShaderSources(map: Record<string, string>): void {
    _browserShaderSources = map;
}

/** Async shader load — works in both Node (reads from disk) and browser
 *  (reads from the bundled source map injected via {@link setBrowserShaderSources}).
 *  The optional `baseUrl` is retained for signature compatibility but is
 *  unused in the browser now that shaders are bundled, not fetched. */
export async function loadShaderAsync(basename: string, baseUrl?: string): Promise<string> {
    void baseUrl;
    if (isBrowser()) {
        if (!_browserShaderSources) {
            throw new Error(
                `WGSL source map not initialised: call setBrowserShaderSources(...) at browser `
                + `startup before any GPU dispatch (missing shader "${basename}").`,
            );
        }
        const src = _browserShaderSources[basename];
        if (src === undefined) {
            throw new Error(
                `WGSL shader "${basename}" not found in the bundled source map `
                + `(have: ${Object.keys(_browserShaderSources).join(', ')}).`,
            );
        }
        return src;
    }
    await loadNodeImports();
    const dir = await wgslDir();
    return _fs!.readFileSync(_path!.join(dir, basename), 'utf-8');
}

/** Synchronous Node-side wrapper retained for the existing scripts
 *  in `ts/webgpu/scripts/` that haven't yet been migrated to async.
 *  Internally requires `loadNodeImports()` to have been called once;
 *  the typical Node script calls `await tryGetHost()` first which
 *  triggers that load.  Falls back to a synchronous Node require if
 *  the lazy imports haven't been resolved. */
export function loadShader(basename: string): string {
    if (isBrowser()) {
        throw new Error('loadShader() is sync Node-only; use loadShaderAsync() in browser.');
    }
    if (!_fs || !_path || !_url) {
        // Synchronous fallback for the first call.  In ESM we can't
        // `require()` directly; use createRequire from the URL.
        // eslint-disable-next-line @typescript-eslint/no-var-requires
        const m: typeof import('module') = (
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            (globalThis as any).__esm_module_for_evolmoves_webgpu_host
            ?? ((): typeof import('module') => {
                throw new Error(
                    'loadShader called before tryGetHost; await tryGetHost() first to initialise Node imports.',
                );
            })()
        );
        void m;
    }
    const here = _path!.dirname(_url!.fileURLToPath(import.meta.url));
    const dir = _path!.resolve(here, '../../webgpu/kernels/wgsl');
    return _fs!.readFileSync(_path!.join(dir, basename), 'utf-8');
}

/** Build a GPUBuffer pre-loaded with `data`, USAGE = STORAGE|COPY_SRC|COPY_DST. */
export function storageBuffer(
    host: WebGPUHost,
    label: string,
    data: Float32Array | Uint32Array | Uint8Array,
): GPUBuffer {
    const buf = host.device.createBuffer({
        label,
        size: data.byteLength,
        usage:
            GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_SRC |
            GPUBufferUsage.COPY_DST,
    });
    host.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
    return buf;
}

/** Build a GPUBuffer holding `data`, USAGE = UNIFORM|COPY_DST. */
export function uniformBuffer(
    host: WebGPUHost,
    label: string,
    data: Float32Array | Uint32Array,
): GPUBuffer {
    const buf = host.device.createBuffer({
        label,
        size: data.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    host.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
    return buf;
}

/** Build an empty (zero-initialised) GPUBuffer of `n_bytes`. */
export function emptyStorageBuffer(
    host: WebGPUHost,
    label: string,
    nBytes: number,
): GPUBuffer {
    return host.device.createBuffer({
        label,
        size: nBytes,
        usage:
            GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_SRC |
            GPUBufferUsage.COPY_DST,
    });
}

/** Read a `Float32Array` of `n` elements back from a storage buffer,
 *  starting at `offsetElems` f32 elements into `buf` (default 0).  A small
 *  `n` (e.g. the 3-float final DP cell) skips the multi-MB transfer that a
 *  full-matrix readback would pay — the dominant cost of prob-only SMIDE
 *  Forward calls (see dispatchers/smide.ts scalarOnly). */
export async function readBufferF32(
    host: WebGPUHost,
    buf: GPUBuffer,
    n: number,
    offsetElems: number = 0,
): Promise<Float32Array> {
    const size = n * 4;
    const staging = host.device.createBuffer({
        label: 'staging',
        size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = host.device.createCommandEncoder({ label: 'readback' });
    encoder.copyBufferToBuffer(buf, offsetElems * 4, staging, 0, size);
    host.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const arr = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy(); // deterministic free; don't lean on GC/FinalizationRegistry
    return arr;
}

