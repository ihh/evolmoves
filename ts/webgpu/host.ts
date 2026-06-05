/**
 * WebGPU host module — TS-side equivalent of `rust/src/wgpu_host.rs`.
 *
 * Loads the `webgpu` npm package (wraps Google's Dawn), assembles a
 * navigator + device, and exposes pipeline/buffer/dispatch primitives
 * that the per-kernel dispatchers in `ts/webgpu/<kernel>.ts` consume.
 *
 * Skip-on-no-GPU: `tryGetHost()` returns `null` when the webgpu npm
 * package isn't installed or `requestAdapter()` returns `null`.
 * Callers should match on `null` and skip gracefully.
 *
 * Browser fallback: this module is Node-only.  The browser dispatcher
 * lives in `ts/webgpu/host_browser.ts` (deferred until Phase 3 of the
 * webgpu port).
 */
import { createRequire } from 'module';
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

const localRequire = createRequire(import.meta.url);

export interface WebGPUHost {
    device: GPUDevice;
    queue: GPUQueue;
}

let cachedHost: WebGPUHost | null | undefined; // undefined = not yet probed

/**
 * Resolve a WebGPU host on the local machine.  Loads the `webgpu` npm
 * package and assembles a `{device, queue}` from Dawn.  Returns `null`
 * once and caches that — no per-call retry.
 */
export async function tryGetHost(): Promise<WebGPUHost | null> {
    if (cachedHost !== undefined) return cachedHost;
    const debug = typeof process !== 'undefined' && process.env.EVOLMOVES_WEBGPU_DEBUG === '1';
    try {
        if (debug) console.error('[wgpu host] importing webgpu npm...');
        const m = await import('webgpu');
        if (debug) console.error('[wgpu host] import keys:', Object.keys(m));
        Object.assign(globalThis, m.globals);
        const navigator: { gpu: GPU } = { gpu: m.create([]) };
        if (debug) console.error('[wgpu host] navigator.gpu type:', typeof navigator.gpu);
        const adapter = await navigator.gpu.requestAdapter({
            powerPreference: 'high-performance',
        });
        if (debug) console.error('[wgpu host] adapter:', adapter ? 'OK' : 'null');
        if (!adapter) {
            cachedHost = null;
            return null;
        }
        const device = await adapter.requestDevice({ label: 'evolmoves-ts-wgpu' });
        if (debug) console.error('[wgpu host] device label:', device.label);
        cachedHost = { device, queue: device.queue };
        return cachedHost;
    } catch (e) {
        if (debug) console.error('[wgpu host] failed:', e);
        cachedHost = null;
        return null;
    }
}

/** Path to the shared WGSL source directory.  Resolved relative to
 *  this file so it works from `npm run` or `jest` regardless of cwd. */
export function wgslDir(): string {
    const here = path.dirname(fileURLToPath(import.meta.url));
    return path.resolve(here, '../../webgpu/kernels/wgsl');
}

/** Synchronously load one WGSL shader source by basename. */
export function loadShader(basename: string): string {
    return fs.readFileSync(path.join(wgslDir(), basename), 'utf-8');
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

/** Read a `Float32Array` of `n` elements back from a storage buffer. */
export async function readBufferF32(
    host: WebGPUHost,
    buf: GPUBuffer,
    n: number,
): Promise<Float32Array> {
    const size = n * 4;
    const staging = host.device.createBuffer({
        label: 'staging',
        size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = host.device.createCommandEncoder({ label: 'readback' });
    encoder.copyBufferToBuffer(buf, 0, staging, 0, size);
    host.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const arr = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    return arr;
}

// Silence unused-import lint for `localRequire`; it's kept for parity
// with the Rust `wgpu_host.rs` `bytemuck` pattern in case future
// dispatchers need a synchronous-CJS escape hatch.
const _unused = localRequire;
void _unused;
