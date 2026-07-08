/**
 * platform.ts — gather the COARSE, privacy-aware code+platform provenance that rides alongside a ledger block
 * ({@link PlatformFingerprint} + {@link codeHash}).  Two facts a block should attest without leaking identity:
 *   - WHICH platform class ran it (OS / arch / JS engine, and — if GPU — the coarse WebGPU adapter class), and
 *   - WHICH kernel code produced it (a build-baked hash of the wasm + bundle; stubbed here).
 *
 * NO unique device identifier is ever collected (no MAC / serial / hostname) — only the categorical facts that
 * group blocks for cross-implementation concordance and forensic bucketing.
 *
 * Host-agnostic: Node reads `os`/`process` via a GUARDED lazy `require` (so the browser import closure never
 * sees a node builtin — this file may be pulled into `ts/browser.ts`'s closure through the ledger client), and
 * the browser reads `navigator`.  Every host access is `typeof`-guarded so a bare reference never throws.
 */
import type { PlatformFingerprint } from './block';

/** The subset of a WebGPU `GPUAdapterInfo` we retain (all coarse — a device CLASS, never a serial).  The
 *  caller (the WebGPU host) passes `adapter.info` here; this module never imports the WebGPU host. */
export interface GpuAdapterInfo {
    vendor?: string;
    architecture?: string;
    device?: string;
    description?: string;
}

function isBrowserHost(): boolean {
    // `window` on a main thread, `importScripts` inside a Web Worker (mirrors ts/wasm/wasm-loader.ts).
    const g = globalThis as unknown as { window?: unknown; importScripts?: unknown };
    return typeof g.window !== 'undefined' || typeof g.importScripts !== 'undefined';
}

function isNodeHost(): boolean {
    return typeof process !== 'undefined' && !!process.versions?.node && !isBrowserHost();
}

/** Node host facts via a guarded lazy `require('os')` (never fires at module-eval time / in a browser). */
function nodeFingerprint(): PlatformFingerprint {
    try {
        // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
        const os = require('os') as typeof import('os');
        return { os: os.platform(), arch: os.arch(), engine: `node-${process.version}` };
    } catch {
        return { os: 'unknown', arch: 'unknown', engine: 'node' };
    }
}

/** Browser host facts from `navigator` (coarse; `platform` is deprecated but still the OS-family signal). */
function browserFingerprint(): PlatformFingerprint {
    const nav = (globalThis as unknown as { navigator?: { userAgent?: string; platform?: string } }).navigator;
    return { os: String(nav?.platform ?? 'unknown'), arch: 'unknown', engine: String(nav?.userAgent ?? 'browser') };
}

/**
 * Gather the coarse platform fingerprint of the current host.  Pass `gpuInfo` (a WebGPU `adapter.info`) ONLY
 * when the block ran on the GPU — its coarse class is retained; any per-device serial fields are ignored.
 */
export function gatherPlatform(gpuInfo?: GpuAdapterInfo): PlatformFingerprint {
    const fp = isNodeHost() ? nodeFingerprint() : isBrowserHost() ? browserFingerprint() : { os: 'unknown', arch: 'unknown', engine: 'unknown' };
    if (gpuInfo) {
        fp.gpu = {
            vendor: String(gpuInfo.vendor ?? 'unknown'),
            architecture: String(gpuInfo.architecture ?? 'unknown'),
            device: String(gpuInfo.device ?? gpuInfo.description ?? 'unknown'),
        };
    }
    return fp;
}

/**
 * The kernel code hash to attest.  STUB: returns the build-baked `KERNEL_CODE_HASH` if the build stamped one
 * (a `globalThis.__KERNEL_CODE_HASH__` a browser bundle can define, or a generated `./kernel-code-hash`
 * module in Node), else a clearly-marked `'unknown'`.
 *
 * TODO (noted follow-up, deliberately NOT built here): a build step that bakes `H(wasm ‖ bundle)` into that
 * generated module / global.  This helper is only the read-side seam.
 */
export function kernelCodeHash(): string {
    const baked = (globalThis as unknown as { __KERNEL_CODE_HASH__?: string }).__KERNEL_CODE_HASH__;
    if (typeof baked === 'string' && baked.length > 0) return baked;
    if (isNodeHost()) {
        try {
            // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
            const { createRequire } = require('module') as typeof import('module');
            const localRequire = createRequire(import.meta.url);
            const mod = localRequire('./kernel-code-hash') as { KERNEL_CODE_HASH?: string };
            if (typeof mod.KERNEL_CODE_HASH === 'string' && mod.KERNEL_CODE_HASH.length > 0) return mod.KERNEL_CODE_HASH;
        } catch { /* no generated module baked yet */ }
    }
    return 'unknown';
}
