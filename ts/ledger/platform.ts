/**
 * platform.ts — gather the COARSE, privacy-aware code+platform provenance that rides alongside a ledger block
 * ({@link PlatformFingerprint} + {@link CodeProvenance}).  Two facts a block should attest without leaking identity:
 *   - WHICH platform class ran it (OS / arch / JS engine, and — if GPU — the coarse WebGPU adapter class), and
 *   - WHICH kernel code produced it ({@link kernelProvenance}: a build-baked hash + release version; the hash is stubbed here).
 *
 * NO unique device identifier is ever collected (no MAC / serial / hostname) — only the categorical facts that
 * group blocks for cross-implementation concordance and forensic bucketing.
 *
 * Host-agnostic: Node reads `os`/`process` via a GUARDED lazy `require` (so the browser import closure never
 * sees a node builtin — this file may be pulled into `ts/browser.ts`'s closure through the ledger client), and
 * the browser reads `navigator`.  Every host access is `typeof`-guarded so a bare reference never throws.
 */
import type { PlatformFingerprint, CodeProvenance } from './block';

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

/** The fields a build step can bake into the generated `./kernel-provenance.generated` module (all
 *  OPTIONAL — the emitter omits any it can't compute; see `scripts/emit-kernel-provenance.mjs`). */
interface BakedProvenance {
    hash?: string;
    commit?: string;
    dirty?: boolean;
}

/**
 * Read the build-baked provenance literal, if `scripts/emit-kernel-provenance.mjs` has stamped one.  This
 * is a GUARDED-LAZY read of the generated `./kernel-provenance.generated` module — a plain literal of
 * constants (no git/fs at runtime; the capture happened at BUILD time, the firewall).  Node-only (the
 * generated module is resolved via `createRequire`); on a fresh checkout that never ran the emitter, the
 * module is absent and this returns `{}` (→ `kernelProvenance` falls back to `hash:'unknown'`, no commit).
 *
 * Browser-closure-safe: `require('module')` is behind `isNodeHost()`; a browser never touches it.  A
 * browser bundle may still surface a code hash the old way, via a `globalThis.__KERNEL_CODE_HASH__` global.
 */
function readBakedProvenance(): BakedProvenance {
    if (isNodeHost()) {
        try {
            // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
            const { createRequire } = require('module') as typeof import('module');
            const localRequire = createRequire(import.meta.url);
            const mod = localRequire('./kernel-provenance.generated') as { KERNEL_PROVENANCE?: BakedProvenance };
            if (mod.KERNEL_PROVENANCE && typeof mod.KERNEL_PROVENANCE === 'object') return mod.KERNEL_PROVENANCE;
        } catch { /* no generated provenance module baked yet (e.g. a fresh checkout / browser) */ }
    }
    return {};
}

/** The build-baked kernel code hash: the generated module's baked WASM hash, else a
 *  `globalThis.__KERNEL_CODE_HASH__` a browser bundle can define, else a clearly-marked `'unknown'`. */
function kernelCodeHash(baked: BakedProvenance): string {
    if (typeof baked.hash === 'string' && baked.hash.length > 0) return baked.hash;
    const global = (globalThis as unknown as { __KERNEL_CODE_HASH__?: string }).__KERNEL_CODE_HASH__;
    if (typeof global === 'string' && global.length > 0) return global;
    return 'unknown';
}

/** A literal fallback release lineage, used when `package.json` is unreadable (e.g. a browser bundle that did
 *  not inline it).  Kept deliberately coarse — the exact version is a build-baked concern (noted follow-up). */
const FALLBACK_VERSION = '0.0.0-unknown';

/** The release lineage the running code belongs to — read from `package.json` via the SAME guarded-lazy Node
 *  `createRequire` pattern as {@link kernelCodeHash}, with a literal fallback if unreadable / in a browser. */
function kernelVersion(): string {
    if (isNodeHost()) {
        try {
            // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
            const { createRequire } = require('module') as typeof import('module');
            const localRequire = createRequire(import.meta.url);
            const pkg = localRequire('../../package.json') as { version?: string };
            if (typeof pkg.version === 'string' && pkg.version.length > 0) return pkg.version;
        } catch { /* package.json not resolvable from here (e.g. bundled) */ }
    }
    return FALLBACK_VERSION;
}

/**
 * The forward-compatible {@link CodeProvenance} to attest.  Fills the two REQUIRED slots — `hash` (the
 * build-baked {@link kernelCodeHash}, else `'unknown'`) and `version` (from `package.json`, else a literal
 * fallback) — and MERGES the build-baked optional slots when present:
 *   - `commit` + `dirty`  ← the git SHA + working-tree state captured by `scripts/emit-kernel-provenance.mjs`,
 * which are OMITTED entirely on a fresh checkout that never ran the emitter (so the object stays honest:
 * no commit claim rather than a fabricated one).  The remaining optional slots are still populate-later
 * seams handled elsewhere:
 *   - `release`           ← whether the build is an official tagged release (noted follow-up),
 *   - `plugins`           ← {@link activePluginProvenance} (a standalone helper; wired by the run config).
 * Browser-closure-safe: every host access is `typeof`-/`isNodeHost`-guarded (the baked module is a plain
 * literal — safe to require — and this function never reads git/fs at runtime).
 */
export function kernelProvenance(): CodeProvenance {
    const baked = readBakedProvenance();
    const prov: CodeProvenance = { hash: kernelCodeHash(baked), version: kernelVersion() };
    if (typeof baked.commit === 'string' && baked.commit.length > 0) prov.commit = baked.commit;
    if (typeof baked.dirty === 'boolean') prov.dirty = baked.dirty;
    return prov;
}
