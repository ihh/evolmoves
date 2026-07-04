/**
 * Shared WASM loader — the ONE place that decides HOW the compiled Rust kernel
 * (`rust/pkg/…`) is obtained, so the seven `ts/wasm/*-wasm.ts` shims never
 * duplicate the `createRequire` / `fs.existsSync` / `nodeRequire` dance (and so
 * a browser build has a single init seam).
 *
 * Two hosts, one module surface:
 *
 * - **Node** (default, UNCHANGED): the `--target nodejs` artifact
 *   (`rust/pkg/evolmoves.js`) is `require`d lazily on the first
 *   {@link getWasmModuleSync} call.  That artifact does `readFileSync` +
 *   `new WebAssembly.Module/Instance` at require time, so the module is ready
 *   synchronously — exactly as the old per-shim `tryLoadWasm()` did.  Moving the
 *   `createRequire` from module top-level into this guarded lazy body does NOT
 *   change WHEN it runs in Node (still on first use), so the Node WASM tier is
 *   bit-identical to before.
 *
 * - **Browser / web-worker**: the `--target web` artifact
 *   (`rust/pkg-web/evolmoves.js`) exposes a default `init(url)` that fetches +
 *   instantiates the `.wasm` asynchronously.  There is no synchronous require in
 *   a browser, so the module must be initialised ONCE up-front via
 *   {@link initBrowserWasm} (awaited before the first MCMC step); afterwards
 *   {@link getWasmModuleSync} returns the already-loaded module synchronously,
 *   just like Node.  Calling {@link getWasmModuleSync} in a browser BEFORE
 *   {@link initBrowserWasm} has resolved THROWS a clear error (fail-loud — the
 *   project convention; a silent TS fallback would mask a wiring bug).
 *
 * The shims import {@link getWasmModuleSync} + {@link isBrowser} from here and
 * keep their own `WasmModule` interface + graceful-TS-fallback (`wasmAvailable`)
 * unchanged — the loader only centralises the load, not the per-kernel API.
 */

/**
 * True in a browser main thread OR a web worker (window OR importScripts),
 * independent of WebGPU.
 *
 * NOTE: this is intentionally NOT `ts/webgpu/host.ts`'s `isBrowser()`, which
 * probes `navigator.gpu` — that returns `false` in a perfectly good browser
 * that simply lacks WebGPU, which is exactly the environment where we still want
 * the browser WASM path.  Here we detect the JS HOST, not the GPU capability.
 */
export function isBrowser(): boolean {
    // `window` on a main thread; `importScripts` inside a Web Worker.  Guard each
    // with `typeof` so a bare reference never throws in Node (where both are
    // undefined) or in a bundler's static analysis.
    const g = globalThis as unknown as { window?: unknown; importScripts?: unknown };
    return typeof g.window !== 'undefined' || typeof g.importScripts !== 'undefined';
}

// ---------------------------------------------------------------------------
// Node path — lazy require of the --target nodejs artifact (rust/pkg).
// ---------------------------------------------------------------------------

// The loaded module (either the Node require result or the browser init result),
// as an opaque record of exported functions.  Each shim casts it to its own
// narrow `WasmModule` interface at the call site.
type WasmExports = Record<string, unknown>;

let nodeModule: WasmExports | null = null;
let nodeTriedLoad = false;

/** Load the `--target nodejs` package synchronously (first call only), lazily
 *  constructing `createRequire` INSIDE this guarded body so no `module` /
 *  `fs` / `path` import fires at module-evaluation time (which would break a
 *  browser bundle).  Node-only; never reached in a browser (see
 *  {@link getWasmModuleSync}). */
function loadNodeWasm(): WasmExports | null {
    if (nodeTriedLoad) return nodeModule;
    nodeTriedLoad = true;
    try {
        // Lazy, guarded ESM-compatible require.  `import('module')` etc. are
        // NOT used (they'd be async); the synchronous builtin resolution below
        // runs only in Node, where these specifiers exist.
        // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
        const { createRequire } = require('module') as typeof import('module');
        // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
        const path = require('path') as typeof import('path');
        // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
        const fs = require('fs') as typeof import('fs');
        const nodeRequire = createRequire(import.meta.url);
        const here = path.dirname(new URL(import.meta.url).pathname);
        const pkg = path.resolve(here, '../../rust/pkg/evolmoves.js');
        if (!fs.existsSync(pkg)) return null;
        nodeModule = nodeRequire(pkg) as WasmExports;
    } catch {
        nodeModule = null;
    }
    return nodeModule;
}

// ---------------------------------------------------------------------------
// Browser path — async init of the --target web artifact (rust/pkg-web).
// ---------------------------------------------------------------------------

let browserModule: WasmExports | null = null;
let browserInitPromise: Promise<WasmExports> | null = null;

/**
 * Initialise the browser WASM kernel.  Idempotent: concurrent / repeated calls
 * share ONE in-flight promise and, once resolved, return immediately.  MUST be
 * awaited before the first synchronous WASM use in a browser (the first MCMC
 * step) — after it resolves, {@link getWasmModuleSync} returns the module
 * synchronously, exactly as in Node.
 *
 * The `--target web` glue (`rust/pkg-web/evolmoves.js`) exports the wasm-bindgen
 * functions AND a default `init(input)` that fetches + instantiates the
 * companion `evolmoves_bg.wasm`.  We resolve the `.wasm` URL relative to that
 * glue module via `import.meta.url`, so a bundler (Vite) rewrites it to the
 * hashed asset automatically.
 *
 * No-op / harmless in Node (there `initBrowserWasm` is simply never called; the
 * Node path uses the synchronous require above).
 */
export async function initBrowserWasm(): Promise<void> {
    if (browserModule) return;
    if (browserInitPromise) { await browserInitPromise; return; }
    browserInitPromise = (async (): Promise<WasmExports> => {
        // Dynamic import so the web glue is NOT pulled into the Node graph, and
        // is code-split by the bundler.  The path is the --target web output
        // (a sibling of the --target nodejs rust/pkg), a BUILD ARTIFACT produced
        // by `npm run build:wasm:web` and gitignored — hence `@ts-ignore`: it may
        // be absent at typecheck time, and is only ever reached in a browser after
        // the web build exists.
        // @ts-ignore — rust/pkg-web is a gitignored build output (may not exist at typecheck)
        const m = (await import('../../rust/pkg-web/evolmoves.js')) as WasmExports & {
            default: (input?: unknown) => Promise<unknown>;
        };
        // Resolve the .wasm via the ACTUAL build-output path relative to THIS module (ts/wasm/), so
        // Vite's static `new URL(<literal>, import.meta.url)` asset handling finds + emits it and rewrites
        // the expression to the real (hashed) asset URL — valid in both the main-thread AND the Web Worker
        // chunk.  (Passing bare `'evolmoves_bg.wasm'` resolved to ts/wasm/, which Vite can't find, so at
        // runtime the dev server served index.html → "expected magic word … found 3c 21 64 6f" (`<!do`).)
        await m.default(new URL('../../rust/pkg-web/evolmoves_bg.wasm', import.meta.url));
        return m;
    })();
    browserModule = await browserInitPromise;
}

// ---------------------------------------------------------------------------
// Shared synchronous accessor — the single call the shims use.
// ---------------------------------------------------------------------------

/**
 * Return the loaded WASM module synchronously, or `null` when the kernel is
 * unavailable and the caller should use its TS fallback.
 *
 * - **Node**: lazily requires `rust/pkg` on first call (ready synchronously);
 *   returns `null` if the artifact is missing (fresh checkout without
 *   `npm run build:wasm`) — the shim then falls back to TS.  This is
 *   behaviourally identical to the old per-shim `tryLoadWasm()`.
 * - **Browser**: returns the module initialised by {@link initBrowserWasm}.
 *   If that has NOT been awaited yet (module still null) this THROWS a clear
 *   error rather than returning `null` — a hot-path shim doing
 *   `getWasmModuleSync()!` would otherwise turn the null into an opaque
 *   downstream "cannot read property of null", masking the wiring bug (see the
 *   design's landmine 5; fail-loud is the project convention).
 */
export function getWasmModuleSync(): WasmExports | null {
    if (isBrowser()) {
        if (browserModule) return browserModule;
        throw new Error(
            'EvolMoves WASM kernel used before initialisation: await initBrowserWasm() '
            + '(exported from ts/browser.ts) before the first MCMC step / kernel call.',
        );
    }
    return loadNodeWasm();
}
