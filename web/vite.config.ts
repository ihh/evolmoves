import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import * as path from 'path';
import { execSync } from 'child_process';
import { resolve } from 'path';

// A short build fingerprint so a user can confirm which deploy they're seeing (Pages' edge cache can lag).
// CI sets BUILD_SHA (= github.sha); local builds read git; falls back to 'dev'.
function buildSha(): string {
    if (process.env.BUILD_SHA) return process.env.BUILD_SHA.slice(0, 7);
    try { return execSync('git rev-parse --short HEAD').toString().trim(); } catch { return 'dev'; }
}

// The app imports the kernel's browser-safe option/manifest modules directly (same language, no
// interop shim — kickoff §5).  Those live outside the app root (`../ts/...`), so allow Vite's dev
// server to serve from the repo root.
export default defineConfig({
    plugins: [react()],
    define: { __BUILD_SHA__: JSON.stringify(buildSha()) },
    // GitHub Pages serves a project site under /<repo>/, so the production build needs a base path
    // (assets, incl. the wasm emitted by `new URL(...,import.meta.url)`, are prefixed with it).  The
    // Pages CI sets PAGES_BASE=/evolmoves/; dev + a custom-domain build stay at '/'.
    base: process.env.PAGES_BASE || '/',
    // The in-browser MCMC Worker (`src/sampler.worker.ts`) pulls a large shared kernel graph that
    // Vite code-splits.  The default worker output format is `iife`, which Rollup rejects for a
    // code-splitting build ("UMD and IIFE output formats are not supported for code-splitting
    // builds").  ES-module workers support code splitting; all target browsers support `{type:'module'}`.
    worker: { format: 'es' },
    // Vite pre-bundles deps by crawling only the HTML entry, so a dep reachable ONLY through the Web
    // Worker's kernel import graph (e.g. `mersennetwister` via `rng.ts`) is discovered at RUNTIME on the
    // worker's first run — Vite then optimizes it and force-reloads the page ("optimized dependencies
    // changed. reloading") MID-RUN, wiping the app state.  Crawl the worker too so its deps are
    // pre-bundled up front (dev-only; the production build is unaffected).
    optimizeDeps: { entries: ['index.html', 'src/sampler.worker.ts'] },
    resolve: {
        alias: [
            // The kernel's `ts/webgpu/host.ts` dynamically `import('webgpu')`s the Node-only
            // Dawn-bindings package — but ONLY in its `!isBrowser()` branch, which the browser
            // never evaluates (it uses `navigator.gpu`).  The real package statically imports
            // `createRequire` from the `module` builtin, which Rollup can't resolve for a browser
            // bundle, so the production `vite build` errored on dead code.  Alias the bare `webgpu`
            // specifier to an empty browser stub so Rollup never pulls the Node package (or its node
            // builtins) in.  Exact-match regex so relative `../webgpu/...` kernel paths are untouched.
            { find: /^webgpu$/, replacement: path.resolve(__dirname, 'stubs/webgpu-node.ts') },
        ],
    },
    server: {
        fs: { allow: [path.resolve(__dirname, '..')] },
        // Reachable on the LAN by mDNS hostname (e.g. http://<machine>.local:5173/), not just
        // localhost. A leading dot allows the host + any subdomain, so `.local` covers any dev's
        // mDNS hostname without hard-coding one machine.
        allowedHosts: ['.local'],
    },
    preview: {
        allowedHosts: ['.local'],   // same, for `npm run preview -- --host`
    },
    build: {
        outDir: 'dist',
        sourcemap: true,
        // Multi-page build: the app (`index.html`) PLUS the standalone cross-engine determinism harness
        // page (`determinism.html`, driven by web/playwright/determinism-gate.spec.ts).  Both are emitted
        // by `npm run build` and served by `npm run preview`.
        rollupOptions: {
            input: {
                main: resolve(__dirname, 'index.html'),
                determinism: resolve(__dirname, 'determinism.html'),
            },
        },
    },
});
