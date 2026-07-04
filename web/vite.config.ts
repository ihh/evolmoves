import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import * as path from 'path';

// The app imports the kernel's browser-safe option/manifest modules directly (same language, no
// interop shim — kickoff §5).  Those live outside the app root (`../ts/...`), so allow Vite's dev
// server to serve from the repo root.
export default defineConfig({
    plugins: [react()],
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
    build: { outDir: 'dist', sourcemap: true },
});
