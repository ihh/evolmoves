import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import * as path from 'path';

// The app imports the kernel's browser-safe option/manifest modules directly (same language, no
// interop shim — kickoff §5).  Those live outside the app root (`../ts/...`), so allow Vite's dev
// server to serve from the repo root.
export default defineConfig({
    plugins: [react()],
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
