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
    },
    build: { outDir: 'dist', sourcemap: true },
});
