import { defineConfig } from '@playwright/test';

/**
 * Playwright config for the WebGPU browser parity test in
 * `webgpu/browser/index.html`.  Headless Chromium with WebGPU enabled
 * via launch args.
 *
 * Run with: `npm run test:webgpu:browser`
 */
export default defineConfig({
    testDir: './ts/webgpu/playwright',
    fullyParallel: false,
    workers: 1,
    use: {
        baseURL: 'http://localhost:8765',
        headless: true,
        launchOptions: {
            args: [
                '--enable-unsafe-webgpu',
                '--enable-features=Vulkan,UseSkiaRenderer',
                '--use-vulkan',
                '--no-sandbox',
            ],
        },
    },
    webServer: {
        // Serve the repo root so /webgpu/browser/index.html resolves +
        // the relative fetch('../kernels/wgsl/...') works.
        command: 'npx http-server -p 8765 -c-1 --silent',
        port: 8765,
        reuseExistingServer: true,
        timeout: 30000,
    },
});
