import { test, expect } from '@playwright/test';

/**
 * End-to-end browser WebGPU parity test.  Loads
 * `webgpu/browser/index.html` (served by Playwright's webServer),
 * waits for the in-page JS to dispatch the SMIDE Pattern B WGSL
 * kernel and compare against the in-page CPU reference.  Asserts
 * the `#status` text becomes "✓ PASS".
 */
test('SMIDE Pattern B parity in headless Chromium', async ({ page }) => {
    await page.goto('/webgpu/browser/index.html');
    const status = page.locator('#status');
    await expect(status).toHaveText(/✓ PASS|✗ FAIL/, { timeout: 30000 });
    const text = await status.textContent();
    if (text?.includes('FAIL')) {
        const log = await page.locator('#log').textContent();
        throw new Error(`Browser parity FAIL.  Log:\n${log}`);
    }
});
