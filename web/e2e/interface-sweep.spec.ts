/** Issue54 browser boundaries. Real UI; controlled worker events isolate lifecycle
 * errors from compute time. smoke.spec.ts separately exercises the actual WASM. */
import { test, expect, type Page } from '@playwright/test';

async function prepare(page: Page) {
    await page.goto('/');
    await page.locator('.source-manual').first().click();
    await page.getByRole('textbox', { name: 'Alignment content', exact: true }).fill('>A\nACGT\n>B\nACGA\n>C\nACTT');
    await page.locator('#opt-iterations').fill('12');
}
async function controlledWorker(page: Page) {
    await page.addInitScript(() => {
        const state = window as any;
        state.testWorkers = [];
        state.Worker = class {
            onmessage: any = null;
            onerror: any = null;
            onmessageerror: any = null;
            terminated = false;
            posted: any[] = [];
            constructor() { state.testWorkers.push(this); }
            postMessage(message: any) {
                this.posted.push(message);
                if (message.type === 'start') queueMicrotask(() => this.emit({ type: 'setup', totalIterations: 12, seriesNames: ['logL'], seedInfo: 'controlled' }));
            }
            terminate() { this.terminated = true; }
            emit(data: any) { this.onmessage?.({ data }); }
        };
        const timeout = window.setTimeout.bind(window);
        window.setTimeout = ((fn: any, ms?: number, ...args: any[]) => timeout(fn, ms === 8000 ? 20 : ms, ...args)) as typeof window.setTimeout;
    });
}
async function complete(page: Page) {
    await page.evaluate(() => {
        const w = (window as any).testWorkers.at(-1);
        w.emit({ type: 'results', consensusMsa: { names: ['A', 'B', 'C'], symbols: ['A', 'C', 'G', 'T'], matrix: [[0,1,2,3],[0,1,2,0],[0,1,3,3]] }, consensusNewick: '(A:0.1,B:0.1,C:0.1);', meaScore: 1, mccScore: 0, nSamples: 12 });
        w.emit({ type: 'done', summary: { iterations: 12, samples: 12, finalLogL: -30, acceptance: { branchSlide: { accepted: 8, proposed: 12 } }, stoppedReason: 'iterations', epochSize: 12, epochIter: 0, chainHeight: 1, blockHash: ['fixture'], chainId: 'fixture', tier: 'wasm-f64' } });
    });
}

test('source names, active path, and zero-observation rejection agree with Run readiness', async ({ page }) => {
    await prepare(page);
    const run = page.getByRole('button', { name: /Run in browser/ });
    await expect(run).toBeEnabled();
    await page.getByLabel('Input alignment', { exact: true }).fill('/analysis/input.sto');
    await expect(run).toBeDisabled();
    await expect(page.getByText(/Active source: file path/)).toBeVisible();
    await expect(page.locator('.data-embedded-note')).toHaveCount(0);
    await page.getByLabel('Input alignment', { exact: true }).clear();
    await expect(run).toBeEnabled();
    await page.getByRole('textbox', { name: 'Alignment content', exact: true }).fill('>A\n----\n>B\n----');
    await expect(run).toBeDisabled();
    await expect(page.locator('#run-readiness')).toContainText('no observed residues');
});

test('keyboard configuration stays frozen and a hard-stopped continuation offers Reset', async ({ page }) => {
    await controlledWorker(page);
    await prepare(page);
    await page.getByRole('button', { name: /Run in browser/ }).click();
    await expect(page.locator('#opt-iterations')).toBeDisabled();
    await complete(page);
    await expect(page.getByText(/iter 12 \/ 12 — completed/)).toBeVisible();
    await expect(page.locator('#opt-iterations')).toBeDisabled();
    await page.getByRole('button', { name: /Run 12 more/ }).click();
    await page.getByRole('button', { name: '■ Stop', exact: true }).click();
    await expect(page.getByRole('button', { name: /Run.*more/ })).toHaveCount(0);
    await expect(page.getByText(/iter 12 \/ 12 — stopped/)).toBeVisible();
    await page.getByRole('button', { name: /Reset/ }).click();
    await expect(page.locator('#opt-iterations')).toBeEnabled();
});

test('stored keys remain replaceable and storage failure never claims a save', async ({ page }) => {
    await page.addInitScript(() => {
        localStorage.setItem('evolbrew.llm-key.v1', 'test-only-fake-key');
        Storage.prototype.setItem = () => { throw new DOMException('denied', 'QuotaExceededError'); };
    });
    await page.goto('/');
    await page.getByRole('button', { name: 'Assistant', exact: true }).click();
    await expect(page.getByRole('button', { name: 'Reveal key' })).toBeVisible();
    await page.getByLabel('Replace API key', { exact: true }).fill('test-only-replacement');
    await page.getByRole('button', { name: 'Replace key', exact: true }).click();
    await expect(page.getByRole('status')).toContainText('Could not save');
    await expect(page.getByLabel('Replace API key', { exact: true })).toHaveValue('test-only-replacement');
    await expect(page.getByText('Saved ✓ — stored only in this browser.')).toHaveCount(0);
});

for (const mode of ['ngl', 'linked']) {
    test(`failed optional ${mode} viewer keeps results and a close path`, async ({ page }) => {
        await controlledWorker(page);
        // Matches Vite production chunk names as well as dev modules.
        await page.route(/\/(StructureViewer|LinkedMsaStructureView)[^/]*\.(js|tsx)(\?|$)/, r => r.abort());
        await prepare(page);
        await page.getByRole('button', { name: /Run in browser/ }).click();
        await complete(page);
        await page.getByRole('button', { name: /^Results/ }).click();
        await page.getByRole('button', { name: /Load 3-D structure/ }).click();
        await page.getByRole('combobox', { name: 'Source', exact: true }).selectOption('pdb');
        await page.getByRole('textbox', { name: /Accession/ }).fill('4HHB');
        await page.getByRole('combobox', { name: 'View', exact: true }).selectOption(mode);
        await page.getByRole('button', { name: /Show (linked viewer|3-D structure)/ }).click();
        await expect(page.getByRole('alert')).toContainText('Your analysis results and downloads are still available');
        await expect(page.getByRole('heading', { name: 'Results — posterior summary', exact: true })).toBeVisible();
        await page.getByRole('button', { name: 'Close structure viewer', exact: true }).click();
        await expect(page.getByRole('alert')).toHaveCount(0);
        await expect(page.getByRole('heading', { name: 'Results — posterior summary', exact: true })).toBeVisible();
    });
}

test('tip-date paths override retained inline dates and clearing the path restores them', async ({ page }) => {
    await prepare(page);
    await page.locator('.source-manual').nth(1).click();
    const dates = 'A\t2018.25\nB\t2020.75\nC\t2021.5\n';
    await page.getByRole('textbox', { name: 'Tip dates TSV', exact: true }).fill(dates);
    const preview = async () => JSON.parse(await page.locator('pre.manifest').innerText());
    const run = page.getByRole('button', { name: /Run in browser/ });
    await expect.poll(async () => (await preview()).inputs.leafAnnotationData)
        .toEqual([{ feature: 'sampling.date', content: dates }]);
    expect((await preview()).options).not.toHaveProperty('dates');
    await expect(run).toBeEnabled();

    await page.getByLabel('Tip dates (optional)', { exact: true }).fill('  /analysis/dates.tsv  ');
    await expect.poll(async () => (await preview()).options.dates).toBe('/analysis/dates.tsv');
    expect((await preview()).inputs).not.toHaveProperty('leafAnnotationData');
    await expect(run).toBeDisabled();
    await expect(page.locator('#run-readiness')).toContainText('tip dates file path');

    await page.getByLabel('Tip dates (optional)', { exact: true }).fill('  ');
    await expect.poll(async () => (await preview()).inputs.leafAnnotationData)
        .toEqual([{ feature: 'sampling.date', content: dates }]);
    expect((await preview()).options).not.toHaveProperty('dates');
    await expect(run).toBeEnabled();
});
