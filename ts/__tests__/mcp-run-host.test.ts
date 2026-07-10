/**
 * mcp-run-host.test.ts — the in-process NodeRunHost (MCP increment 2 run-lifecycle).
 *
 * Drives `NodeRunHost` directly (the same object the MCP server wires into `callAgentTool`): it
 * launches a TINY chain from an inline BuilderConfig, drives the event loop so the async, yielding
 * run makes progress, and asserts the lifecycle (running → done), the consensus summary, and that
 * `stop` cancels a longer run before it reaches its iteration budget.  Kept to a few seconds.
 */
import { NodeRunHost } from '../mcp/run-host';
import type { BuilderConfig } from '../evolbrew/manifest-builder';

/** A tiny 4-leaf DNA Stockholm alignment (with tree) carried inline — self-contained, no files. */
const INLINE_STK = [
    '# STOCKHOLM 1.0',
    '#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;',
    'a         ACGTA',
    'b         ACGTA',
    'c         AGGTC',
    'd         AGGTC',
    '//',
    '',
].join('\n');

/** Yield a macrotask so the run's `setImmediate` cooperative-yield continuations get to run. */
const tick = (): Promise<void> => new Promise((r) => setImmediate(r));

function tinyRunConfig(overrides: Record<string, string> = {}): BuilderConfig {
    return {
        activePlugins: [],
        inputData: INLINE_STK,
        alphabet: 'dna',
        optionValues: { iterations: '40', thinning: '2', burnIn: '0', seed: '1', ...overrides },
    };
}

/** Poll the host (driving the event loop between polls) until the run leaves the 'running' state. */
async function waitUntilFinished(host: NodeRunHost, runId: string, maxTicks = 200_000): Promise<void> {
    for (let i = 0; i < maxTicks; i++) {
        if (host.getDiagnostics(runId).status !== 'running') return;
        await tick();
    }
    throw new Error(`run '${runId}' did not finish within ${maxTicks} ticks`);
}

describe('NodeRunHost — launch / diagnostics / summarize', () => {
    it('runs a tiny chain to completion and summarizes a consensus tree + alignment', async () => {
        const host = new NodeRunHost();
        const { runId } = await host.launch(tinyRunConfig());
        expect(runId).toMatch(/^run-/);

        // Immediately after launch the run is in flight (async, not awaited).
        expect(host.getDiagnostics(runId).status).toBe('running');
        expect(host.getDiagnostics(runId).totalIters).toBe(40);

        // summarize before finishing throws a clear error.
        expect(() => host.summarize(runId)).toThrow(/not finished/);

        await waitUntilFinished(host, runId);

        const diag = host.getDiagnostics(runId);
        expect(diag.status).toBe('done');
        expect(diag.iter).toBeGreaterThan(0);         // progress advanced
        expect(diag.iter).toBe(40);                    // ran the full budget
        expect(diag.acceptRate).toBeGreaterThanOrEqual(0);
        expect(diag.acceptRate).toBeLessThanOrEqual(1);
        expect(diag.asdsf).toBeUndefined();            // single-chain ⇒ no ASDSF

        const summary = host.summarize(runId);
        expect(summary.runId).toBe(runId);
        expect(summary.samples).toBeGreaterThan(0);
        expect(summary.consensusNewick).toMatch(/;\s*$/);            // a rooted Newick
        expect(summary.consensusNewick).toContain('a');             // a leaf name survives
        expect(summary.consensusAlignment).toMatch(/^>a\n/);         // FASTA, first leaf 'a'
        expect(summary.consensusAlignment).toContain('>d');          // every leaf present
        expect(summary.artifacts.map((x) => x.type).sort()).toEqual(['alignment', 'tree']);
        expect(Number.isFinite(summary.finalLogL)).toBe(true);
    }, 30_000);

    it('reports ESS once enough thinned samples exist', async () => {
        const host = new NodeRunHost();
        // thinning 1 ⇒ many thinned samples quickly (≥ 8 needed before ESS is reported).
        const { runId } = await host.launch(tinyRunConfig({ iterations: '60', thinning: '1' }));
        await waitUntilFinished(host, runId);
        const diag = host.getDiagnostics(runId);
        expect(diag.status).toBe('done');
        expect(diag.ess).toBeDefined();
        expect(diag.ess!).toBeGreaterThan(0);
    }, 30_000);
});

describe('NodeRunHost — stop cancels a longer run', () => {
    it('halts before the iteration budget and reports status "cancelled"', async () => {
        const host = new NodeRunHost();
        const { runId } = await host.launch(tinyRunConfig({ iterations: '1000000' }));

        // Let it commit a few iterations, then stop it.
        for (let i = 0; i < 50 && host.getDiagnostics(runId).iter < 1; i++) await tick();
        expect(host.getDiagnostics(runId).iter).toBeGreaterThan(0);
        host.stop(runId);

        await waitUntilFinished(host, runId);
        const diag = host.getDiagnostics(runId);
        expect(diag.status).toBe('cancelled');
        expect(diag.iter).toBeLessThan(1_000_000);     // stopped early, well before the budget
    }, 30_000);

    it('throws a clear error for an unknown run id', () => {
        const host = new NodeRunHost();
        expect(() => host.getDiagnostics('nope')).toThrow(/unknown run/);
        expect(() => host.stop('nope')).toThrow(/unknown run/);
        expect(() => host.summarize('nope')).toThrow(/unknown run/);
    });
});
