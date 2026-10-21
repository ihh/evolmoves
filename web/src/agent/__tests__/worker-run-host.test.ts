/**
 * worker-run-host.test — drives {@link WorkerRunHost} with a MOCK {@link WorkerLike} that plays the
 * `FromWorker` protocol (setup → progress → results → done), so the browser run-lifecycle host is
 * unit-tested with NO real Worker/WASM.  Asserts: `launch` posts `start` + returns a runId;
 * `getDiagnostics` reflects progress then completion; `summarize` maps the consensus; `stop` posts
 * `cancel` + terminates; and unknown-runId lookups throw.
 */
import { describe, it, expect } from 'vitest';
import { WorkerRunHost, type WorkerLike } from '../worker-run-host';
import type { FromWorker, RunSummary as WorkerRunSummary } from '../../sampler-protocol';
import type { BuilderConfig } from '../../../../ts/evolbrew/manifest-builder';

/** A mock worker that records every posted message and exposes an `emit()` to play worker→main msgs. */
class MockWorker implements WorkerLike {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    posted: any[] = [];
    onmessage: ((e: { data: FromWorker }) => void) | null = null;
    onerror: ((e: { message?: string }) => void) | null = null;
    onmessageerror: (() => void) | null = null;
    terminated = false;

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    postMessage(message: any): void { this.posted.push(message); }
    terminate(): void { this.terminated = true; }

    /** Deliver a worker→main message to the host's handler (as the real Worker's onmessage would). */
    emit(msg: FromWorker): void {
        if (!this.onmessage) throw new Error('mock worker: no onmessage registered');
        this.onmessage({ data: msg });
    }
}

/** A minimal, self-contained BuilderConfig the manifest builder accepts (inline data, preset model). */
function sampleConfig(): BuilderConfig {
    return {
        activePlugins: [],
        inputData: [
            '# STOCKHOLM 1.0',
            'A ACGT',
            'B ACGA',
            'C ACTT',
            '//',
        ].join('\n'),
        alphabet: 'dna',
    };
}

/** A canned worker `done.summary` (the worker's RunSummary shape, distinct from the agent's). */
function doneSummary(): WorkerRunSummary {
    return {
        iterations: 1000,
        samples: 20,
        finalLogL: -42.5,
        acceptance: { alignSubtree: { accepted: 30, proposed: 100 }, pruneGraft: { accepted: 10, proposed: 100 } },
        stoppedReason: undefined,
        epochSize: 1000,
        epochIter: 0,
        chainHeight: 1,
        blockHash: ['deadbeef'],
        chainId: 'chain-x',
        tier: 'wasm-f64',
    };
}

describe('WorkerRunHost', () => {
    it.each(['error', 'messageerror'] as const)('records native %s, releases the worker and ignores late messages', async (kind) => {
        const mock = new MockWorker();
        const host = new WorkerRunHost(() => mock);
        const { runId } = await host.launch(sampleConfig());
        const late = mock.onmessage!;
        if (kind === 'error') mock.onerror?.({ message: 'module failed to load' });
        else mock.onmessageerror?.();
        expect(host.getDiagnostics(runId)).toMatchObject({ status: 'error', error: expect.stringMatching(/load|deserial/i) });
        expect(mock.terminated).toBe(true);
        late({ data: { type: 'done', summary: doneSummary() } });
        expect(host.getDiagnostics(runId).status).toBe('error');
    });

    it('releases completed workers while keeping summaries, then disposes all records', async () => {
        const mocks: MockWorker[] = [];
        const host = new WorkerRunHost(() => { const w = new MockWorker(); mocks.push(w); return w; });
        const a = await host.launch(sampleConfig());
        await host.launch(sampleConfig());
        mocks[0].emit({ type: 'done', summary: doneSummary() });
        expect(mocks[0].terminated).toBe(true);
        expect(host.summarize(a.runId).iterations).toBe(1000);
        host.stop(a.runId);
        expect(mocks[0].posted).toHaveLength(1);
        host.dispose();
        expect(mocks.every((w) => w.terminated)).toBe(true);
        expect(() => host.getDiagnostics(a.runId)).toThrow(/unknown run/);
        await expect(host.launch(sampleConfig())).rejects.toThrow(/disposed/);
    });

    it('cleans up a worker when posting the start message fails', async () => {
        const mock = new MockWorker();
        mock.postMessage = () => { throw new Error('cannot clone manifest'); };
        const host = new WorkerRunHost(() => mock);
        await expect(host.launch(sampleConfig())).rejects.toThrow(/cannot clone/);
        expect(mock.terminated).toBe(true);
        expect(() => host.getDiagnostics('run-1')).toThrow(/unknown run/);
    });
    it('launch builds a manifest, posts start, and returns a runId', async () => {
        const mock = new MockWorker();
        const host = new WorkerRunHost(() => mock);
        const { runId } = await host.launch(sampleConfig());

        expect(runId).toBe('run-1');
        expect(mock.posted).toHaveLength(1);
        expect(mock.posted[0].type).toBe('start');
        expect(mock.posted[0].manifest).toBeDefined();
        expect(mock.posted[0].manifest.command).toBe('mcmc');
    });

    it('getDiagnostics reflects setup/progress while running, then completion at done', async () => {
        const mock = new MockWorker();
        const host = new WorkerRunHost(() => mock);
        const { runId } = await host.launch(sampleConfig());

        // running: setup then progress
        mock.emit({ type: 'setup', totalIterations: 1000, seriesNames: ['logL'], seedInfo: 'seed=1' });
        mock.emit({ type: 'progress', iter: 250, total: 1000 });
        let diag = host.getDiagnostics(runId);
        expect(diag.status).toBe('running');
        expect(diag.iter).toBe(250);
        expect(diag.totalIters).toBe(1000);
        expect(diag.acceptRate).toBe(0);        // no accept tally surfaced until done
        expect(diag.ess).toBeUndefined();        // worker does not surface ESS
        expect(diag.asdsf).toBeUndefined();

        // completion
        mock.emit({ type: 'results', consensusMsa: { names: ['A'], symbols: ['A', 'C', 'G', 'T'], matrix: [[0, 1, 2, 3]] }, consensusNewick: '(A,(B,C));', meaScore: 1, mccScore: -2, nSamples: 20 });
        mock.emit({ type: 'done', summary: doneSummary() });
        diag = host.getDiagnostics(runId);
        expect(diag.status).toBe('done');
        expect(diag.iter).toBe(1000);
        expect(diag.acceptRate).toBeCloseTo(40 / 200, 10);   // (30+10)/(100+100)
    });

    it('summarize maps the worker consensus + summary into the agent RunSummary shape', async () => {
        const mock = new MockWorker();
        const host = new WorkerRunHost(() => mock);
        const { runId } = await host.launch(sampleConfig());

        mock.emit({ type: 'setup', totalIterations: 1000, seriesNames: ['logL'], seedInfo: 'seed=1' });
        mock.emit({
            type: 'results',
            consensusMsa: { names: ['A', 'B'], symbols: ['A', 'C', 'G', 'T'], matrix: [[0, 1, -1, 3], [0, 1, 2, 3]] },
            consensusNewick: '(A,B);', meaScore: 1, mccScore: -2, nSamples: 20,
        });
        mock.emit({ type: 'done', summary: doneSummary() });

        const summary = host.summarize(runId);
        expect(summary.runId).toBe(runId);
        expect(summary.iterations).toBe(1000);
        expect(summary.samples).toBe(20);
        expect(summary.finalLogL).toBe(-42.5);
        expect(summary.consensusNewick).toBe('(A,B);');
        // FASTA: gap (-1) → '-', codes → symbols
        expect(summary.consensusAlignment).toBe('>A\nAC-T\n>B\nACGT\n');
        expect(summary.artifacts.map((a) => a.type)).toEqual(['tree', 'alignment']);
        expect(summary.artifacts.find((a) => a.type === 'alignment')?.name).toBe('consensus.fasta');
    });

    it('summarize throws a clear error until the run has finished', async () => {
        const mock = new MockWorker();
        const host = new WorkerRunHost(() => mock);
        const { runId } = await host.launch(sampleConfig());
        mock.emit({ type: 'progress', iter: 10, total: 1000 });
        expect(() => host.summarize(runId)).toThrow(/not finished/);
    });

    it('stop posts cancel, terminates the worker, and marks the run cancelled', async () => {
        const mock = new MockWorker();
        const host = new WorkerRunHost(() => mock);
        const { runId } = await host.launch(sampleConfig());

        host.stop(runId);
        expect(mock.posted.some((m) => m.type === 'cancel')).toBe(true);
        expect(mock.terminated).toBe(true);
        expect(host.getDiagnostics(runId).status).toBe('cancelled');
    });

    it('records error status from a worker error message', async () => {
        const mock = new MockWorker();
        const host = new WorkerRunHost(() => mock);
        const { runId } = await host.launch(sampleConfig());
        mock.emit({ type: 'error', message: 'kernel blew up' });
        const diag = host.getDiagnostics(runId);
        expect(diag.status).toBe('error');
        expect(diag.error).toBe('kernel blew up');
        expect(mock.terminated).toBe(true);
    });

    it('throws a clear error for an unknown runId', () => {
        const host = new WorkerRunHost(() => new MockWorker());
        expect(() => host.getDiagnostics('run-999')).toThrow(/unknown run/);
        expect(() => host.stop('run-999')).toThrow(/unknown run/);
        expect(() => host.summarize('run-999')).toThrow(/unknown run/);
    });

    it('assigns distinct incrementing runIds across launches', async () => {
        const host = new WorkerRunHost(() => new MockWorker());
        const a = await host.launch(sampleConfig());
        const b = await host.launch(sampleConfig());
        expect(a.runId).toBe('run-1');
        expect(b.runId).toBe('run-2');
    });
});
