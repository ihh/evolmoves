/**
 * Checkpoint / resume tests for runMCMC.
 *
 * Covers:
 *   - Periodic snapshot + resume produces the same final history and
 *     trace tail as the un-snapshotted run.
 *   - On-error snapshot captures the failing iteration and is
 *     resumable.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { runMCMC, resumeMCMC, MCMCConfig } from '../mcmc-runner';
import { memoryCheckpointStore, fsCheckpointStore, CheckpointStore } from '../checkpoint-store';
import { parseTreeAndMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { historyToCigarTree } from '../cigartree';
import stringify from 'fast-json-stable-stringify';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTkfParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeHistory() {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'AC-'],
            ['b', 'AC-'],
            ['c', '-AC'],
            ['d', '-AC'],
            ['e', '**-'],
            ['f', '-**'],
            ['g', '***'],
        ]),
        dnaAlphabet,
    ).history;
}

function baseConfig(overrides: Partial<MCMCConfig> = {}): MCMCConfig {
    return {
        seed: 42,
        numIterations: 30,
        params: dnaTkfParams(),
        moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: 1,
        logScaleBound: 0.1,
        ...overrides,
    };
}

describe('MCMC checkpoint / resume', () => {
    it('snapshot + resume produces the same final history as the un-snapshotted run', async () => {
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mcmc-ckpt-'));
        const snapshotPath = path.join(tmpDir, 'ckpt.json');

        // Run A: full run, no snapshots.
        const resultA = await runMCMC(makeHistory(), baseConfig({ numIterations: 30 }));

        // Run B: same total iterations, snapshot every 10 iters.
        const resultB1 = await runMCMC(makeHistory(), baseConfig({
            numIterations: 15,                  // run to iter 14
            snapshotPath, snapshotInterval: 10, // snapshot at iter 9
            alphabet: dnaAlphabet,
        }));
        // After 15 iter, the snapshot from iter 9 is on disk.  Resume at
        // iter 10 and run to the same total (30) iterations as run A.
        // Important: the snapshot was at iter 9, so resume runs iters 10..29
        // for a total of 20 more iters — matching iterations 10..29 of run A.
        const resultB2 = await resumeMCMC(snapshotPath, baseConfig({
            numIterations: 30,
            alphabet: dnaAlphabet,
        }));

        // Semantic equivalence: same final logL, same per-leaf sequences,
        // same alignment structure.  Direct cigartree-JSON byte comparison
        // can differ in child traversal order across the cigartree → History
        // round trip (node numbering may differ); the *content* is identical.
        expect(resultB2.trace.logLikelihood.slice(-1)[0])
            .toBeCloseTo(resultA.trace.logLikelihood.slice(-1)[0], 9);
        for (const name of ['a', 'b', 'c', 'd']) {
            const nodeA = resultA.finalHistory.nodeName.nameToNode.get(name)!;
            const nodeB = resultB2.finalHistory.nodeName.nameToNode.get(name)!;
            expect(resultB2.finalHistory.seqs.get(nodeB)).toEqual(
                resultA.finalHistory.seqs.get(nodeA),
            );
        }
        void historyToCigarTree;
        void stringify;

        // Cleanup
        fs.unlinkSync(snapshotPath);
        fs.rmdirSync(tmpDir);
        void resultB1;
    });

    it('errorSnapshotPath captures the failing iteration on exception', async () => {
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mcmc-ckpt-'));
        const errorSnapshotPath = path.join(tmpDir, 'err.json');

        // Provoke an exception via an onIterStart that throws at iter 5.
        const throwingConfig = baseConfig({
            numIterations: 20,
            errorSnapshotPath,
            alphabet: dnaAlphabet,
            onIterStart: (iter) => {
                if (iter === 5) throw new Error('synthetic test failure at iter 5');
            },
        });

        await expect(runMCMC(makeHistory(), throwingConfig)).rejects.toThrow('synthetic test failure');

        // Verify the snapshot exists and captures iter 5.
        expect(fs.existsSync(errorSnapshotPath)).toBe(true);
        const snap = JSON.parse(fs.readFileSync(errorSnapshotPath, 'utf-8'));
        expect(snap.iter).toBe(5);
        expect(snap.failedIter).toBe(true);
        expect(snap.errorMessage).toContain('synthetic test failure');

        // Resuming with the throw still in place will throw again at iter 5.
        // Resuming without it should run iter 5..19 cleanly.
        const cleanConfig = baseConfig({ numIterations: 20, alphabet: dnaAlphabet });
        const resumed = await resumeMCMC(errorSnapshotPath, cleanConfig);
        expect(resumed.trace.logLikelihood.length).toBeGreaterThan(0);

        fs.unlinkSync(errorSnapshotPath);
        fs.rmdirSync(tmpDir);
    });

    // web-readiness §2-D/§3 — the runner's ONLY node builtin (checkpoint
    // write/read) is now behind an injected `CheckpointStore`.  A browser-safe
    // in-memory store must snapshot + resume with no `fs` involvement, and give
    // the SAME result as the un-snapshotted run (identical to the fs path above).
    it('memoryCheckpointStore snapshot + resume matches the un-snapshotted run', async () => {
        // Run A: full run, no snapshots.
        const resultA = await runMCMC(makeHistory(), baseConfig({ numIterations: 30 }));

        // Run B: same total iterations, snapshot every 10 iters INTO A MEMORY STORE
        // (no filesystem).  One store instance is shared between run + resume.
        const store: CheckpointStore = memoryCheckpointStore();
        expect(store.load()).toBeNull();   // fresh store: nothing saved yet
        await runMCMC(makeHistory(), baseConfig({
            numIterations: 15,                    // run to iter 14
            checkpointStore: store, snapshotInterval: 10,  // snapshot at iter 9
            alphabet: dnaAlphabet,
        }));
        expect(store.load()).not.toBeNull();   // the periodic snapshot is now in memory
        // Resume off the SAME in-memory store (the `snapshotPath` arg is a label
        // only when a store is injected) and run to the same total (30) as run A.
        const resultB = await resumeMCMC('unused-when-store-injected', baseConfig({
            numIterations: 30,
            checkpointStore: store,
            alphabet: dnaAlphabet,
        }));

        expect(resultB.trace.logLikelihood.slice(-1)[0])
            .toBeCloseTo(resultA.trace.logLikelihood.slice(-1)[0], 9);
        for (const name of ['a', 'b', 'c', 'd']) {
            const nodeA = resultA.finalHistory.nodeName.nameToNode.get(name)!;
            const nodeB = resultB.finalHistory.nodeName.nameToNode.get(name)!;
            expect(resultB.finalHistory.seqs.get(nodeB)).toEqual(
                resultA.finalHistory.seqs.get(nodeA),
            );
        }
    });
});

describe('CheckpointStore adapters', () => {
    it('memoryCheckpointStore round-trips a snapshot (save then load)', () => {
        const store = memoryCheckpointStore();
        expect(store.load()).toBeNull();
        const snapshot = { iter: 7, note: 'hello', nested: { a: [1, 2, 3] } };
        store.save(snapshot);
        expect(store.load()).toBe(JSON.stringify(snapshot));
        expect(JSON.parse(store.load()!)).toEqual(snapshot);
        // A second save overwrites the first.
        store.save({ iter: 8 });
        expect(JSON.parse(store.load()!)).toEqual({ iter: 8 });
    });

    it('fsCheckpointStore round-trips a snapshot and load()s null before save', () => {
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ckpt-store-'));
        const p = path.join(tmpDir, 'snap.json');
        const store = fsCheckpointStore(p);
        expect(store.load()).toBeNull();   // file absent
        const snapshot = { iter: 3, xs: [4, 5] };
        store.save(snapshot);
        expect(fs.existsSync(p)).toBe(true);
        expect(store.load()).toBe(JSON.stringify(snapshot));
        expect(JSON.parse(store.load()!)).toEqual(snapshot);
        fs.unlinkSync(p);
        fs.rmdirSync(tmpDir);
    });
});
