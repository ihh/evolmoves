/**
 * F2.8 parallel `FamilyWorkerPool` — fast-suite regression for the config
 * transport helpers and the runner's serial FALLBACK.
 *
 * The actual worker-pool byte-identicality gate needs the tsx loader (it registers
 * `tsx/esm/api` inside each worker thread), so it lives as a standalone script:
 * `ts/experiments/diag-family-pool-equiv.ts` (run `npx tsx …`), mirroring the
 * replica ladder's `diag-replica-param-parallel-equiv.ts`.  That script asserts
 * (A) pool@2 vs pool@4 FULLY byte-identical (scheduling independence) and
 * (B) serial vs pool structural byte-identity + floats < 1e-9.
 *
 * This jest file pins, every commit, the pure main-thread logic the pool relies
 * on: (1) the transportability gate names the un-crossable fields; (2) the config
 * clone keeps the scalar subset and drops the function/out-of-band fields; and
 * (3) requesting `familyWorkers > 1` with a pool-INCOMPATIBLE config transparently
 * falls back to the SERIAL loop (never silently dropping an observer/term).
 */
import { runMCMC } from '../mcmc-runner';
import { runMultiFamilyMCMC } from '../multifamily-mcmc';
import { familyPoolIncompatibility, cloneableFamilyConfig } from '../family-pool-config';
import { emptyExtraState } from '../priors';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(): TKF92Params {
    const matrix = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeHistory(msa: Record<string, string>): History {
    return parseTreeAndMSA('((a:1,b:1)e:1,(c:1,d:1)f:1)g;', new Map(Object.entries(msa)), dna).history;
}

const baseConfig = () => ({
    seed: 424242, numIterations: 12, params: dnaParams(),
    moveWeights: { alignSubtree: 1, pruneGraftAlign: 1, pruneGraft: 1, treeScale: 1, branchSlide: 1 },
    subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
    skipSampledHistoriesStorage: true,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- loose MCMCConfig for the tests
}) as any;

describe('F2.8 familyPoolIncompatibility', () => {
    test('a plain base-TKF92 config is pool-eligible (null)', () => {
        expect(familyPoolIncompatibility(baseConfig())).toBeNull();
    });
    test('function-valued / observer fields are named as incompatible', () => {
        expect(familyPoolIncompatibility({ ...baseConfig(), onProposal: () => {} })).toMatch(/onProposal/);
        expect(familyPoolIncompatibility({ ...baseConfig(), onThinnedSample: () => {} })).toMatch(/onThinnedSample/);
        expect(familyPoolIncompatibility({ ...baseConfig(), finalTarget: {} as any })).toMatch(/finalTarget/);
        expect(familyPoolIncompatibility({ ...baseConfig(), proposeEnvCoords: (() => {}) as any })).toMatch(/proposeEnvCoords/);
        expect(familyPoolIncompatibility({ ...baseConfig(), cooperativeYield: () => {} })).toMatch(/cooperativeYield/);
        expect(familyPoolIncompatibility({ ...baseConfig(), checkpointStore: {} as any })).toMatch(/checkpointStore/);
        expect(familyPoolIncompatibility({ ...baseConfig(), snapshotPath: '/tmp/x' })).toMatch(/snapshotPath/);
        expect(familyPoolIncompatibility({ ...baseConfig(), referenceHistory: makeHistory({ a: 'A', b: 'A', c: 'A', d: 'A', e: 'A', f: 'A', g: 'A' }) })).toMatch(/referenceHistory/);
    });
});

describe('F2.8 cloneableFamilyConfig', () => {
    test('keeps the structured-clone-safe scalar subset, drops out-of-band + function fields', () => {
        const cfg = {
            ...baseConfig(),
            gpuPolicy: 'neither', maxSeqLength: 500, reattachAttach: 'likelihood',
            onProposal: () => {}, shouldStop: () => false, snapshotPath: '/tmp/x',
            resumeExtra: emptyExtraState(),
        };
        const scalar = cloneableFamilyConfig(cfg);
        // Kept scalars:
        expect(scalar.numIterations).toBe(12);
        expect(scalar.gpuPolicy).toBe('neither');
        expect(scalar.maxSeqLength).toBe(500);
        expect(scalar.reattachAttach).toBe('likelihood');
        expect(scalar.bandWidth).toBe(Infinity);
        // Dropped (out-of-band or un-transportable):
        for (const k of ['params', 'priorTerms', 'seed', 'resumeExtra', 'alphabet',
            'onProposal', 'shouldStop', 'snapshotPath', 'finalTarget', 'proposeEnvCoords']) {
            expect(scalar).not.toHaveProperty(k);
        }
        // The whole scalar subset must survive a structured-clone round-trip
        // (this is exactly what postMessage does) — no functions/class instances.
        expect(() => structuredClone(scalar)).not.toThrow();
    });
});

describe('F2.8 runMultiFamilyMCMC serial fallback (pool-incompatible config)', () => {
    test('familyWorkers>1 with an onProposal observer runs SERIAL and still fires onProposal', async () => {
        const fired: number[] = [];
        const config = {
            ...baseConfig(),
            onProposal: (_a: unknown, _b: unknown, iter: number) => { fired.push(iter); },
        };
        const collection = {
            families: [
                { history: makeHistory({ a: 'AC-', b: 'AC-', c: '-AC', d: '-AC', e: '**-', f: '-**', g: '***' }), extra: emptyExtraState() },
                { history: makeHistory({ a: 'GT-', b: 'GT-', c: '-GT', d: '-GT', e: '**-', f: '-**', g: '***' }), extra: emptyExtraState() },
            ],
            globalExtra: emptyExtraState(),
        };
        // familyWorkers:3 requested, but onProposal makes it pool-incompatible ⇒
        // the runner declines to the serial loop.  If the pool had (wrongly) run,
        // onProposal could not cross the worker boundary and `fired` would be empty.
        const res = await runMultiFamilyMCMC(collection, { ...config, familyWorkers: 3 } as any, {});
        expect(res.families.length).toBe(2);
        // Serial ran both families' iterations and fired onProposal for each.
        expect(fired.length).toBe(2 * 12);
    });

    test('the serial fallback matches a direct per-family runMCMC (index-derived seeds)', async () => {
        // Family 0 keeps the base seed ⇒ identical to a standalone chain.
        const h0 = makeHistory({ a: 'AC-', b: 'AC-', c: '-AC', d: '-AC', e: '**-', f: '-**', g: '***' });
        const direct = await runMCMC(makeHistory({ a: 'AC-', b: 'AC-', c: '-AC', d: '-AC', e: '**-', f: '-**', g: '***' }), baseConfig());
        const res = await runMultiFamilyMCMC(
            { families: [{ history: h0, extra: emptyExtraState() }], globalExtra: emptyExtraState() },
            { ...baseConfig(), familyWorkers: 4 } as any, {},
        );
        // N=1 ⇒ the pool is never engaged (the single-family fast path), so this is
        // the direct chain regardless of familyWorkers.
        expect(res.families[0].logLikelihoods).toEqual(direct.logLikelihoods);
    });
});
