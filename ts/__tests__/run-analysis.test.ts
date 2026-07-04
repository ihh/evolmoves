/**
 * run-analysis — the extracted, fs-free single-chain MCMC run core (EvolBrew
 * Phase 2b-i).  These tests call the extracted `runSingleChainAnalysis` /
 * `buildAnalysisConfig` DIRECTLY on an in-memory parsed History (no CLI, no
 * files), which is exactly what a Web Worker does.  They assert a coherent
 * `MCMCResult` comes back and that the run is deterministic for a fixed seed
 * (the same determinism the CLI equivalence gate relies on).
 */
import { runSingleChainAnalysis, buildAnalysisConfig } from '../run-analysis';
import { parseTreeAndMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { optionSpecsFor } from '../options-spec';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.1);
        }
    }
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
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

/**
 * Build a raw-commander-style `opts` from the mcmc option specs' registered
 * defaults (parseOptions coerces these exactly as it does for a real CLI run),
 * with a few overrides.  Mirrors what commander hands the CLI handler.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function defaultOpts(overrides: Record<string, unknown> = {}): any {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const opts: any = {};
    for (const s of optionSpecsFor('mcmc')) if (s.default !== undefined) opts[s.key] = s.default;
    return { ...opts, ...overrides };
}

describe('runSingleChainAnalysis (extracted single-chain core)', () => {
    it('returns a coherent MCMCResult from an in-memory History (no files, no CLI)', async () => {
        const result = await runSingleChainAnalysis(
            makeHistory(), dnaTKFParams(), dnaAlphabet,
            defaultOpts({ iterations: '30', seed: '7', thinning: '1', quiet: true }),
        );
        expect(result).toBeDefined();
        expect(result.finalHistory).toBeDefined();
        expect(Array.isArray(result.sampledHistories)).toBe(true);
        expect(result.sampledHistories.length).toBeGreaterThan(0);
        // One recorded log-likelihood per thinned sample, all finite.
        expect(result.logLikelihoodThinned.length).toBe(result.sampledHistories.length);
        for (const ll of result.logLikelihoodThinned) expect(Number.isFinite(ll)).toBe(true);
        // The move accounting is populated (the chain actually proposed moves).
        expect(result.acceptanceCounts).toBeDefined();
    });

    it('is deterministic for a fixed seed (the equivalence-gate property)', async () => {
        const opts = defaultOpts({ iterations: '25', seed: '11', thinning: '1', quiet: true });
        const r1 = await runSingleChainAnalysis(makeHistory(), dnaTKFParams(), dnaAlphabet, opts);
        const r2 = await runSingleChainAnalysis(makeHistory(), dnaTKFParams(), dnaAlphabet, opts);
        expect(r1.logLikelihoodThinned).toEqual(r2.logLikelihoodThinned);
        expect(r1.sampledHistories.length).toBe(r2.sampledHistories.length);
    });

    it('buildAnalysisConfig assembles a runnable config and fires onSetup', async () => {
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        let captured: any;
        const setup = await buildAnalysisConfig(
            makeHistory(), dnaTKFParams(), dnaAlphabet,
            defaultOpts({ iterations: '10', seed: '3', thinning: '2', quiet: true }),
            undefined,
            { onSetup: (s) => { captured = s; } },
        );
        expect(setup.config.numIterations).toBe(10);
        expect(setup.config.seed).toBe(3);
        expect(setup.config.thinning).toBe(2);
        expect(setup.moveWeights).toBeDefined();
        expect(Array.isArray(setup.priorTerms)).toBe(true);
        // onSetup receives the same setup object that is returned.
        expect(captured).toBe(setup);
    });
});
