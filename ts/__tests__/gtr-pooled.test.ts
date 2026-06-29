/**
 * F2.8 — pooled GTR-frequency CollectionOperator.
 *  (1) pooledHolmesRubinStats SUMS the Holmes-Rubin E-step over families exactly
 *      (the only genuinely new step; the draw + logHR are reused verbatim from the
 *      DB-validated FreqBlockOperator).
 *  (2) end-to-end: a GLOBAL GTR term whose frequencies are shared across two
 *      families resamples them via the collection operator through the coupled
 *      runner (DB-correctness inherited from globalMetropolisStep).
 */
import { pooledHolmesRubinStats, gtrPooledFreqCollectionOperator } from '../substmodels/gtr-pooled';
import { holmesRubinEStepAuto } from '../wasm/holmes-rubin-wasm';
import { gtrBlockGibbsPrior } from '../substmodels/gtr-blockgibbs';
import { runMultiFamilyMCMC, buildMultiFamilyDefault } from '../multifamily-mcmc';
import { indelRatesPrior } from '../substmodels/indel-rates';
import { linkShared } from '../linkage';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { emptyExtraState, LogTargetTerm } from '../priors';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dna);
    const m = new DenseRateMatrix(mapping);
    // non-uniform eqm so Nij / rootOcc are non-trivial
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.08 + 0.01 * j);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.04, r: 0.5 } };
}
const histA = (): History => parseTreeAndMSA(
    '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
    new Map([['a', 'ACG'], ['b', 'ACA'], ['c', 'GCA'], ['d', 'GTA'], ['e', '***'], ['f', '***'], ['g', '***']]), dna,
).history;
const histB = (): History => parseTreeAndMSA(
    '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
    new Map([['a', 'TTG'], ['b', 'TCG'], ['c', 'CCG'], ['d', 'CCA'], ['e', '***'], ['f', '***'], ['g', '***']]), dna,
).history;

describe('pooledHolmesRubinStats — exact sum of the E-step over families', () => {
    test('pooled == Σ per-family (Nij, Ti, rootOcc, logL); N=1 reduces to the single E-step', async () => {
        const sub = dnaParams().sub as DenseRateMatrix;
        const h1 = histA(), h2 = histB();
        const s1 = await holmesRubinEStepAuto(h1, sub);
        const s2 = await holmesRubinEStepAuto(h2, sub);
        const pooled = await pooledHolmesRubinStats([h1, h2], sub);

        expect(pooled.logL).toBeCloseTo(s1.logL + s2.logL, 9);
        for (let i = 0; i < 4; i++) {
            expect(pooled.Ti[i]).toBeCloseTo(s1.Ti[i] + s2.Ti[i], 9);
            expect(pooled.rootOcc[i]).toBeCloseTo(s1.rootOcc[i] + s2.rootOcc[i], 9);
            for (let j = 0; j < 4; j++) expect(pooled.Nij[i][j]).toBeCloseTo(s1.Nij[i][j] + s2.Nij[i][j], 9);
        }
        // N=1 ⇒ exactly the single-family E-step
        const p1 = await pooledHolmesRubinStats([h1], sub);
        expect(p1.logL).toBeCloseTo(s1.logL, 12);
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) expect(p1.Nij[i][j]).toBeCloseTo(s1.Nij[i][j], 12);
    });
});

describe('gtrPooledFreqCollectionOperator — shared frequencies across families via the coupled runner', () => {
    test('runs end-to-end; shared frequencies stay a valid simplex; global moves are proposed', async () => {
        const base = dnaParams();
        // A GLOBAL GTR term: reuse gtrBlockGibbsPrior's slots/sampleInitial/prior, scope
        // its slots global, drop its single-family ops, and provide the collection op.
        const t = gtrBlockGibbsPrior(base, { freqWeight: 0, exchWeight: 0 });
        const globalGtr: LogTargetTerm = {
            ...t,
            stateSchema: t.stateSchema.map((s) => ({ ...s, scope: 'global' as const })),
            operators: [],
            collectionOperators: [gtrPooledFreqCollectionOperator(base, { weight: 1 })],
        };

        const res = await runMultiFamilyMCMC(
            {
                families: [
                    { history: histA(), extra: emptyExtraState() },
                    { history: histB(), extra: emptyExtraState() },
                ],
                globalExtra: emptyExtraState(),
            },
            {
                seed: 20260629, numIterations: 9, params: base,
                moveWeights: { alignSubtree: 1 }, priorTerms: [globalGtr],
                bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
            } as never,
            { linkage: linkShared(['gtr.frequencies', 'gtr.exchangeabilities']), rounds: 3, globalMovesPerRound: 2 },
        );

        expect(res.globalAcceptance!.proposed).toBe(3 * 2);
        const freq = res.globalExtra.get('gtr.frequencies')!.value as number[];
        expect(freq).toHaveLength(4);
        expect(Math.abs(freq.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-9); // valid simplex
        expect(freq.every((x) => x > 0)).toBe(true);
        expect(res.families).toHaveLength(2);
    });
});

describe('buildMultiFamilyDefault — N families, common params, separate trees+alignments', () => {
    test('shares canonical GTR+indel slots, equips the GTR with the pooled-freq op, runs end-to-end', async () => {
        const base = dnaParams();
        const gtr = gtrBlockGibbsPrior(base, { freqWeight: 0, exchWeight: 0 });
        const indel = indelRatesPrior({ init: { lambda: 0.02, mu: 0.04, r: 0.5 } });
        const d = buildMultiFamilyDefault([histA(), histB()], [gtr, indel], base);

        // canonical substitution + indel params are shared (global); nothing else.
        expect(d.linkage.scopeBySlot.get('gtr.frequencies')).toBe('global');
        expect(d.linkage.scopeBySlot.get('gtr.exchangeabilities')).toBe('global');
        expect(d.linkage.scopeBySlot.get('indel.rates')).toBe('global');
        // the GTR term is equipped with the pooled-frequency collection op...
        const gtrOut = d.priorTerms.find((t) => t.stateSchema.some((s) => s.slotName === 'gtr.frequencies'))!;
        expect((gtrOut.collectionOperators ?? []).some((op) => op.name === 'gtrPooledFreq')).toBe(true);
        // ...the indel term is left untouched (shares via its own MH slides).
        const indelOut = d.priorTerms.find((t) => t.name === 'indelRatesPrior')!;
        expect(indelOut.collectionOperators ?? []).toHaveLength(0);
        expect(d.collection.families).toHaveLength(2);

        const res = await runMultiFamilyMCMC(
            d.collection,
            {
                seed: 11, numIterations: 6, params: base, moveWeights: { alignSubtree: 1 },
                priorTerms: d.priorTerms, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
            } as never,
            { linkage: d.linkage, rounds: 2, globalMovesPerRound: 2 },
        );
        expect(res.globalAcceptance!.proposed).toBe(2 * 2);
        expect(res.families).toHaveLength(2);
        // shared params remained valid
        const freq = res.globalExtra.get('gtr.frequencies')!.value as number[];
        expect(Math.abs(freq.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-9);
        const ind = res.globalExtra.get('indel.rates')!.value as number[];
        expect(ind[0]).toBeGreaterThan(0); // λ
        expect(ind[1]).toBeGreaterThan(ind[0]); // μ > λ
    });
});
