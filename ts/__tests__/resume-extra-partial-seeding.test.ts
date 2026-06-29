/**
 * Tier-(i) polish (compatibility-by-default matrix finding #1): a PARTIAL
 * `resumeExtra` (e.g. Mode-2 supplies only the tree-state slots) must still let a
 * plugin's own slots be seeded — `runMCMC` now runs `sampleInitial` for any term
 * whose declared slots aren't already present, instead of skipping ALL seeding
 * whenever `resumeExtra` is set.  Previously this caused `--time-tree
 * --sample-mixdom` (and any Mode-2 × auto-seeded plugin) to throw "slot not in
 * extra" mid-chain.  A FULL resume (every owned slot present) still re-seeds
 * nothing (resume stays bit-identical) and present values are never overwritten.
 */
import { runMCMC } from '../mcmc-runner';
import { indelRatesPrior } from '../substmodels/indel-rates';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dna);
    const m = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.1);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.04, r: 0.5 } };
}
function hist(): History {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'], ['e', '**-'], ['f', '-**'], ['g', '***']]),
        dna,
    ).history;
}

describe('partial resumeExtra seeds a term\'s absent slots', () => {
    test('a plugin slot ABSENT from resumeExtra is seeded (the Mode-2×plugin fix)', async () => {
        const term = indelRatesPrior(); // owns the indel-rates slot; samples from prior
        const slotName = term.stateSchema[0].slotName;
        // resumeExtra is a PARTIAL pre-seed: an unrelated slot, NOT the indel slot.
        const resumeExtra = new Map<string, StateSlot>([['unrelated.preseed', { kind: 'RealArray', value: [1] }]]);

        const res = await runMCMC(hist(), {
            seed: 5, numIterations: 3, params: dnaParams(),
            moveWeights: { alignSubtree: 1 } as never,
            priorTerms: [term], resumeExtra,
            bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        } as never);

        // The fix: the indel slot was seeded at startup despite resumeExtra being set.
        expect(res.finalExtra.has(slotName)).toBe(true);
        const v = res.finalExtra.get(slotName)!.value as number[];
        expect(v).toHaveLength(3);
        expect(v[0]).toBeGreaterThan(0); // λ
        expect(v[1]).toBeGreaterThan(v[0]); // μ > λ
        // the pre-seeded unrelated slot is preserved
        expect(res.finalExtra.has('unrelated.preseed')).toBe(true);
    });

    test('a slot PRESENT in resumeExtra is NOT re-seeded (value preserved; full-resume bit-identicality)', async () => {
        // indel operators OFF ⇒ no move touches the slot ⇒ its value must be exactly what we pre-seeded.
        const term = indelRatesPrior({ kappaWeight: 0, rateWeight: 0, rWeight: 0 });
        const slotName = term.stateSchema[0].slotName;
        const pinned = [0.013, 0.026, 0.421];
        const resumeExtra = new Map<string, StateSlot>([[slotName, { kind: 'RealArray', value: pinned.slice() }]]);

        const res = await runMCMC(hist(), {
            seed: 5, numIterations: 2, params: dnaParams(),
            moveWeights: { alignSubtree: 1 } as never,
            priorTerms: [term], resumeExtra,
            bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        } as never);

        // present ⇒ not re-drawn from the prior; the exact pre-seeded value survives.
        expect(res.finalExtra.get(slotName)!.value).toEqual(pinned);
    });
});
