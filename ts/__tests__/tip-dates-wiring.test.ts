/**
 * F3.5 sampled tip-date uncertainty — CLI-wiring + FIXED-DATE BIT-IDENTICAL pin.
 *
 * Drives the extracted `buildAnalysisConfig` on an in-memory DATED time-tree History (no CLI,
 * no files), asserting:
 *   1. OPT-IN: with `--dates` but NO `--date-uncertainty`, the assembled `priorTerms` contain NO
 *      `tipDatePrior` term — so a fixed-date run's term set (⇒ chain trajectory) is byte-identical
 *      to before the feature (the feature is purely additive, gated behind `if (opts.dateUncertainty)`).
 *   2. ADDITIVE: with `--date-uncertainty`, the ONLY change is one extra `tipDatePrior` term; every
 *      other term is unchanged (same names, same order).
 *   3. determinism: two fixed-date runs give byte-identical thinned log-likelihoods.
 */
import { buildAnalysisConfig, runSingleChainAnalysis } from '../run-analysis';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { optionSpecsFor } from '../options-spec';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dna);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

/** A 4-leaf DNA history with `sampling.date` leaf annotations (a,b,c,d dated 2000..2003). */
function datedHistory(): History {
    const h = parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'], ['e', '**-'], ['f', '-**'], ['g', '***']]),
        dna,
    ).history;
    const n2n = h.nodeName!.nameToNode;
    const dates = new Map<number, number>([
        [n2n.get('a')!, 2000], [n2n.get('b')!, 2001], [n2n.get('c')!, 2002], [n2n.get('d')!, 2003],
    ]);
    h.leafAnnotations = new Map([['sampling.date', dates]]);
    return h;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function defaultOpts(overrides: Record<string, unknown> = {}): any {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const opts: any = {};
    for (const s of optionSpecsFor('mcmc')) if (s.default !== undefined) opts[s.key] = s.default;
    return { ...opts, timeTree: true, quiet: true, ...overrides };
}

const termNames = (setup: { priorTerms: { name: string }[] }) => setup.priorTerms.map((t) => t.name);

describe('tip-date uncertainty CLI wiring + fixed-date bit-identical pin', () => {
    it('OPT-IN: no --date-uncertainty ⇒ no tipDatePrior term (fixed-date term set unchanged)', async () => {
        const setup = await buildAnalysisConfig(datedHistory(), dnaTKFParams(), dna, defaultOpts());
        expect(termNames(setup)).not.toContain('tipDatePrior');
    });

    it('ADDITIVE: --date-uncertainty adds ONLY a tipDatePrior term (all others unchanged)', async () => {
        const base = await buildAnalysisConfig(datedHistory(), dnaTKFParams(), dna, defaultOpts());
        const withUnc = await buildAnalysisConfig(
            datedHistory(), dnaTKFParams(), dna,
            defaultOpts({ dateUncertainty: 'a:uniform:0.5|b:normal:0.25' }),
        );
        expect(termNames(withUnc)).toContain('tipDatePrior');
        // Removing the single new term recovers the fixed-date term list exactly (order preserved).
        expect(termNames(withUnc).filter((n) => n !== 'tipDatePrior')).toEqual(termNames(base));
    });

    it('errors clearly when --date-uncertainty is given without --dates', async () => {
        // Undated history (no sampling.date annotation) ⇒ tip-dating not active ⇒ must fail.
        const undated = parseTreeAndMSA(
            '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
            new Map([['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'], ['e', '**-'], ['f', '-**'], ['g', '***']]),
            dna,
        ).history;
        await expect(buildAnalysisConfig(
            undated, dnaTKFParams(), dna, defaultOpts({ dateUncertainty: 'a:uniform:0.5' }),
        )).rejects.toThrow();
    });

    it('determinism: two fixed-date runs give byte-identical thinned log-likelihoods', async () => {
        const opts = defaultOpts({ iterations: '25', seed: '9', thinning: '1' });
        const r1 = await runSingleChainAnalysis(datedHistory(), dnaTKFParams(), dna, opts);
        const r2 = await runSingleChainAnalysis(datedHistory(), dnaTKFParams(), dna, opts);
        expect(r1.logLikelihoodThinned).toEqual(r2.logLikelihoodThinned);
    });
});
