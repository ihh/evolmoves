/**
 * Class×move product-weight model (`doc/archive/proposals/sampler-intent-redesign.md` §2).
 *
 * The effective per-move selection weight is `w_i = C_{class(i)} · m_i` — `C_class` = the user's
 * cross-class effort lever (`MCMCConfig.classWeights`), `m_i` = the within-class move weight
 * (`MCMCConfig.moveWeights`).  Two properties are pinned here:
 *
 *  (a) Scaling a class weight scales THAT class's moves' effective selection weight proportionally,
 *      leaving the relative mix of other classes untouched.  The per-iteration move selection is
 *      `∝ w_i` and STATE-INDEPENDENT (one Uniform(0, Σw) draw per iter), so the empirical proposal
 *      fractions in `perIterMoveType` are an unbiased, tight estimate of `w_i / Σw`.
 *
 *  (b) Under adaptation, a class's TOTAL raw weight is preserved across an adaptation step — the
 *      adapter redistributes WITHIN each class only, so it can never disturb the `C_class` balance.
 *      (`finalMoveWeights` reports the adapted RAW `m_i`.)
 *
 * The default-path bit-identicality (`classWeights` omitted ⇒ `w_i = 1 · m_i = m_i`) is pinned by the
 * existing goldens (branch-length-migration-bit-identical, mcmc.test); here we exercise the LEVER.
 */
import { runMCMC, MCMCConfig, MoveType } from '../mcmc-runner';
import { parseTreeAndMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeTestHistory() {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'],
            ['e', '**-'], ['f', '-**'], ['g', '***'],
        ]),
        dnaAlphabet,
    ).history;
}

function baseConfig(overrides: Partial<MCMCConfig> = {}): MCMCConfig {
    return {
        seed: 11,
        numIterations: 4000,
        params: dnaTKFParams(),
        // Three moves in three distinct classes: alignSubtree (alignment),
        // pruneGraft (topology), branchSlide (branchLength) — equal m_i.
        moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 1, branchSlide: 1 },
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: 1,
        logScaleBound: 0.1,
        recordPerIter: true,
        ...overrides,
    };
}

function counts(perIter: MoveType[]): Record<string, number> {
    const c: Record<string, number> = {};
    for (const m of perIter) c[m] = (c[m] ?? 0) + 1;
    return c;
}

describe('class×move product weights — the C_class lever', () => {
    it('(a) classWeights scales that class proportionally; other classes\' relative mix is unchanged', async () => {
        const history = makeTestHistory();

        // Baseline: all classes at C=1 ⇒ effective 1:1:1.
        const base = await runMCMC(history, baseConfig());
        const cb = counts(base.perIterMoveType!);

        // Double the TOPOLOGY class only ⇒ effective align:topo:bsl = 1:2:1.
        const scaled = await runMCMC(history, baseConfig({ classWeights: { topology: 2 } }));
        const cs = counts(scaled.perIterMoveType!);

        // Sanity: every move was proposed a healthy number of times.
        for (const m of ['alignSubtree', 'pruneGraft', 'branchSlide']) {
            expect(cb[m]).toBeGreaterThan(500);
            expect(cs[m]).toBeGreaterThan(500);
        }

        // Odds of topology vs branch-length: baseline ≈ 1, weighted ≈ 2 (doubled).
        const oddsTopoBslBase = cb.pruneGraft / cb.branchSlide;
        const oddsTopoBslScaled = cs.pruneGraft / cs.branchSlide;
        expect(oddsTopoBslBase).toBeGreaterThan(0.85);
        expect(oddsTopoBslBase).toBeLessThan(1.18);
        expect(oddsTopoBslScaled).toBeGreaterThan(1.7);
        expect(oddsTopoBslScaled).toBeLessThan(2.35);
        // The scaling ratio is ≈ the class-weight ratio (2).
        expect(oddsTopoBslScaled / oddsTopoBslBase).toBeGreaterThan(1.7);
        expect(oddsTopoBslScaled / oddsTopoBslBase).toBeLessThan(2.35);

        // The UNSCALED classes keep their relative mix: align:bsl odds ≈ 1 both runs
        // (scaling topology does not touch how alignment and branch-length compare).
        const oddsAlignBslBase = cb.alignSubtree / cb.branchSlide;
        const oddsAlignBslScaled = cs.alignSubtree / cs.branchSlide;
        expect(oddsAlignBslBase).toBeGreaterThan(0.85);
        expect(oddsAlignBslBase).toBeLessThan(1.18);
        expect(oddsAlignBslScaled).toBeGreaterThan(0.85);
        expect(oddsAlignBslScaled).toBeLessThan(1.18);
    });

    it('(b) adaptation redistributes WITHIN a class; each class\'s raw total is preserved', async () => {
        const history = makeTestHistory();
        // Two classes, two active moves each:
        //   branchLength = {treeScale, branchSlide}  (raw total 2)
        //   topology     = {pruneGraft, nni}         (raw total 2)
        const r = await runMCMC(history, {
            seed: 3,
            numIterations: 200,
            params: dnaTKFParams(),
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, treeScale: 1, branchSlide: 1, pruneGraft: 1, nni: 1 },
            subtreeExpansionProb: 0.5,
            bandWidth: Infinity,
            thinning: 1,
            logScaleBound: 0.1,
            // A non-trivial class balance the adapter must NOT disturb.
            classWeights: { topology: 4 },
            adaptMoveWeights: true,
            moveWeightAdaptInterval: 10,
            moveWeightAdaptGain: 0.5,
        });
        const fw = r.finalMoveWeights!;
        expect(fw).toBeDefined();

        // `finalMoveWeights` holds the adapted RAW m_i.  Per-class raw totals are
        // preserved exactly by the within-class renormalisation — the adapter never
        // moves effort ACROSS classes (that is the user's classWeights, unchanged).
        const branchTotal = (fw.get('treeScale') ?? 0) + (fw.get('branchSlide') ?? 0);
        const topoTotal = (fw.get('pruneGraft') ?? 0) + (fw.get('nni') ?? 0);
        expect(branchTotal).toBeCloseTo(2, 6);
        expect(topoTotal).toBeCloseTo(2, 6);

        // The within-class mix DID move (adaptation is doing something) — the
        // branch-length pair, which jumps the log-target every accept, redistributes.
        const moved =
            Math.abs((fw.get('treeScale') ?? 1) - 1) > 1e-3 ||
            Math.abs((fw.get('branchSlide') ?? 1) - 1) > 1e-3;
        expect(moved).toBe(true);

        // Ergodicity floor honoured within each 2-move class (0.1 · 2 / 2 = 0.1).
        for (const w of fw.values()) expect(w).toBeGreaterThanOrEqual(0.1 - 1e-9);
    });
});
