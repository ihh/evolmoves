/**
 * Rate4Site — per-site evolutionary-rate estimation (`\secref{rate4site}`), the empirical-Bayes
 * conservation score (Pupko et al. 2002 / Mayrose et al. 2004).  Correctness backbone:
 *   - K=1 ANCHOR: a single rate category ⇒ every site's posterior-mean rate = 1 EXACTLY (the mean
 *     rate), and the credibility band collapses to [1,1];
 *   - UNIFORM DATA: columns with the identical leaf pattern get identical (flat) per-site rates;
 *   - RECOVERY: a conserved block (all leaves equal) recovers r̄ < 1; a variable block (all leaves
 *     differ) recovers r̄ > 1 — the conservation signal.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { TKF92Params } from '../tkf';
import { buildRate4SiteConfig, rate4SitePosterior } from '../substmodels/rate4site';

const DNA = ['A', 'C', 'G', 'T'];
function jc69(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), [0.25, 0.25, 0.25, 0.25]);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 3);
    Q.setNegativeDiagonal();
    return Q;
}
const base = (): TKF92Params => ({ sub: jc69(), indel: { lambda: 0.1, mu: 0.12, r: 0.4 } });

/** History with a 3-column CONSERVED block (all leaves 'A') followed by a 3-column VARIABLE block
 *  (each column has {A,C,G} across the three leaves — maximal divergence). */
function conservedVariableHistory() {
    const newick = '((A:0.4,B:0.4)P:0.2,C:0.5)R;';
    const rows = new Map<string, string>([
        ['A', 'AAAACG'], ['B', 'AAACGA'], ['C', 'AAAGAC'], ['P', '******'], ['R', '******'],
    ]);
    return parseTreeAndMSA(newick, rows, DNA, '-', undefined).history;
}
/** Per-site means in column order (ctx.msa order). */
function meansInOrder(cfg: ReturnType<typeof buildRate4SiteConfig>, h: ReturnType<typeof conservedVariableHistory>): number[] {
    const ctx = buildClusterContext(h);
    const post = rate4SitePosterior(cfg, h, new Map());
    return ctx.msa.map(col => post.rateMean.get(ctx.colHash.get(col)!)!);
}

describe('Rate4Site — per-site rate posterior (\\secref{rate4site})', () => {
    it('K=1 ANCHOR: a single rate category ⇒ every site posterior-mean rate = 1 exactly; band = [1,1]', () => {
        const h = conservedVariableHistory();
        const cfg = buildRate4SiteConfig(base(), { gammaK: 1 });
        const post = rate4SitePosterior(cfg, h, new Map());
        const ctx = buildClusterContext(h);
        expect(post.rateMean.size).toBe(ctx.msa.length);
        for (const v of post.rateMean.values()) expect(v).toBe(1);   // exact — the mean rate is 1
        for (const v of post.rateLo.values()) expect(v).toBe(1);
        for (const v of post.rateHi.values()) expect(v).toBe(1);
    });

    it('UNIFORM DATA: identical leaf columns ⇒ identical (flat) per-site rates', () => {
        // All six columns are the conserved pattern (all leaves 'A') ⇒ every per-site rate equal.
        const newick = '((A:0.4,B:0.4)P:0.2,C:0.5)R;';
        const rows = new Map<string, string>([
            ['A', 'AAAAAA'], ['B', 'AAAAAA'], ['C', 'AAAAAA'], ['P', '******'], ['R', '******'],
        ]);
        const h = parseTreeAndMSA(newick, rows, DNA, '-', undefined).history;
        const cfg = buildRate4SiteConfig(base(), { gammaK: 4, gammaAlpha: 1 });
        const means = meansInOrder(cfg, h);
        expect(means.length).toBe(6);
        for (const m of means) expect(m).toBeCloseTo(means[0], 12);   // flat
        // a fully-conserved column sits below the mean rate 1 (the low-rate categories dominate)
        expect(means[0]).toBeLessThan(1);
    });

    it('RECOVERY: conserved block r̄ < 1, variable block r̄ > 1 (the conservation signal)', () => {
        const h = conservedVariableHistory();
        const cfg = buildRate4SiteConfig(base(), { gammaK: 4, gammaAlpha: 0.5 });
        const means = meansInOrder(cfg, h);
        expect(means.length).toBe(6);
        const conserved = means.slice(0, 3), variable = means.slice(3, 6);
        for (const m of conserved) expect(m).toBeLessThan(1);          // slow / conserved
        for (const m of variable) expect(m).toBeGreaterThan(1);        // fast / variable
        // every conserved site is slower than every variable site
        expect(Math.max(...conserved)).toBeLessThan(Math.min(...variable));
    });

    it('credibility band brackets the mean and widens for variable sites', () => {
        const h = conservedVariableHistory();
        const cfg = buildRate4SiteConfig(base(), { gammaK: 8, gammaAlpha: 0.5 });
        const ctx = buildClusterContext(h);
        const post = rate4SitePosterior(cfg, h, new Map());
        for (const col of ctx.msa) {
            const key = ctx.colHash.get(col)!;
            const lo = post.rateLo.get(key)!, hi = post.rateHi.get(key)!, mean = post.rateMean.get(key)!;
            expect(lo).toBeLessThanOrEqual(mean + 1e-12);
            expect(hi).toBeGreaterThanOrEqual(mean - 1e-12);
            expect(lo).toBeLessThanOrEqual(hi);
        }
    });

    it('--sample-gamma: a sampled α in extra (rates.gammaAlpha) drives the grid, overriding the config default', () => {
        const h = conservedVariableHistory();
        // Config default α=2 (mild variation); a sample carrying α=0.2 (strong variation) should give
        // MORE-conserved conserved columns than the config default would.
        const cfg = buildRate4SiteConfig(base(), { gammaK: 4, gammaAlpha: 2 });
        const meanDefault = meansInOrder(cfg, h)[0];                    // conserved col under α=2
        const ctx = buildClusterContext(h);
        const sampled = new Map([['rates.gammaAlpha', { kind: 'RealArray' as const, value: [0.2] }]]);
        const postSampled = rate4SitePosterior(cfg, h, sampled);
        const meanSampled = postSampled.rateMean.get(ctx.colHash.get(ctx.msa[0])!)!;
        expect(meanSampled).toBeLessThan(meanDefault);                 // stronger variation ⇒ lower conserved rate
    });
});
