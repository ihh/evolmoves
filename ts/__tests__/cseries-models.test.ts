/**
 * Regression tests for the committed LG+C10..C60 empirical profile-mixture
 * model assets (ts/__tests__/__data__/lg-c{10,20,30,40,50,60}.json), built by
 * ts/experiments/build-cseries-models.ts.
 *
 * Pins the defining properties of an "LG+CK" model:
 *   - K components whose weights sum to 1;
 *   - every component shares the LG exchangeabilities S_LG (up to a per-
 *     component rate-normalization scalar) — this is what makes it "LG+CK"
 *     rather than a Poisson/F81 C-series;
 *   - every component is reversible w.r.t. its own equilibrium pi_c;
 *   - every component is normalized to mean rate 1 (composition heterogeneity,
 *     not rate heterogeneity);
 *   - the file loads through blockyRateMatrixFromJSON into a 20*K-state mixture.
 */
import * as fs from 'fs';
import * as path from 'path';
import { blockyRateMatrixFromJSON } from '../submat';

const DATA = path.join(__dirname, '__data__');
const AA = 'arndcqeghilkmfpstwyv'.split('');
const N = AA.length;

function loadJSON(name: string): any {
    return JSON.parse(fs.readFileSync(path.join(DATA, name), 'utf8'));
}

/** Symmetric exchangeabilities S[i][j] = Q[i][j] / pi[j] from a (subrate, pi) pair. */
function exchangeabilities(sub: Record<string, Record<string, number>>, pi: number[]): number[][] {
    return AA.map((ri, i) => AA.map((cj, j) => (i === j ? 0 : sub[ri][cj] / pi[j])));
}

describe('LG+C-series profile-mixture model assets', () => {
    const lg = loadJSON('lg.json');
    const piLG = AA.map((s) => lg.rootprob[s] as number);
    const Slg = exchangeabilities(lg.subrate, piLG);

    for (const K of [10, 20, 30, 40, 50, 60]) {
        describe(`lg-c${K}`, () => {
            const model = loadJSON(`lg-c${K}.json`);

            test(`has ${K} components with weights summing to 1`, () => {
                expect(model.mixture).toHaveLength(K);
                const wsum = model.mixture.reduce((s: number, m: any) => s + m.weight, 0);
                expect(wsum).toBeCloseTo(1, 10);
                for (const m of model.mixture) expect(m.weight).toBeGreaterThan(0);
            });

            test('each component: rootprob normalized, subrate is 20x20 off-diagonal', () => {
                for (const comp of model.mixture) {
                    const pi = AA.map((s) => comp.rootprob[s]);
                    expect(pi.reduce((a: number, b: number) => a + b, 0)).toBeCloseTo(1, 8);
                    for (const ri of AA) expect(Object.keys(comp.subrate[ri])).toHaveLength(N - 1);
                }
            });

            test('each component is reversible w.r.t. its own pi_c (detailed balance)', () => {
                for (const comp of model.mixture) {
                    const pi = AA.map((s) => comp.rootprob[s]);
                    for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) {
                        const fwd = pi[i] * comp.subrate[AA[i]][AA[j]];
                        const rev = pi[j] * comp.subrate[AA[j]][AA[i]];
                        expect(Math.abs(fwd - rev)).toBeLessThan(1e-9);
                    }
                }
            });

            test('every component shares the LG exchangeabilities (up to a per-component scale)', () => {
                for (const comp of model.mixture) {
                    const pi = AA.map((s) => comp.rootprob[s]);
                    const Sc = exchangeabilities(comp.subrate, pi);
                    // Scale = 1/meanRate_c, constant across (i,j); recover from a representative entry.
                    let scale = 0;
                    for (let i = 0; i < N && scale === 0; i++)
                        for (let j = 0; j < N; j++)
                            if (i !== j && Slg[i][j] > 1e-6) { scale = Sc[i][j] / Slg[i][j]; break; }
                    expect(scale).toBeGreaterThan(0);
                    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (i !== j)
                        expect(Sc[i][j]).toBeCloseTo(scale * Slg[i][j], 6);
                }
            });

            test('every component normalized to mean rate ~1', () => {
                for (const comp of model.mixture) {
                    const pi = AA.map((s) => comp.rootprob[s]);
                    let mr = 0;
                    for (let i = 0; i < N; i++) {
                        let row = 0;
                        for (let j = 0; j < N; j++) if (i !== j) row += comp.subrate[AA[i]][AA[j]];
                        mr += pi[i] * row;
                    }
                    expect(mr).toBeCloseTo(1, 6);
                }
            });

            test('loads via blockyRateMatrixFromJSON into a 20*K-state mixture', () => {
                const brm = blockyRateMatrixFromJSON(model);
                const eqm = brm.getEqmProbs();
                expect(eqm).toHaveLength(N * K);
                expect(eqm.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 8);
                expect(brm.getConnectedComponents()).toHaveLength(K); // block-diagonal, K classes
            });
        });
    }
});
