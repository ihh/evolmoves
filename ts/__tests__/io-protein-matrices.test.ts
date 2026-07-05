/**
 * Tests for built-in protein matrix fixtures (`ts/io/protein-matrices.ts`).
 *
 * Each canonical empirical matrix is verified to:
 *  - parse without error
 *  - produce a valid Q matrix (row sums = 0, off-diagonals ≥ 0)
 *  - have mean rate 1.0 (∑ π_i · (-Q_ii) = 1)
 *  - have frequency vector summing to 1
 *
 * Also a sanity test that `applyEmpiricalFrequencies` rebuilds a valid
 * matrix when swapping in dataset frequencies.
 */
import { describe, it, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import {
    buildBuiltInMatrix, applyEmpiricalFrequencies,
    BuiltInProteinMatrix,
} from '../io/protein-matrices';

const ALL: BuiltInProteinMatrix[] = ['dayhoff', 'jtt', 'wag', 'lg', 'mtrev', 'hivb'];

function checkValidQMatrix(json: any, atol = 1e-6) {
    const alpha = json.alphabet;
    expect(alpha.length).toBe(20);
    let piSum = 0;
    for (const c of alpha) {
        const p = json.rootprob[c];
        expect(p).toBeGreaterThanOrEqual(0);
        piSum += p;
    }
    expect(piSum).toBeCloseTo(1, 4);
    // Row sums of Q (treating diagonal as -sum off-diagonal) must be 0
    // by construction; we recompute and check the off-diagonals are >= 0.
    let meanRate = 0;
    for (let i = 0; i < 20; i++) {
        const ci = alpha[i];
        let rowOff = 0;
        for (let j = 0; j < 20; j++) {
            if (i === j) continue;
            const cj = alpha[j];
            const q = json.subrate[ci][cj];
            expect(q).toBeGreaterThanOrEqual(-atol);
            rowOff += q;
        }
        meanRate += json.rootprob[ci] * rowOff;
    }
    // Mean substitution rate = 1.0 (normalisation)
    expect(meanRate).toBeCloseTo(1.0, 4);
}

describe('built-in protein matrices', () => {
    for (const name of ALL) {
        it(`builds a valid Q matrix for ${name}`, async () => {
            const json = buildBuiltInMatrix(name);
            checkValidQMatrix(json);
            expect(json.alphabet).toBe('arndcqeghilkmfpstwyv');
        });
    }

    it('applyEmpiricalFrequencies rebuilds a valid Q with the new π', async () => {
        const base = buildBuiltInMatrix('wag');
        // Simulate empirical frequencies (slightly biased away from defaults)
        const empirical = new Array(20).fill(1 / 20);
        empirical[0] = 0.10; empirical[1] = 0.03;
        // Renormalise after manual edits
        const s = empirical.reduce((a, b) => a + b, 0);
        for (let i = 0; i < 20; i++) empirical[i] /= s;
        const rebuilt = applyEmpiricalFrequencies(base, empirical);
        checkValidQMatrix(rebuilt);
        // π_i in rebuilt should match `empirical[i]` (in PAML order)
        const alpha = rebuilt.alphabet;
        for (let i = 0; i < 20; i++) {
            expect(rebuilt.rootprob[alpha[i]]).toBeCloseTo(empirical[i], 6);
        }
    });

    it('Dayhoff fixture has the expected π_a (matching PAML dat/dayhoff.dat)', async () => {
        // PAML's Dayhoff π[0] = 0.087127 (Ala).  After we re-emit as JSON
        // the equilibrium freq for "a" should match.
        const json = buildBuiltInMatrix('dayhoff');
        expect(json.rootprob['a']).toBeCloseTo(0.087127, 6);
    });

    it('WAG fixture has the expected π_a (matching PAML dat/wag.dat)', async () => {
        const json = buildBuiltInMatrix('wag');
        expect(json.rootprob['a']).toBeCloseTo(0.0866279, 6);
    });

    describe('LG (Le & Gascuel 2008)', () => {
        it('is a 20×20 matrix with π summing to 1 and the published π_a', () => {
            const json = buildBuiltInMatrix('lg');
            expect(json.alphabet).toBe('arndcqeghilkmfpstwyv');
            expect(json.alphabet.length).toBe(20);
            let piSum = 0;
            for (const c of json.alphabet) piSum += json.rootprob[c];
            expect(piSum).toBeCloseTo(1, 5);
            expect(json.rootprob['a']).toBeCloseTo(0.079066, 6);   // published LG08 π(Ala)
        });

        it('Q is reversible (π_i Q_ij = π_j Q_ji) and mean-rate normalised', () => {
            const json = buildBuiltInMatrix('lg');
            const alpha = json.alphabet.split('');
            const pi = alpha.map((c) => json.rootprob[c]);
            let maxRev = 0;
            let meanRate = 0;
            for (let i = 0; i < 20; i++) {
                let rowOff = 0;
                for (let j = 0; j < 20; j++) {
                    if (i === j) continue;
                    const qij = json.subrate[alpha[i]][alpha[j]];
                    const qji = json.subrate[alpha[j]][alpha[i]];
                    expect(qij).toBeGreaterThanOrEqual(0);
                    maxRev = Math.max(maxRev, Math.abs(pi[i] * qij - pi[j] * qji));
                    rowOff += qij;
                }
                meanRate += pi[i] * rowOff;
            }
            expect(maxRev).toBeLessThan(1e-12);
            expect(meanRate).toBeCloseTo(1.0, 5);
        });

        it('reproduces the authenticated lg.json fixture (proves the values are genuine LG08)', () => {
            const built = buildBuiltInMatrix('lg');
            const lgJson = JSON.parse(
                fs.readFileSync(path.join(__dirname, '__data__', 'lg.json'), 'utf8'),
            );
            const alpha = built.alphabet.split('');
            for (let i = 0; i < 20; i++) {
                expect(built.rootprob[alpha[i]]).toBeCloseTo(lgJson.rootprob[alpha[i]], 6);
                for (let j = 0; j < 20; j++) {
                    if (i === j) continue;
                    expect(built.subrate[alpha[i]][alpha[j]]).toBeCloseTo(
                        lgJson.subrate[alpha[i]][alpha[j]], 5,
                    );
                }
            }
        });
    });
});
