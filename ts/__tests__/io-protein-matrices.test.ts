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
import {
    buildBuiltInMatrix, applyEmpiricalFrequencies,
    BuiltInProteinMatrix,
} from '../io/protein-matrices';

const ALL: BuiltInProteinMatrix[] = ['dayhoff', 'jtt', 'wag', 'mtrev', 'hivb'];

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
});
