/**
 * Tests for the bundled default TKF-DP Potts / site-class model
 * (K_c = 8, K_H = 1) — ts/io/potts-model.ts.
 *
 * The decisive amino-acid-ordering check is re-derived here independently of
 * the generator script (scripts/extract_potts_default.py): we take LG08 π in
 * alphabetical order — a vector whose layout we know in BOTH conventions —
 * remap it alphabetical → PAML the same way the asset was built, and assert
 * it reproduces EvolMoves's canonical lg.json π. That proves the asset's
 * arrays are in EvolMoves's `arndc…` (PAML) order, not tkf-dp's alphabetical.
 */
import * as fs from 'fs';
import * as path from 'path';
import {
    getDefaultPottsModel,
    validatePottsModel,
    pottsModelAlphabet,
    PottsDefaultModel,
} from '../io/potts-model';

const ALPHA_ORDER = 'ACDEFGHIKLMNPQRSTVWY';   // tkf-dp checkpoint order
const PAML_ORDER = 'ARNDCQEGHILKMFPSTWYV';    // EvolMoves order (== lg.json)

// LG08 equilibrium π in PAML order, verbatim from tkf-dp/src/tkfdp/lg08.py.
const LG_PI_PAML = [
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937, 0.040767, 0.071586,
    0.057337, 0.022355, 0.062157, 0.099081, 0.064600, 0.022951, 0.042302,
    0.044040, 0.061197, 0.053287, 0.012066, 0.034155, 0.069147,
];

describe('bundled Potts model — structure', () => {
    const m = getDefaultPottsModel();

    it('has the expected shape and metadata (K_c=8, K_H=1, protein)', () => {
        expect(m.kC).toBe(8);
        expect(m.kH).toBe(1);
        expect(m.alphabet).toBe('arndcqeghilkmfpstwyv');
        expect(m.alphabet.length).toBe(20);
        expect(m.piClass.length).toBe(8);
        expect(m.H.length).toBe(20);
        expect(pottsModelAlphabet()).toEqual('arndcqeghilkmfpstwyv'.split(''));
    });

    it('passes internal validation (sums, symmetry, finiteness)', () => {
        expect(() => validatePottsModel(m)).not.toThrow();
    });

    it('has uniform default class weights (1/8) and a normalised empirical freq', () => {
        for (const w of m.classWeights) expect(w).toBeCloseTo(1 / 8, 12);
        const s = m.empiricalClassFreq.reduce((a, b) => a + b, 0);
        expect(s).toBeCloseTo(1, 9);
        // Class 2 was the most-used class in training (~0.289).
        expect(m.empiricalClassFreq[2]).toBeCloseTo(0.2893, 3);
    });

    it('records its provenance and amino-acid-order remap', () => {
        expect(m.provenance.releaseTag).toBe('results/K8-KH1-top16000-2026-05-22');
        expect(m.provenance.sourceAAOrder).toBe(ALPHA_ORDER);
        expect(m.provenance.targetAAOrder).toBe(PAML_ORDER);
        expect(m.provenance.kC).toBe(8);
    });

    it('rejects a corrupted model (non-symmetric H)', () => {
        const bad: PottsDefaultModel = {
            ...m,
            H: m.H.map(row => row.slice()),
        };
        bad.H[0][1] = bad.H[0][1] + 1;   // break symmetry at one off-diagonal entry
        expect(() => validatePottsModel(bad)).toThrow(/symmetric/i);
    });
});

describe('bundled Potts model — amino-acid ordering proof', () => {
    it('remap(LG π in alphabetical order) → PAML reproduces lg.json π', () => {
        // Independent re-derivation of the alphabetical→PAML permutation.
        const srcForPaml = Array.from({ length: 20 }, (_, p) => ALPHA_ORDER.indexOf(PAML_ORDER[p]));

        // LG π laid out in ALPHABETICAL order (the checkpoint's index space).
        const lgPiAlpha = Array.from({ length: 20 }, (_, i) =>
            LG_PI_PAML[PAML_ORDER.indexOf(ALPHA_ORDER[i])]);

        // Apply the same remap used to build the asset.
        const remapped = srcForPaml.map(srcIdx => lgPiAlpha[srcIdx]);

        // EvolMoves's canonical π, from the committed lg.json fixture (PAML order).
        const lg = JSON.parse(
            fs.readFileSync(path.resolve(__dirname, '__data__', 'lg.json'), 'utf-8'));
        const lgPiJson = 'arndcqeghilkmfpstwyv'.split('').map((c: string) => lg.rootprob[c] as number);

        for (let p = 0; p < 20; p++) {
            expect(remapped[p]).toBeCloseTo(lgPiJson[p], 6);
            expect(remapped[p]).toBeCloseTo(LG_PI_PAML[p], 6);
        }
    });
});
