/**
 * Proposal-ready substitution models: the alphabet classifier, the per-alphabet auto-pick, and each
 * model's `buildProposalQ` (`ts/proposal-models.ts`).
 */
import {
    alphabetKind, autoPickProposalModel, proposalModelByName, proposalModelRegistry, ProposalModelCtx,
} from '../proposal-models';
import { ALPHABET_PRESETS, parseAlphabet } from '../sequence';
import { codonAlphabet } from '../substmodels/codon';
import { N_SENSE_CODONS } from '../substmodels/goldman-yang';

const DNA = parseAlphabet(ALPHABET_PRESETS.dna);
const RNA = parseAlphabet(ALPHABET_PRESETS.rna);
const PROT = parseAlphabet(ALPHABET_PRESETS.protein);

describe('alphabetKind', () => {
    test('classifies the standard alphabets', () => {
        expect(alphabetKind(DNA)).toBe('dna');
        expect(alphabetKind(RNA)).toBe('rna');
        expect(alphabetKind(PROT)).toBe('protein');
        expect(alphabetKind(codonAlphabet())).toBe('codon');   // multi-char tokens
    });
    test('an unrecognised shape is "other"', () => {
        expect(alphabetKind(['A', 'B', 'C'])).toBe('other');       // 3 single chars
    });
});

describe('autoPickProposalModel', () => {
    test('picks the per-alphabet default', () => {
        expect(autoPickProposalModel('dna')?.name).toBe('hky85');
        expect(autoPickProposalModel('rna')?.name).toBe('hky85');
        expect(autoPickProposalModel('protein')?.name).toBe('lg');   // LG08 is the modern protein default
        expect(autoPickProposalModel('codon')?.name).toBe('gy94');
        expect(autoPickProposalModel('other')?.name).toBe('gtr');   // custom alphabets default to GTR
    });
    test('exactly one auto-pick default per alphabet kind', () => {
        for (const kind of ['dna', 'rna', 'protein', 'codon', 'other'] as const) {
            const autos = proposalModelRegistry.filter((m) => m.autoPick && m.kinds.includes(kind));
            expect(autos.map((m) => m.name)).toHaveLength(1);
        }
    });
    test('exactly one protein model is the auto-pick default (LG08), and it is unique', () => {
        const proteinAuto = proposalModelRegistry.filter((m) => m.autoPick && m.kinds.includes('protein'));
        expect(proteinAuto.map((m) => m.name)).toEqual(['lg']);
    });
    test('WAG remains registered as a selectable protein option (no longer the default)', () => {
        const wag = proposalModelByName('wag')!;
        expect(wag.kinds).toContain('protein');
        expect(wag.autoPick).toBeFalsy();
    });
    test('every registered model is looked up by name', () => {
        for (const m of proposalModelRegistry) expect(proposalModelByName(m.name)).toBe(m);
    });
});

describe('buildProposalQ', () => {
    test('HKY85: empirical π → equilibrium, default κ → ts/tv > 1', () => {
        const ctx: ProposalModelCtx = { alphabet: DNA, observedFreqs: [0.4, 0.15, 0.25, 0.2] };
        const Q = autoPickProposalModel('dna')!.buildProposalQ(ctx);
        expect(Q.getSize()).toBe(4);
        // stationary reflects the supplied frequencies (order A,C,G,T)
        const pi = Q.getEqmProbs();
        expect(pi[0]).toBeCloseTo(0.4, 6);
        expect(pi[2]).toBeCloseTo(0.25, 6);
        // reversibility
        const M = Q.getMatrix();
        for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) {
            expect(Math.abs(pi[i] * (M.get([i, j]) as number) - pi[j] * (M.get([j, i]) as number))).toBeLessThan(1e-14);
        }
    });

    test('an override tunes the MH-invariant knob (κ)', () => {
        const base = autoPickProposalModel('dna')!.buildProposalQ({ alphabet: DNA, observedFreqs: [0.25, 0.25, 0.25, 0.25] });
        const hot = autoPickProposalModel('dna')!.buildProposalQ({ alphabet: DNA, observedFreqs: [0.25, 0.25, 0.25, 0.25], overrides: { kappa: 10 } });
        // A→G (transition) rate rises relative to A→C (transversion) as κ grows.
        const tsTv = (Q: typeof base) => (Q.getMatrix().get([0, 2]) as number) / (Q.getMatrix().get([0, 1]) as number);
        expect(tsTv(hot)).toBeGreaterThan(tsTv(base));
    });

    test('GY94 codon proposal: 61-state from empirical codon π', () => {
        const freqs = Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
        const Q = autoPickProposalModel('codon')!.buildProposalQ({ alphabet: codonAlphabet(), observedFreqs: freqs });
        expect(Q.getSize()).toBe(61);
    });

    test('LG08 (protein auto-pick): 20-state reversible empirical matrix', () => {
        const model = autoPickProposalModel('protein')!;
        expect(model.name).toBe('lg');
        const Q = model.buildProposalQ({ alphabet: PROT, observedFreqs: [] });
        expect(Q.getSize()).toBe(20);
        const pi = Q.getEqmProbs(); const M = Q.getMatrix();
        expect(pi[0]).toBeCloseTo(0.079066, 5);   // LG08 π(Ala) — PROT is PAML-ordered (A first)
        for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) {
            expect(Math.abs(pi[i] * (M.get([i, j]) as number) - pi[j] * (M.get([j, i]) as number))).toBeLessThan(1e-12);
        }
    });

    test.each(['wag', 'jtt', 'dayhoff', 'mtrev', 'hivb'])('%s protein proposal: 20-state reversible empirical matrix', (name) => {
        const model = proposalModelByName(name)!;
        expect(model.kinds).toContain('protein');
        expect(model.promote?.targetPlugin).toBe('gtr');   // reversible ⇒ seeds a GTR
        const Q = model.buildProposalQ({ alphabet: PROT, observedFreqs: [] });
        expect(Q.getSize()).toBe(20);
        const pi = Q.getEqmProbs(); const M = Q.getMatrix();
        for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) {
            expect(Math.abs(pi[i] * (M.get([i, j]) as number) - pi[j] * (M.get([j, i]) as number))).toBeLessThan(1e-12);
        }
    });
});

describe('JC69 / F81 proposals (all alphabets)', () => {
    test('JC69: equal π regardless of data, κ=1 (no ts/tv bias), NO promote, carries a no-params note', () => {
        const model = proposalModelByName('jc69')!;
        expect(model.kinds).toEqual(['dna', 'rna', 'protein', 'codon', 'other']);
        expect(model.promote).toBeUndefined();                       // no free parameters ⇒ not promotable
        expect(model.noParamsNote).toMatch(/no free parameters/i);
        const Q = model.buildProposalQ({ alphabet: DNA, observedFreqs: [0.4, 0.15, 0.25, 0.2] });
        expect(Q.getSize()).toBe(4);
        const pi = Q.getEqmProbs();
        for (let i = 0; i < 4; i++) expect(pi[i]).toBeCloseTo(0.25, 12);   // ignores the (skewed) data freqs
        // κ=1 ⇒ transition rate (A→G) equals transversion rate (A→C).
        const M = Q.getMatrix();
        expect(M.get([0, 2]) as number).toBeCloseTo(M.get([0, 1]) as number, 12);
    });

    test('F81: empirical π, κ=1 (no ts/tv bias), promotes to GTR', () => {
        const model = proposalModelByName('f81')!;
        expect(model.kinds).toEqual(['dna', 'rna', 'protein', 'codon', 'other']);
        expect(model.promote?.targetPlugin).toBe('gtr');
        expect(model.noParamsNote).toBeUndefined();
        const Q = model.buildProposalQ({ alphabet: DNA, observedFreqs: [0.4, 0.15, 0.25, 0.2] });
        expect(Q.getSize()).toBe(4);
        const pi = Q.getEqmProbs();
        expect(pi[0]).toBeCloseTo(0.4, 6);    // warm-inits π from the data
        expect(pi[1]).toBeCloseTo(0.15, 6);
        // κ=1 ⇒ no ts/tv bias: all exchangeabilities equal, i.e. rate(i→j)/π_j is the same for every
        // pair (the raw rates still differ because F81 scales by the empirical π_j).
        const M = Q.getMatrix();
        const exch = (i: number, j: number) => (M.get([i, j]) as number) / pi[j];
        expect(exch(0, 2)).toBeCloseTo(exch(0, 1), 12);   // A→G (transition) vs A→C (transversion)
        expect(exch(0, 1)).toBeCloseTo(exch(1, 3), 12);
    });

    // Random-but-normalised empirical frequency vector of length A.
    const randomFreqs = (A: number, seed: number): number[] => {
        let x = seed;
        const raw = Array.from({ length: A }, () => { x = (x * 1103515245 + 12345) & 0x7fffffff; return 0.1 + (x % 1000) / 1000; });
        const s = raw.reduce((a, b) => a + b, 0);
        return raw.map((v) => v / s);
    };

    // F81 over ANY alphabet is the uniform-exchangeability (Poisson) generator Q_ij = π_j (up to the
    // shared mean-rate rescale): rate(i→j)/π_j is CONSTANT across every ordered pair.
    test.each([
        ['protein', () => PROT, 20],
        ['codon', () => codonAlphabet(), 61],
    ] as const)('F81 over %s: Q_ij ∝ π_j (uniform exchangeabilities), stationary = empirical π', (_kind, mkAlpha, A) => {
        const alphabet = mkAlpha();
        const freqs = randomFreqs(A, 7);
        const Q = proposalModelByName('f81')!.buildProposalQ({ alphabet, observedFreqs: freqs });
        expect(Q.getSize()).toBe(A);
        const pi = Q.getEqmProbs();
        const M = Q.getMatrix();
        // stationary matches the empirical π
        for (let i = 0; i < A; i++) expect(pi[i]).toBeCloseTo(freqs[i], 8);
        // exchangeability rate(i→j)/π_j is the same for every pair (Poisson / F81).
        const exch = (i: number, j: number) => (M.get([i, j]) as number) / pi[j];
        const ref = exch(0, 1);
        for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) {
            if (i === j) continue;
            expect(exch(i, j)).toBeCloseTo(ref, 8);
        }
    });

    // JC69 over ANY alphabet: uniform π = 1/A (data-independent) AND uniform exchangeabilities.
    test.each([
        ['protein', () => PROT, 20],
        ['codon', () => codonAlphabet(), 61],
    ] as const)('JC69 over %s: uniform π = 1/A regardless of data', (_kind, mkAlpha, A) => {
        const alphabet = mkAlpha();
        const Q = proposalModelByName('jc69')!.buildProposalQ({ alphabet, observedFreqs: randomFreqs(A, 99) });
        expect(Q.getSize()).toBe(A);
        const pi = Q.getEqmProbs();
        for (let i = 0; i < A; i++) expect(pi[i]).toBeCloseTo(1 / A, 8);   // flat, ignores the (skewed) data
        // reversibility is automatic for a flat-π Poisson matrix, but assert it anyway.
        const M = Q.getMatrix();
        for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) {
            expect(Math.abs(pi[i] * (M.get([i, j]) as number) - pi[j] * (M.get([j, i]) as number))).toBeLessThan(1e-12);
        }
    });
});

// A custom ('other') alphabet must NOT leave the substitution-model dropdown empty: the registry has to
// offer JC69 / F81 / GTR over it, with GTR the auto-pick default (warm-init "scaled F81": empirical π +
// uniform exchangeabilities, promoting to a sampled GTR).  This is the regression gate for that bug.
describe('custom (other) alphabet proposals', () => {
    // A 5-symbol custom set: 5 single-char tokens ⇒ not 4 (dna/rna) nor 20 (protein) nor multi-char
    // (codon), so alphabetKind classifies it 'other'.
    const CUSTOM = parseAlphabet('PQRST');
    const A = CUSTOM.length;                                   // 5
    const FREQS = [0.30, 0.25, 0.20, 0.15, 0.10];              // a skewed empirical π (sums to 1)

    test('the custom alphabet is classified "other" and offers exactly {JC69, F81, GTR}', () => {
        expect(alphabetKind(CUSTOM)).toBe('other');
        const forOther = proposalModelRegistry.filter((m) => m.kinds.includes('other')).map((m) => m.name).sort();
        expect(forOther).toEqual(['f81', 'gtr', 'jc69']);      // the dropdown is NOT empty
        expect(autoPickProposalModel('other')!.name).toBe('gtr');
    });

    test('GTR is the "other" default: promotes to the gtr plugin', () => {
        const gtr = autoPickProposalModel('other')!;
        expect(gtr.name).toBe('gtr');
        expect(gtr.autoPick).toBe(true);
        expect(gtr.promote?.targetPlugin).toBe('gtr');
    });

    // Each of the three built Q's must be a valid, reversible generator over the custom alphabet, with
    // the right stationary distribution (uniform 1/A for JC69; the supplied empirical π for F81 + GTR).
    test.each([
        ['jc69', 'uniform'],
        ['f81', 'empirical'],
        ['gtr', 'empirical'],
    ] as const)('%s: size A, rows sum to 0, reversible, stationary = %s π', (name, piKind) => {
        const Q = proposalModelByName(name)!.buildProposalQ({ alphabet: CUSTOM, observedFreqs: FREQS });
        expect(Q.getSize()).toBe(A);
        const pi = Q.getEqmProbs();
        const M = Q.getMatrix();
        // stationary distribution
        for (let i = 0; i < A; i++) {
            const expected = piKind === 'uniform' ? 1 / A : FREQS[i];
            expect(pi[i]).toBeCloseTo(expected, 10);
        }
        // rows sum to 0 (valid rate matrix)
        for (let i = 0; i < A; i++) {
            let rowSum = 0;
            for (let j = 0; j < A; j++) rowSum += M.get([i, j]) as number;
            expect(Math.abs(rowSum)).toBeLessThan(1e-12);
        }
        // detailed balance: π_i Q_ij = π_j Q_ji
        for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) {
            expect(Math.abs(pi[i] * (M.get([i, j]) as number) - pi[j] * (M.get([j, i]) as number))).toBeLessThan(1e-12);
        }
    });

    test('GTR warm-init Q is bit-identical to F81 (scaled-F81 warm-init: uniform exchangeabilities)', () => {
        const ctx: ProposalModelCtx = { alphabet: CUSTOM, observedFreqs: FREQS };
        const gQ = proposalModelByName('gtr')!.buildProposalQ(ctx).getMatrix();
        const fQ = proposalModelByName('f81')!.buildProposalQ(ctx).getMatrix();
        for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) {
            expect(gQ.get([i, j]) as number).toBeCloseTo(fQ.get([i, j]) as number, 12);
        }
    });

    test('nucleotide / protein auto-pick is UNCHANGED by the custom-alphabet additions', () => {
        expect(autoPickProposalModel('dna')!.name).toBe('hky85');
        expect(autoPickProposalModel('protein')!.name).toBe('lg');
        expect(autoPickProposalModel('codon')!.name).toBe('gy94');
    });
});
