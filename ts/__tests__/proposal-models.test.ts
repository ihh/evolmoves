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
        expect(autoPickProposalModel('protein')?.name).toBe('wag');
        expect(autoPickProposalModel('codon')?.name).toBe('gy94');
        expect(autoPickProposalModel('other')).toBeUndefined();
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

    test('WAG protein proposal: 20-state reversible empirical matrix', () => {
        const Q = autoPickProposalModel('protein')!.buildProposalQ({ alphabet: PROT, observedFreqs: [] });
        expect(Q.getSize()).toBe(20);
        const pi = Q.getEqmProbs(); const M = Q.getMatrix();
        for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) {
            expect(Math.abs(pi[i] * (M.get([i, j]) as number) - pi[j] * (M.get([j, i]) as number))).toBeLessThan(1e-12);
        }
    });

    test.each(['jtt', 'dayhoff', 'mtrev', 'hivb'])('%s protein proposal: 20-state reversible empirical matrix', (name) => {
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

describe('nucleotide JC69 / F81 proposals', () => {
    test('JC69: equal π regardless of data, κ=1 (no ts/tv bias), NO promote, carries a no-params note', () => {
        const model = proposalModelByName('jc69')!;
        expect(model.kinds).toEqual(['dna', 'rna']);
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
        expect(model.kinds).toEqual(['dna', 'rna']);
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
});
