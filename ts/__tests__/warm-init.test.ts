/**
 * Warm-init facility (`ts/warm-init.ts`, Phase 4a) — the pure data-driven helpers that seed a run.
 *
 * Fixture: a 3-leaf DNA history ((A,B)P,C)R with hand-chosen, gap-free leaf rows so the empirical
 * symbol counts are exact and easy to check.  The counts are engineered so that one symbol (T) is
 * ABSENT from every leaf — that is what exercises the Laplace pseudocount.
 */
import { parseTreeAndMSA } from '../history';
import { Alphabet } from '../sequence';
import { observedResidueFrequencies, resolveProposalQ } from '../warm-init';

const DNA: Alphabet = ['A', 'C', 'G', 'T'];

// Leaf rows (aligned, no gaps):
//   A: AAC   B: ACG   C: AAG
// Raw counts:  A=5, C=2, G=2, T=0   (total 9)
const NEWICK = '((A:0.1,B:0.1)P:0.1,C:0.1)R;';
const ROWS = new Map<string, string>([
  ['A', 'AAC'],
  ['B', 'ACG'],
  ['C', 'AAG'],
]);

function dnaHistory() {
  return parseTreeAndMSA(NEWICK, ROWS, DNA).history;
}

describe('observedResidueFrequencies', () => {
  test('empirical frequencies with default Laplace pseudocount (1)', () => {
    const freqs = observedResidueFrequencies(dnaHistory(), DNA);
    // pseudocounted: A=6, C=3, G=3, T=1  (total 13)
    const total = 13;
    expect(freqs.length).toBe(4);
    expect(freqs[0]).toBeCloseTo(6 / total, 12); // A
    expect(freqs[1]).toBeCloseTo(3 / total, 12); // C
    expect(freqs[2]).toBeCloseTo(3 / total, 12); // G
    expect(freqs[3]).toBeCloseTo(1 / total, 12); // T (absent from data)
    // Normalised.
    expect(freqs.reduce((s, f) => s + f, 0)).toBeCloseTo(1, 12);
  });

  test('pseudocount removes zeros — an absent symbol still gets positive frequency', () => {
    const freqs = observedResidueFrequencies(dnaHistory(), DNA);
    for (const f of freqs) expect(f).toBeGreaterThan(0);
    expect(freqs[3]).toBeGreaterThan(0); // T never appears in any leaf, yet > 0.
  });

  test('pseudocount 0 recovers the raw empirical MLE (and can be zero)', () => {
    const freqs = observedResidueFrequencies(dnaHistory(), DNA, { pseudocount: 0 });
    const total = 9;
    expect(freqs[0]).toBeCloseTo(5 / total, 12); // A
    expect(freqs[1]).toBeCloseTo(2 / total, 12); // C
    expect(freqs[2]).toBeCloseTo(2 / total, 12); // G
    expect(freqs[3]).toBe(0); // T absent, no pseudocount
    expect(freqs.reduce((s, f) => s + f, 0)).toBeCloseTo(1, 12);
  });

  test('a non-default pseudocount shifts the frequencies toward uniform', () => {
    const freqs = observedResidueFrequencies(dnaHistory(), DNA, { pseudocount: 2 });
    // A=7, C=4, G=4, T=2  (total 17)
    const total = 17;
    expect(freqs[0]).toBeCloseTo(7 / total, 12);
    expect(freqs[3]).toBeCloseTo(2 / total, 12);
  });
});

describe('resolveProposalQ', () => {
  test('DNA auto-pick returns a 4-state matrix whose stationary reflects empirical π', () => {
    const history = dnaHistory();
    const freqs = observedResidueFrequencies(history, DNA); // default pseudocount 1
    const Q = resolveProposalQ(history, DNA);
    expect(Q.getSize()).toBe(4);
    const eqm = Q.getEqmProbs();
    expect(eqm.length).toBe(4);
    for (let i = 0; i < 4; i++) expect(eqm[i]).toBeCloseTo(freqs[i], 10);
  });

  test("a forced modelName ('hky85') is honored and matches the auto-pick here", () => {
    const history = dnaHistory();
    const auto = resolveProposalQ(history, DNA);
    const forced = resolveProposalQ(history, DNA, { modelName: 'hky85' });
    expect(forced.getSize()).toBe(4);
    const a = auto.getMatrix();
    const f = forced.getMatrix();
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        expect(f.get([i, j]) as number).toBeCloseTo(a.get([i, j]) as number, 12);
      }
    }
  });

  test('unknown modelName throws a clear error', () => {
    expect(() => resolveProposalQ(dnaHistory(), DNA, { modelName: 'no-such-model' }))
      .toThrow(/no proposal-ready model named/);
  });

  test('a named model that does not serve the alphabet kind throws', () => {
    // gy94 is codon-only; asking for it over a DNA alphabet is a clear error.
    expect(() => resolveProposalQ(dnaHistory(), DNA, { modelName: 'gy94' }))
      .toThrow(/not alphabet kind/);
  });

  test('a custom "other" alphabet auto-picks the GTR proposal (every kind now has one)', () => {
    // Was: threw ("no proposal-ready model for kind 'other'").  Now kind "other" auto-picks GTR
    // (warm-init π + uniform exchangeabilities, promotes to GTR), so it RESOLVES.  Use a genuinely
    // 3-symbol history so the empirical-frequency count matches the alphabet size.
    const CUSTOM: Alphabet = ['X', 'Y', 'Z'];
    const rows = new Map<string, string>([['A', 'XYZ'], ['B', 'XYY'], ['C', 'XZZ']]);
    const history = parseTreeAndMSA(NEWICK, rows, CUSTOM).history;
    const Q = resolveProposalQ(history, CUSTOM);
    expect(Q.getRepresentativeDense().getSize()).toBe(3);
  });

  test('resolveProposalQ still throws for an unknown explicit modelName', () => {
    expect(() => resolveProposalQ(dnaHistory(), DNA, { modelName: 'nope' }))
      .toThrow(/no proposal-ready model named/);
  });
});
