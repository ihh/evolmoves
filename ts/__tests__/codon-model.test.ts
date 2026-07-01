/**
 * F2.3 codon models — tests for (A) the general multi-character prefix-code
 * alphabet primitive and (B) the codon worked example with the empirical KGH07
 * ECMrest matrix.
 *
 * The existing single-character models (LG, GTR DNA) are covered by their own
 * suites; the bit-identicality guarantee for them is the whole fast suite (this
 * file only adds new behaviour and must not perturb the old paths).
 */

import { readFileSync } from 'fs';
import * as path from 'path';

import {
  validatePrefixCode,
  tokenizePrefixCode,
  Alphabet,
} from '../sequence';
import {
  denseRateMatrixFromJSON,
  alphabetFromModelJSON,
} from '../submat';
import {
  STANDARD_CODON_ORDER,
  STOP_CODONS,
  STANDARD_GENETIC_CODE,
  translateCodon,
  isStopCodon,
  codonAlphabet,
  tokenizeCodons,
  tokenizeCodonRow,
} from '../substmodels/codon';
import {
  convertHolmesCodonModel,
  HolmesCodonModelJSON,
} from '../substmodels/ecm-convert';
import { parseNewickAndFasta } from '../history';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { TKF92Params } from '../tkf';

const DATA = path.join(__dirname, '__data__');

// ============================================================
// Part A — prefix-code alphabet primitive
// ============================================================

describe('validatePrefixCode', () => {
  test('single-character alphabets pass trivially (DNA, protein)', () => {
    expect(() => validatePrefixCode(['A', 'C', 'G', 'T'])).not.toThrow();
    expect(() => validatePrefixCode('arndcqeghilkmfpstwyv'.split(''))).not.toThrow();
  });

  test('61 fixed-length codon tokens pass (none a prefix of another)', () => {
    expect(() => validatePrefixCode(codonAlphabet())).not.toThrow();
  });

  test('throws when one token is a proper prefix of another', () => {
    // 'AT' is a prefix of 'ATG' → ambiguous parse.
    expect(() => validatePrefixCode(['A', 'AT', 'ATG', 'C'])).toThrow(/prefix/i);
  });

  test('throws on a duplicate token', () => {
    expect(() => validatePrefixCode(['AA', 'CC', 'AA'])).toThrow(/duplicate/i);
  });

  test('throws on an empty-string token', () => {
    expect(() => validatePrefixCode(['A', '', 'C'])).toThrow(/empty/i);
  });

  test('mixed-length but prefix-free alphabet passes', () => {
    // No token is a prefix of another: {A, CG, CT, GGG} — 'C' never stands alone.
    expect(() => validatePrefixCode(['A', 'CG', 'CT', 'GGG'])).not.toThrow();
  });
});

describe('tokenizePrefixCode', () => {
  const codons = codonAlphabet();

  test('greedily decodes a DNA stream into unique codon tokens', () => {
    expect(tokenizePrefixCode('TTTGGGAAA', codons)).toEqual(['TTT', 'GGG', 'AAA']);
  });

  test('decodes an empty string to an empty token list', () => {
    expect(tokenizePrefixCode('', codons)).toEqual([]);
  });

  test('throws on an undecodable stream (partial trailing codon)', () => {
    expect(() => tokenizePrefixCode('TTTGG', codons)).toThrow(/cannot decode/i);
  });

  test('throws on an out-of-alphabet character', () => {
    expect(() => tokenizePrefixCode('TTTNNN', codons)).toThrow(/cannot decode/i);
  });

  test('mixed-length prefix-free alphabet decodes uniquely', () => {
    const alph = ['A', 'CG', 'CT', 'GGG'];
    expect(tokenizePrefixCode('ACGGGGCTA', alph)).toEqual(['A', 'CG', 'GGG', 'CT', 'A']);
  });
});

describe('alphabetFromModelJSON', () => {
  test('string alphabet splits into single-char tokens (legacy, byte-identical)', () => {
    expect(alphabetFromModelJSON('acgt')).toEqual(['a', 'c', 'g', 't']);
    expect(alphabetFromModelJSON('arndcqeghilkmfpstwyv'))
      .toEqual('arndcqeghilkmfpstwyv'.split(''));
  });

  test('array alphabet is taken verbatim (multi-char tokens)', () => {
    expect(alphabetFromModelJSON(['TTT', 'TTC'])).toEqual(['TTT', 'TTC']);
  });

  test('array alphabet is prefix-code validated', () => {
    expect(() => alphabetFromModelJSON(['A', 'AT'])).toThrow(/prefix/i);
  });

  test('throws on a non-string/non-array alphabet field', () => {
    expect(() => alphabetFromModelJSON(42 as any)).toThrow();
    expect(() => alphabetFromModelJSON(['TTT', 5] as any)).toThrow();
  });
});

describe('multi-char array alphabet loads a DenseRateMatrix with per-token keys', () => {
  test('rootprob/subrate keyed by multi-char tokens resolve correctly', () => {
    // A 2-token toy model with 3-char keys.
    const json = {
      alphabet: ['AAA', 'CCC'],
      rootprob: { AAA: 0.4, CCC: 0.6 },
      subrate: { AAA: { CCC: 1.0 }, CCC: { AAA: 0.5 } },
    };
    const Q = denseRateMatrixFromJSON(json);
    expect(Q.getSize()).toBe(2);
    expect(Q.getEqmProbs()).toEqual([0.4, 0.6]);
    const M = Q.getMatrix();
    expect(M.get([0, 1])).toBeCloseTo(1.0, 12);   // AAA->CCC
    expect(M.get([1, 0])).toBeCloseTo(0.5, 12);   // CCC->AAA
    expect(M.get([0, 0])).toBeCloseTo(-1.0, 12);  // row sums to zero
  });
});

// ============================================================
// Part B — codon alphabet, genetic code, tokenization
// ============================================================

describe('standard genetic code and codon alphabet', () => {
  test('exactly 61 sense codons and 3 stops', () => {
    expect(STANDARD_CODON_ORDER.length).toBe(61);
    expect(new Set(STANDARD_CODON_ORDER).size).toBe(61);
    expect(STOP_CODONS).toEqual(['TAA', 'TAG', 'TGA']);
    const stops = Object.entries(STANDARD_GENETIC_CODE)
      .filter(([, aa]) => aa === '*').map(([c]) => c).sort();
    expect(stops).toEqual(['TAA', 'TAG', 'TGA']);
  });

  test('genetic code has all 64 codons; no stop is in the sense alphabet', () => {
    expect(Object.keys(STANDARD_GENETIC_CODE).length).toBe(64);
    for (const c of STANDARD_CODON_ORDER) {
      expect(STANDARD_GENETIC_CODE[c]).not.toBe('*');
    }
    for (const s of STOP_CODONS) {
      expect(STANDARD_CODON_ORDER).not.toContain(s);
    }
  });

  test('translation table spot-checks (ATG=M, TGG=W, standard code)', () => {
    expect(translateCodon('ATG')).toBe('M');
    expect(translateCodon('TGG')).toBe('W');
    expect(translateCodon('TTT')).toBe('F');
    expect(translateCodon('GGG')).toBe('G');
    expect(translateCodon('AAA')).toBe('K');
    expect(isStopCodon('TAA')).toBe(true);
    expect(isStopCodon('ATG')).toBe(false);
  });

  test('translateCodon is RNA- and case-tolerant', () => {
    expect(translateCodon('aug')).toBe('M');   // RNA lowercase
    expect(translateCodon('UGG')).toBe('W');
  });

  test('codon alphabet is a valid prefix code of 61 length-3 tokens', () => {
    const a = codonAlphabet();
    expect(a.length).toBe(61);
    expect(() => validatePrefixCode(a)).not.toThrow();
    expect(a.every(t => t.length === 3)).toBe(true);
  });
});

describe('tokenizeCodons (DNA/RNA leaf → codon tokens)', () => {
  test('round-trips a whole-codon DNA string', () => {
    const tokens = tokenizeCodons('ATGTTTGGGAAA');
    expect(tokens).toEqual(['ATG', 'TTT', 'GGG', 'AAA']);
    expect(tokens.join('')).toBe('ATGTTTGGGAAA');  // round-trip
  });

  test('accepts RNA (U) and lowercase, normalising to DNA tokens', () => {
    expect(tokenizeCodons('auguuu')).toEqual(['ATG', 'TTT']);
  });

  test('rejects a length that is not a multiple of 3', () => {
    expect(() => tokenizeCodons('ATGTT')).toThrow(/multiple of 3/i);
  });

  test('rejects a stop codon with a clear message', () => {
    expect(() => tokenizeCodons('ATGTAAGGG')).toThrow(/stop codon 'TAA'/);
    expect(() => tokenizeCodons('TAG')).toThrow(/stop codon 'TAG'/);
    expect(() => tokenizeCodons('TGA')).toThrow(/stop codon 'TGA'/);
  });

  test('rejects an out-of-alphabet nucleotide', () => {
    expect(() => tokenizeCodons('ATGNNN')).toThrow();
  });

  test('tokenizeCodonRow splits an aligned row with 3-char gap columns', () => {
    expect(tokenizeCodonRow('TTT---GGG')).toEqual(['TTT', '---', 'GGG']);
    expect(tokenizeCodonRow('')).toEqual([]);
    // A whole placeholder codon column is written width-3 as '***' (the form the
    // codon-aware writer emits) and consumed as one token so it round-trips.
    expect(tokenizeCodonRow('TTT***')).toEqual(['TTT', '***']);
    // A lone / odd '*' (legacy single-char placeholder) is still consumed as a
    // single-char token so it is recognised in the column scan.
    expect(tokenizeCodonRow('TTT*')).toEqual(['TTT', '*']);
  });

  test('tokenizeCodonRow throws on a dangling partial column', () => {
    expect(() => tokenizeCodonRow('TTTGG')).toThrow(/whole number/i);
  });
});

// ============================================================
// Part B — ECM conversion + validation
// ============================================================

describe('ECMrest conversion (convertHolmesCodonModel)', () => {
  // Build a small synthetic Holmes-lab (byte-symbol) model and convert it.
  const src: HolmesCodonModelJSON = {
    insrate: 0.01,
    delrate: 0.02,
    insextprob: 0.66,
    delextprob: 0.66,
    // 61 arbitrary bytes; use the printable-ASCII range for the test fixture.
    alphabet: Array.from({ length: 61 }, (_, i) => String.fromCharCode(33 + i)).join(''),
    rootprob: {},
    subrate: {},
  };
  {
    const bytes = src.alphabet.split('');
    bytes.forEach((b, i) => { src.rootprob[b] = (i + 1) / (61 * 31); });
    // normalise rootprob
    const tot = Object.values(src.rootprob).reduce((a, b) => a + b, 0);
    for (const b of bytes) src.rootprob[b] /= tot;
    for (const bi of bytes) {
      src.subrate[bi] = {};
      for (const bj of bytes) if (bi !== bj) src.subrate[bi][bj] = 1.0;
    }
  }

  test('re-keys byte[i] → codon[i] positionally', () => {
    const out = convertHolmesCodonModel(src);
    expect(out.alphabet).toEqual([...STANDARD_CODON_ORDER]);
    // byte 0 (rootprob for '!') maps to codon 0 = 'TTT'.
    expect(out.rootprob['TTT']).toBeCloseTo(src.rootprob['!'], 15);
    expect(out.insrate).toBe(0.01);
    expect(out.delrate).toBe(0.02);
    expect(out.insextprob).toBe(0.66);
  });

  test('rejects a source alphabet that is not 61 symbols', () => {
    const bad = { ...src, alphabet: 'ABC', rootprob: {}, subrate: {} };
    expect(() => convertHolmesCodonModel(bad)).toThrow(/61/);
  });

  test('rejects a codonOrder containing a stop codon', () => {
    const badOrder = [...STANDARD_CODON_ORDER];
    badOrder[0] = 'TAA';
    expect(() => convertHolmesCodonModel(src, badOrder)).toThrow(/stop codon/);
  });
});

describe('bundled ecm-rest.json validations (accuracy-critical)', () => {
  const ecm = JSON.parse(readFileSync(path.join(DATA, 'ecm-rest.json'), 'utf-8'));
  // Historian source for the spot-check.
  const historianPath = '/home/yam/historian/model/codon/ECMrest.json';
  let historian: any = null;
  try { historian = JSON.parse(readFileSync(historianPath, 'utf-8')); } catch { /* optional */ }

  test('alphabet is exactly the 61 sense codons in KGH07 order (no stops)', () => {
    expect(Array.isArray(ecm.alphabet)).toBe(true);
    expect(ecm.alphabet).toEqual([...STANDARD_CODON_ORDER]);
    for (const s of STOP_CODONS) expect(ecm.alphabet).not.toContain(s);
    expect(ecm.alphabet.length).toBe(61);
  });

  test('rootprob keyed by codon strings, sums to ~1', () => {
    const codons = ecm.alphabet as string[];
    const sum = codons.reduce((a, c) => a + ecm.rootprob[c], 0);
    expect(sum).toBeCloseTo(1.0, 4);
    for (const c of codons) expect(typeof ecm.rootprob[c]).toBe('number');
  });

  test('reversibility π_i·q_ij == π_j·q_ji to ~1e-6', () => {
    const codons = ecm.alphabet as string[];
    const pi = ecm.rootprob as Record<string, number>;
    const sub = ecm.subrate as Record<string, Record<string, number>>;
    let maxDev = 0;
    for (const i of codons) {
      for (const j of codons) {
        if (i === j) continue;
        const qij = sub[i]?.[j] ?? 0;
        const qji = sub[j]?.[i] ?? 0;
        maxDev = Math.max(maxDev, Math.abs(pi[i] * qij - pi[j] * qji));
      }
    }
    expect(maxDev).toBeLessThan(1e-6);
  });

  test('expected substitution rate ≈ 1 (ECMrest is unit-rate-normalised)', () => {
    const codons = ecm.alphabet as string[];
    const pi = ecm.rootprob as Record<string, number>;
    const sub = ecm.subrate as Record<string, Record<string, number>>;
    let rate = 0;
    for (const i of codons) for (const j of codons) if (i !== j) rate += pi[i] * (sub[i]?.[j] ?? 0);
    expect(rate).toBeCloseTo(1.0, 3);
  });

  test('≥5 subrate entries equal Historian ECMrest.json values for the corresponding bytes', () => {
    if (!historian) {
      // Historian model file not present in this environment — skip the spot-check.
      console.warn('ecm-rest.json spot-check skipped: historian ECMrest.json not found');
      return;
    }
    const bytes: string[] = historian.alphabet.split('');
    const b2c = new Map<string, string>();
    bytes.forEach((b, i) => b2c.set(b, STANDARD_CODON_ORDER[i]));
    // Collect the first 6 non-zero off-diagonal entries deterministically.
    let checked = 0;
    for (const bi of bytes) {
      const row = historian.subrate[bi] ?? {};
      for (const bj of Object.keys(row)) {
        if (bi === bj) continue;
        const hv = row[bj];
        if (!hv) continue;
        const cv = ecm.subrate[b2c.get(bi)!]?.[b2c.get(bj)!];
        expect(cv).toBe(hv);   // exact programmatic copy
        checked++;
        if (checked >= 6) break;
      }
      if (checked >= 6) break;
    }
    expect(checked).toBeGreaterThanOrEqual(5);
  });
});

// ============================================================
// Part B — 61-state Felsenstein likelihood + wiring
// ============================================================

describe('61-state codon Felsenstein likelihood', () => {
  const ecm = JSON.parse(readFileSync(path.join(DATA, 'ecm-rest.json'), 'utf-8'));

  test('loads the codon model as a 61-state reversible DenseRateMatrix', () => {
    const Q = denseRateMatrixFromJSON(ecm);
    expect(Q.getSize()).toBe(61);
    expect(Q.usesEigendecomp()).toBe(true);  // reversible ⇒ symmetric-eigendecomp fast path
  });

  test('produces a finite, sane log-likelihood on a tiny 3-leaf codon alignment', () => {
    const Q = denseRateMatrixFromJSON(ecm);
    const params: TKF92Params = {
      sub: Q,
      indel: { lambda: ecm.insrate, mu: Math.max(ecm.delrate, ecm.insrate * 1.1), r: ecm.insextprob },
    };
    const newick = '((A:0.3,B:0.3):0.2,C:0.4);';
    const fasta = ['>A', 'TTTAAAGGG', '>B', 'TTCAAAGGG', '>C', 'TTGAATGGG'].join('\n');
    const { history } = parseNewickAndFasta(
      newick, fasta, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r));
    const comp = makeTKFLogLikelihoodComponents(params)(history);
    expect(Number.isFinite(comp.logSub)).toBe(true);
    expect(Number.isFinite(comp.logIndel)).toBe(true);
    expect(comp.logSub).toBeLessThan(0);   // a log-probability
    // Sanity band: 3 codon columns over 5 tree nodes — order of a few tens of nats.
    expect(comp.logSub).toBeGreaterThan(-100);
  });

  test('direct 2-leaf codon substitution LL matches historian fixed-align Forward LL', () => {
    // Historian's fixed-alignment Forward log-likelihood for
    //   (A:0.3,B:0.3);  A=TTTAAAGGG  B=TTCAAAGGG  under -codon ECMrest
    // is -15.3396 (indel transitions included).  The pure substitution
    // emission LL (no indel-transition weight) is the cleanly comparable part.
    const Q = denseRateMatrixFromJSON(ecm);
    const pi = Q.getEqmProbs();
    const P = Q.exp(0.3);
    const order = STANDARD_CODON_ORDER;
    const idx = (c: string) => order.indexOf(c);
    const cols: [string, string][] = [['TTT', 'TTC'], ['AAA', 'AAA'], ['GGG', 'GGG']];
    let subLL = 0;
    for (const [ca, cb] of cols) {
      const a = idx(ca), b = idx(cb);
      let s = 0;
      for (let x = 0; x < 61; x++) s += pi[x] * (P.get([x, a]) as number) * (P.get([x, b]) as number);
      subLL += Math.log(s);
    }
    // Within the small indel-transition offset historian's Forward adds.
    expect(subLL).toBeCloseTo(-15.2974, 2);
    expect(Math.abs(subLL - (-15.3396))).toBeLessThan(0.1);
  });
});

// ============================================================
// Backward-compat: existing single-char models unaffected
// ============================================================

describe('backward compatibility — single-char models load identically', () => {
  test('lg.json (string alphabet) loads as a 20-state matrix, byte-identical path', () => {
    const lg = JSON.parse(readFileSync(path.join(DATA, 'lg.json'), 'utf-8'));
    // The alphabet resolution goes through the same alphabetFromModelJSON, which
    // splits the string exactly as before.
    expect(alphabetFromModelJSON(lg.alphabet)).toEqual(lg.alphabet.split(''));
    const Q = denseRateMatrixFromJSON(lg);
    expect(Q.getSize()).toBe(20);
    expect(Q.usesEigendecomp()).toBe(true);
  });
});
