/**
 * ECM (empirical codon model) converter (F2.3).
 *
 * Converts a Holmes-lab codon model JSON — whose alphabet is 61 single-BYTE
 * codon symbols in the KGH07 codon order (as `historian/model/codon/ECMrest.json`
 * ships it) — into an EvolMoves codon model JSON whose alphabet is the ARRAY of
 * the 61 three-character codon strings, with `rootprob` / `subrate` re-keyed by
 * those codon strings.  The byte → codon correspondence is positional: byte[i]
 * of the source alphabet is codon[i] of the KGH07 codon-order list (the ordering
 * printed in `ECMrest.dat`'s header, mirrored by {@link STANDARD_CODON_ORDER}).
 *
 * ACCURACY-CRITICAL: numbers are copied programmatically, never hand-transcribed.
 * The source `subrate` is already the instantaneous rate matrix Q (net
 * replacement rates), so it is carried through UNCHANGED; the resulting Q is
 * time-reversible (ECMrest is a reversible model) and — for ECMrest —
 * already unit-rate-normalised, so the loader's #163 rescale is a near-no-op.
 */

import { STANDARD_CODON_ORDER, STOP_CODONS } from './codon';

/** The Holmes-lab source JSON shape (e.g. `ECMrest.json`): a single-byte-symbol
 *  codon model.  `alphabet` is a 61-char string of arbitrary single bytes IN THE
 *  KGH07 codon order; `rootprob`/`subrate` are keyed by those bytes. */
export interface HolmesCodonModelJSON {
  insrate?: number;
  delrate?: number;
  insextprob?: number;
  delextprob?: number;
  alphabet: string;
  rootprob: Record<string, number>;
  subrate: Record<string, Record<string, number>>;
}

/** The EvolMoves codon model JSON shape: an ARRAY-alphabet of 61 codon strings,
 *  `rootprob`/`subrate` re-keyed by codon, indel params copied through. */
export interface EvolMovesCodonModelJSON {
  insrate?: number;
  delrate?: number;
  insextprob?: number;
  delextprob?: number;
  alphabet: string[];
  rootprob: Record<string, number>;
  subrate: Record<string, Record<string, number>>;
}

/**
 * Convert a Holmes-lab byte-symbol codon model JSON to an EvolMoves codon-string
 * model JSON, mapping byte[i] → codon[i] using the supplied codon order (default
 * {@link STANDARD_CODON_ORDER}).
 *
 * @param src The parsed Holmes-lab codon model JSON.
 * @param codonOrder The 61 codon strings in the SAME order as `src.alphabet`'s
 *   bytes.  Defaults to {@link STANDARD_CODON_ORDER} (the KGH07 order).
 * @throws Error if the source alphabet length ≠ 61, if the codon order length ≠
 *   61, if the codon order contains a stop codon, or if a byte is missing from
 *   `rootprob` / `subrate`.
 */
export function convertHolmesCodonModel(
  src: HolmesCodonModelJSON,
  codonOrder: readonly string[] = STANDARD_CODON_ORDER,
): EvolMovesCodonModelJSON {
  const bytes = src.alphabet.split('');
  if (bytes.length !== 61) {
    throw new Error(
      `convertHolmesCodonModel: source alphabet has ${bytes.length} symbols, ` +
      `expected 61 sense codons.`);
  }
  if (codonOrder.length !== 61) {
    throw new Error(
      `convertHolmesCodonModel: codonOrder has ${codonOrder.length} codons, ` +
      `expected 61.`);
  }
  const stopSet = new Set(STOP_CODONS);
  for (const c of codonOrder) {
    if (stopSet.has(c)) {
      throw new Error(
        `convertHolmesCodonModel: codonOrder contains stop codon '${c}' — the ` +
        `sense alphabet must exclude stops.`);
    }
  }
  if (new Set(codonOrder).size !== 61) {
    throw new Error('convertHolmesCodonModel: codonOrder contains duplicate codons.');
  }
  if (new Set(bytes).size !== 61) {
    throw new Error('convertHolmesCodonModel: source alphabet contains duplicate bytes.');
  }

  // byte → codon positional map.
  const byteToCodon = new Map<string, string>();
  for (let i = 0; i < 61; i++) byteToCodon.set(bytes[i], codonOrder[i]);

  // Re-key rootprob.
  const rootprob: Record<string, number> = {};
  for (const b of bytes) {
    const p = src.rootprob[b];
    if (typeof p !== 'number' || !Number.isFinite(p)) {
      throw new Error(
        `convertHolmesCodonModel: rootprob missing/non-numeric for byte '${b}'.`);
    }
    rootprob[byteToCodon.get(b)!] = p;
  }

  // Re-key subrate (row byte → col byte → rate) into codon → codon → rate.
  const subrate: Record<string, Record<string, number>> = {};
  for (const bi of bytes) {
    const rowSrc = src.subrate[bi];
    if (rowSrc === undefined) {
      throw new Error(`convertHolmesCodonModel: subrate missing row for byte '${bi}'.`);
    }
    const rowDst: Record<string, number> = {};
    for (const bj of bytes) {
      if (bi === bj) continue;               // diagonal recomputed by the loader
      const q = rowSrc[bj];
      if (q === undefined) continue;         // absent ⇒ 0 (loader treats as 0)
      if (typeof q !== 'number' || !Number.isFinite(q)) {
        throw new Error(
          `convertHolmesCodonModel: subrate['${bi}']['${bj}'] is non-numeric.`);
      }
      if (q !== 0) rowDst[byteToCodon.get(bj)!] = q;
    }
    subrate[byteToCodon.get(bi)!] = rowDst;
  }

  return {
    insrate: src.insrate,
    delrate: src.delrate,
    insextprob: src.insextprob,
    delextprob: src.delextprob,
    alphabet: [...codonOrder],
    rootprob,
    subrate,
  };
}
