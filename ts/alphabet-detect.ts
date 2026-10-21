/**
 * The ONE shared nucleotide-vs-protein auto-detector.
 *
 * Every "guess the alphabet from the alignment" site (the web input panel, the warm-init input
 * reader, the CLI modelless build, and ModelFinder) routes through {@link classifyResidues} so they
 * cannot drift apart again.  (They used to: each had its own rule, and three of them classified DNA
 * carrying ordinary IUPAC ambiguity codes such as `R`/`Y` as protein.)
 *
 * Rule: count the residue LETTERS (case-insensitive; gaps and any non-letter characters such as
 * `-`, `.`, `~`, `?`, `*` are skipped).  The data is NUCLEOTIDE iff
 *   (1) every letter is a nucleotide symbol — `ACGTU` or an IUPAC nucleotide ambiguity code
 *       (`RYSWKMBDHVN`, the codes the nucleotide decoder in `iupac.ts` accepts), AND
 *   (2) at least {@link NUCLEOTIDE_CORE_FRACTION} (75%) of the letters are unambiguous-or-N (`ACGTUN`).
 * Condition (2) guards against short protein fragments made only of letters that happen to be
 * nucleotide codes (e.g. `MKVHDSW`).  Nucleotide data with `U` but no `T` is RNA; otherwise DNA.
 * Anything else is protein.  An empty residue set yields `null` (callers keep their own fallback).
 *
 * Browser-safe (no node builtins) — the web app imports it directly.
 */

export type DetectedSeqKind = 'dna' | 'rna' | 'protein';

/** Minimum fraction of residue letters that must be `A/C/G/T/U/N` for the data to be nucleotide. */
export const NUCLEOTIDE_CORE_FRACTION = 0.75;

const NUCLEOTIDE_CORE = new Set(['A', 'C', 'G', 'T', 'U', 'N']);
const NUCLEOTIDE_AMBIGUITY = new Set(['R', 'Y', 'S', 'W', 'K', 'M', 'B', 'D', 'H', 'V']);

/**
 * Classify a stream of residue characters (e.g. every character of every sequence row — gaps and
 * other non-letters are skipped here) as DNA, RNA or protein.  Returns `null` when there are no
 * residue letters at all.
 */
export function classifyResidues(chars: Iterable<string>): DetectedSeqKind | null {
    let total = 0, core = 0;
    let allNucleotide = true, hasT = false, hasU = false;
    for (const raw of chars) {
        for (const ch of raw) {                  // tolerate multi-char strings (whole rows)
            const c = ch.toUpperCase();
            if (c < 'A' || c > 'Z') continue;
            total++;
            if (NUCLEOTIDE_CORE.has(c)) {
                core++;
                if (c === 'T') hasT = true;
                else if (c === 'U') hasU = true;
            } else if (!NUCLEOTIDE_AMBIGUITY.has(c)) {
                allNucleotide = false;
            }
        }
    }
    if (total === 0) return null;
    if (allNucleotide && core / total >= NUCLEOTIDE_CORE_FRACTION) return hasU && !hasT ? 'rna' : 'dna';
    return 'protein';
}
