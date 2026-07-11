/**
 * mapping.ts — the PURE alignment-column → reference-row ungapped-residue → structure-residue map that
 * lets a per-site quantity computed over the CONSENSUS ALIGNMENT (column confidence, per-site ω, a
 * Rate4Site rate, …) be painted onto a 3-D structure.
 *
 * The chain of coordinate systems:
 *   alignment column c  ──(reference row's gaps)──►  ungapped residue index i (0-based)
 *                       ──(structure numbering)────►  structure residue number  = firstResno + i
 *
 * A `matrix` row is `number[]` where a value `< 0` is a gap and `>= 0` is a residue code (the
 * {@link import('../sampler-protocol').MsaSnapshot} / consensus convention).  The reference row is the
 * alignment row whose sequence the fetched structure corresponds to (its resolved accession).
 *
 * No DOM, no NGL, no fetch — everything here unit-tests directly.
 */

/**
 * For a single alignment row, the per-COLUMN ungapped residue index: `map[c]` is the 0-based index of
 * the residue in that row's UNGAPPED sequence when column `c` holds a residue, or `null` when the row is
 * gapped at `c`.  Built by a single left-to-right scan (a residue advances the running index).
 */
export function columnToUngappedIndex(row: number[]): (number | null)[] {
    const out: (number | null)[] = new Array(row.length);
    let idx = 0;
    for (let c = 0; c < row.length; c++) {
        if (row[c] < 0) {
            out[c] = null;              // gap → no residue in this column
        } else {
            out[c] = idx;               // residue → its ungapped position
            idx++;
        }
    }
    return out;
}

/** The ungapped (gap-free) length of a row — how many residues the reference sequence actually has. */
export function ungappedLength(row: number[]): number {
    let n = 0;
    for (const code of row) if (code >= 0) n++;
    return n;
}

/**
 * Map a per-COLUMN quantity onto STRUCTURE residue numbers, through a reference row.
 *
 * @param row            the reference alignment row (`matrix[refRow]`): `< 0` = gap, `>= 0` = residue code.
 * @param columnValues   one value per alignment column (e.g. `columnReliabilities`); a `undefined` /
 *                       non-finite entry (or a value for a gapped column) contributes no residue.
 * @param firstResno     the structure residue number of the FIRST ungapped residue (auth/label seq id;
 *                       AlphaFold + most PDB chains number from 1, so this defaults to 1).  Set this to a
 *                       chain's real start residue when it is known (from the mmCIF) to align the paint.
 * @returns              `residueNumber → value` for every column that carries a residue AND a finite value.
 *                       Residues the alignment does not cover (or gapped/NaN columns) are simply absent, so
 *                       the caller paints them a neutral default.
 */
export function mapColumnValuesToResidues(
    row: number[],
    columnValues: readonly (number | undefined)[],
    firstResno = 1,
): Map<number, number> {
    const idxByCol = columnToUngappedIndex(row);
    const byResidue = new Map<number, number>();
    const n = Math.min(row.length, columnValues.length);
    for (let c = 0; c < n; c++) {
        const i = idxByCol[c];
        if (i === null) continue;                       // gapped in the reference row
        const v = columnValues[c];
        if (v === undefined || !Number.isFinite(v)) continue;
        byResidue.set(firstResno + i, v as number);
    }
    return byResidue;
}

/** Reconstruct a row's UNGAPPED residue-code sequence (drops gaps), preserving order — the input a
 *  UniProt sequence search needs (decoded to characters by the caller via the alignment `symbols`). */
export function ungappedCodes(row: number[]): number[] {
    return row.filter((code) => code >= 0);
}

/** The single-letter ungapped sequence string of a row, given the alignment `symbols` table. Unknown /
 *  multi-char codes are emitted as their symbol (a caller wanting a strict 1-letter protein string should
 *  pass a residue alphabet); this is what the UniProt search query is built from. */
export function ungappedSequenceString(row: number[], symbols: string[]): string {
    let s = '';
    for (const code of row) {
        if (code < 0) continue;
        s += symbols[code] ?? 'X';
    }
    return s;
}
