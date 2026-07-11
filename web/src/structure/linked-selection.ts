/**
 * linked-selection.ts — the PURE, testable core of the react-msaview ⟷ 3-D structure LINKED viewer.
 *
 * The linked view has two surfaces that share a reference row: the react-msaview MSA panel (indexed by
 * alignment COLUMN) and the NGL structure (indexed by structure RESIDUE NUMBER).  Hovering one must
 * highlight the mapped element in the other, so we need the column⟷residue map in BOTH directions:
 *
 *   alignment column c  ──(reference row's gaps)──►  ungapped residue index i (0-based)  ──►  resno = firstResno + i
 *   structure resno     ──►  i = resno − firstResno  ──(inverse of the gap scan)────────►  alignment column c
 *
 * This mirrors {@link import('./mapping').mapColumnValuesToResidues} (which paints a per-column quantity
 * onto the structure) but is a POINT map used for interactive hover — and it adds the reverse direction
 * the paint pipeline never needed.  No DOM, no NGL, no react-msaview — unit-tests directly.
 */

import { columnToUngappedIndex } from './mapping';

/**
 * The structure residue NUMBER a given alignment column maps to, through a reference row, or `null` when
 * the reference row is gapped at that column (no residue to point at).
 *
 * @param row         the reference alignment row (`matrix[refRow]`): `< 0` = gap, `>= 0` = residue code.
 * @param col         0-based alignment column.
 * @param firstResno  structure residue number of the row's FIRST ungapped residue (auth numbering; 1 by default).
 */
export function columnToResidueNumber(row: number[], col: number, firstResno = 1): number | null {
    if (col < 0 || col >= row.length) return null;
    if (row[col] < 0) return null; // gap in the reference row
    // count residues strictly before `col` = this residue's 0-based ungapped index
    let i = 0;
    for (let c = 0; c < col; c++) if (row[c] >= 0) i++;
    return firstResno + i;
}

/**
 * The alignment COLUMN a structure residue number maps back to (the inverse of {@link columnToResidueNumber}),
 * or `null` when the residue number is outside the row's ungapped range (before `firstResno`, or past its
 * last residue).  Walks the row to find the column holding the `i`-th ungapped residue.
 */
export function residueNumberToColumn(row: number[], resno: number, firstResno = 1): number | null {
    const i = resno - firstResno; // target ungapped index
    if (i < 0) return null;
    let seen = 0;
    for (let c = 0; c < row.length; c++) {
        if (row[c] < 0) continue;
        if (seen === i) return c;
        seen++;
    }
    return null; // resno past the last residue of the reference row
}

/**
 * The full `structure residue number → alignment column` map for a reference row (one entry per residue).
 * The dense counterpart of {@link residueNumberToColumn} — build once, then hover lookups are O(1).
 */
export function buildResidueToColumn(row: number[], firstResno = 1): Map<number, number> {
    const idxByCol = columnToUngappedIndex(row);
    const out = new Map<number, number>();
    for (let c = 0; c < row.length; c++) {
        const i = idxByCol[c];
        if (i === null) continue;
        out.set(firstResno + i, c);
    }
    return out;
}

/**
 * Render a consensus {@link import('../sampler-protocol').MsaSnapshot}-style alignment (rows of residue
 * codes, `< 0` = gap; `symbols[code]` the letter) as a FASTA string — the input react-msaview's `MSAView`
 * model consumes (`setData({ msa })` / `MSAModelF().create({ data: { msa } })`; FASTA is the parser's
 * default-detected format).  Gaps become `-`; an unknown / out-of-range code becomes `X`.  Names are
 * de-blanked (`seq{n}`) and de-duplicated so every FASTA record has a unique, non-empty header (react-msaview
 * keys rows by name).
 */
export function msaToFasta(names: string[], symbols: string[], matrix: number[][]): string {
    const seen = new Map<string, number>();
    const lines: string[] = [];
    for (let r = 0; r < matrix.length; r++) {
        let name = (names[r] ?? '').trim() || `seq${r + 1}`;
        const dup = seen.get(name);
        if (dup !== undefined) { seen.set(name, dup + 1); name = `${name}_${dup + 1}`; }
        else seen.set(name, 0);
        let seq = '';
        for (const code of matrix[r]) seq += code < 0 ? '-' : (symbols[code] ?? 'X');
        lines.push(`>${name}`);
        lines.push(seq);
    }
    return lines.join('\n') + '\n';
}
