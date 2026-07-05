/**
 * Tests for the baked-in worked examples (`web/src/examples.ts`): each bundled dataset must be a
 * FASTA the direct-data-entry parser accepts end-to-end — `detectFormat` → fasta, `resolveAlphabet`
 * matches the declared alphabet, and `parseData` returns a History (aligned ⇒ a BioNJ starting tree is
 * built) with the expected sequence count and no `error` / `needs`.  Plus the provenance invariants
 * that make the datasets AUTHENTIC: the primate FASTA has no NEXUS matchchar (`.`) and every row is 898
 * columns; the globins rows are all 159 columns.
 */
import { WORKED_EXAMPLES } from '../examples';
import { detectFormat, resolveAlphabet, parseData } from '../data-input';

/** Split a FASTA string into `{ name → sequence }`, concatenating wrapped lines. */
function fastaRows(fasta: string): Map<string, string> {
    const rows = new Map<string, string>();
    let name: string | null = null;
    for (const line of fasta.split(/\r?\n/)) {
        if (line.startsWith('>')) { name = line.slice(1).trim().split(/\s+/)[0]; rows.set(name, ''); }
        else if (name && line.trim() !== '') rows.set(name, (rows.get(name) ?? '') + line.trim());
    }
    return rows;
}

const EXPECTED_COUNTS: Record<string, number> = { 'primate-mtDNA': 12, globins: 10 };

describe('worked examples — provenance + shape', () => {
    test('exactly the two named examples are bundled, with full provenance', () => {
        expect(WORKED_EXAMPLES.map((e) => e.id).sort()).toEqual(['globins', 'primate-mtDNA']);
        for (const ex of WORKED_EXAMPLES) {
            expect(ex.name.trim()).not.toBe('');
            expect(ex.description.trim()).not.toBe('');
            expect(ex.citation.trim()).not.toBe('');
            expect(ex.sourceUrl).toMatch(/^https:\/\//);
            expect(['dna', 'protein']).toContain(ex.alphabet);
            expect(ex.fasta.trim()).not.toBe('');
        }
    });

    test('primate-mtDNA: DNA, 12 rows, every row 898 columns, NO NEXUS matchchar "." in any sequence', () => {
        const ex = WORKED_EXAMPLES.find((e) => e.id === 'primate-mtDNA')!;
        expect(ex.alphabet).toBe('dna');
        const rows = fastaRows(ex.fasta);
        expect(rows.size).toBe(12);
        for (const [name, seq] of rows) {
            expect(seq.length).toBe(898);          // NEXUS nchar=898, matchchar expanded, gaps kept
            expect(seq).not.toContain('.');         // '.' must have been expanded against the reference
            expect(seq).toMatch(/^[ACGT-]+$/);      // only DNA residues + '-' gap survive
            expect(name).toBeTruthy();
        }
        // The reference taxon (first in the NEXUS) is present and complete.
        expect(rows.has('Lemur_catta')).toBe(true);
    });

    test('globins: protein, 10 rows, every row 159 columns (aligned)', () => {
        const ex = WORKED_EXAMPLES.find((e) => e.id === 'globins')!;
        expect(ex.alphabet).toBe('protein');
        const rows = fastaRows(ex.fasta);
        expect(rows.size).toBe(10);
        for (const seq of rows.values()) {
            expect(seq.length).toBe(159);
            expect(seq).toMatch(/^[A-Z-]+$/);
        }
        expect(rows.has('LGB1_LUPLU')).toBe(true);  // the leghemoglobin anchor
    });
});

describe('worked examples — the "Load example" flow parses end-to-end', () => {
    test.each(WORKED_EXAMPLES.map((ex) => [ex.id, ex] as const))(
        '%s: detectFormat=fasta, resolveAlphabet matches declared alphabet, parseData → History (BioNJ tree, no error/needs)',
        (id, ex) => {
            // The bundled data is FASTA…
            expect(detectFormat(ex.fasta)).toBe('fasta');

            // …its declared alphabet resolves to the right kind (DNA = 4 tokens, protein = 20)…
            const alphabet = resolveAlphabet(ex.alphabet, ex.fasta, 'fasta');
            expect(alphabet.length).toBe(ex.alphabet === 'dna' ? 4 : 20);

            // …and parseData (the exact call the browser paste path makes) returns a usable History:
            // aligned ⇒ a BioNJ starting tree is built, so no `needs`/`error`.
            const r = parseData(ex.fasta, undefined, alphabet);
            expect(r.error).toBeUndefined();
            expect(r.needs).toBeUndefined();
            expect(r.history).toBeDefined();
            expect(r.summary?.nSeqs).toBe(EXPECTED_COUNTS[id]);
            expect(r.summary?.leafNames).toHaveLength(EXPECTED_COUNTS[id]);
            // The alignment width is preserved (898 primate columns / 159 globin columns).
            expect(r.summary?.nCols).toBe(id === 'primate-mtDNA' ? 898 : 159);
        },
    );
});
