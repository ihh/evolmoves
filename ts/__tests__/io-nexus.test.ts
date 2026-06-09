/**
 * Tests for the Mesquite-compatible NEXUS reader (`ts/io/nexus.ts`).
 */
import { describe, it, expect } from '@jest/globals';
import { parseNexus } from '../io/nexus';

const SIMPLE_DNA = `#NEXUS
BEGIN TAXA;
  DIMENSIONS NTAX=3;
  TAXLABELS Human Chimp Gorilla;
END;
BEGIN DATA;
  DIMENSIONS NTAX=3 NCHAR=10;
  FORMAT DATATYPE=DNA GAP=- MISSING=? MATCHCHAR=.;
  MATRIX
    Human   ACGTACGTAC
    Chimp   ......G..A
    Gorilla ..A.....-A
  ;
END;
BEGIN TREES;
  TRANSLATE 1 Human, 2 Chimp, 3 Gorilla;
  TREE primates = ((1:0.05,2:0.05):0.02,3:0.07);
END;`;

describe('parseNexus', () => {
    it('reads TAXA, DATA, and TREES blocks of a minimal primates fixture', async () => {
        const out = parseNexus(SIMPLE_DNA);
        expect(out.taxa).toEqual(['Human', 'Chimp', 'Gorilla']);
        expect(out.datatype).toBe('DNA');
        expect(out.rows.get('Human')).toBe('ACGTACGTAC');
        // MATCHCHAR-expanded: '.' fills in the reference, only non-`.` chars are real changes.
        expect(out.rows.get('Chimp')).toBe('ACGTACGTAA');
        expect(out.rows.get('Gorilla')).toBe('ACATACGT-A');
        expect(out.trees.length).toBe(1);
        expect(out.trees[0].name).toBe('primates');
        // TRANSLATE applied (taxon names should appear in the Newick).
        expect(out.trees[0].newick).toContain('Human');
        expect(out.trees[0].newick).toContain('Chimp');
        expect(out.trees[0].newick).toContain('Gorilla');
    });

    it('handles CHARSET definitions in an ASSUMPTIONS block', async () => {
        const src = `#NEXUS
BEGIN TAXA;
  DIMENSIONS NTAX=2;
  TAXLABELS A B;
END;
BEGIN ASSUMPTIONS;
  CHARSET codon1 = 1-30 \\ 3;
  CHARSET firstHalf = 1-15;
END;`;
        const out = parseNexus(src);
        expect(out.charSets.length).toBe(2);
        const c1 = out.charSets.find(c => c.name === 'codon1')!;
        // step-3 expansion: 10 single-column ranges
        expect(c1.ranges.length).toBe(10);
        // firstHalf: one half-open [0, 15) range
        const firstHalf = out.charSets.find(c => c.name === 'firstHalf')!;
        expect(firstHalf.ranges).toEqual([{ start: 0, end: 15 }]);
    });

    it('strips top-level NEXUS comments [...] but preserves BEAST metadata in tree statements', async () => {
        const src = `#NEXUS
[This is a NEXUS comment that should be stripped.]
BEGIN TAXA;
  [Even mid-block comments are removed.]
  DIMENSIONS NTAX=2;
  TAXLABELS A B;
END;
BEGIN TREES;
  TREE t = (A:0.1[&rate=1.2],B:0.2[&rate=0.9])[&prob=0.95];
END;`;
        const out = parseNexus(src);
        expect(out.taxa).toEqual(['A', 'B']);
        // Tree payload must preserve [&...] BEAST annotations verbatim.
        expect(out.trees[0].newick).toContain('[&rate=1.2]');
        expect(out.trees[0].newick).toContain('[&prob=0.95]');
    });

    it('handles INTERLEAVE matrices by concatenating per-taxon rows across blocks', async () => {
        const src = `#NEXUS
BEGIN DATA;
  DIMENSIONS NTAX=2 NCHAR=10;
  FORMAT DATATYPE=DNA INTERLEAVE;
  MATRIX
    A ACGTA
    B AGGTA

    A CGTAC
    B CCTAC
  ;
END;`;
        const out = parseNexus(src);
        expect(out.rows.get('A')).toBe('ACGTACGTAC');
        expect(out.rows.get('B')).toBe('AGGTACCTAC');
    });

    it('strips a leading [&R] / [&U] rooting marker from tree payloads', async () => {
        const src = `#NEXUS
BEGIN TREES;
  TREE t = [&R] (A:0.1,B:0.2);
END;`;
        const out = parseNexus(src);
        expect(out.trees[0].newick.trim().startsWith('(')).toBe(true);
        expect(out.trees[0].newick).not.toContain('[&R]');
    });
});
