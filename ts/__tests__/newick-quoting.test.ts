/**
 * Newick label quoting round-trip (`quoteNewickLabel` / `treeToNewick` / `parseNewick`).
 *
 * Regression for issue #49: `treeToNewick` appended node names raw, so an identifier containing
 * Newick punctuation — `A:one` is the reported case — was re-read as syntax rather than a name.
 * The taxon name and its sequence mapping were lost, and the browser's "prepared, self-contained
 * analysis" no longer represented the accepted taxa.
 *
 * Labels needing no quoting MUST serialise byte-identically: ordinary trees (and every golden
 * that pins them) cannot shift.
 */
import { describe, it, expect } from '@jest/globals';
import { parseNewick, treeToNewick, quoteNewickLabel, makeBranchKey, Tree, BranchLengthMap } from '../tree';

describe('quoteNewickLabel', () => {
    it('leaves ordinary labels untouched (byte-identical output)', () => {
        for (const n of ['A', 'human', 'HBB_HUMAN', 'seq.1', 'seq-1', 'seq_1', 'x123', '*1']) {
            expect(quoteNewickLabel(n)).toBe(n);
        }
    });

    it('quotes each Newick metacharacter', () => {
        expect(quoteNewickLabel('A:one')).toBe("'A:one'");
        expect(quoteNewickLabel('a,b')).toBe("'a,b'");
        expect(quoteNewickLabel('a(b')).toBe("'a(b'");
        expect(quoteNewickLabel('a)b')).toBe("'a)b'");
        expect(quoteNewickLabel('a;b')).toBe("'a;b'");
        expect(quoteNewickLabel('a b')).toBe("'a b'");
    });

    it("doubles an internal single quote", () => {
        expect(quoteNewickLabel("O'Brien:1")).toBe("'O''Brien:1'");
    });

    it('leaves the empty label alone', () => {
        expect(quoteNewickLabel('')).toBe('');
    });
});

describe('parseNewick — quoted labels round-trip', () => {
    /** Build a 2-leaf tree with the given leaf names, serialise, reparse, return the names. */
    const roundTrip = (names: string[]): string[] => {
        const tree: Tree = new Set([makeBranchKey(0, 2), makeBranchKey(1, 2)]);
        const bl: BranchLengthMap = new Map([
            [makeBranchKey(0, 2), 0.1], [makeBranchKey(1, 2), 0.2],
        ]);
        const nw = treeToNewick(tree, bl, [...names, 'root'], 2);
        const parsed = parseNewick(nw);
        return parsed.nodeNames.filter(n => names.includes(n));
    };

    it('round-trips a name containing a colon (the reported case)', () => {
        expect(roundTrip(['A:one', 'B']).sort()).toEqual(['A:one', 'B']);
    });

    it('round-trips every Newick metacharacter in a name', () => {
        for (const bad of ['A:one', 'a,b', 'a(b', 'a)b', 'a;b', 'a b', "O'B"]) {
            expect(roundTrip([bad, 'B'])).toContain(bad);
        }
    });

    it('reads a quoted label whose content is itself a structural character', () => {
        const p = parseNewick("('(':0.1,'B':0.2)r;");
        expect(p.nodeNames).toContain('(');
        expect(p.nodeNames).toContain('B');
    });

    it('reads a doubled single quote as one literal quote', () => {
        expect(parseNewick("('O''Brien':0.1,B:0.2)r;").nodeNames).toContain("O'Brien");
    });

    it('parses branch lengths that follow a quoted label', () => {
        const p = parseNewick("('A:one':0.25,B:0.5)r;");
        const idA = p.nodeNames.indexOf('A:one');
        const idR = p.nodeNames.indexOf('r');
        expect(p.branchLengths.get(makeBranchKey(idA, idR))).toBeCloseTo(0.25, 12);
    });

    it('throws on an unterminated quoted label rather than silently truncating', () => {
        expect(() => parseNewick("('A:one:0.1,B:0.2)r;")).toThrow(/Unterminated quoted label/);
    });

    it('leaves unquoted parsing byte-identical', () => {
        const nw = '(A:0.1,B:0.2)r;';
        const p = parseNewick(nw);
        expect(p.nodeNames.sort()).toEqual(['A', 'B', 'r']);
        expect(treeToNewick(p.tree, p.branchLengths, p.nodeNames, p.nodeNames.indexOf('r'))).toBe(nw);
    });
});
