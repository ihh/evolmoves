/**
 * Tests for extended Newick metadata parsing (`ts/io/newick-meta.ts`).
 *
 * Covers BEAST / FigTree / TreeAnnotator-style `[&k=v,...]` comments
 * attached to node labels (clade posterior support, node ages, HPDs)
 * and to branch lengths (per-branch rates, length HPDs).
 */
import { describe, it, expect } from '@jest/globals';
import { parseNewickWithMetadata, parseRangeValue } from '../io/newick-meta';

describe('parseNewickWithMetadata', () => {
    it('parses a plain Newick (no metadata) and returns empty metadata maps', async () => {
        const out = parseNewickWithMetadata('((A:0.1,B:0.2):0.3,C:0.5);');
        expect(out.tree.size).toBe(4);
        expect(out.nodeMetadata.size).toBe(0);
        expect(out.branchMetadata.size).toBe(0);
    });

    it('extracts node-label metadata `[&prob=...]` from internal nodes', async () => {
        const out = parseNewickWithMetadata('((A:0.1,B:0.2)clade1[&prob=0.95]:0.3,C:0.5);');
        const cladeId = out.nodeNames.indexOf('clade1');
        expect(cladeId).toBeGreaterThanOrEqual(0);
        const meta = out.nodeMetadata.get(cladeId);
        expect(meta).toBeDefined();
        expect(meta!.get('prob')).toBe('0.95');
    });

    it('extracts branch metadata `[&rate=...]` after `:length`', async () => {
        const out = parseNewickWithMetadata('((A:0.1[&rate=1.2],B:0.2)clade:0.3,C:0.5);');
        // A is a leaf; its parent-branch metadata sits on the (A, parent) branch.
        let found = false;
        for (const [_b, m] of out.branchMetadata) {
            if (m.has('rate') && m.get('rate') === '1.2') { found = true; break; }
        }
        expect(found).toBe(true);
    });

    it('handles brace-enclosed range values like [&age_HPD={0.8,1.5}]', async () => {
        const out = parseNewickWithMetadata('((A:0.1,B:0.2)c[&age_HPD={0.8,1.5}]:0.3,C:0.5);');
        const cid = out.nodeNames.indexOf('c');
        expect(cid).toBeGreaterThanOrEqual(0);
        const meta = out.nodeMetadata.get(cid)!;
        const v = meta.get('age_HPD');
        expect(v).toBe('{0.8,1.5}');
        const parsed = parseRangeValue(v!);
        expect(parsed).toEqual([0.8, 1.5]);
    });

    it('ignores generic bracket comments (no leading `&`)', async () => {
        const out = parseNewickWithMetadata('((A:0.1,B:0.2)[a generic comment]:0.3,C:0.5);');
        // No `[&...]` present anywhere → no metadata
        expect(out.nodeMetadata.size).toBe(0);
        expect(out.branchMetadata.size).toBe(0);
    });

    it('parses multiple key=value fields in one comment', async () => {
        const out = parseNewickWithMetadata('((A:0.1,B:0.2)c[&prob=0.95,height=0.2,support=0.8]:0.3,C:0.5);');
        const cid = out.nodeNames.indexOf('c');
        const m = out.nodeMetadata.get(cid)!;
        expect(m.get('prob')).toBe('0.95');
        expect(m.get('height')).toBe('0.2');
        expect(m.get('support')).toBe('0.8');
    });

    it('parseRangeValue returns null for non-range strings', async () => {
        expect(parseRangeValue('0.95')).toBeNull();
        expect(parseRangeValue('foo')).toBeNull();
        expect(parseRangeValue('{0.1,0.2}')).toEqual([0.1, 0.2]);
        expect(parseRangeValue('{}')).toEqual([]);
    });
});
