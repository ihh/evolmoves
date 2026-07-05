/**
 * liveSnapshot() — the shared tree↔alignment row layout for the live dashboard: one row per tree node
 * (leaves + ancestral internals), a stable in-order traversal, parallel arrays (nodeIds/isLeaf/names/
 * treeX/parentRow) so the alignment matrix and the tree glyph render the SAME rows and line up.
 */
import { parseData, resolveAlphabet, detectFormat, liveSnapshot } from '../data-input';
import { WORKED_EXAMPLES } from '../examples';
import { GetTreeNodes, degree } from '../../../ts/tree';
import type { NodeSeqMap } from '../../../ts/sequence';

test('liveSnapshot: one row per node, well-formed layout, leaf-consistent, ancestral overlay', () => {
    const fasta = WORKED_EXAMPLES.find((e) => e.id === 'globins')!.fasta;
    const alphabet = resolveAlphabet('auto', fasta, detectFormat(fasta));
    const h = parseData(fasta, undefined, alphabet).history!;
    const nodes = [...GetTreeNodes(h.tree)];
    const nLeaves = nodes.filter((n) => degree(n, h.tree) === 1).length;

    const s = liveSnapshot(h, alphabet);
    // ONE row per tree node; all parallel arrays agree in length
    expect(s.matrix.length).toBe(nodes.length);
    for (const arr of [s.nodeIds, s.names, s.treeX, s.parentRow, s.isLeaf]) expect(arr.length).toBe(nodes.length);
    // leaf/internal split
    expect(s.isLeaf.filter(Boolean).length).toBe(nLeaves);
    expect(s.isLeaf.filter((x) => !x).length).toBe(nodes.length - nLeaves);
    expect(nodes.length - nLeaves).toBeGreaterThan(0);                 // there ARE ancestral rows
    // exactly one root; every other parentRow is a valid, non-self row index
    expect(s.parentRow.filter((p) => p === -1).length).toBe(1);
    s.parentRow.forEach((p, r) => {
        if (p >= 0) { expect(p).toBeGreaterThanOrEqual(0); expect(p).toBeLessThan(nodes.length); expect(p).not.toBe(r); }
    });
    // treeX normalized to [0,1]; nodeIds are the real node set
    for (const x of s.treeX) { expect(x).toBeGreaterThanOrEqual(0); expect(x).toBeLessThanOrEqual(1); }
    expect(new Set(s.nodeIds)).toEqual(new Set(nodes));
    // every row is full alignment width
    const nCols = s.matrix[0].length;
    for (const row of s.matrix) expect(row.length).toBe(nCols);
    // WITHOUT ancestral seqs: internal rows are all-gap, leaf rows carry residues
    for (let r = 0; r < nodes.length; r++) if (!s.isLeaf[r]) expect(s.matrix[r].every((x) => x < 0)).toBe(true);
    expect(s.matrix.some((row, r) => s.isLeaf[r] && row.some((x) => x >= 0))).toBe(true);

    // WITH an ancestral overlay: internal rows populate where the node is present; leaf rows unchanged
    const anc: NodeSeqMap = new Map();
    for (const n of nodes) if (degree(n, h.tree) !== 1) anc.set(n, new Array(nCols + 1).fill(0));
    const s2 = liveSnapshot(h, alphabet, anc);
    expect(s2.matrix.some((row, r) => !s2.isLeaf[r] && row.some((x) => x >= 0))).toBe(true);
    for (let r = 0; r < nodes.length; r++) if (s2.isLeaf[r]) expect(s2.matrix[r]).toEqual(s.matrix[r]);
});
