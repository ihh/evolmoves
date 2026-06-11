/**
 * MCC (maximum-clade-credibility) tree decoder — unit tests.
 *
 * Builds minimal History objects carrying only the fields the decoder reads
 * (tree, branchLength, nodeName.nodeToName) on a 4-taxon fixture with two
 * competing topologies, and checks clade-support tallying, MCC selection,
 * branch-length summaries, and the annotated-Newick / TSV outputs.
 */
import { History } from '../history';
import { makeBranchKey, BranchKey, Tree, Node } from '../tree';
import { maxCladeCredibilityTree, cladePosteriors, cladeSupportTSV } from '../tree-consensus';

const NAMES: Record<number, string> = { 0: 'A', 1: 'B', 2: 'C', 3: 'D' };
// Rooted bifurcating 4-taxon trees, root = node 6 (the max node id).
const T1: [number, number][] = [[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]]; // ((A,B),(C,D))
const T2: [number, number][] = [[0, 4], [2, 4], [1, 5], [3, 5], [4, 6], [5, 6]]; // ((A,C),(B,D))

function mkHist(branches: [number, number][], bl = 0.1): History {
    const tree: Tree = new Set<BranchKey>();
    const branchLength = new Map<BranchKey, number>();
    for (const [i, j] of branches) {
        const k = makeBranchKey(i, j);
        tree.add(k);
        branchLength.set(k, bl);
    }
    const nodeToName = new Map<Node, string>();
    for (const [id, nm] of Object.entries(NAMES)) nodeToName.set(Number(id), nm);
    return { tree, branchLength, nodeName: { nodeToName } } as unknown as History;
}

describe('tree-consensus (MCC)', () => {
    test('all-same tree → every clade support 1.0, score 0', () => {
        const samples = Array.from({ length: 5 }, () => mkHist(T1));
        const r = maxCladeCredibilityTree(samples);
        expect(r.cladeSupport.get('A|B')).toBeCloseTo(1.0, 9);
        expect(r.cladeSupport.get('C|D')).toBeCloseTo(1.0, 9);
        expect(r.score).toBeCloseTo(0, 9);              // log 1 + log 1
        expect(r.bestCladeStats.size).toBe(2);          // two internal clades, no root/leaves
        for (const st of r.bestCladeStats.values()) expect(st.support).toBeCloseTo(1.0, 9);
    });

    test('2-topology mix → correct clade posteriors and MCC selects the majority topology', () => {
        const samples = [
            ...Array.from({ length: 7 }, () => mkHist(T1)),
            ...Array.from({ length: 3 }, () => mkHist(T2)),
        ];
        const sup = cladePosteriors(samples);
        expect(sup.get('A|B')).toBeCloseTo(0.7, 9);
        expect(sup.get('C|D')).toBeCloseTo(0.7, 9);
        expect(sup.get('A|C')).toBeCloseTo(0.3, 9);
        expect(sup.get('B|D')).toBeCloseTo(0.3, 9);

        const r = maxCladeCredibilityTree(samples);
        // MCC must be a T1 draw: score 2·log0.7 > 2·log0.3.
        expect(r.score).toBeCloseTo(2 * Math.log(0.7), 6);
        const supports = [...r.bestCladeStats.values()].map(s => s.support).sort();
        expect(supports.length).toBe(2);
        for (const s of supports) expect(s).toBeCloseTo(0.7, 9);
    });

    test('branch-length summary is the posterior mean over samples with the clade', () => {
        const samples = [mkHist(T1, 0.1), mkHist(T1, 0.2), mkHist(T1, 0.3)];
        const r = maxCladeCredibilityTree(samples);
        for (const st of r.bestCladeStats.values()) {
            expect(st.count).toBe(3);
            expect(st.blMean).toBeCloseTo(0.2, 9);      // mean(0.1,0.2,0.3)
            expect(st.blMedian).toBeCloseTo(0.2, 9);
        }
        // annotated Newick carries the clade probability + mean length.
        expect(r.rootedNewick).toContain('[&prob=1,length_mean=0.2]');
        expect(r.rootedNewick.startsWith('(')).toBe(true);
        expect(r.rootedNewick.endsWith(';')).toBe(true);
    });

    test('cladeSupportTSV: header + one row per internal clade, sorted by support', () => {
        const samples = [
            ...Array.from({ length: 7 }, () => mkHist(T1)),
            ...Array.from({ length: 3 }, () => mkHist(T2)),
        ];
        const tsv = cladeSupportTSV(maxCladeCredibilityTree(samples));
        const lines = tsv.trim().split('\n');
        expect(lines[0]).toBe('support\tn\tblMean\tblMedian\tbl95Lo\tbl95Hi\tleaves');
        expect(lines.length).toBe(3);                   // header + two clades
        // both clades of the MCC (T1) tree are at 0.7
        expect(lines[1].split('\t')[0]).toBe('0.7000');
    });

    test('empty sample throws', () => {
        expect(() => maxCladeCredibilityTree([])).toThrow();
    });
});
