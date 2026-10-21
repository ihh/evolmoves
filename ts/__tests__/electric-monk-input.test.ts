import { buildRunFromConfig, restoreFixedLeafRows } from '../evolbrew/build-run';
import { BuildMSA, History, isValidHistory, historyToStockholm } from '../history';
import { GetTreeNodes, degree, parseBranch } from '../tree';
import { computeLogSub } from '../mcmc';

const rows = new Map([
    ['cedar', 'ACGTACGTACGT'],
    ['elm', 'ACGT-CGTACGA'],
    ['fir', 'ACGTTCGTACGA'],
    ['oak', 'ACGTTCGCACGA'],
]);
const tree = '((cedar:0.11,elm:0.12):0.16,(fir:0.13,oak:0.14):0.17);';
const stockholm = (withTree: boolean) => '# STOCKHOLM 1.0\n' +
    (withTree ? `#=GF NH ${tree}\n` : '') +
    [...rows].map(([name, row]) => `${name} ${row}\n`).join('') + '//\n';
const fasta = [...rows].map(([name, row]) => `>${name}\n${row}\n`).join('');

// Independent JC69 oracle: enumerate every internal-state assignment directly,
// using the original aligned characters and closed-form transition probabilities.
// It does not consume the history's pairwise alignments, decoded observations,
// MSA reconstruction, matrix exponentials, or Felsenstein implementation.
function jc69FromOriginalColumns(h: History): number {
    const nodes = [...GetTreeNodes(h.tree)];
    const internals = nodes.filter(n => degree(n, h.tree) !== 1);
    const states = new Map<number, number>();
    const probability = (i: number, j: number, t: number) =>
        0.25 + (i === j ? 0.75 : -0.25) * Math.exp(-4 * t / 3);
    let logL = 0;
    for (let col = 0; col < 12; col++) {
        const sumStates = (index: number): number => {
            if (index < internals.length) {
                let sum = 0;
                for (let s = 0; s < 4; s++) {
                    states.set(internals[index], s);
                    sum += sumStates(index + 1);
                }
                return sum;
            }
            let p = 0.25;
            for (const branch of h.tree) {
                const [a, b] = parseBranch(branch);
                const t = h.branchLength.get(branch)!;
                const leaf = degree(a, h.tree) === 1 ? a : degree(b, h.tree) === 1 ? b : undefined;
                if (leaf !== undefined) {
                    const observed = rows.get(h.nodeName.nodeToName.get(leaf)!)![col];
                    if (observed !== '-') p *= probability(states.get(leaf === a ? b : a)!, 'ACGT'.indexOf(observed), t);
                } else {
                    p *= probability(states.get(a)!, states.get(b)!, t);
                }
            }
            return p;
        };
        logL += Math.log(sumStates(0));
    }
    return logL;
}

describe('fixed-alignment production ingest', () => {
    it.each([
        ['Stockholm with a leaf-only starting tree', stockholm(true), { electricMonk: true }],
        ['tree-less Stockholm', stockholm(false), { electricMonk: true }],
        ['tree-less FASTA via the legacy alias', fasta, { beastMode: true }],
    ])('%s preserves columns and matches independent JC69', async (_label, input, profile) => {
        const built = await buildRunFromConfig({ input: 'input', alphabet: 'dna', substModel: 'jc69', ...profile }, () => input);
        const h = built.initialHistory;
        expect(isValidHistory(h)).toBe(true);
        const msa = BuildMSA(h);
        expect(msa).toHaveLength(12);
        for (const col of msa) expect(col.size).toBe(GetTreeNodes(h.tree).size);
        for (const [node, seq] of h.seqs) {
            const original = rows.get(h.nodeName.nodeToName.get(node)!)!;
            expect(seq).toEqual([...original].map(c => built.decodeChar(c)));
        }
        const expected = jc69FromOriginalColumns(h);
        if (input === stockholm(true)) expect(expected).toBeCloseTo(-33.900079164040505, 10);
        expect(computeLogSub(h, built.params.sub)).toBeCloseTo(expected, 9);
    });

    // Issue #40: gaps are wildcard observations internally; output must restore the input rows.
    it.each([
        ['Stockholm with a starting tree', stockholm(true), { electricMonk: true }],
        ['tree-less Stockholm', stockholm(false), { electricMonk: true }],
        ['tree-less FASTA via the legacy alias', fasta, { beastMode: true }],
    ])('%s: written leaf rows equal the input rows (gaps kept)', async (_label, input, profile) => {
        const built = await buildRunFromConfig({ input: 'input', alphabet: 'dna', substModel: 'jc69', ...profile }, () => input);
        expect(built.fixedLeafRows).toEqual(rows);
        const raw = historyToStockholm(built.initialHistory, built.ext.alphabet);
        expect(raw).not.toContain('elm ACGT-CGTACGA');          // the generic writer loses the gap
        const out = restoreFixedLeafRows(raw, built.fixedLeafRows!);
        for (const [name, row] of rows) expect(out).toContain(`\n${name} ${row}\n`);
        expect(out.split('\n')[1]).toBe(raw.split('\n')[1]);    // tree line untouched
    });

    it('joint (non-fixed) runs carry no fixed leaf rows', async () => {
        const built = await buildRunFromConfig({ input: 'input', alphabet: 'dna', substModel: 'jc69' }, () => stockholm(true));
        expect(built.fixedLeafRows).toBeUndefined();
    });

    it('rejects an unobserved leaf instead of constructing a partial fixed alignment', async () => {
        await expect(buildRunFromConfig({ input: 'input', alphabet: 'dna', electricMonk: true },
            () => stockholm(true).replace('elm ACGT-CGTACGA\n', ''))).rejects.toThrow(/fixed.alignment.*elm|elm.*fixed.alignment/i);
    });
});
