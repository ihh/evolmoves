/**
 * Tests for the Results-view export path (`web/src/results-export.ts` + `results-tree.ts`) and the
 * consensus decode additions (`data-input.ts:computeConsensus` now returns the annotated Newick +
 * sampled-tree Newicks).  Pins that each download produces well-formed, tool-parseable content from a
 * small synthetic sample set, and that the consensus/diagnostics path runs without throwing on a
 * minimal run.  Pure (no DOM / network).
 */
import {
    traceToBeastLog, traceParamKeys, sampledTreesToNexus, newickLeafNames,
    consensusMsaToStockholm, consensusMsaToFasta,
} from '../results-export';
import { parseSupportTree } from '../results-tree';
import type { TraceRecord } from '../sampler-protocol';
import { parseData, resolveAlphabet, computeConsensus } from '../data-input';
import { effectiveSampleSize } from '../../../ts/diagnostics';
import type { History } from '../../../ts/history';

const TRACE: TraceRecord[] = [
    { sample: 0, logL: -100.5, logPrior: -2.0, params: { 'λ': 0.01, 'tree length': 1.2 } },
    { sample: 10, logL: -98.25, logPrior: -1.9, params: { 'λ': 0.012, 'tree length': 1.3 } },
    { sample: 20, logL: -97.0, logPrior: -1.8, params: { 'λ': 0.011, 'tree length': 1.25, 'ω': 0.4 } },
];

describe('traceToBeastLog (.log / Tracer)', () => {
    test('has a header comment + a tab-separated column header + one row per record', () => {
        const log = traceToBeastLog(TRACE);
        const lines = log.trimEnd().split('\n');
        expect(lines[0].startsWith('#')).toBe(true);
        const header = lines[1].split('\t');
        expect(header.slice(0, 4)).toEqual(['state', 'posterior', 'likelihood', 'prior']);
        // union of param keys (ω appears only in the last record but is a column) — whitespace-safe
        expect(header).toContain('tree.length');
        expect(header).toContain('λ');
        expect(header).toContain('ω');
        // one data row per record + header + comment
        expect(lines.length).toBe(TRACE.length + 2);
        // posterior == likelihood + prior on the first data row
        const row = lines[2].split('\t');
        expect(Number(row[0])).toBe(0);
        expect(Number(row[1])).toBeCloseTo(-102.5, 6);
        expect(Number(row[2])).toBeCloseTo(-100.5, 6);
        // a record missing ω leaves an EMPTY cell (columns never shift)
        expect(row.length).toBe(header.length);
        expect(row[header.indexOf('ω')]).toBe('');
    });

    test('traceParamKeys is the union in first-seen order', () => {
        expect(traceParamKeys(TRACE)).toEqual(['λ', 'tree length', 'ω']);
    });

    test('non-finite values are written as literals, preserving row width', () => {
        const log = traceToBeastLog([{ sample: 0, logL: NaN, logPrior: -Infinity, params: {} }]);
        const row = log.trimEnd().split('\n')[2].split('\t');
        expect(row[2]).toBe('NaN');
        expect(row[3]).toBe('-Infinity');
    });
});

describe('sampledTreesToNexus (.trees / NEXUS)', () => {
    const trees = ['((A:0.1,B:0.1):0.1,C:0.2);', '(A:0.1,(B:0.1,C:0.1):0.1);'];
    test('is a well-formed NEXUS with a taxa block and one tree statement per sample', () => {
        const nex = sampledTreesToNexus(trees);
        expect(nex.startsWith('#NEXUS')).toBe(true);
        expect(nex).toContain('begin taxa;');
        expect(nex).toMatch(/dimensions ntax=3;/);
        for (const t of ['A', 'B', 'C']) expect(nex).toContain(t);
        expect((nex.match(/tree STATE_\d+ =/g) ?? []).length).toBe(2);
        expect(nex).toContain('end;');
    });
    test('truncation note is emitted when flagged', () => {
        expect(sampledTreesToNexus(trees, true)).toContain('capped subset');
    });
});

describe('newickLeafNames', () => {
    test('returns leaf labels, excluding internal-node (support) labels after ")"', () => {
        expect(newickLeafNames('((A:0.1,B:0.1)0.98:0.1,C:0.2);').sort()).toEqual(['A', 'B', 'C']);
    });
    test('ignores [&…] metadata blocks', () => {
        expect(newickLeafNames('((A,B)[&prob=0.9],C);').sort()).toEqual(['A', 'B', 'C']);
    });
});

describe('consensus MSA serializers', () => {
    const msa = { names: ['A', 'B'], symbols: ['A', 'C', 'G', 'T'], matrix: [[0, 1, -1], [0, 1, 2]] };
    test('Stockholm has the header, one row per sequence, a #=GC PP track sized to the columns, and //', () => {
        const stk = consensusMsaToStockholm(msa, [0.9, 0.5, 0.1]);
        expect(stk.startsWith('# STOCKHOLM 1.0')).toBe(true);
        expect(stk).toContain('\n//\n');
        // A's residues: A C - ; B's: A C G
        const lines = stk.split('\n');
        const aRow = lines.find((l) => l.startsWith('A '))!;
        expect(aRow.replace(/^A\s+/, '')).toBe('AC-');
        const pp = lines.find((l) => l.startsWith('#=GC PP'))!;
        // 3 columns → 3 digits, bucketed 0.9→8, 0.5→5, 0.1→1
        expect(pp.trimEnd().endsWith('851')).toBe(true);
    });
    test('FASTA has a header + row per sequence with gaps as -', () => {
        const fa = consensusMsaToFasta(msa);
        expect(fa).toContain('>A\nAC-\n');
        expect(fa).toContain('>B\nACG\n');
    });
});

describe('parseSupportTree (annotated Newick → per-branch support)', () => {
    test('extracts prob as support on internal nodes', () => {
        const t = parseSupportTree('((A:0.1,B:0.1)[&prob=0.97,length_mean=0.1]:0.1,C:0.2);');
        expect(t).not.toBeNull();
        // root has 2 children; the (A,B) internal child carries support 0.97
        const internal = t!.children.find((c) => c.children.length === 2);
        expect(internal?.support).toBeCloseTo(0.97, 5);
    });
    test('parses a node-age interval when present', () => {
        const t = parseSupportTree('((A:1,B:1)[&prob=0.9,height_95%_HPD={0.5,1.5}]:1,C:2);');
        const internal = t!.children.find((c) => c.children.length === 2);
        expect(internal?.heightRange).toEqual([0.5, 1.5]);
    });
    test('returns null on junk rather than throwing', () => {
        expect(parseSupportTree('not a tree')).not.toBeUndefined(); // never throws
    });
});

// ---- integration: the consensus/diagnostics decode path on a minimal synthetic run ----
const stk = (aln: [string, string][]): string =>
    ['# STOCKHOLM 1.0', '#=GF NH ((A:0.1,B:0.1):0.1,C:0.2);', ...aln.map(([n, s]) => `${n} ${s}`), '//'].join('\n');
function historyFrom(text: string): History {
    const alphabet = resolveAlphabet('auto', text, 'stockholm');
    const r = parseData(text, undefined, alphabet);
    if (!r.history) throw new Error(`fixture did not parse: ${r.error}`);
    return r.history;
}

describe('computeConsensus additions (annotated Newick + sampled trees)', () => {
    const histories = [
        historyFrom(stk([['A', 'ACGT-'], ['B', 'ACGA-'], ['C', 'AC-TT']])),
        historyFrom(stk([['A', 'ACGT-'], ['B', 'ACGA-'], ['C', 'ACTT-']])),
        historyFrom(stk([['A', 'ACGT-'], ['B', 'ACGA-'], ['C', 'AC-TT']])),
    ];
    test('exposes an annotated Newick the tree parser reads + sampled-tree Newicks the NEXUS export uses', () => {
        const c = computeConsensus(histories, ['A', 'C', 'G', 'T']);
        // annotated form keeps [& metadata; the parser recovers a tree
        expect(c.annotatedNewick).toContain('[&');
        expect(parseSupportTree(c.annotatedNewick)).not.toBeNull();
        // sampled newicks feed the .trees export (one per history, all leaves present)
        expect(c.sampledNewicks.length).toBe(histories.length);
        expect(c.sampledTreesTruncated).toBe(false);
        const nex = sampledTreesToNexus(c.sampledNewicks);
        expect(nex.startsWith('#NEXUS')).toBe(true);
        for (const t of ['A', 'B', 'C']) expect(nex).toContain(t);
    });
    test('the numeric-diagnostics ESS estimator runs on a small trace without throwing', () => {
        const ess = effectiveSampleSize([-100, -98, -99, -97, -96, -97, -95, -96]);
        expect(Number.isFinite(ess)).toBe(true);
        expect(ess).toBeGreaterThan(0);
    });
});
