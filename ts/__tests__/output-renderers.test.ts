/**
 * Trace-averaged OutputType→renderer plumbing (`ts/output-renderers.ts`).  Each renderer turns a
 * per-sample extract list into a TSV, TRACE-AVERAGED: site-quantity rows = #sites with posterior
 * means; node-label per-branch means (branch decoded to parent/child); trajectory a monotone-time
 * (mean, lo, hi) series resampled onto a common grid.  Plus the registry dispatch + null fall-through.
 */
import {
    siteQuantityRenderer, nodeLabelRenderer, trajectoryRenderer, renderReport, OUTPUT_RENDERERS,
    ReportSource, TraceSample,
} from '../output-renderers';
import { makeBranchKey } from '../tree';
import type { History } from '../history';

// A minimal history stub — only `nodeName` is read (by the node-label renderer).
function stubHistory(names?: Map<number, string>): History {
    return { nodeName: names ? { nodeToName: names, nameToNode: new Map() } : { nodeToName: new Map(), nameToNode: new Map() } } as unknown as History;
}
function sample(extract: unknown): TraceSample {
    // The renderers get their data from the extract list, not from the sample; a stub history is fine.
    return { history: stubHistory(), extra: new Map() };
}

describe('siteQuantityRenderer — trace-averaged per-site TSV', () => {
    const src: ReportSource = { outputType: 'site-quantity', name: 'x', label: 'q', extract: () => new Map() };

    it('rows = #distinct sites, each the posterior mean over samples', () => {
        // three sites A,B,C; two samples.  Means: A=(1+3)/2=2, B=(2+2)/2=2, C only in sample 1 ⇒ 5.
        const s1 = new Map([['A', 1], ['B', 2], ['C', 5]]);
        const s2 = new Map([['A', 3], ['B', 2]]);
        const tsv = siteQuantityRenderer.render([s1, s2], src, []);
        const lines = tsv.trimEnd().split('\n');
        expect(lines[0]).toBe('site\tq');
        expect(lines.length).toBe(1 + 3);                       // header + 3 sites
        expect(lines[1]).toBe('0\t2.000000');                   // A, first-seen ⇒ index 0
        expect(lines[2]).toBe('1\t2.000000');                   // B
        expect(lines[3]).toBe('2\t5.000000');                   // C (mean over the 1 sample it appears in)
    });

    it('empty trace ⇒ header only', () => {
        expect(siteQuantityRenderer.render([], src, [])).toBe('site\tq\n');
    });
});

describe('nodeLabelRenderer — trace-averaged per-branch TSV', () => {
    const src: ReportSource = { outputType: 'node-label', name: 'x', label: 'p', extract: () => new Map() };
    const bk12 = makeBranchKey(1, 2), bk03 = makeBranchKey(0, 3);

    it('per-branch mean, decoded to parent/child, sorted; names when present', () => {
        const s1 = new Map<number, number>([[bk12, 0.4], [bk03, 1.0]]);
        const s2 = new Map<number, number>([[bk12, 0.6]]);
        const samples = [{ history: stubHistory(new Map([[0, 'root'], [1, 'p'], [2, 'leaf'], [3, 'x']])), extra: new Map() }];
        const tsv = nodeLabelRenderer.render([s1, s2], src, samples);
        const lines = tsv.trimEnd().split('\n');
        expect(lines[0]).toBe('parent\tchild\tp');
        // sorted by (lo,hi): (0,3) before (1,2)
        expect(lines[1]).toBe('root\tx\t1.000000');             // bk03 mean over 1 sample = 1.0
        expect(lines[2]).toBe('p\tleaf\t0.500000');             // bk12 mean = (0.4+0.6)/2 = 0.5
    });

    it('falls back to node ids when no nodeName', () => {
        const s1 = new Map<number, number>([[bk12, 0.2]]);
        const tsv = nodeLabelRenderer.render([s1], src, [sample(null)]);
        expect(tsv.trimEnd().split('\n')[1]).toBe('1\t2\t0.200000');
    });
});

describe('trajectoryRenderer — trace-averaged (time, mean, lo, hi) series', () => {
    const src: ReportSource = { outputType: 'trajectory', name: 'x', label: 'I', timeLabel: 'age', extract: () => [] };

    it('monotone time, mean between the two series, band brackets the mean', () => {
        // two flat-ish series with DIFFERENT tMax; renderer resamples onto [0,maxTime].
        const a = [{ time: 0, value: 10 }, { time: 1, value: 20 }];
        const b = [{ time: 0, value: 20 }, { time: 2, value: 40 }];
        const tsv = trajectoryRenderer.render([a, b], src, []);
        const lines = tsv.trimEnd().split('\n');
        expect(lines[0]).toBe('age\tI_mean\tI_lo\tI_hi');
        const rows = lines.slice(1).map((l) => l.split('\t').map(Number));
        expect(rows.length).toBeGreaterThan(1);
        // time strictly increasing
        for (let i = 1; i < rows.length; i++) expect(rows[i][0]).toBeGreaterThan(rows[i - 1][0]);
        // at t=0 both series = {10,20} ⇒ mean 15, lo≤mean≤hi
        expect(rows[0][0]).toBeCloseTo(0, 9);
        expect(rows[0][1]).toBeCloseTo(15, 6);
        expect(rows[0][2]).toBeLessThanOrEqual(rows[0][1]);
        expect(rows[0][3]).toBeGreaterThanOrEqual(rows[0][1]);
        // last grid time = maxTime = 2
        expect(rows[rows.length - 1][0]).toBeCloseTo(2, 6);
    });

    it('empty trace ⇒ header only', () => {
        expect(trajectoryRenderer.render([], src, [])).toBe('age\tI_mean\tI_lo\tI_hi\n');
    });

    it('multi-series (per-type): one mean/lo/hi column-triple per named series', () => {
        const msrc: ReportSource = { outputType: 'trajectory', name: 'x', label: 'prevalence', timeLabel: 'age', extract: () => [] };
        // two samples, each carrying TWO series 'europe' + 'asia' (first-appearance column order).
        const s1 = [
            { time: 0, value: 10, series: 'europe' }, { time: 1, value: 20, series: 'europe' },
            { time: 0, value: 100, series: 'asia' }, { time: 1, value: 200, series: 'asia' },
        ];
        const s2 = [
            { time: 0, value: 12, series: 'europe' }, { time: 1, value: 22, series: 'europe' },
            { time: 0, value: 110, series: 'asia' }, { time: 1, value: 210, series: 'asia' },
        ];
        const tsv = trajectoryRenderer.render([s1, s2], msrc, []);
        const lines = tsv.trimEnd().split('\n');
        expect(lines[0]).toBe('age\teurope_mean\teurope_lo\teurope_hi\tasia_mean\tasia_lo\tasia_hi');
        const first = lines[1].split('\t').map(Number);
        expect(first[0]).toBeCloseTo(0, 9);
        expect(first[1]).toBeCloseTo(11, 6);      // europe mean at t=0 = (10+12)/2
        expect(first[4]).toBeCloseTo(105, 6);     // asia mean at t=0 = (100+110)/2
    });
});

describe('OutputType→Renderer registry dispatch', () => {
    it('renderReport routes site-quantity through siteQuantityRenderer', () => {
        const src: ReportSource = {
            outputType: 'site-quantity', name: 'demo', label: 'v',
            extract: () => new Map([['k', 7]]),
        };
        const r = renderReport(src, [sample(null), sample(null)]);
        expect(r).not.toBeNull();
        expect(r!.ext).toBe('tsv');
        expect(r!.content).toContain('site\tv');
        expect(r!.content).toContain('0\t7.000000');
    });

    it('an OutputType with no registered renderer ⇒ null (clean skip)', () => {
        const src: ReportSource = { outputType: 'scalar-posterior', name: 'x', label: 'v', extract: () => new Map() };
        expect(OUTPUT_RENDERERS.has('scalar-posterior')).toBe(false);
        expect(renderReport(src, [])).toBeNull();
    });

    it('the registry covers the {site,node}×{label,quantity} grid + trajectory', () => {
        for (const t of ['site-quantity', 'site-label', 'node-label', 'node-quantity', 'trajectory'] as const) {
            expect(OUTPUT_RENDERERS.has(t)).toBe(true);
        }
    });
});
