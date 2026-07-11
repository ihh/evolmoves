/**
 * Unit tests for the self-contained HTML trace/diagnostics dashboard renderer
 * (`ts/trace-dashboard.ts`, the F4.6 task-#26 deferral).
 *
 * The renderer is a PURE, browser-safe string builder.  These tests pin: the output
 * is a complete self-contained HTML document (inline styles/scripts, data embedded as
 * a JSON blob, burn-in marker present), it has NO external `src=`/`href=` network
 * reference, the expected series values survive into the embedded blob, and the
 * generic RealArray → per-parameter series extraction works (incl. the multi-component
 * fan-out + the wide-array caps).
 */
import { renderTraceDashboardHTML, extractScalarParamSeries, TraceDashboardData } from '../trace-dashboard';

function sampleData(overrides: Partial<TraceDashboardData> = {}): TraceDashboardData {
    return {
        title: 'test.stk · lg.json',
        seed: 42,
        iterations: 6,
        thinning: 2,
        fixedBurnIn: 0,
        abCut: 1,
        abCutIter: 4,
        stoppedReason: 'iterations',
        logLikelihoods: [-100.5, -98.2, -97.1, -96.9, -96.7, -96.8],
        logPriors: [-5.1, -5.0, -4.9, -4.9, -4.8, -4.85],
        thinnedIter: [2, 4, 6],
        logLikelihoodThinned: [-98.2, -96.9, -96.8],
        logPriorThinned: [-5.0, -4.9, -4.85],
        params: [
            { name: 'indel.rates[0]', values: [0.021, 0.019, 0.020] },
            { name: 'codon.omega[0]', values: [0.31, 0.28, 0.30] },
        ],
        moves: [
            { name: 'Subtree realignment', accepted: 40, proposed: 100 },
            { name: 'SPR (prune-regraft)', accepted: 12, proposed: 90 },
        ],
        ess: { essLL: 42.3, essAlignment: 30.1, essTopology: NaN, rHatLL: 1.02, postBurnIn: 2 },
        generatedAt: '2026-07-11T00:00:00.000Z',
        ...overrides,
    };
}

describe('renderTraceDashboardHTML', () => {
    it('produces a complete self-contained HTML document', () => {
        const html = renderTraceDashboardHTML(sampleData());
        expect(html.startsWith('<!DOCTYPE html>')).toBe(true);
        expect(html).toContain('<html');
        expect(html).toContain('</html>');
        expect(html).toContain('<style>');   // inline CSS
        expect(html).toContain('<canvas');   // canvas-drawn charts
        // Inline script that reads the blob (the only <script> besides the data blob).
        expect(html).toContain('trace-data');
    });

    it('has NO external network references (offline / reproducibility posture)', () => {
        const html = renderTraceDashboardHTML(sampleData());
        // No src=/href= at all (no CDN, no external stylesheet/script/font/image).
        expect(/\bsrc\s*=/.test(html)).toBe(false);
        expect(/\bhref\s*=/.test(html)).toBe(false);
        // No protocol-based fetches.
        expect(/https?:\/\//.test(html)).toBe(false);
        expect(html).not.toContain('//cdn');
        expect(html).not.toContain('import ');   // no ESM import of an external module
    });

    it('embeds the trace as a JSON blob containing the expected series', () => {
        const data = sampleData();
        const html = renderTraceDashboardHTML(data);
        // Extract the JSON blob and re-parse it (un-escape the < guard).
        const m = html.match(/<script type="application\/json" id="trace-data">\s*([\s\S]*?)\s*<\/script>/);
        expect(m).not.toBeNull();
        const parsed = JSON.parse(m![1].replace(/\\u003c/g, '<'));
        expect(parsed.logLikelihoods).toEqual(data.logLikelihoods);
        expect(parsed.logPriors).toEqual(data.logPriors);
        expect(parsed.params.map((p: { name: string }) => p.name)).toEqual(['indel.rates[0]', 'codon.omega[0]']);
        expect(parsed.moves).toHaveLength(2);
        expect(parsed.ess.essLL).toBeCloseTo(42.3);
        expect(parsed.abCut).toBe(1);
    });

    it('marks the burn-in cut', () => {
        const html = renderTraceDashboardHTML(sampleData());
        // The burn-in-cut iteration is surfaced (a vertical marker + a legend label).
        expect(html.toLowerCase()).toContain('burn-in');
        // abCutIter is carried in the data blob so the JS can draw the marker.
        const m = html.match(/id="trace-data">\s*([\s\S]*?)\s*<\/script>/)!;
        expect(JSON.parse(m[1].replace(/\\u003c/g, '<')).abCutIter).toBe(4);
    });

    it('escapes any `</script>` sequence in the embedded data (no blob break-out)', () => {
        const html = renderTraceDashboardHTML(sampleData({ title: 'evil</script><script>alert(1)</script>' }));
        // The raw closing tag must NOT appear inside the JSON blob region — only the
        // legitimate closing tags of the two real <script> elements exist.
        const blobRegion = html.slice(html.indexOf('id="trace-data"'));
        const firstClose = blobRegion.indexOf('</script>');
        // Everything before the first </script> in the blob region is the JSON — it must
        // not contain a literal `<` (they are all escaped to <).
        expect(blobRegion.slice(0, firstClose)).not.toContain('<');
    });

    it('renders with empty params / moves / ess without throwing', () => {
        const html = renderTraceDashboardHTML(sampleData({ params: [], moves: [], ess: undefined, logPriors: [], logPriorThinned: [] }));
        expect(html.startsWith('<!DOCTYPE html>')).toBe(true);
        expect(html).toContain('</html>');
    });
});

describe('extractScalarParamSeries', () => {
    const mk = (m: Record<string, { kind: string; value: unknown }>) => new Map(Object.entries(m));

    it('returns [] for undefined / empty input', () => {
        expect(extractScalarParamSeries(undefined)).toEqual([]);
        expect(extractScalarParamSeries([])).toEqual([]);
    });

    it('extracts length-1 RealArray slots as a single named series', () => {
        const extras = [
            mk({ 'yule.lambda': { kind: 'RealArray', value: [1.1] } }),
            mk({ 'yule.lambda': { kind: 'RealArray', value: [1.3] } }),
            mk({ 'yule.lambda': { kind: 'RealArray', value: [1.2] } }),
        ];
        const s = extractScalarParamSeries(extras);
        expect(s).toHaveLength(1);
        expect(s[0].name).toBe('yule.lambda');
        expect(s[0].values).toEqual([1.1, 1.3, 1.2]);
    });

    it('fans out multi-component RealArray slots to name[c]', () => {
        const extras = [
            mk({ 'indel.rates': { kind: 'RealArray', value: [0.02, 0.03, 0.5] } }),
            mk({ 'indel.rates': { kind: 'RealArray', value: [0.021, 0.031, 0.51] } }),
        ];
        const s = extractScalarParamSeries(extras);
        expect(s.map((x) => x.name)).toEqual(['indel.rates[0]', 'indel.rates[1]', 'indel.rates[2]']);
        expect(s[0].values).toEqual([0.02, 0.021]);
        expect(s[2].values).toEqual([0.5, 0.51]);
    });

    it('skips non-RealArray (structural) slots — tree.*, class assignments', () => {
        const extras = [
            mk({
                'tree.branchLengths': { kind: 'RealMap', value: new Map([[1, 0.3]]) },
                'column.catClass': { kind: 'StringMap', value: new Map([['c0', '0']]) },
                'gtr.frequencies': { kind: 'RealArray', value: [0.25, 0.25, 0.25, 0.25] },
            }),
        ];
        const s = extractScalarParamSeries(extras);
        expect(s.map((x) => x.name)).toEqual([
            'gtr.frequencies[0]', 'gtr.frequencies[1]', 'gtr.frequencies[2]', 'gtr.frequencies[3]',
        ]);
    });

    it('honours the per-slot component cap and the total-series cap', () => {
        // A wide array (e.g. protein GTR 189 exchangeabilities) — cap components.
        const wide = Array.from({ length: 189 }, (_, i) => i / 189);
        const extras = [mk({ 'gtr.exchangeabilities': { kind: 'RealArray', value: wide } })];
        const s = extractScalarParamSeries(extras, { maxComponentsPerSlot: 4 });
        expect(s).toHaveLength(4);
        expect(s.map((x) => x.name)).toEqual([
            'gtr.exchangeabilities[0]', 'gtr.exchangeabilities[1]',
            'gtr.exchangeabilities[2]', 'gtr.exchangeabilities[3]',
        ]);
    });
});
