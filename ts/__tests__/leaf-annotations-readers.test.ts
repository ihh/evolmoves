/**
 * F1.6 file-embedded reader unit tests — the per-format readers that turn
 * an input file's per-taxon annotation carrier into the canonical
 * `Map<feature, Map<Node, unknown>>` shape:
 *   - Stockholm `#=GS <name> <feature> <value>` lines,
 *   - Newick `[&key=value]` leaf-node metadata,
 *   - BEAST `<attr name=… value=…/>` + `<date value=…/>` taxon children.
 *
 * The readers CAPTURE every feature value as a RAW TRIMMED STRING
 * (dropping nothing); coercion to number/boolean is DEFERRED to a single
 * `coerceRegisteredAnnotations` pass the CLI runs after all sources are
 * merged and all ad-hoc kinds are registered (so parse order no longer
 * matters).  The readers never throw (validation is deferred to
 * `validateLeafAnnotations`).
 */
import { describe, it, expect } from '@jest/globals';
import {
    LEAF_ANNOTATION_SPECS,
    registerLeafAnnotationKind,
    leafAnnotationsFromStockholmGS,
    leafAnnotationsFromNewickMetadata,
    leafAnnotationsFromBeastTaxa,
    coerceLeafAnnotationValue,
    coerceRegisteredAnnotations,
} from '../leaf-annotations';
import { Node } from '../tree';
import { parseNewickWithMetadata } from '../io/newick-meta';
import { parseBeastXML } from '../io/beast-xml';

describe('F1.6 coerceLeafAnnotationValue', () => {
    const NUM = '__f16_reader_num__';
    beforeAll(() => registerLeafAnnotationKind(NUM, { valueType: 'number', doc: 'reader test (num)' }));
    afterAll(() => { delete LEAF_ANNOTATION_SPECS[NUM]; });

    it('keeps an unregistered feature as a raw trimmed string', () => {
        expect(coerceLeafAnnotationValue('no.such.kind', '  Asia ')).toEqual({ value: 'Asia' });
    });
    it('coerces a registered numeric kind', () => {
        expect(coerceLeafAnnotationValue(NUM, '2003.5')).toEqual({ value: 2003.5 });
    });
    it('returns an error (not a throw) for a bad numeric value', () => {
        const r = coerceLeafAnnotationValue(NUM, 'nope');
        expect('error' in r).toBe(true);
    });
});

describe('F1.6 leafAnnotationsFromStockholmGS', () => {
    const DATE = '__f16_gs_date__';
    beforeAll(() => registerLeafAnnotationKind(DATE, { valueType: 'number', doc: 'gs test (date)' }));
    afterAll(() => { delete LEAF_ANNOTATION_SPECS[DATE]; });

    const nameToNode = new Map<string, Node>([['VirusA', 1], ['VirusB', 2]]);

    it('parses #=GS lines into features keyed by leaf node', () => {
        const stk = [
            '# STOCKHOLM 1.0',
            '#=GF NH (VirusA:0.1,VirusB:0.2);',
            '#=GS VirusA location Asia',
            '#=GS VirusB location Europe',
            'VirusA ACGT',
            'VirusB ACGA',
            '//',
        ].join('\n');
        const out = leafAnnotationsFromStockholmGS(stk, nameToNode);
        expect(out.get('location')!.get(1)).toBe('Asia');
        expect(out.get('location')!.get(2)).toBe('Europe');
    });

    it('preserves multi-word values (value is the rest of the line)', () => {
        const stk = '#=GS VirusA location North America\n';
        const out = leafAnnotationsFromStockholmGS(stk, nameToNode);
        expect(out.get('location')!.get(1)).toBe('North America');
    });

    it('captures values as RAW strings; deferred coercion turns registered numerics into numbers', () => {
        const stk = [
            `#=GS VirusA ${DATE} 2003.5`,
            '#=GS VirusA host bat',
            '',
        ].join('\n');
        const out = leafAnnotationsFromStockholmGS(stk, nameToNode);
        // Reader captures raw strings regardless of registration (order-independence).
        expect(out.get(DATE)!.get(1)).toBe('2003.5');
        expect(out.get('host')!.get(1)).toBe('bat');
        // The deferred single pass coerces the registered-numeric feature (mirrors the CLI).
        coerceRegisteredAnnotations(out);
        expect(out.get(DATE)!.get(1)).toBe(2003.5);   // number now
        expect(out.get('host')!.get(1)).toBe('bat');  // unregistered stays raw
    });

    it('skips #=GS for taxa not in the alignment (never throws)', () => {
        const stk = '#=GS NotInTree location Mars\n#=GS VirusA location Asia\n';
        const out = leafAnnotationsFromStockholmGS(stk, nameToNode);
        expect(out.get('location')!.has(1)).toBe(true);
        expect(out.get('location')!.size).toBe(1);
    });

    it('skips #=GS on INTERNAL node names when a leaf set is supplied (minor a)', () => {
        // nameToNode resolves an internal node name (e.g. from #=GF NH); with a leaf set,
        // its #=GS row must be skipped so the leaf-only validator never sees it.
        const nm = new Map<string, Node>([['VirusA', 1], ['VirusB', 2], ['ancestor', 3]]);
        const leaves = new Set<Node>([1, 2]);   // 3 is internal
        const stk = [
            '#=GS VirusA location Asia',
            '#=GS ancestor location Nowhere',   // internal — must be dropped
            '',
        ].join('\n');
        const out = leafAnnotationsFromStockholmGS(stk, nm, leaves);
        expect(out.get('location')!.has(1)).toBe(true);
        expect(out.get('location')!.has(3)).toBe(false);
        expect(out.get('location')!.size).toBe(1);
    });

    it('returns an empty map when there are no #=GS lines (byte-identical no-op source)', () => {
        const stk = '# STOCKHOLM 1.0\n#=GF NH (VirusA:0.1,VirusB:0.2);\nVirusA ACGT\nVirusB ACGA\n//\n';
        expect(leafAnnotationsFromStockholmGS(stk, nameToNode).size).toBe(0);
    });
});

describe('F1.6 leafAnnotationsFromNewickMetadata', () => {
    it('threads leaf-node [&kind=…] metadata into per-leaf annotations', () => {
        const parsed = parseNewickWithMetadata('((A[&location=us]:0.1,B[&location=uk]:0.2):0.3,C[&location=cn]:0.5);');
        const idA = parsed.nodeNames.indexOf('A');
        const idB = parsed.nodeNames.indexOf('B');
        const idC = parsed.nodeNames.indexOf('C');
        const leaves = new Set<Node>([idA, idB, idC]);
        const out = leafAnnotationsFromNewickMetadata(parsed.nodeMetadata, leaves);
        expect(out.get('location')!.get(idA)).toBe('us');
        expect(out.get('location')!.get(idB)).toBe('uk');
        expect(out.get('location')!.get(idC)).toBe('cn');
    });

    it('ignores metadata on internal (non-leaf) nodes', () => {
        const parsed = parseNewickWithMetadata('((A:0.1,B:0.2)clade[&prob=0.95]:0.3,C:0.5);');
        const idA = parsed.nodeNames.indexOf('A');
        const idB = parsed.nodeNames.indexOf('B');
        const idC = parsed.nodeNames.indexOf('C');
        const leaves = new Set<Node>([idA, idB, idC]);   // clade excluded
        const out = leafAnnotationsFromNewickMetadata(parsed.nodeMetadata, leaves);
        expect(out.has('prob')).toBe(false);
    });

    it('returns an empty map for a plain Newick (no metadata)', () => {
        const parsed = parseNewickWithMetadata('((A:0.1,B:0.2):0.3,C:0.5);');
        const leaves = new Set<Node>(parsed.nodeNames.map((_, i) => i as Node));
        expect(leafAnnotationsFromNewickMetadata(parsed.nodeMetadata, leaves).size).toBe(0);
    });
});

describe('F1.6 leafAnnotationsFromBeastTaxa', () => {
    const XML = `<?xml version="1.0"?>
<beast>
  <taxa id="taxa">
    <taxon id="Human">
      <date value="2003.5"/>
      <attr name="location" value="US"/>
    </taxon>
    <taxon id="Chimp">
      <attr name="location" value="UK"/>
    </taxon>
    <taxon id="Gorilla"/>
  </taxa>
</beast>`;

    it('parses <attr/> and <date/> from taxon children', () => {
        const parsed = parseBeastXML(XML);
        expect(parsed.taxa[0].attrs.get('location')).toBe('US');
        expect(parsed.taxa[1].attrs.get('location')).toBe('UK');
        expect(parsed.taxa[2].attrs.size).toBe(0);
    });

    it('maps <date> under sampling.date and <attr> under its name', () => {
        const parsed = parseBeastXML(XML);
        const nameToNode = new Map<string, Node>([['Human', 10], ['Chimp', 11], ['Gorilla', 12]]);
        const out = leafAnnotationsFromBeastTaxa(parsed.taxa, nameToNode);
        expect(out.get('sampling.date')!.get(10)).toBe(2003.5);
        expect(out.get('location')!.get(10)).toBe('US');
        expect(out.get('location')!.get(11)).toBe('UK');
        expect(out.get('location')!.has(12)).toBe(false);
    });

    it('skips taxa not in the tree', () => {
        const parsed = parseBeastXML(XML);
        const nameToNode = new Map<string, Node>([['Human', 10]]);  // Chimp/Gorilla absent
        const out = leafAnnotationsFromBeastTaxa(parsed.taxa, nameToNode);
        expect(out.get('location')!.size).toBe(1);
        expect(out.get('location')!.get(10)).toBe('US');
    });
});
