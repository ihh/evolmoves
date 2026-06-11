/**
 * F1.6 foundational unit tests — registry, validator, sidecar TSV loader.
 *
 * Plugin-specific kinds are NOT registered yet (no consumer plugin has
 * landed); these tests use a transient registration via the public
 * `registerLeafAnnotationKind` API, then clean up by mutating the
 * registry directly.  When plugins land, their kinds belong in the
 * static `LEAF_ANNOTATION_SPECS` declaration and these tests use
 * those names directly.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {
    LEAF_ANNOTATION_SPECS,
    registerLeafAnnotationKind,
    validateLeafAnnotations,
    loadLeafAnnotationsTSV,
    mergeLeafAnnotations,
} from '../leaf-annotations';
import { History } from '../history';
import { Node } from '../tree';
import { NodeNameMap } from '../sequence';

function makeStubHistory(annotations?: Map<string, Map<Node, unknown>>): History {
    return {
        pairwise: new Map(),
        tree: new Set(),
        branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() } as NodeNameMap,
        seqs: new Map(),
        seqLen: new Map(),
        leafAnnotations: annotations,
    } as any;
}

describe('F1.6 leaf-annotations — registry + validator', () => {
    const TEST_KIND = '__test_string_kind__';
    const TEST_NUM_KIND = '__test_number_kind__';
    const TEST_REQUIRED_KIND = '__test_required_kind__';

    beforeAll(() => {
        registerLeafAnnotationKind(TEST_KIND, {
            valueType: 'string',
            doc: 'test kind for string values',
        });
        registerLeafAnnotationKind(TEST_NUM_KIND, {
            valueType: 'number',
            doc: 'test kind for number values',
        });
        registerLeafAnnotationKind(TEST_REQUIRED_KIND, {
            valueType: 'string',
            doc: 'test kind: required per-leaf',
            requiredPerLeaf: true,
        });
    });

    afterAll(() => {
        delete LEAF_ANNOTATION_SPECS[TEST_KIND];
        delete LEAF_ANNOTATION_SPECS[TEST_NUM_KIND];
        delete LEAF_ANNOTATION_SPECS[TEST_REQUIRED_KIND];
    });

    test('register twice throws', () => {
        expect(() => registerLeafAnnotationKind(TEST_KIND, { valueType: 'string', doc: 'redup' }))
            .toThrow(/already registered/);
    });

    test('validate accepts well-formed annotations', () => {
        const leaves = new Set<Node>([1, 2, 3]);
        const h = makeStubHistory(new Map([
            [TEST_KIND, new Map<Node, unknown>([
                [1, 'Asia'],
                [2, 'Europe'],
            ])],
            [TEST_NUM_KIND, new Map<Node, unknown>([
                [1, 2003.5],
                [2, 2007.0],
                [3, 2010.0],
            ])],
        ]));
        expect(() => validateLeafAnnotations(h, leaves)).not.toThrow();
    });

    test('validate rejects unknown kind name', () => {
        const leaves = new Set<Node>([1]);
        const h = makeStubHistory(new Map([
            ['unknown.kind', new Map<Node, unknown>([[1, 'value']])],
        ]));
        expect(() => validateLeafAnnotations(h, leaves)).toThrow(/Unknown annotation kind/);
    });

    test('validate rejects wrong value type', () => {
        const leaves = new Set<Node>([1]);
        const h = makeStubHistory(new Map([
            [TEST_NUM_KIND, new Map<Node, unknown>([[1, 'not-a-number']])],
        ]));
        expect(() => validateLeafAnnotations(h, leaves)).toThrow(/runtime type 'string'.*'number'/);
    });

    test('validate rejects annotations on non-leaf nodes', () => {
        const leaves = new Set<Node>([1, 2]);
        const h = makeStubHistory(new Map([
            [TEST_KIND, new Map<Node, unknown>([
                [1, 'Asia'],
                [99, 'Mars'],  // node 99 not in leafNodes
            ])],
        ]));
        expect(() => validateLeafAnnotations(h, leaves)).toThrow(/not a leaf/);
    });

    test('validate throws on required-per-leaf kind missing for a leaf', () => {
        const leaves = new Set<Node>([1, 2, 3]);
        const h = makeStubHistory(new Map([
            [TEST_REQUIRED_KIND, new Map<Node, unknown>([
                [1, 'value1'],
                [2, 'value2'],
                // leaf 3 missing
            ])],
        ]));
        expect(() => validateLeafAnnotations(h, leaves)).toThrow(/Required annotation.*missing for leaf/);
    });

    test('validate flags missing-but-required kind when annotations are absent', () => {
        const h = makeStubHistory(undefined);
        // TEST_REQUIRED_KIND is registered as required-per-leaf.
        expect(() => validateLeafAnnotations(h, new Set([1, 2])))
            .toThrow(/required per-leaf but no annotations loaded/);
    });
});

describe('F1.6 leaf-annotations — sidecar TSV loader', () => {
    const TEST_KIND = '__test_tsv_string__';
    const TEST_NUM = '__test_tsv_number__';

    beforeAll(() => {
        registerLeafAnnotationKind(TEST_KIND, {
            valueType: 'string',
            doc: 'tsv-loader test kind (string)',
        });
        registerLeafAnnotationKind(TEST_NUM, {
            valueType: 'number',
            doc: 'tsv-loader test kind (number)',
        });
    });

    afterAll(() => {
        delete LEAF_ANNOTATION_SPECS[TEST_KIND];
        delete LEAF_ANNOTATION_SPECS[TEST_NUM];
    });

    test('loads a simple two-column TSV', () => {
        const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f16-'));
        try {
            const file = path.join(tmp, 'demes.tsv');
            fs.writeFileSync(file, [
                '# header comment ignored',
                'VirusA\tAsia',
                'VirusB\tEurope',
                'VirusC\tNorth America',
                '',
            ].join('\n'));
            const nameToNode = new Map<string, Node>([
                ['VirusA', 1], ['VirusB', 2], ['VirusC', 3],
            ]);
            const out = loadLeafAnnotationsTSV(file, TEST_KIND, nameToNode);
            expect(out.get(1)).toBe('Asia');
            expect(out.get(2)).toBe('Europe');
            expect(out.get(3)).toBe('North America');
        } finally {
            fs.rmSync(tmp, { recursive: true });
        }
    });

    test('parses number values', () => {
        const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f16-'));
        try {
            const file = path.join(tmp, 'dates.tsv');
            fs.writeFileSync(file, 'A\t2003.5\nB\t2007\n');
            const nameToNode = new Map<string, Node>([['A', 1], ['B', 2]]);
            const out = loadLeafAnnotationsTSV(file, TEST_NUM, nameToNode);
            expect(out.get(1)).toBe(2003.5);
            expect(out.get(2)).toBe(2007);
        } finally {
            fs.rmSync(tmp, { recursive: true });
        }
    });

    test('throws on unknown kind', () => {
        const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f16-'));
        try {
            const file = path.join(tmp, 'x.tsv');
            fs.writeFileSync(file, 'A\tvalue\n');
            expect(() => loadLeafAnnotationsTSV(file, 'no.such.kind', new Map([['A', 1]])))
                .toThrow(/not registered/);
        } finally {
            fs.rmSync(tmp, { recursive: true });
        }
    });

    test('throws on taxon not found', () => {
        const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f16-'));
        try {
            const file = path.join(tmp, 'x.tsv');
            fs.writeFileSync(file, 'A\tAsia\nUNKNOWN_TAXON\tEurope\n');
            expect(() => loadLeafAnnotationsTSV(file, TEST_KIND, new Map([['A', 1]])))
                .toThrow(/taxon 'UNKNOWN_TAXON' not found/);
        } finally {
            fs.rmSync(tmp, { recursive: true });
        }
    });

    test('throws on non-numeric value for numeric kind', () => {
        const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f16-'));
        try {
            const file = path.join(tmp, 'x.tsv');
            fs.writeFileSync(file, 'A\tnot-a-number\n');
            expect(() => loadLeafAnnotationsTSV(file, TEST_NUM, new Map([['A', 1]])))
                .toThrow(/is not a number/);
        } finally {
            fs.rmSync(tmp, { recursive: true });
        }
    });
});

describe('F1.6 leaf-annotations — mergeLeafAnnotations precedence', () => {
    test('keeps existing values on conflict (earlier-loaded source wins)', () => {
        const existing = new Map<string, Map<Node, unknown>>([
            ['k', new Map<Node, unknown>([[1, 'A']])],
        ]);
        const incoming = new Map<Node, unknown>([[1, 'B']]);
        const logged: string[] = [];
        const merged = mergeLeafAnnotations(existing, 'k', incoming, (m) => logged.push(m));
        expect(merged.get('k')!.get(1)).toBe('A');
        expect(logged.length).toBe(1);
        expect(logged[0]).toMatch(/conflict.*existing="A".*incoming="B"/);
    });

    test('appends non-conflicting nodes from incoming', () => {
        const existing = new Map<string, Map<Node, unknown>>([
            ['k', new Map<Node, unknown>([[1, 'A']])],
        ]);
        const incoming = new Map<Node, unknown>([[2, 'B']]);
        const merged = mergeLeafAnnotations(existing, 'k', incoming);
        expect(merged.get('k')!.get(1)).toBe('A');
        expect(merged.get('k')!.get(2)).toBe('B');
    });

    test('creates new kind entry when none existed', () => {
        const merged = mergeLeafAnnotations(undefined, 'k', new Map([[1, 'A']]));
        expect(merged.get('k')!.get(1)).toBe('A');
    });
});
