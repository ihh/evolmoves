/**
 * S2.3a — the {@link FileResolver} host-agnostic input-data seam.
 *
 * The CLI run path reads its uploaded INPUT DATA (model matrix, input alignment,
 * families, mixfrag, dates, leaf-annotation / deme / trait TSVs, run manifest)
 * through an injected `FileResolver` instead of hard-coding `fs`.  On Node the
 * default `fsFileResolver` reads off disk; a browser host injects a
 * `mapFileResolver` over its in-memory upload map.  This test proves the seam is
 * behaviour-identical: the threaded helpers (`loadModel`, `readManifest`,
 * `loadLeafAnnotationsTSV`) produce the SAME result whether backed by `fs` or by
 * an in-memory `Map` of the same fixture bytes — the enabling step before
 * `buildRunFromConfig` (S2.3b) takes the resolver as a parameter.
 *
 * Importing the CLI module is safe: `program.parse` is guarded by JEST_WORKER_ID.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { FileResolver, fsFileResolver, mapFileResolver } from '../io/file-resolver';
import { loadModel, writeManifest, readManifest } from '../cli/evolmoves';
import { loadLeafAnnotationsTSV, registerLeafAnnotationKind, LEAF_ANNOTATION_SPECS } from '../leaf-annotations';
import { Node } from '../tree';

const TEST_DATA = path.resolve(__dirname, '__data__');
const MODEL_FILE = path.join(TEST_DATA, 'lg.json');
const STK_FILE = path.join(TEST_DATA, 'test.stk');

/** Build a `mapFileResolver` whose keys are the exact paths the callers read. */
function uploadMapFor(paths: string[]): FileResolver {
    const files = new Map<string, string>();
    for (const p of paths) files.set(p, fs.readFileSync(p, 'utf-8'));
    return mapFileResolver(files);
}

describe('S2.3a FileResolver seam', () => {
    describe('mapFileResolver', () => {
        it('serves mapped content and matches the fs resolver byte-for-byte', () => {
            const map = uploadMapFor([MODEL_FILE, STK_FILE]);
            expect(map(MODEL_FILE)).toBe(fsFileResolver(MODEL_FILE));
            expect(map(STK_FILE)).toBe(fsFileResolver(STK_FILE));
        });

        it('throws a clear error naming the missing path (and the available keys)', () => {
            const map = mapFileResolver(new Map([['/upload/a.sto', '# STOCKHOLM 1.0\n//\n']]));
            expect(() => map('/upload/missing.json')).toThrow(/no uploaded file for path '\/upload\/missing\.json'/);
            expect(() => map('/upload/missing.json')).toThrow(/\/upload\/a\.sto/);   // lists what IS available
        });
    });

    describe('threaded run-path helpers are backend-agnostic', () => {
        it('loadModel: fs and map resolvers parse identical params + alphabet', () => {
            const map = uploadMapFor([MODEL_FILE]);
            const viaFs = loadModel(MODEL_FILE);                 // default fsFileResolver
            const viaMap = loadModel(MODEL_FILE, map);
            expect(viaMap.alphabet).toEqual(viaFs.alphabet);
            expect(viaMap.params.indel).toEqual(viaFs.params.indel);
            expect(viaMap.params.sub.getEqmProbs()).toEqual(viaFs.params.sub.getEqmProbs());
        });

        it('readManifest: fs and map resolvers parse an identical manifest', () => {
            const p = path.join(os.tmpdir(), `evolmoves-fr-${process.pid}-${process.hrtime.bigint()}.json`);
            writeManifest(
                p,
                { gtr: true, gtrNormalize: true, iterations: '10' },
                { inputAbsPath: '/abs/in.sto', modelAbsPath: '/abs/model.json' },
                { outputAbsPath: null, traceAbsPath: null },
            );
            try {
                const map = uploadMapFor([p]);
                expect(readManifest(p, map)).toEqual(readManifest(p));   // default fsFileResolver
            } finally {
                fs.unlinkSync(p);
            }
        });

        it('loadLeafAnnotationsTSV: fs and map resolvers load an identical annotation map', () => {
            const KIND = 'test.file-resolver.deme';
            registerLeafAnnotationKind(KIND, { valueType: 'string', doc: 'seam test kind' });
            const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fr-'));
            const tsv = path.join(dir, 'demes.tsv');
            fs.writeFileSync(tsv, 'A\tAsia\nB\tEurope\n');
            const nameToNode = new Map<string, Node>([['A', 1], ['B', 2]]);
            try {
                const map = uploadMapFor([tsv]);
                const viaFs = loadLeafAnnotationsTSV(tsv, KIND, nameToNode);           // default fsFileResolver
                const viaMap = loadLeafAnnotationsTSV(tsv, KIND, nameToNode, map);
                expect([...viaMap.entries()]).toEqual([...viaFs.entries()]);
                expect(viaMap.get(1)).toBe('Asia');
            } finally {
                fs.rmSync(dir, { recursive: true });
                delete LEAF_ANNOTATION_SPECS[KIND];
            }
        });
    });
});
