/**
 * checkpoint-store-split.test.ts — pins the fs-free split of the checkpoint-store
 * abstraction (EvolBrew Phase-2 bundling fix): the `CheckpointStore` interface + the
 * in-memory adapter live in `checkpoint-store-memory.ts` (NO `import 'fs'`), and
 * `checkpoint-store.ts` re-exports them so every existing Node caller keeps ONE import
 * site.  A browser/Worker bundle imports the fs-free module directly; this test proves
 * the two import paths resolve to the same `memoryCheckpointStore` and that it still
 * round-trips a snapshot.
 */
import { memoryCheckpointStore as fromMain } from '../checkpoint-store';
import { memoryCheckpointStore as fromMemory } from '../checkpoint-store-memory';

describe('checkpoint-store fs-free split', () => {
    it('re-exports the SAME memoryCheckpointStore from both modules', () => {
        expect(fromMain).toBe(fromMemory);
    });

    it('memoryCheckpointStore round-trips a snapshot (save then load)', () => {
        const store = fromMemory();
        expect(store.load()).toBeNull();                 // empty before first save
        const snap = { iter: 42, extra: { 'indel.rates': [0.01, 0.011, 0.5] } };
        store.save(snap);
        expect(JSON.parse(store.load()!)).toEqual(snap); // stored as JSON string
        store.save({ iter: 7 });                          // overwrites
        expect(JSON.parse(store.load()!)).toEqual({ iter: 7 });
    });
});
