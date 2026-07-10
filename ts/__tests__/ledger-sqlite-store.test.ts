/**
 * SqliteStore — the production StoragePort.  Proves (a) the pure handlers run against SQLite with no change
 * (the StoragePort abstraction holds) and (b) data survives close/reopen (real persistence, file-backed).
 */
import * as os from 'os';
import * as path from 'path';
import * as fs from 'fs';
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { SqliteStore } from '../ledger/sqlite-store';
import { submitManifest, postBlock, recomputeReputation, getLeaderboard } from '../ledger/ledger-handlers';
import { generateIdentity, signBytes, toHex } from '../ledger/identity';
import { signBlock, type BlockClaim } from '../ledger/block';

const MID = 'aa'.repeat(32);
const mkClaim = (o: Partial<BlockClaim> = {}): BlockClaim => ({
    chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01',
    steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64', ...o,
});
const ownerSig = (id: ReturnType<typeof generateIdentity>) => toHex(signBytes(id, utf8ToBytes(MID)));

describe('SqliteStore', () => {
    it('the pure handlers run against SqliteStore unchanged (veteran lifts newbie)', async () => {
        const store = new SqliteStore(':memory:');
        const owner = generateIdentity(), newbie = generateIdentity(), veteran = generateIdentity();
        await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSig(owner), epochSize: 1000 }, 0);
        expect((await postBlock(store, signBlock(newbie, mkClaim()), 0)).status).toBe('discovery');
        expect((await postBlock(store, signBlock(veteran, mkClaim()), 1)).status).toBe('confirmation');
        await recomputeReputation(store, new Map([[toHex(veteran.publicKey), 1]]), 2);
        const lb = await getLeaderboard(store);
        expect(lb.find((r) => r.signerId === toHex(newbie.publicKey))!.repCpu).toBeGreaterThan(0);
        store.close();
    });

    it('admin owner-policy fields round-trip via the JSON `admin` column (and stay undefined when unset)', async () => {
        const store = new SqliteStore(':memory:');
        const owner = generateIdentity();
        await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSig(owner), epochSize: 1000 }, 0);
        const bare = (await store.getManifest(MID))!;
        expect(bare.closed).toBeUndefined();
        expect(bare.allowlist).toBeUndefined();
        expect(bare.banlist).toBeUndefined();
        expect(bare.maxIterations).toBeUndefined();
        await store.putManifest({ ...bare, closed: true, allowlist: ['aa', 'bb'], banlist: ['cc'], maxIterations: 5000 });
        const admin = (await store.getManifest(MID))!;
        expect(admin.closed).toBe(true);
        expect(admin.allowlist).toEqual(['aa', 'bb']);
        expect(admin.banlist).toEqual(['cc']);
        expect(admin.maxIterations).toBe(5000);
        store.close();
    });

    it('persists across close/reopen (file-backed)', async () => {
        const p = path.join(os.tmpdir(), `ledger-test-${Date.now()}-${Math.random().toString(36).slice(2)}.db`);
        try {
            const owner = generateIdentity(), a = generateIdentity();
            const s1 = new SqliteStore(p);
            await submitManifest(s1, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSig(owner), epochSize: 1000 }, 0);
            await postBlock(s1, signBlock(a, mkClaim()), 5);
            s1.close();

            const s2 = new SqliteStore(p);                       // reopen the same file
            expect(await s2.getManifest(MID)).not.toBeNull();
            const blocks = await s2.listAllBlocks();
            expect(blocks.length).toBe(1);
            expect(blocks[0].firstPoster).toBe(toHex(a.publicKey));
            expect(blocks[0].firstPostedAt).toBe(5);
            s2.close();
        } finally {
            for (const ext of ['', '-wal', '-shm']) { try { fs.unlinkSync(p + ext); } catch { /* best effort */ } }
        }
    });
});
