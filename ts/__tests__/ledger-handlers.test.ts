/**
 * ledger server handlers (doc/plans/ledger-server.md §5) over the in-memory StoragePort: manifest signature
 * check, postBlock discovery/confirmation/anti-poaching + rejection paths, the earliest-under-confirmed
 * prefer-short scheduler, the reputation recompute + leaderboard (a veteran-confirmed discoverer outranks a
 * lone poster), and the mutual key-claim endpoint.
 */
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { InMemoryStore } from '../ledger/storage';
import { submitManifest, postBlock, postKeyClaim, getWork, recomputeReputation, getLeaderboard, getData, getBoard } from '../ledger/ledger-handlers';
import { generateIdentity, signBytes, toHex, type LedgerIdentity } from '../ledger/identity';
import { signBlock, signKeyClaim, blockId, type BlockClaim } from '../ledger/block';

const MID = 'aa'.repeat(32);
const ownerSigHex = (id: LedgerIdentity, mid = MID) => toHex(signBytes(id, utf8ToBytes(mid)));
async function withManifest(store: InMemoryStore, owner: LedgerIdentity) {
    await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSigHex(owner), epochSize: 1000 }, 0);
}
const mkClaim = (over: Partial<BlockClaim> = {}): BlockClaim => ({
    chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01',
    steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64', ...over,
});

describe('ledger handlers', () => {
    it('submitManifest verifies the owner signature (accept good, reject wrong signer)', async () => {
        const store = new InMemoryStore(), owner = generateIdentity();
        expect((await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSigHex(owner), epochSize: 1000 }, 0)).ok).toBe(true);
        const impostor = generateIdentity();
        expect((await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSigHex(impostor), epochSize: 1000 }, 0)).ok).toBe(false);
    });

    it('postBlock: discovery then confirmation; first-poster preserved (anti-poaching)', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const alice = generateIdentity(), bob = generateIdentity(), claim = mkClaim();
        expect((await postBlock(store, signBlock(alice, claim), 100)).status).toBe('discovery');
        expect((await postBlock(store, signBlock(bob, claim), 200)).status).toBe('confirmation');  // identical block
        const rec = (await store.getBlock(blockId(claim)))!;
        expect(rec.firstPoster).toBe(toHex(alice.publicKey));                    // alice keeps discovery credit
        expect(rec.confirmers.map((c) => c.signer)).toEqual([toHex(bob.publicKey)]);
    });

    it('postBlock rejects a tampered signature, an unknown manifest, and an orphan', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const a = generateIdentity();
        expect((await postBlock(store, { ...signBlock(a, mkClaim()), signature: '00'.repeat(64) }, 0)).status).toBe('rejected');
        expect((await postBlock(store, signBlock(a, mkClaim({ manifestHash: 'cc'.repeat(32) })), 0)).status).toBe('rejected');
        expect((await postBlock(store, signBlock(a, mkClaim({ height: 1, prevStateHash: '99'.repeat(32) })), 0)).status).toBe('rejected');
    });

    it('getWork serves the earliest under-confirmed block, then extends once confirmed', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const a = generateIdentity();
        await postBlock(store, signBlock(a, mkClaim({ chainId: 's1', height: 0 })), 0);
        const w1 = await getWork(store, MID, { threshold: 1, cooldownMs: 0 }, 1000);
        expect(w1).toMatchObject({ task: 'confirm', height: 0 });
        await store.putReputations([{ signerId: toHex(a.publicKey), reputation: 5, updatedAt: 0 }]);
        const w2 = await getWork(store, MID, { threshold: 1, cooldownMs: 0 }, 1000);
        expect(w2).toMatchObject({ task: 'extend', height: 1 });
    });

    it('recompute + leaderboard: a veteran-confirmed discoverer outranks a lone poster', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const veteran = generateIdentity(), newbie = generateIdentity(), lone = generateIdentity();
        await postBlock(store, signBlock(newbie, mkClaim({ chainId: 's1' })), 0);         // newbie discovers
        await postBlock(store, signBlock(veteran, mkClaim({ chainId: 's1' })), 1);        // veteran confirms ⇒ endorses newbie
        await postBlock(store, signBlock(lone, mkClaim({ chainId: 's2' })), 2);           // lone, unconfirmed
        await recomputeReputation(store, new Map([[toHex(veteran.publicKey), 1]]), 3);
        const lb = await getLeaderboard(store);
        const rep = (id: LedgerIdentity) => lb.find((r) => r.signerId === toHex(id.publicKey))!.reputation;
        expect(rep(newbie)).toBeGreaterThan(rep(lone));
    });

    it('capability URLs: data token opens data only, board token opens board only, no cross-access + no token leak', async () => {
        const store = new InMemoryStore(), owner = generateIdentity();
        const res = await submitManifest(store, { manifest: 'SEQUENCES', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSigHex(owner), epochSize: 1000 }, 0);
        expect(res.dataUrl).toMatch(/^\/data\/[0-9a-f]+$/);
        expect(res.boardUrl).toMatch(/^\/board\/[0-9a-f]+$/);
        const dataToken = res.dataUrl!.slice('/data/'.length), boardToken = res.boardUrl!.slice('/board/'.length);
        expect(dataToken).not.toBe(boardToken);
        const a = generateIdentity();
        await postBlock(store, signBlock(a, mkClaim()), 0);
        // each token opens ONLY its own surface
        expect((await getData(store, dataToken)).ok).toBe(true);
        expect((await getData(store, boardToken)).ok).toBe(false);
        expect((await getBoard(store, boardToken)).ok).toBe(true);
        expect((await getBoard(store, dataToken)).ok).toBe(false);
        // the board attributes the discovery; the data view never echoes a capability token
        const board = await getBoard(store, boardToken);
        expect(board.contributors!.find((c) => c.signer === toHex(a.publicKey))!.discoveries).toBe(1);
        expect(JSON.stringify(await getData(store, dataToken))).not.toContain(boardToken);
    });

    it('postKeyClaim requires a valid mutual claim', async () => {
        const store = new InMemoryStore(), home = generateIdentity(), dev = generateIdentity();
        expect((await postKeyClaim(store, signKeyClaim(home, dev), 0)).ok).toBe(true);
        expect((await postKeyClaim(store, { ...signKeyClaim(home, dev), ephemeralSignature: '00'.repeat(64) }, 0)).ok).toBe(false);
    });
});
