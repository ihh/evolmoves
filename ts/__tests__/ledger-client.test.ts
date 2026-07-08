/**
 * LedgerClient ↔ server end-to-end: the host-agnostic client drives a real in-process ledger server over
 * HTTP — submit a manifest, sign + post an epoch block (discovery), a second signer confirms it, the
 * leaderboard reflects the contributor, and the returned data capability URL resolves.  This is the wiring
 * the browser "Run N more" uses: the worker produces the unsigned BlockClaim, the main thread signs + posts.
 */
import type { AddressInfo } from 'node:net';
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { createLedgerServer } from '../ledger/server';
import { InMemoryStore } from '../ledger/storage';
import { LedgerClient } from '../ledger/ledger-client';
import { generateIdentity, signBytes, toHex } from '../ledger/identity';
import { blockId, type BlockClaim } from '../ledger/block';

const MID = 'aa'.repeat(32);
const mkClaim = (o: Partial<BlockClaim> = {}): BlockClaim => ({
    chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01',
    steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64', ...o,
});

describe('LedgerClient ↔ server end-to-end', () => {
    it('submit manifest → sign+post epoch block (discovery, then confirmation) → leaderboard + data URL', async () => {
        const server = createLedgerServer(new InMemoryStore(), { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 } });
        await new Promise<void>((r) => server.listen(0, r));
        const client = new LedgerClient(`http://127.0.0.1:${(server.address() as AddressInfo).port}`);
        try {
            const owner = generateIdentity();
            const sub = await client.submitManifest({ manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: toHex(signBytes(owner, utf8ToBytes(MID))), epochSize: 1000 });
            expect(sub.body.ok).toBe(true);
            expect(sub.body.dataUrl).toMatch(/^\/data\//);

            const contributor = generateIdentity();
            expect((await client.signAndPostBlock(mkClaim(), contributor)).body.status).toBe('discovery');
            expect((await client.signAndPostBlock(mkClaim(), generateIdentity())).body.status).toBe('confirmation');

            const lb = await client.getLeaderboard();
            expect(lb.body.map((r) => r.signerId)).toContain(toHex(contributor.publicKey));

            const dataToken = sub.body.dataUrl!.slice('/data/'.length);
            expect((await client.getData(dataToken)).status).toBe(200);
        } finally {
            await new Promise<void>((r) => server.close(() => r()));
        }
    });

    it('signAndPostAttestedBlock: auto-filled provenance rides through the server, blockId unchanged', async () => {
        const store = new InMemoryStore();
        const server = createLedgerServer(store, { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 } });
        await new Promise<void>((r) => server.listen(0, r));
        const client = new LedgerClient(`http://127.0.0.1:${(server.address() as AddressInfo).port}`);
        try {
            const owner = generateIdentity();
            await client.submitManifest({ manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: toHex(signBytes(owner, utf8ToBytes(MID))), epochSize: 1000 });
            const contributor = generateIdentity();
            const res = await client.signAndPostAttestedBlock(mkClaim(), contributor);
            expect(res.body.status).toBe('discovery');
            // the discoverer's attestation persisted (populated coarse fingerprint), and blockId is the bare id
            const rec = (await store.getBlock(blockId(mkClaim())))!;
            expect(rec.block.code).toBeDefined();
            expect(rec.block.code!.hash.length).toBeGreaterThan(0);   // hash slot filled (build-baked or 'unknown')
            expect(rec.block.code!.version.length).toBeGreaterThan(0); // version slot from package.json / fallback
            expect(rec.block.platform!.engine).toMatch(/^node-/);
        } finally {
            await new Promise<void>((r) => server.close(() => r()));
        }
    });
});
