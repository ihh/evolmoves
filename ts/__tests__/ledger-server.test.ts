/**
 * ledger HTTP shell (ts/ledger/server.ts) — boots the zero-dep node:http server over an InMemoryStore and
 * routes a real request cycle (health → submit manifest → post block → leaderboard), confirming the thin
 * shell wires each route to its pure handler and serialises JSON both ways.
 */
import type { AddressInfo } from 'node:net';
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { createLedgerServer, anchorsFromEnv } from '../ledger/server';
import { InMemoryStore } from '../ledger/storage';
import { generateIdentity, signBytes, toHex } from '../ledger/identity';
import { signBlock, type BlockClaim } from '../ledger/block';

describe('ledger HTTP server (thin shell)', () => {
    it('routes health → manifest → block → leaderboard end-to-end', async () => {
        const server = createLedgerServer(new InMemoryStore(), { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 } });
        await new Promise<void>((r) => server.listen(0, r));
        const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
        try {
            expect(await (await fetch(`${base}/health`)).json()).toEqual({ ok: true });

            const owner = generateIdentity(), MID = 'aa'.repeat(32);
            const man = await (await fetch(`${base}/manifest`, {
                method: 'POST',
                body: JSON.stringify({ manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: toHex(signBytes(owner, utf8ToBytes(MID))), epochSize: 1000 }),
            })).json();
            expect(man.ok).toBe(true);

            const a = generateIdentity();
            const claim: BlockClaim = { chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01', steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64' };
            const blk = await (await fetch(`${base}/block`, { method: 'POST', body: JSON.stringify(signBlock(a, claim)) })).json();
            expect(blk.status).toBe('discovery');

            const lb = await (await fetch(`${base}/leaderboard`)).json();
            expect(lb.map((r: { signerId: string }) => r.signerId)).toContain(toHex(a.publicKey));

            // a bad signature is rejected with 400
            const badRes = await fetch(`${base}/block`, { method: 'POST', body: JSON.stringify({ ...signBlock(a, claim), signature: '00'.repeat(64) }) });
            expect(badRes.status).toBe(400);
        } finally {
            await new Promise<void>((r) => server.close(() => r()));
        }
    });

    it('anchorsFromEnv parses the maintainer/verified-id set', () => {
        const m = anchorsFromEnv('key1:3, key2:1, key3');
        expect(m.get('key1')).toBe(3);
        expect(m.get('key2')).toBe(1);
        expect(m.get('key3')).toBe(1);      // default weight
        expect(anchorsFromEnv(undefined).size).toBe(0);
    });
});
