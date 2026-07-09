/**
 * The browser "Contribute this run to the ledger" flow, exercised end-to-end against an IN-PROCESS ledger
 * server (never the live API):
 *   - OFF ⇒ no post: {@link ledgerUrlForRun} returns undefined unless contribute is on AND the backend is the
 *     reproducible CPU/WASM tier — so a non-contributing run hands `start()` no URL and posts nothing.
 *   - ON  ⇒ posts + status: {@link postEpochToLedger} submits the manifest (returns capability URLs) and
 *     signs + posts the epoch block (discovery), and {@link applyEpochResult} folds that into the panel status.
 *   - GPU / tier-forcing manifest ⇒ DECLINED without contacting the server (a gpu-f32 run can't join a
 *     wasm-f64 audit chain).
 */
import type { AddressInfo } from 'node:net';
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { createLedgerServer } from '../../../ts/ledger/server';
import { InMemoryStore } from '../../../ts/ledger/storage';
import { LedgerClient } from '../../../ts/ledger/ledger-client';
import { generateIdentity, signBytes, toHex } from '../../../ts/ledger/identity';
import type { BlockClaim } from '../../../ts/ledger/block';
import { ledgerUrlForRun, contributeBackendOk } from '../ledger/config';
import { postEpochToLedger } from '../ledger/post-epoch';
import { initLedgerState, applyEpochResult } from '../ledger/ledger-state';
import { resetContributorKey, contributorPublicKeyHex } from '../ledger/contributor-key';

const MID = 'cc'.repeat(32);
const mkClaim = (o: Partial<BlockClaim> = {}): BlockClaim => ({
    chainId: '42', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01',
    steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64', ...o,
});

// post-epoch reaches localStorage (the contributor key); install a mock like contributor-key.test.ts.
beforeEach(() => {
    const store = new Map<string, string>();
    (globalThis as unknown as { localStorage: Storage }).localStorage = {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => { store.set(k, v); },
        removeItem: (k: string) => { store.delete(k); },
        clear: () => store.clear(),
        key: (i: number) => [...store.keys()][i] ?? null,
        get length() { return store.size; },
    } as Storage;
    resetContributorKey();
});

describe('ledgerUrlForRun — OFF ⇒ no post', () => {
    it('only yields a URL when contribute is on AND the backend is CPU/WASM', () => {
        const base = 'http://ledger.test';
        expect(ledgerUrlForRun(false, 'neither', base)).toBeUndefined();  // toggle off
        expect(ledgerUrlForRun(true, 'both', base)).toBeUndefined();      // GPU backend ⇒ blocked
        expect(ledgerUrlForRun(true, 'felsenstein', base)).toBeUndefined();
        expect(ledgerUrlForRun(true, 'neither', base)).toBe(base);        // the only contributing case
        expect(contributeBackendOk('neither')).toBe(true);
        expect(contributeBackendOk('both')).toBe(false);
    });
});

describe('postEpochToLedger — ON ⇒ posts + status', () => {
    it('submits the manifest (capability URLs) and posts the epoch block as a discovery', async () => {
        const server = createLedgerServer(new InMemoryStore(), { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 } });
        await new Promise<void>((r) => server.listen(0, r));
        const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
        try {
            const manifest = { command: 'mcmc', options: { seed: 42, iterations: 1000 } };
            const res = await postEpochToLedger(base, JSON.stringify(manifest), manifest.options, mkClaim());
            expect(res.declined).toBe(false);
            expect(res.posted).toBe(true);
            expect(res.status).toBe('discovery');
            expect(res.dataUrl).toBe(`${base}/data/${res.dataUrl!.split('/data/')[1]}`);   // absolute, rooted at base
            expect(res.dataUrl).toMatch(/\/data\/[0-9a-f]+$/);
            expect(res.boardUrl).toMatch(/\/board\/[0-9a-f]+$/);

            // The block actually landed on the chain (the DATA capability view reveals it).
            const client = new LedgerClient(base);
            const dataToken = res.dataUrl!.split('/data/')[1];
            const view = await client.getData(dataToken) as { status: number; body: { blocks?: unknown[] } };
            expect(view.status).toBe(200);
            expect(view.body.blocks?.length).toBe(1);

            // Fold it into panel status: contributor id, chain, height, one discovery epoch.
            let ledger = initLedgerState(base, contributorPublicKeyHex());
            ledger = applyEpochResult(ledger, '42', 0, res);
            expect(ledger.chainId).toBe('42');
            expect(ledger.height).toBe(0);
            expect(ledger.epochs).toEqual([{ height: 0, status: 'discovery', posted: true, reason: undefined }]);
            expect(ledger.dataUrl).toBe(res.dataUrl);
            expect(ledger.leaderboardUrl).toBe(`${base}/leaderboard`);
            expect(ledger.error).toBeNull();
        } finally {
            await new Promise<void>((r) => server.close(() => r()));
        }
    });
});

describe('postEpochToLedger — tier-forcing manifest ⇒ DECLINED (never contacts the server)', () => {
    it('declines a gpu-forcing manifest without posting', async () => {
        const store = new InMemoryStore();
        const server = createLedgerServer(store, { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 } });
        await new Promise<void>((r) => server.listen(0, r));
        const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
        try {
            const manifest = { command: 'mcmc', options: { seed: 42, iterations: 1000, gpu: true } };   // gpu = tier-forcing
            const res = await postEpochToLedger(base, JSON.stringify(manifest), manifest.options, mkClaim());
            expect(res.declined).toBe(true);
            expect(res.posted).toBe(false);
            expect(res.status).toBe('declined');
            expect(res.reason).toMatch(/backend/i);
            // Nothing was submitted or posted — the manifest never registered.
            expect(await store.getManifest(MID)).toBeFalsy();
        } finally {
            await new Promise<void>((r) => server.close(() => r()));
        }
    });
});

describe('confirmation edge — a second contributor re-posting the same block confirms it', () => {
    it('a different signer earns a confirmation, folded as posted', async () => {
        const server = createLedgerServer(new InMemoryStore(), { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 } });
        await new Promise<void>((r) => server.listen(0, r));
        const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
        try {
            const manifest = { command: 'mcmc', options: { seed: 42, iterations: 1000 } };
            // First contributor (device key) discovers.
            const first = await postEpochToLedger(base, JSON.stringify(manifest), manifest.options, mkClaim());
            expect(first.status).toBe('discovery');
            // A DIFFERENT owner submits the manifest, and a different signer re-posts the identical block.
            const other = generateIdentity();
            const client = new LedgerClient(base);
            await client.submitManifest({ manifest: JSON.stringify(manifest), manifestId: MID, ownerPubkey: toHex(other.publicKey), ownerSig: toHex(signBytes(other, utf8ToBytes(MID))), epochSize: 1000 });
            const confirm = await client.signAndPostAttestedBlock(mkClaim(), other, undefined, manifest.options);
            expect(confirm.body.status).toBe('confirmation');
        } finally {
            await new Promise<void>((r) => server.close(() => r()));
        }
    });
});
