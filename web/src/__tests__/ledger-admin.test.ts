/**
 * The browser ledger ADMIN flow, exercised end-to-end against an IN-PROCESS ledger server (never the live
 * API):
 *   - signing an admin action produces the correct canonical message + POST body (owner-bound, sorted list);
 *   - an owner-authenticated mutation succeeds and the status the view renders reflects it;
 *   - a non-owner / invalid action is REJECTED and the server's reason is surfaced;
 *   - the owned-chains localStorage cache round-trips (what "chains I own" reads).
 */
import type { AddressInfo } from 'node:net';
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { createLedgerServer } from '../../../ts/ledger/server';
import { InMemoryStore } from '../../../ts/ledger/storage';
import { LedgerClient } from '../../../ts/ledger/ledger-client';
import { adminActionMessage } from '../../../ts/ledger/ledger-handlers';
import { generateIdentity, identityFromSecret, signBytes, verifyBytes, toHex, fromHex } from '../../../ts/ledger/identity';
import { LedgerAdminClient, sortedUniqueSigners } from '../ledger/admin-client';
import { loadOrCreateContributorKey, resetContributorKey } from '../ledger/contributor-key';
import { loadOwnedChains, recordOwnedChain, addManualOwnedChain, removeOwnedChain } from '../ledger/owned-chains';

// admin-client + owned-chains + contributor-key reach localStorage; install the same mock the sibling tests use.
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

/** Spin up an in-process ledger and submit a manifest OWNED by `ownerHex` so it can be administered. */
async function ledgerWithOwnedChain(ownerHex: string, ownerSecret: Uint8Array): Promise<{ base: string; manifestId: string; close: () => Promise<void> }> {
    const server = createLedgerServer(new InMemoryStore(), { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 } });
    await new Promise<void>((r) => server.listen(0, r));
    const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    const manifestId = 'ab'.repeat(32);
    const client = new LedgerClient(base);
    const id = identityFromSecret(ownerSecret);
    await client.submitManifest({
        manifest: JSON.stringify({ command: 'mcmc', options: { seed: 1, iterations: 100 } }),
        manifestId, ownerPubkey: ownerHex, ownerSig: toHex(signBytes(id, utf8ToBytes(manifestId))), epochSize: 100,
    });
    return { base, manifestId, close: () => new Promise<void>((r) => server.close(() => r())) };
}

describe('LedgerAdminClient — canonical message + body', () => {
    it('signs the domain-tagged message and POSTs the owner-bound body (sorted, de-duped list)', async () => {
        const owner = loadOrCreateContributorKey();
        const ownerHex = toHex(owner.publicKey);
        const { base, manifestId, close } = await ledgerWithOwnedChain(ownerHex, owner.secretKey);
        // capture every fetch the client makes, delegating to the in-process server.
        const calls: { url: string; body?: unknown }[] = [];
        const spyFetch: typeof fetch = async (input, init) => {
            calls.push({ url: String(input), body: init?.body ? JSON.parse(init.body as string) : undefined });
            return fetch(input as string, init);
        };
        try {
            const admin = new LedgerAdminClient(base, owner, spyFetch);

            // signAction is exactly the domain-tagged canonical message, signed by the owner key.
            const sig = admin.signAction('set-allowlist', manifestId, 'aa,bb');
            expect(verifyBytes(owner.publicKey, fromHex(sig), utf8ToBytes(adminActionMessage('set-allowlist', manifestId, 'aa,bb')))).toBe(true);

            // set-allowlist with unsorted dupes ⇒ the body list AND the signed arg are the canonical sorted-unique set.
            const r = await admin.setAllowlist(manifestId, ['bb', 'aa', 'aa', '  ']);
            expect(r.ok).toBe(true);
            const call = calls.find((c) => c.url.endsWith('/admin/allowlist'))!;
            const body = call.body as { manifestId: string; signers: string[]; ownerSig: string };
            expect(body.manifestId).toBe(manifestId);
            expect(body.signers).toEqual(['aa', 'bb']);                          // sorted + de-duped + trimmed
            const expectMsg = adminActionMessage('set-allowlist', manifestId, 'aa,bb');
            expect(verifyBytes(owner.publicKey, fromHex(body.ownerSig), utf8ToBytes(expectMsg))).toBe(true);
        } finally {
            await close();
        }
    });

    it('sends maxIterations as the body field and String(n) as the signed arg', async () => {
        const owner = loadOrCreateContributorKey();
        const { base, manifestId, close } = await ledgerWithOwnedChain(toHex(owner.publicKey), owner.secretKey);
        const calls: { url: string; body?: unknown }[] = [];
        const spyFetch: typeof fetch = async (input, init) => {
            calls.push({ url: String(input), body: init?.body ? JSON.parse(init.body as string) : undefined });
            return fetch(input as string, init);
        };
        try {
            const admin = new LedgerAdminClient(base, owner, spyFetch);
            const r = await admin.setMaxIterations(manifestId, 5000);
            expect(r.ok).toBe(true);
            const body = calls.find((c) => c.url.endsWith('/admin/max-iterations'))!.body as { maxIterations: number; ownerSig: string };
            expect(body.maxIterations).toBe(5000);
            expect(verifyBytes(owner.publicKey, fromHex(body.ownerSig), utf8ToBytes(adminActionMessage('set-max-iterations', manifestId, '5000')))).toBe(true);
        } finally {
            await close();
        }
    });
});

describe('LedgerAdminClient — owner-auth success updates the rendered status', () => {
    it('close / max-iterations / allowlist land and surface in getChainStatus (what the view reads)', async () => {
        const owner = loadOrCreateContributorKey();
        const { base, manifestId, close } = await ledgerWithOwnedChain(toHex(owner.publicKey), owner.secretKey);
        try {
            const admin = new LedgerAdminClient(base, owner);
            expect((await admin.status(manifestId)).closed).toBe(false);

            expect((await admin.close(manifestId)).ok).toBe(true);
            expect((await admin.status(manifestId)).closed).toBe(true);

            expect((await admin.reopen(manifestId)).ok).toBe(true);
            expect((await admin.status(manifestId)).closed).toBe(false);

            expect((await admin.setMaxIterations(manifestId, 4200)).ok).toBe(true);
            expect((await admin.setAllowlist(manifestId, ['aa', 'bb', 'cc'])).ok).toBe(true);
            expect((await admin.setBanlist(manifestId, ['dd'])).ok).toBe(true);
            const s = await admin.status(manifestId);
            expect(s.maxIterations).toBe(4200);
            expect(s.allowlistSize).toBe(3);
            expect(s.banlistSize).toBe(1);
        } finally {
            await close();
        }
    });
});

describe('LedgerAdminClient — non-owner action is rejected with a reason', () => {
    it('a different identity cannot administer the chain', async () => {
        const owner = loadOrCreateContributorKey();
        const { base, manifestId, close } = await ledgerWithOwnedChain(toHex(owner.publicKey), owner.secretKey);
        try {
            const stranger = generateIdentity();                                 // NOT the manifest's owner
            const admin = new LedgerAdminClient(base, stranger);
            const r = await admin.close(manifestId);
            expect(r.ok).toBe(false);
            expect(r.reason).toMatch(/invalid owner signature/i);
            expect((await admin.status(manifestId)).closed).toBe(false);         // unchanged
        } finally {
            await close();
        }
    });

    it('an unknown manifest surfaces the not-found reason', async () => {
        const owner = loadOrCreateContributorKey();
        const { base, close } = await ledgerWithOwnedChain(toHex(owner.publicKey), owner.secretKey);
        try {
            const admin = new LedgerAdminClient(base, owner);
            const r = await admin.close('ff'.repeat(32));
            expect(r.ok).toBe(false);
            expect(r.reason).toMatch(/unknown manifest/i);
        } finally {
            await close();
        }
    });
});

describe('owned-chains localStorage cache', () => {
    it('records (dedup by manifestId, refreshing URLs), lists most-recent-first, and removes', () => {
        expect(loadOwnedChains()).toEqual([]);
        recordOwnedChain({ manifestId: 'm1', createdAt: 1 });
        recordOwnedChain({ manifestId: 'm2', dataUrl: 'http://x/data/t', createdAt: 2 });
        recordOwnedChain({ manifestId: 'm1', boardUrl: 'http://x/board/t', createdAt: 3 });  // upsert, keeps createdAt
        const chains = loadOwnedChains();
        expect(chains.map((c) => c.manifestId)).toEqual(['m2', 'm1']);            // most-recent first, no dup
        expect(chains.find((c) => c.manifestId === 'm1')!.boardUrl).toBe('http://x/board/t');
        expect(chains.find((c) => c.manifestId === 'm1')!.createdAt).toBe(1);     // earliest kept

        addManualOwnedChain('  m3  ');                                            // trimmed
        expect(loadOwnedChains()[0].manifestId).toBe('m3');
        addManualOwnedChain('m3');                                                // no-op on dup
        expect(loadOwnedChains().filter((c) => c.manifestId === 'm3')).toHaveLength(1);

        removeOwnedChain('m2');
        expect(loadOwnedChains().map((c) => c.manifestId)).toEqual(['m3', 'm1']);
    });
});

describe('sortedUniqueSigners', () => {
    it('trims, drops blanks, de-dupes, and sorts', () => {
        expect(sortedUniqueSigners(['bb', ' aa ', 'aa', '', '  ', 'cc'])).toEqual(['aa', 'bb', 'cc']);
    });
});
