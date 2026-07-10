/**
 * The browser contributor-key wrapper (localStorage-persisted Ed25519 ledger identity).
 */
import {
    loadOrCreateContributorKey, contributorPublicKeyHex, resetContributorKey, shortKey,
    exportContributorKeyHex, importContributorKeyHex,
} from '../ledger/contributor-key';
import { identityFromSecret, toHex, signBytes } from '../../../ts/ledger/identity';

let store: Map<string, string>;
beforeEach(() => {
    store = new Map<string, string>();
    (globalThis as unknown as { localStorage: Storage }).localStorage = {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => { store.set(k, v); },
        removeItem: (k: string) => { store.delete(k); },
        clear: () => store.clear(),
        key: (i: number) => [...store.keys()][i] ?? null,
        get length() { return store.size; },
    } as Storage;
    resetContributorKey();   // fresh key into the fresh mock (defeats the module-level cache across tests)
});

test('produces a stable 64-hex public key and persists a loadable secret', () => {
    const pub = contributorPublicKeyHex();
    expect(pub).toMatch(/^[0-9a-f]{64}$/);
    expect(contributorPublicKeyHex()).toBe(pub);                       // stable (cached)
    expect(loadOrCreateContributorKey().publicKey.length).toBe(32);
    // exactly one persisted entry, and the persisted SECRET round-trips to the SAME public key
    expect(store.size).toBe(1);
    const secretHex = [...store.values()][0];
    expect(secretHex).toMatch(/^[0-9a-f]{64}$/);
    expect(toHex(identityFromSecret(secretHex).publicKey)).toBe(pub);
});

test('reset generates a new key and re-persists it', () => {
    const before = contributorPublicKeyHex();
    const beforeSecret = [...store.values()][0];
    const after = toHex(resetContributorKey().publicKey);
    expect(after).not.toBe(before);
    expect(contributorPublicKeyHex()).toBe(after);                     // cache updated
    expect([...store.values()][0]).not.toBe(beforeSecret);             // persisted secret replaced
});

test('shortKey abbreviates long hex, passes short strings through', () => {
    expect(shortKey('a'.repeat(64))).toBe('aaaaaa…aaaa');
    expect(shortKey('abcd')).toBe('abcd');
});

test('export → import round-trips to the SAME identity (same pubkey, signs identically)', () => {
    const origPub = contributorPublicKeyHex();
    const backup = exportContributorKeyHex();
    expect(backup).toMatch(/^[0-9a-f]{64}$/);

    // Sign a message under the original identity, then throw the identity away.
    const msg = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const origSig = toHex(signBytes(loadOrCreateContributorKey(), msg));
    const erasedPub = toHex(resetContributorKey().publicKey);
    expect(erasedPub).not.toBe(origPub);                               // genuinely a different key now

    // Import the backup: identity is restored (same pubkey, same signature over the same message).
    const res = importContributorKeyHex(backup);
    expect(res.ok).toBe(true);
    expect(contributorPublicKeyHex()).toBe(origPub);
    expect(toHex(signBytes(loadOrCreateContributorKey(), msg))).toBe(origSig);
    expect([...store.values()][0]).toBe(backup);                       // persisted secret is the imported one
});

test('import tolerates surrounding whitespace and uppercase hex', () => {
    const backup = exportContributorKeyHex();
    const pub = contributorPublicKeyHex();
    resetContributorKey();
    const res = importContributorKeyHex(`  \n${backup.toUpperCase()}\t `);
    expect(res.ok).toBe(true);
    expect(contributorPublicKeyHex()).toBe(pub);
});

test('import rejects malformed input without disturbing the current key', () => {
    const before = contributorPublicKeyHex();
    const beforeSecret = [...store.values()][0];
    for (const bad of ['', '   ', 'not-hex-!!', 'abcd', 'a'.repeat(63), 'a'.repeat(66), 'g'.repeat(64)]) {
        const res = importContributorKeyHex(bad);
        expect(res.ok).toBe(false);
        expect(typeof res.reason).toBe('string');
    }
    // current key is untouched by every rejected attempt
    expect(contributorPublicKeyHex()).toBe(before);
    expect([...store.values()][0]).toBe(beforeSecret);
});

test('new key (reset) produces a DIFFERENT identity than export captured', () => {
    const backup = exportContributorKeyHex();
    const newPub = toHex(resetContributorKey().publicKey);
    expect(toHex(identityFromSecret(backup).publicKey)).not.toBe(newPub);
    expect(exportContributorKeyHex()).not.toBe(backup);                // the stored secret really changed
});
