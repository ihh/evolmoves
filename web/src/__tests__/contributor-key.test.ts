/**
 * The browser contributor-key wrapper (localStorage-persisted Ed25519 ledger identity).
 */
import { loadOrCreateContributorKey, contributorPublicKeyHex, resetContributorKey, shortKey } from '../ledger/contributor-key';
import { identityFromSecret, toHex } from '../../../ts/ledger/identity';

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
