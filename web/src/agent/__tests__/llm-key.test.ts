/**
 * llm-key.test — round-trips the pasted-LLM-key store over a localStorage mock: set/get/clear/has,
 * malformed rejection, provider default + persistence, and the security invariant that a cleared key is
 * never returned.  No network, no real localStorage.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import {
    getLlmKey, setLlmKey, clearLlmKey, hasLlmKey, validateLlmKey,
    getLlmProvider, setLlmProvider, DEFAULT_LLM_PROVIDER,
} from '../llm-key';

/** A minimal in-memory localStorage stand-in, installed on globalThis before each test. */
class MockStorage {
    private m = new Map<string, string>();
    getItem(k: string): string | null { return this.m.has(k) ? this.m.get(k)! : null; }
    setItem(k: string, v: string): void { this.m.set(k, String(v)); }
    removeItem(k: string): void { this.m.delete(k); }
    clear(): void { this.m.clear(); }
    get length(): number { return this.m.size; }
    key(i: number): string | null { return [...this.m.keys()][i] ?? null; }
}

beforeEach(() => {
    (globalThis as unknown as { localStorage: MockStorage }).localStorage = new MockStorage();
});

describe('llm-key', () => {
    it.each(['unavailable', 'throws', 'discarded'])('reports failed persistence when storage is %s', (kind) => {
        if (kind === 'unavailable') Reflect.deleteProperty(globalThis, 'localStorage');
        else localStorage.setItem = () => { if (kind === 'throws') throw new Error('quota'); };
        expect(setLlmKey('fake-test-key')).toMatchObject({ ok: false, reason: expect.stringMatching(/storage|save/i) });
        expect(hasLlmKey()).toBe(false);
    });

    it('does not claim a key was cleared when storage refuses removal', () => {
        setLlmKey('fake-test-key');
        localStorage.removeItem = () => { throw new Error('denied'); };
        expect(clearLlmKey()).toMatchObject({ ok: false });
        expect(hasLlmKey()).toBe(true);
    });
    it('set/get/has round-trip over localStorage', () => {
        expect(hasLlmKey()).toBe(false);
        expect(getLlmKey()).toBeNull();

        const res = setLlmKey('sk-test-abc123');
        expect(res.ok).toBe(true);
        expect(getLlmKey()).toBe('sk-test-abc123');
        expect(hasLlmKey()).toBe(true);
    });

    it('trims the key on save', () => {
        setLlmKey('   sk-padded-key   ');
        expect(getLlmKey()).toBe('sk-padded-key');
    });

    it('rejects a malformed (empty / whitespace-only) key with a clear reason and does not store it', () => {
        const empty = setLlmKey('');
        expect(empty.ok).toBe(false);
        expect(empty.reason).toMatch(/empty/i);
        expect(hasLlmKey()).toBe(false);

        const blank = setLlmKey('    ');
        expect(blank.ok).toBe(false);
        expect(hasLlmKey()).toBe(false);
        expect(getLlmKey()).toBeNull();
    });

    it('validateLlmKey accepts a non-empty key and rejects blanks without storing', () => {
        expect(validateLlmKey('anything').ok).toBe(true);
        expect(validateLlmKey('   ').ok).toBe(false);
        // validate must not store
        expect(hasLlmKey()).toBe(false);
    });

    it('clear removes the key — it is never returned after clear', () => {
        setLlmKey('sk-secret');
        expect(hasLlmKey()).toBe(true);

        clearLlmKey();
        expect(hasLlmKey()).toBe(false);
        expect(getLlmKey()).toBeNull();
    });

    it('a failed save does not overwrite an existing stored key', () => {
        setLlmKey('sk-good');
        const bad = setLlmKey('   ');
        expect(bad.ok).toBe(false);
        expect(getLlmKey()).toBe('sk-good');
    });

    it('provider defaults to anthropic and persists a chosen value', () => {
        expect(getLlmProvider()).toBe(DEFAULT_LLM_PROVIDER);
        expect(getLlmProvider()).toBe('anthropic');

        setLlmProvider('openai');
        expect(getLlmProvider()).toBe('openai');
    });

    it('an unrecognized stored provider falls back to the default', () => {
        (globalThis as unknown as { localStorage: MockStorage }).localStorage
            .setItem('evolbrew.llm-provider.v1', 'not-a-provider');
        expect(getLlmProvider()).toBe(DEFAULT_LLM_PROVIDER);
    });
});
