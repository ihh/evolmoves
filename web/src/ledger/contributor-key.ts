/**
 * The browser's persistent CONTRIBUTOR identity for the crowdsourcing ledger: a throwaway Ed25519 key
 * kept in localStorage (`ts/ledger/identity`).  Correctness needs no persistent key — this only lets a
 * volunteer's contributions accrue under one public label (rank) across sessions on this device.  A
 * "home" key can later claim several device keys by cross-signing (`ts/ledger/block` `signKeyClaim`).
 */
import { generateIdentity, identityFromSecret, toHex, type LedgerIdentity } from '../../../ts/ledger/identity';

const LS_KEY = 'evolbrew.contributorKey.v1';

let cached: LedgerIdentity | null = null;

function safeLocalStorage(): Storage | null {
    try { return typeof localStorage !== 'undefined' ? localStorage : null; } catch { return null; }
}

/** Load this device's contributor identity, creating + persisting one on first use.  Falls back to an
 *  in-memory key when localStorage is unavailable (private mode / SSR). */
export function loadOrCreateContributorKey(): LedgerIdentity {
    if (cached) return cached;
    const ls = safeLocalStorage();
    const stored = ls?.getItem(LS_KEY);
    if (stored) {
        try { cached = identityFromSecret(stored); return cached; } catch { /* corrupt — regenerate below */ }
    }
    cached = generateIdentity();
    try { ls?.setItem(LS_KEY, toHex(cached.secretKey)); } catch { /* quota / private mode — stay in-memory */ }
    return cached;
}

/** The device contributor's public key (hex) — the rank label. */
export function contributorPublicKeyHex(): string {
    return toHex(loadOrCreateContributorKey().publicKey);
}

/** A short, human-readable form of a hex public key (e.g. "a1b2c3…9f0e"). */
export function shortKey(hex: string): string {
    return hex.length <= 12 ? hex : `${hex.slice(0, 6)}…${hex.slice(-4)}`;
}

/** Replace the device identity with a fresh throwaway key (abandons the old one's accrued rank). */
export function resetContributorKey(): LedgerIdentity {
    cached = generateIdentity();
    try { safeLocalStorage()?.setItem(LS_KEY, toHex(cached.secretKey)); } catch { /* stay in-memory */ }
    return cached;
}

/**
 * Export (back up) this device's SECRET key as 64-char hex — the 32-byte Ed25519 secret that IS the
 * contributor identity.  Anyone holding it can post as this contributor and claim its rank, so it must be
 * revealed only on an explicit user action and never logged.  {@link importContributorKeyHex} reconstructs
 * the identical identity from this string on another machine.
 */
export function exportContributorKeyHex(): string {
    return toHex(loadOrCreateContributorKey().secretKey);
}

/**
 * Adopt (import) an identity from a 64-char hex secret key produced by {@link exportContributorKeyHex},
 * REPLACING the current device key.  Validates the input is a well-formed 32-byte hex secret, reconstructs
 * the Ed25519 identity from it (deriving + checking the public key), and persists it.  Returns `{ok:false,
 * reason}` on malformed input without touching the stored key.
 */
export function importContributorKeyHex(hex: string): { ok: boolean; reason?: string } {
    const trimmed = (hex ?? '').trim().toLowerCase();
    if (trimmed === '') return { ok: false, reason: 'Paste a key first.' };
    if (!/^[0-9a-f]+$/.test(trimmed)) return { ok: false, reason: 'Not a hex key (expected 0-9 / a-f characters only).' };
    if (trimmed.length !== 64) return { ok: false, reason: `A secret key is 64 hex characters (32 bytes); got ${trimmed.length}.` };
    let id: LedgerIdentity;
    try {
        id = identityFromSecret(trimmed);
        if (id.publicKey.length !== 32) return { ok: false, reason: 'Key did not derive a valid public key.' };
    } catch (e) {
        return { ok: false, reason: `Invalid Ed25519 secret key: ${(e as Error).message}` };
    }
    cached = id;
    try { safeLocalStorage()?.setItem(LS_KEY, toHex(id.secretKey)); } catch { /* stay in-memory */ }
    return { ok: true };
}
