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
