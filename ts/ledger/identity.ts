/**
 * Ledger identity — throwaway Ed25519 keypairs for the EvolBrew crowdsourcing ledger.
 *
 * A key is just 32 random bytes; pure JS (`@noble/curves`), so it works in the browser, a Web Worker,
 * Node, AND iOS WebKit with no native/WASM dependency.  There is no PKI (no CA / trust root / revocation):
 * a key is a self-made label attached to already-verifiable claims, not an authentication against a root.
 *
 * Correctness needs NO persistent identity — an anonymous throwaway key's block is just as verifiable.
 * Only rank/reputation wants continuity, and that is opt-in: a persistent "home" key can CLAIM ephemeral
 * keys by cross-signing (see {@link signKeyClaim} in `./block`) so their contributions merge under one
 * rank.  See `doc/archive/evolbrew-roadmap.md` "Verifiable crowdsourcing ledger".
 */
import { ed25519 } from '@noble/curves/ed25519.js';
import { bytesToHex, hexToBytes } from '@noble/hashes/utils.js';

export interface LedgerIdentity {
    /** 32-byte Ed25519 secret key = the identity.  Keep private (localStorage on the client). */
    secretKey: Uint8Array;
    /** 32-byte Ed25519 public key = the public label / rank identity. */
    publicKey: Uint8Array;
}

/** Generate a fresh throwaway identity (32 CSPRNG bytes + its derived public key). */
export function generateIdentity(): LedgerIdentity {
    const secretKey = ed25519.utils.randomSecretKey();
    return { secretKey, publicKey: ed25519.getPublicKey(secretKey) };
}

/** Reconstruct an identity from a stored 32-byte secret key (raw bytes or hex). */
export function identityFromSecret(secret: Uint8Array | string): LedgerIdentity {
    const secretKey = typeof secret === 'string' ? hexToBytes(secret) : secret;
    if (secretKey.length !== 32) throw new Error(`ledger secret key must be 32 bytes, got ${secretKey.length}`);
    return { secretKey, publicKey: ed25519.getPublicKey(secretKey) };
}

/** 64-byte Ed25519 signature over `message` (typically a 32-byte digest). */
export function signBytes(id: LedgerIdentity, message: Uint8Array): Uint8Array {
    return ed25519.sign(message, id.secretKey);
}

/** Verify a 64-byte Ed25519 `signature` by `publicKey` over `message`.  Never throws — returns false on
 *  any malformed input. */
export function verifyBytes(publicKey: Uint8Array, signature: Uint8Array, message: Uint8Array): boolean {
    try { return ed25519.verify(signature, message, publicKey); } catch { return false; }
}

export { bytesToHex as toHex, hexToBytes as fromHex };
