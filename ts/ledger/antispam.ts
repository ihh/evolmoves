/**
 * antispam.ts — a lightweight submission barrier that bounds invalid-block flooding on the EvolBrew ledger
 * (roadmap `doc/archive/evolbrew-roadmap.md` "Anti-spam on submission — PoW-lite or stake to bound
 * invalid-block flooding"; the Sybil note: "a small submission cost / stake so invalid-block spam is a
 * self-limiting DoS, not free").
 *
 * CHOICE: **PoW-lite (hashcash-style leading-zero-bits)**, not stake.  It is STATELESS and needs NO reputation
 * lookup, so it does not gate zero-rep newcomers out (the anchor bootstrap + concordance already handle Sybil
 * — a stake/min-rank gate would penalise exactly the honest newcomers the anchor is meant to onboard), and it
 * keeps the server reproducibility-agnostic (a pure hash check, no plugin/tier judgement — see the
 * reproducibility-firewall discipline).  A submitter must find a `nonce` such that
 *
 *     H( POW_DOMAIN ‖ blockId ‖ signer ‖ nonce )   has ≥ `difficultyBits` leading zero bits.
 *
 * - **Cheap to verify** — ONE sha256 + a leading-zero-bit count, independent of the difficulty.
 * - **Modestly costly to produce** — ~2^difficultyBits hashes in expectation (an adjustable DoS tax).
 * - **Bound to (blockId, signer)** so the proof is specific to THIS transition AND THIS signer: a nonce cannot
 *   be precomputed for arbitrary content, cannot be reused across distinct blocks (each distinct blockId a
 *   spammer floods needs its own PoW), and cannot be free-ridden by a copier off the feed (a different signer
 *   ⇒ a different challenge).  The nonce rides ALONGSIDE the block (`SignedBlock.powNonce`), never inside the
 *   blockId (which stays a pure function of the transition — the concordance invariant), exactly like the
 *   provenance attestation.
 */
import { sha256 } from '@noble/hashes/sha2.js';
import { utf8ToBytes, concatBytes } from '@noble/hashes/utils.js';

/** Domain-separates the PoW hash from every other ledger digest (block / keyclaim / attest / admin), so a
 *  hash minted for one protocol can never satisfy another. */
const POW_DOMAIN = 'evolmoves-ledger-pow/1';

/** The challenge digest: `sha256(domain ‖ blockId ‖ signer ‖ nonce)` — length-free concatenation is safe here
 *  because the fields are joined by the fixed non-hex `|` separators, so no two distinct field vectors collide
 *  (blockId/signer are hex; nonce is caller-chosen but separated). */
export function powDigest(blockId: string, signer: string, nonce: string): Uint8Array {
    return sha256(concatBytes(utf8ToBytes(`${POW_DOMAIN}|${blockId}|${signer}|`), utf8ToBytes(nonce)));
}

/** Count the leading zero BITS of a byte array (a full zero byte = 8; a leading `0x0f` = 4; stops at the first
 *  set bit).  This is the hashcash difficulty measure. */
export function leadingZeroBits(hash: Uint8Array): number {
    let bits = 0;
    for (const byte of hash) {
        if (byte === 0) { bits += 8; continue; }
        // count leading zeros within this byte, then stop
        for (let mask = 0x80; mask > 0; mask >>= 1) { if (byte & mask) return bits; bits++; }
        return bits;
    }
    return bits;
}

/** Verify a proof-of-work for `(blockId, signer)`.  `difficultyBits <= 0` ⇒ PoW disabled ⇒ always OK
 *  (backward-compatible: a chain with no difficulty accepts a missing/any nonce).  Otherwise the digest must
 *  carry ≥ `difficultyBits` leading zero bits.  A single hash — cheap regardless of difficulty. */
export function verifyProofOfWork(blockId: string, signer: string, nonce: string, difficultyBits: number): boolean {
    if (difficultyBits <= 0) return true;
    return leadingZeroBits(powDigest(blockId, signer, nonce)) >= difficultyBits;
}

/**
 * Find a nonce that satisfies the PoW for `(blockId, signer)` at `difficultyBits` (client-side / test helper).
 * Scans counter nonces `'0','1',…`; expected ~2^difficultyBits hashes.  Returns the nonce string, or throws if
 * `maxTries` is exhausted (guard against an accidentally-huge difficulty in a test).  `difficultyBits <= 0`
 * returns `'0'` immediately (nothing to solve).
 */
export function solveProofOfWork(blockId: string, signer: string, difficultyBits: number, maxTries = 1 << 24): string {
    if (difficultyBits <= 0) return '0';
    for (let i = 0; i < maxTries; i++) {
        const nonce = i.toString(36);
        if (leadingZeroBits(powDigest(blockId, signer, nonce)) >= difficultyBits) return nonce;
    }
    throw new Error(`solveProofOfWork: no nonce within ${maxTries} tries at ${difficultyBits} bits (difficulty too high?)`);
}
