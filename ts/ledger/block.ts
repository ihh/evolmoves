/**
 * Ledger block — a signed MCMC state-transition claim for the EvolBrew crowdsourcing ledger.
 *
 * A block asserts that running the MCMC deterministically carries one block to the next:
 * `f(X_b, M, n, S_b) → (X_{b+1}, S_{b+1})`.  Determinism makes this a pure function anyone can re-run and
 * check; the Ed25519 signature adds attribution + non-repudiation (see `doc/plans/evolbrew-roadmap.md`).
 *
 * Every block records its execution **tier** — the tiered-verifiability decision (2026-07-06): a `gpu-f32`
 * mass-tier block carries a *statistical* trust claim (checked by redundancy/quorum/reputation, since
 * WebGPU is not bit-reproducible), while a `wasm-f64` audit-tier block carries a *bit-exact* claim (a
 * re-run reproduces it byte-for-byte).  The tier MUST travel with the block so the two are never conflated.
 *
 * State objects (X, X') are referenced by their canonical HASH (opaque hex here — the state-serialization
 * digest is a separate module); the block signs the hashes for compactness.  `prevStateHash` of block b+1
 * must equal `nextStateHash` of block b (chain linkage).
 */
import { sha256 } from '@noble/hashes/sha2.js';
import { bytesToHex, hexToBytes, utf8ToBytes, concatBytes } from '@noble/hashes/utils.js';
import { type LedgerIdentity, signBytes, verifyBytes } from './identity';

/** Execution tier — governs the trust claim a block carries (see the module doc). */
export type LedgerTier = 'gpu-f32' | 'wasm-f64';

/** The signed content of a block.  All state/model objects are referenced by canonical hash (hex). */
export interface BlockClaim {
    /** = the seed / chain identifier (each seed is an independent parallel chain). */
    chainId: string;
    /** block index in the chain. */
    height: number;
    /** H(M) — the manifest, which pins the kernel-binary hash + tier constraints. */
    manifestHash: string;
    /** H(X_b) — must equal block_{b-1}.nextStateHash (chain linkage). */
    prevStateHash: string;
    /** S_b — RNG state at block start. */
    seedIn: string;
    /** n — MCMC iterations run in this block. */
    steps: number;
    /** H(X_{b+1}). */
    nextStateHash: string;
    /** S_{b+1} — RNG state after the block. */
    seedOut: string;
    /** execution tier (governs whether the trust claim is bit-exact or statistical). */
    tier: LedgerTier;
}

export interface SignedBlock extends BlockClaim {
    /** hex Ed25519 public key of the signer. */
    signer: string;
    /** hex Ed25519 signature over {@link blockDigest}. */
    signature: string;
}

const BLOCK_DOMAIN = 'evolmoves-ledger-block/1';
const KEYCLAIM_DOMAIN = 'evolmoves-ledger-keyclaim/1';

/** Length-prefix a list of strings so no two distinct field vectors can collide, then sha256. */
function digestFields(domain: string, fields: string[]): Uint8Array {
    const parts: Uint8Array[] = [utf8ToBytes(domain)];
    for (const f of fields) {
        const b = utf8ToBytes(f);
        const len = new Uint8Array(4);
        new DataView(len.buffer).setUint32(0, b.length);
        parts.push(len, b);
    }
    return sha256(concatBytes(...parts));
}

/** Canonical 32-byte digest that is hashed + signed for a block (ordered, length-prefixed — no JSON
 *  key-order ambiguity). */
export function blockDigest(claim: BlockClaim): Uint8Array {
    return digestFields(BLOCK_DOMAIN, [
        claim.chainId, String(claim.height), claim.manifestHash, claim.prevStateHash,
        claim.seedIn, String(claim.steps), claim.nextStateHash, claim.seedOut, claim.tier,
    ]);
}

/** A stable content address for a block (its digest as hex) — the ledger dedups + links on this. */
export function blockId(claim: BlockClaim): string {
    return bytesToHex(blockDigest(claim));
}

/** Sign a claim → a SignedBlock. */
export function signBlock(id: LedgerIdentity, claim: BlockClaim): SignedBlock {
    return { ...claim, signer: bytesToHex(id.publicKey), signature: bytesToHex(signBytes(id, blockDigest(claim))) };
}

/** Verify a SignedBlock's SIGNATURE (attribution).  This does NOT re-run the transition — that is the
 *  auditor's separate job (bit-exact for `wasm-f64`; statistical/redundancy for `gpu-f32`). */
export function verifyBlock(block: SignedBlock): boolean {
    const { signer, signature, ...claim } = block;
    try { return verifyBytes(hexToBytes(signer), hexToBytes(signature), blockDigest(claim as BlockClaim)); }
    catch { return false; }
}

/** Do two blocks form a valid parent→child link (same chain, contiguous height, matching state hash)? */
export function linksTo(parent: BlockClaim, child: BlockClaim): boolean {
    return child.chainId === parent.chainId
        && child.height === parent.height + 1
        && child.prevStateHash === parent.nextStateHash;
}

// --- optional identity merge: a "home" key and a device key MUTUALLY cross-sign so ranks merge ---
//
// The claim is MUTUAL (both keys sign the same message): a one-sided home→ephemeral claim would let a home
// key absorb the reputation of a high-rank key it does NOT control, so consolidation requires the claimed
// key to counter-sign ("yes, home owns me").  The leaderboard merges a cluster only when BOTH verify.

export interface KeyClaim {
    /** hex home public key. */ home: string;
    /** hex ephemeral (device) public key, claimed as the same identity. */ ephemeral: string;
    /** hex signature by the HOME key over the claim message. */ homeSignature: string;
    /** hex counter-signature by the EPHEMERAL key over the SAME message. */ ephemeralSignature: string;
}

/** The canonical claim message both keys sign (domain-separated, order = home‖ephemeral). */
function keyClaimMessage(homePub: Uint8Array, ephemeralPub: Uint8Array): Uint8Array {
    return sha256(concatBytes(utf8ToBytes(KEYCLAIM_DOMAIN), homePub, ephemeralPub));
}

/** `home` and `ephemeral` MUTUALLY cross-sign to consolidate their reputation (opt-in rank merge). Both
 *  identities are required — in the two-device flow, {@link homeSignKeyClaim} + {@link counterSignKeyClaim}
 *  build the same claim across devices. */
export function signKeyClaim(home: LedgerIdentity, ephemeral: LedgerIdentity): KeyClaim {
    const msg = keyClaimMessage(home.publicKey, ephemeral.publicKey);
    return {
        home: bytesToHex(home.publicKey), ephemeral: bytesToHex(ephemeral.publicKey),
        homeSignature: bytesToHex(signBytes(home, msg)),
        ephemeralSignature: bytesToHex(signBytes(ephemeral, msg)),
    };
}

/** Two-device step 1: the home key signs, leaving the counter-signature blank for the device to fill. */
export function homeSignKeyClaim(home: LedgerIdentity, ephemeralPublicKey: Uint8Array): Omit<KeyClaim, 'ephemeralSignature'> {
    const msg = keyClaimMessage(home.publicKey, ephemeralPublicKey);
    return { home: bytesToHex(home.publicKey), ephemeral: bytesToHex(ephemeralPublicKey), homeSignature: bytesToHex(signBytes(home, msg)) };
}

/** Two-device step 2: the ephemeral (device) key counter-signs the home-signed partial claim. */
export function counterSignKeyClaim(ephemeral: LedgerIdentity, partial: Omit<KeyClaim, 'ephemeralSignature'>): KeyClaim {
    const msg = keyClaimMessage(hexToBytes(partial.home), ephemeral.publicKey);
    return { ...partial, ephemeralSignature: bytesToHex(signBytes(ephemeral, msg)) };
}

/** Verify BOTH signatures of a mutual key claim (either failing ⇒ reject). */
export function verifyKeyClaim(claim: KeyClaim): boolean {
    try {
        const msg = keyClaimMessage(hexToBytes(claim.home), hexToBytes(claim.ephemeral));
        return verifyBytes(hexToBytes(claim.home), hexToBytes(claim.homeSignature), msg)
            && verifyBytes(hexToBytes(claim.ephemeral), hexToBytes(claim.ephemeralSignature), msg);
    } catch { return false; }
}
