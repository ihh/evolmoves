/**
 * Ledger block — a signed MCMC state-transition claim for the EvolBrew crowdsourcing ledger.
 *
 * A block asserts that running the MCMC deterministically carries one block to the next:
 * `f(X_b, M, n, S_b) → (X_{b+1}, S_{b+1})`.  Determinism makes this a pure function anyone can re-run and
 * check; the Ed25519 signature adds attribution + non-repudiation (see `doc/archive/evolbrew-roadmap.md`).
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

/**
 * A coarse, privacy-aware fingerprint of the code+platform that produced a block.  Coarse ON PURPOSE — it
 * carries NO unique device identifier (no MAC / serial / hostname), only the categorical facts that group
 * blocks for cross-implementation concordance + forensic bucketing (which OS/engine/GPU class produced what).
 */
export interface PlatformFingerprint {
    /** OS family, e.g. 'darwin' / 'linux' / 'win32' (Node) or `navigator.platform` (browser). */
    os: string;
    /** CPU architecture, e.g. 'arm64' / 'x64' (Node); 'unknown' where the host doesn't expose it (browser). */
    arch: string;
    /** JS engine / host string, e.g. 'node-v20.11.0' (Node) or the browser `navigator.userAgent`. */
    engine: string;
    /** Present only when the block ran on the GPU: the coarse WebGPU adapter class (no unique device id). */
    gpu?: { vendor: string; architecture: string; device: string };
}

/** Provenance of ONE non-standard code component (e.g. a plugin / extension) that took part in the run.
 *  `id` names it; `hash`/`version` pin it when known.  Empty on a plain public build. */
export interface PluginProvenance {
    /** stable identifier of the plugin / extension. */
    id: string;
    /** optional content hash of the plugin code, when the build can compute it. */
    hash?: string;
    /** optional release/version string of the plugin, when known. */
    version?: string;
}

/**
 * The code provenance a block attests — a FORWARD-COMPATIBLE object (not a bare hash), canonicalized by
 * {@link canonicalJson} (sorted keys, recursive), so new optional slots can be added later WITHOUT a flag day:
 * an old verifier canonicalizes whatever keys arrive and still verifies a block carrying an extra field.
 *
 * Only `hash` + `version` are required: a bare hash dead-ends on bespoke/plugin builds, so `version` anchors
 * the code to a release lineage.  The rest are optional slots, populated when known:
 *   - `commit` + `dirty`  — honest public-build provenance (git SHA + a working-tree-modified flag),
 *   - `release`           — was this an official tagged release build,
 *   - `plugins`           — names the non-standard code that took part (see {@link PluginProvenance}).
 */
export interface CodeProvenance {
    /** content hash of the kernel code that produced the transition (`'unknown'` if the build baked none). */
    hash: string;
    /** release lineage the code belongs to (e.g. the package version). */
    version: string;
    /** OPTIONAL git commit SHA of the build. */
    commit?: string;
    /** OPTIONAL: was the working tree modified relative to `commit`. */
    dirty?: boolean;
    /** OPTIONAL: was this an official tagged-release build. */
    release?: boolean;
    /** OPTIONAL: provenance of any non-standard plugins/extensions that took part. */
    plugins?: PluginProvenance[];
}

export interface SignedBlock extends BlockClaim {
    /** hex Ed25519 public key of the signer. */
    signer: string;
    /** hex Ed25519 signature — over {@link blockDigest} for a legacy (bare) block, or over the attestation
     *  digest (see {@link attestDigest}) when this block carries a {@link code} + {@link platform}. */
    signature: string;
    /**
     * OPTIONAL provenance attestation: the forward-compatible {@link CodeProvenance} of the kernel code that
     * produced the transition.  RIDES ALONGSIDE the block — it is SIGNED but deliberately does NOT enter
     * {@link blockId} (see the concordance invariant below).  When present, `platform` is present too and the
     * signature covers the attestation digest.
     */
    code?: CodeProvenance;
    /** OPTIONAL provenance attestation: the coarse platform fingerprint (see {@link PlatformFingerprint}). */
    platform?: PlatformFingerprint;
    /**
     * OPTIONAL anti-spam proof-of-work nonce (see `./antispam`).  Like {@link code}/{@link platform} it rides
     * ALONGSIDE the block: it is NOT part of {@link blockId} (the concordance invariant — the id stays a pure
     * function of the transition) and NOT covered by the signature (it is a throwaway submission token, not a
     * signed claim).  The server checks it against the (blockId, signer) PoW challenge when a difficulty is set.
     */
    powNonce?: string;
}

const BLOCK_DOMAIN = 'evolmoves-ledger-block/1';
const KEYCLAIM_DOMAIN = 'evolmoves-ledger-keyclaim/1';
/** Domain-separated from {@link BLOCK_DOMAIN}: the attestation digest signs the transition's blockId TOGETHER
 *  with the (code, platform) provenance, without those two ever touching the blockId itself. */
const ATTEST_DOMAIN = 'evolmoves-ledger-attest/1';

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

/** A stable content address for a block (its digest as hex) — the ledger dedups + links on this.
 *
 *  THE CONCORDANCE INVARIANT: `blockId` is a function of the TRANSITION alone (the {@link BlockClaim} fields).
 *  It deliberately excludes `code`/`platform` so two honest clients on DIFFERENT machines/builds that
 *  produce the same bit-exact transition get the SAME blockId — "same blockId ⇒ same transition" is what
 *  makes cross-implementation confirmation meaningful.  The provenance attestation rides alongside (signed,
 *  see {@link signBlock}), never inside, the id. */
export function blockId(claim: BlockClaim): string {
    return bytesToHex(blockDigest(claim));
}

/**
 * Deterministic, SORTED-KEY, recursive JSON canonicalization — the forward-compatibility crux of the
 * attestation.  Object keys are emitted in sorted order (recursively, so nested `gpu` / `plugins[]` are
 * canonical too) and `undefined`-valued keys are dropped.  This is what lets the attestation objects
 * ({@link CodeProvenance}, {@link PlatformFingerprint}) GROW without a flag day: a verifier canonicalizes
 * whatever keys arrive rather than a hardcoded field list, so a block carrying a field the verifier has
 * never heard of still round-trips (the new field enters the signed digest transparently on both sides).
 * Insertion order is irrelevant — two objects with the same keys/values digest identically.
 */
export function canonicalJson(value: unknown): string {
    if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
    if (Array.isArray(value)) return '[' + value.map((v) => canonicalJson(v)).join(',') + ']';
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).filter((k) => obj[k] !== undefined).sort();
    return '{' + keys.map((k) => JSON.stringify(k) + ':' + canonicalJson(obj[k])).join(',') + '}';
}

/** The attestation digest: signs the transition's `blockId` TOGETHER with the (code, platform) provenance —
 *  domain-separated from {@link blockDigest}.  Both provenance objects are serialized by {@link canonicalJson}
 *  (sorted-key, so forward-compatible).  Because it binds `blockId` (not the raw claim), the attestation is
 *  anchored to the exact transition without the provenance ever entering the id. */
export function attestDigest(id: string, code: CodeProvenance, platform: PlatformFingerprint): Uint8Array {
    return digestFields(ATTEST_DOMAIN, [id, canonicalJson(code), canonicalJson(platform)]);
}

/** Sign a claim → a SignedBlock.
 *
 *  With no `attest`, this is the LEGACY path: sign {@link blockDigest} exactly as before (bare block).
 *  With `attest`, sign the {@link attestDigest} over `(blockId, canonicalJson(code), canonicalJson(platform))`
 *  and attach the provenance.  Either way {@link blockId} is untouched (the invariant). */
export function signBlock(
    id: LedgerIdentity,
    claim: BlockClaim,
    attest?: { code: CodeProvenance; platform: PlatformFingerprint },
): SignedBlock {
    const signer = bytesToHex(id.publicKey);
    if (attest) {
        const digest = attestDigest(blockId(claim), attest.code, attest.platform);
        return { ...claim, signer, signature: bytesToHex(signBytes(id, digest)), code: attest.code, platform: attest.platform };
    }
    return { ...claim, signer, signature: bytesToHex(signBytes(id, blockDigest(claim))) };
}

/** Verify a SignedBlock's SIGNATURE (attribution).  This does NOT re-run the transition — that is the
 *  auditor's separate job (bit-exact for `wasm-f64`; statistical/redundancy for `gpu-f32`).
 *
 *  An ATTESTED block (carries `code` + `platform`) is verified over the {@link attestDigest}; a bare block
 *  over {@link blockDigest}.  This makes the attestation NON-STRIPPABLE (dropping it flips the verify path so
 *  the signature no longer matches) and TAMPER-PROOF (mutating any field of code/platform changes the digest). */
export function verifyBlock(block: SignedBlock): boolean {
    // `powNonce` is destructured out (like code/platform) so the anti-spam token NEVER enters the signed
    // digest — it rides alongside the block and is checked separately (see `./antispam`).
    const { signer, signature, code, platform, powNonce: _pow, ...claim } = block;
    try {
        const digest = (code !== undefined && platform !== undefined)
            ? attestDigest(blockId(claim as BlockClaim), code, platform)
            : blockDigest(claim as BlockClaim);
        return verifyBytes(hexToBytes(signer), hexToBytes(signature), digest);
    } catch { return false; }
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
