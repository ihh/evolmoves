/**
 * storage.ts — the EvolBrew ledger server's persistence abstraction.  Handlers depend ONLY on this
 * interface, never on a concrete database, so the SQLite impl (now) and a DynamoDB impl (later) are drop-in
 * (doc/archive/ledger-server.md §1, §7).  The interface is deliberately key-access / single-item (no
 * cross-row transactions), which is exactly what makes it lift to DynamoDB.  All methods are async so the
 * (synchronous) in-memory + SQLite stores and the (asynchronous) DynamoDB store share one signature.
 */
import type { SignedBlock, KeyClaim, LedgerTier, PlatformFingerprint, CodeProvenance } from './block';

/** The provenance a single post attests (see `./platform`): which kernel code + platform class produced it.
 *  Retained PER POST so a transition confirmed on several platforms keeps every platform's attestation
 *  (cross-implementation concordance + GPU/OS forensic grouping). */
export interface PostAttestation { code: CodeProvenance; platform: PlatformFingerprint; }

/** A submitted manifest = one crowdsourcing problem (model + data + immutable epoch size N). */
export interface ManifestRecord {
    manifestId: string;                 // H(M, data, N)
    manifest: string;                   // opaque serialised manifest (the server does not parse it)
    ownerPubkey: string;                // hex Ed25519 key that signed it
    ownerSig: string;                   // hex signature over manifestId
    email?: string;                     // optional contact (NOT auth / recovery)
    epochSize: number;                  // N — immutable per manifest
    tier: LedgerTier;                   // execution tier — bit-exact (wasm-f64) vs statistical (gpu-f32); fixed per chain
    createdAt: number;
    // Two unguessable capability tokens (visibility control, no auth server): share the data URL to reveal the
    // sequences + results, the board URL to reveal who contributed — independently (doc/archive/ledger-server.md §2).
    dataToken: string;
    boardToken: string;
    // --- MUTABLE owner policy (NOT part of the signed manifest — doc/proposals/ledger-admin-page.md "Open
    //     questions": the manifest declares WHAT the result is; these declare HOW the chain is operated).
    //     All optional so an un-administered chain round-trips byte-identically (undefined ⇒ absent). Every
    //     mutation is owner-authenticated (see `authOwnerAction` in ledger-handlers.ts) and enforced at
    //     `postBlock` / `getWork`. ---
    /** When true the chain is CLOSED: no further blocks accepted, no work served (frozen for archival). */
    closed?: boolean;
    /** Signer allowlist (hex Ed25519 pubkeys). When present AND non-empty, ONLY these signers may contribute;
     *  empty/absent ⇒ open (anyone may contribute). An ACCESS control on who may post, orthogonal to the
     *  reputation/concordance trust model (which governs which blocks are believed). */
    allowlist?: string[];
    /** Signer banlist (hex Ed25519 pubkeys). A banlisted signer's blocks are ALWAYS rejected (overrides the
     *  allowlist). */
    banlist?: string[];
    /** The scheduler "finished" threshold (in MCMC iterations). When set, no block at `height·epochSize ≥
     *  maxIterations` is accepted and no further extend work is served — the chain has reached its target. */
    maxIterations?: number;
}

/** A block, with its discovery/confirmation bookkeeping.  `firstPoster` is the discoverer (bound at first
 *  post — anti-poaching); `confirmers` are later signers who posted the byte-identical block (concordance). */
export interface BlockRecord {
    block: SignedBlock;
    blockId: string;
    firstPoster: string;                // discoverer (earliest postedAt) — never overwritten
    firstPostedAt: number;
    // The discoverer's own attestation lives on `block` (block.code / block.platform); each CONFIRMER's
    // attestation is retained here per-post, since only the discoverer's SignedBlock is stored in `block`.
    confirmers: { signer: string; postedAt: number; attestation?: PostAttestation }[];
}

export interface KeyClaimRecord { claim: KeyClaim; createdAt: number; }
export interface ReputationRecord { signerId: string; reputation: number; updatedAt: number; }

/** A recorded BURN: a signer caught contributing an invalid/dishonest block forfeits accrued rank (see
 *  `./rank`).  Append-only ledger state; the fraud-proof that JUSTIFIES a burn is the dispute/bisection
 *  protocol (a separate, deferred piece) — this record is only its durable OUTCOME, consumed by the rank
 *  formula (which keys on `signer` alone; `blockId`/`reason` are provenance). */
export interface BurnRecord { signer: string; blockId?: string; reason?: string; at: number; }

/**
 * The persistence port.  A handler receives one of these; it is the ONLY way a handler touches state.
 * Query shapes are chosen so each maps to a single-partition DynamoDB access:
 *  - blocks partition on `manifestId` (list a manifest's blocks / children of a parent),
 *  - manifests / blocks / keyclaims / reputation are keyed items.
 */
export interface StoragePort {
    putManifest(m: ManifestRecord): Promise<void>;
    getManifest(manifestId: string): Promise<ManifestRecord | null>;
    listManifests(): Promise<ManifestRecord[]>;
    /** Resolve a capability token → its manifest + which surface it grants (data vs board). */
    getManifestByToken(token: string): Promise<{ manifest: ManifestRecord; kind: 'data' | 'board' } | null>;

    getBlock(blockId: string): Promise<BlockRecord | null>;
    putBlock(b: BlockRecord): Promise<void>;
    addConfirmer(blockId: string, signer: string, postedAt: number, attestation?: PostAttestation): Promise<void>;
    /** All blocks of a manifest (the scheduler walks chains). */
    listBlocksByManifest(manifestId: string): Promise<BlockRecord[]>;
    /** All blocks across all manifests (the reputation recompute). */
    listAllBlocks(): Promise<BlockRecord[]>;

    putKeyClaim(k: KeyClaimRecord): Promise<void>;
    listKeyClaims(): Promise<KeyClaimRecord[]>;

    getReputation(signerId: string): Promise<number>;
    putReputations(rs: ReputationRecord[]): Promise<void>;

    /** Record a burn (append-only). */
    putBurn(b: BurnRecord): Promise<void>;
    /** All recorded burns (the rank recompute reads these). */
    listBurns(): Promise<BurnRecord[]>;
}

/** In-memory {@link StoragePort} — zero-dependency, for tests + local dev.  A SqliteStore (same interface,
 *  `better-sqlite3`) or DynamoDbStore swaps in without touching a handler. */
export class InMemoryStore implements StoragePort {
    private manifests = new Map<string, ManifestRecord>();
    private blocks = new Map<string, BlockRecord>();
    private keyclaims: KeyClaimRecord[] = [];
    private reputation = new Map<string, number>();
    private burns: BurnRecord[] = [];

    async putManifest(m: ManifestRecord) { this.manifests.set(m.manifestId, m); }
    async getManifest(id: string) { return this.manifests.get(id) ?? null; }
    async listManifests() { return [...this.manifests.values()]; }
    async getManifestByToken(token: string): Promise<{ manifest: ManifestRecord; kind: 'data' | 'board' } | null> {
        for (const m of this.manifests.values()) {
            if (m.dataToken === token) return { manifest: m, kind: 'data' };
            if (m.boardToken === token) return { manifest: m, kind: 'board' };
        }
        return null;
    }

    async getBlock(id: string) { return this.blocks.get(id) ?? null; }
    async putBlock(b: BlockRecord) { this.blocks.set(b.blockId, b); }
    async addConfirmer(id: string, signer: string, postedAt: number, attestation?: PostAttestation) {
        const b = this.blocks.get(id);
        if (b && b.firstPoster !== signer && !b.confirmers.some((c) => c.signer === signer)) {
            b.confirmers.push(attestation ? { signer, postedAt, attestation } : { signer, postedAt });
        }
    }
    async listBlocksByManifest(manifestId: string) {
        return [...this.blocks.values()].filter((b) => b.block.manifestHash === manifestId);
    }
    async listAllBlocks() { return [...this.blocks.values()]; }

    async putKeyClaim(k: KeyClaimRecord) { this.keyclaims.push(k); }
    async listKeyClaims() { return [...this.keyclaims]; }

    async getReputation(signerId: string) { return this.reputation.get(signerId) ?? 0; }
    async putReputations(rs: ReputationRecord[]) { for (const r of rs) this.reputation.set(r.signerId, r.reputation); }

    async putBurn(b: BurnRecord) { this.burns.push(b); }
    async listBurns() { return [...this.burns]; }
}
