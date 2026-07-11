/**
 * sqlite-store.ts — the production {@link StoragePort} backed by SQLite (better-sqlite3).  Same interface as
 * InMemoryStore, so no handler changes (doc/archive/ledger-server.md §1, §7).  Schema is single-item /
 * key-access with `manifestId`-indexed blocks — deliberately DynamoDB-shaped, so the eventual DynamoDbStore
 * is the same methods over a single table.  better-sqlite3 is synchronous; the async signatures resolve
 * immediately.  This module imports a native addon, so it must NOT enter the browser import closure (server /
 * CLI only).
 */
import Database from 'better-sqlite3';
import type { StoragePort, ManifestRecord, BlockRecord, KeyClaimRecord, ReputationRecord, PostAttestation, BurnRecord } from './storage';
import type { SignedBlock, KeyClaim, LedgerTier } from './block';

interface ManifestRow { manifestId: string; manifest: string; ownerPubkey: string; ownerSig: string; email: string | null; epochSize: number; tier: string; createdAt: number; dataToken: string; boardToken: string; admin: string | null; }
/** The mutable owner-policy admin fields (doc/proposals/ledger-admin-page.md) — serialised into ONE JSON
 *  `admin` column (only the DEFINED keys, so the round-trip matches the InMemory store's `undefined`
 *  semantics field-for-field). */
interface AdminJson { closed?: boolean; allowlist?: string[]; banlist?: string[]; maxIterations?: number; }
interface BlockRow { blockId: string; manifestId: string; block: string; firstPoster: string; firstPostedAt: number; confirmers: string; }
interface KeyClaimRow { claim: string; createdAt: number; }

export class SqliteStore implements StoragePort {
    private db: Database.Database;

    constructor(path = ':memory:') {
        this.db = new Database(path);
        this.db.pragma('journal_mode = WAL');
        this.db.exec(`
            CREATE TABLE IF NOT EXISTS manifests (
                manifestId TEXT PRIMARY KEY, manifest TEXT, ownerPubkey TEXT, ownerSig TEXT,
                email TEXT, epochSize INTEGER, tier TEXT, createdAt INTEGER, dataToken TEXT, boardToken TEXT,
                admin TEXT);
            CREATE INDEX IF NOT EXISTS manifests_data_token ON manifests(dataToken);
            CREATE INDEX IF NOT EXISTS manifests_board_token ON manifests(boardToken);
            CREATE TABLE IF NOT EXISTS blocks (
                blockId TEXT PRIMARY KEY, manifestId TEXT, block TEXT,
                firstPoster TEXT, firstPostedAt INTEGER, confirmers TEXT);
            CREATE INDEX IF NOT EXISTS blocks_by_manifest ON blocks(manifestId);
            CREATE TABLE IF NOT EXISTS keyclaims (id INTEGER PRIMARY KEY AUTOINCREMENT, claim TEXT, createdAt INTEGER);
            CREATE TABLE IF NOT EXISTS reputation (signerId TEXT PRIMARY KEY, reputation REAL, updatedAt INTEGER);
            CREATE TABLE IF NOT EXISTS burns (id INTEGER PRIMARY KEY AUTOINCREMENT, signer TEXT, blockId TEXT, reason TEXT, at INTEGER);
        `);
    }

    /** Release the file handle (tests / graceful shutdown). */
    close(): void { this.db.close(); }

    async putManifest(m: ManifestRecord): Promise<void> {
        this.db.prepare('INSERT OR REPLACE INTO manifests VALUES (@manifestId,@manifest,@ownerPubkey,@ownerSig,@email,@epochSize,@tier,@createdAt,@dataToken,@boardToken,@admin)')
            .run({ ...m, email: m.email ?? null, admin: serialiseAdmin(m) });
    }
    async getManifest(manifestId: string): Promise<ManifestRecord | null> {
        const r = this.db.prepare('SELECT * FROM manifests WHERE manifestId=?').get(manifestId) as ManifestRow | undefined;
        return r ? this.toManifest(r) : null;
    }
    async listManifests(): Promise<ManifestRecord[]> {
        return (this.db.prepare('SELECT * FROM manifests').all() as ManifestRow[]).map((r) => this.toManifest(r));
    }
    async getManifestByToken(token: string): Promise<{ manifest: ManifestRecord; kind: 'data' | 'board' } | null> {
        const r = this.db.prepare('SELECT * FROM manifests WHERE dataToken=? OR boardToken=?').get(token, token) as ManifestRow | undefined;
        if (!r) return null;
        return { manifest: this.toManifest(r), kind: r.dataToken === token ? 'data' : 'board' };
    }

    async getBlock(blockId: string): Promise<BlockRecord | null> {
        const r = this.db.prepare('SELECT * FROM blocks WHERE blockId=?').get(blockId) as BlockRow | undefined;
        return r ? this.toBlock(r) : null;
    }
    async putBlock(b: BlockRecord): Promise<void> {
        this.db.prepare('INSERT OR REPLACE INTO blocks VALUES (@blockId,@manifestId,@block,@firstPoster,@firstPostedAt,@confirmers)')
            .run({ blockId: b.blockId, manifestId: b.block.manifestHash, block: JSON.stringify(b.block), firstPoster: b.firstPoster, firstPostedAt: b.firstPostedAt, confirmers: JSON.stringify(b.confirmers) });
    }
    async addConfirmer(blockId: string, signer: string, postedAt: number, attestation?: PostAttestation): Promise<void> {
        const b = await this.getBlock(blockId);
        if (b && b.firstPoster !== signer && !b.confirmers.some((c) => c.signer === signer)) {
            b.confirmers.push(attestation ? { signer, postedAt, attestation } : { signer, postedAt });
            this.db.prepare('UPDATE blocks SET confirmers=? WHERE blockId=?').run(JSON.stringify(b.confirmers), blockId);
        }
    }
    async listBlocksByManifest(manifestId: string): Promise<BlockRecord[]> {
        return (this.db.prepare('SELECT * FROM blocks WHERE manifestId=?').all(manifestId) as BlockRow[]).map((r) => this.toBlock(r));
    }
    async listAllBlocks(): Promise<BlockRecord[]> {
        return (this.db.prepare('SELECT * FROM blocks').all() as BlockRow[]).map((r) => this.toBlock(r));
    }

    async putKeyClaim(k: KeyClaimRecord): Promise<void> {
        this.db.prepare('INSERT INTO keyclaims (claim, createdAt) VALUES (?,?)').run(JSON.stringify(k.claim), k.createdAt);
    }
    async listKeyClaims(): Promise<KeyClaimRecord[]> {
        return (this.db.prepare('SELECT claim, createdAt FROM keyclaims').all() as KeyClaimRow[])
            .map((r) => ({ claim: JSON.parse(r.claim) as KeyClaim, createdAt: r.createdAt }));
    }

    async getReputation(signerId: string): Promise<number> {
        const r = this.db.prepare('SELECT reputation FROM reputation WHERE signerId=?').get(signerId) as { reputation: number } | undefined;
        return r?.reputation ?? 0;
    }
    async putReputations(rs: ReputationRecord[]): Promise<void> {
        const stmt = this.db.prepare('INSERT OR REPLACE INTO reputation VALUES (@signerId,@reputation,@updatedAt)');
        this.db.transaction((rows: ReputationRecord[]) => { for (const r of rows) stmt.run(r); })(rs);
    }

    async putBurn(b: BurnRecord): Promise<void> {
        this.db.prepare('INSERT INTO burns (signer, blockId, reason, at) VALUES (?,?,?,?)').run(b.signer, b.blockId ?? null, b.reason ?? null, b.at);
    }
    async listBurns(): Promise<BurnRecord[]> {
        return (this.db.prepare('SELECT signer, blockId, reason, at FROM burns').all() as { signer: string; blockId: string | null; reason: string | null; at: number }[])
            .map((r) => ({ signer: r.signer, blockId: r.blockId ?? undefined, reason: r.reason ?? undefined, at: r.at }));
    }

    private toManifest(r: ManifestRow): ManifestRecord {
        const base: ManifestRecord = { manifestId: r.manifestId, manifest: r.manifest, ownerPubkey: r.ownerPubkey, ownerSig: r.ownerSig, email: r.email ?? undefined, epochSize: r.epochSize, tier: r.tier as LedgerTier, createdAt: r.createdAt, dataToken: r.dataToken, boardToken: r.boardToken };
        // Spread ONLY the defined admin keys back on (parsed from the JSON column) so an un-administered
        // manifest round-trips with the fields still `undefined` — field-for-field identical to InMemory.
        return r.admin ? { ...base, ...(JSON.parse(r.admin) as AdminJson) } : base;
    }
    private toBlock(r: BlockRow): BlockRecord {
        return { block: JSON.parse(r.block) as SignedBlock, blockId: r.blockId, firstPoster: r.firstPoster, firstPostedAt: r.firstPostedAt, confirmers: JSON.parse(r.confirmers) as BlockRecord['confirmers'] };
    }
}

/** Serialise the mutable owner-policy admin fields → a JSON string (only the DEFINED keys), or `null` when
 *  none are set (⇒ an un-administered manifest keeps a NULL `admin` column and round-trips byte-identically). */
function serialiseAdmin(m: ManifestRecord): string | null {
    const admin: AdminJson = {};
    if (m.closed !== undefined) admin.closed = m.closed;
    if (m.allowlist !== undefined) admin.allowlist = m.allowlist;
    if (m.banlist !== undefined) admin.banlist = m.banlist;
    if (m.maxIterations !== undefined) admin.maxIterations = m.maxIterations;
    return Object.keys(admin).length > 0 ? JSON.stringify(admin) : null;
}
