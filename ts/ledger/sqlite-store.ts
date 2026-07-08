/**
 * sqlite-store.ts — the production {@link StoragePort} backed by SQLite (better-sqlite3).  Same interface as
 * InMemoryStore, so no handler changes (doc/plans/ledger-server.md §1, §7).  Schema is single-item /
 * key-access with `manifestId`-indexed blocks — deliberately DynamoDB-shaped, so the eventual DynamoDbStore
 * is the same methods over a single table.  better-sqlite3 is synchronous; the async signatures resolve
 * immediately.  This module imports a native addon, so it must NOT enter the browser import closure (server /
 * CLI only).
 */
import Database from 'better-sqlite3';
import type { StoragePort, ManifestRecord, BlockRecord, KeyClaimRecord, ReputationRecord, PostAttestation } from './storage';
import type { SignedBlock, KeyClaim, LedgerTier } from './block';

interface ManifestRow { manifestId: string; manifest: string; ownerPubkey: string; ownerSig: string; email: string | null; epochSize: number; tier: string; createdAt: number; dataToken: string; boardToken: string; }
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
                email TEXT, epochSize INTEGER, tier TEXT, createdAt INTEGER, dataToken TEXT, boardToken TEXT);
            CREATE INDEX IF NOT EXISTS manifests_data_token ON manifests(dataToken);
            CREATE INDEX IF NOT EXISTS manifests_board_token ON manifests(boardToken);
            CREATE TABLE IF NOT EXISTS blocks (
                blockId TEXT PRIMARY KEY, manifestId TEXT, block TEXT,
                firstPoster TEXT, firstPostedAt INTEGER, confirmers TEXT);
            CREATE INDEX IF NOT EXISTS blocks_by_manifest ON blocks(manifestId);
            CREATE TABLE IF NOT EXISTS keyclaims (id INTEGER PRIMARY KEY AUTOINCREMENT, claim TEXT, createdAt INTEGER);
            CREATE TABLE IF NOT EXISTS reputation (signerId TEXT PRIMARY KEY, reputation REAL, updatedAt INTEGER);
        `);
    }

    /** Release the file handle (tests / graceful shutdown). */
    close(): void { this.db.close(); }

    async putManifest(m: ManifestRecord): Promise<void> {
        this.db.prepare('INSERT OR REPLACE INTO manifests VALUES (@manifestId,@manifest,@ownerPubkey,@ownerSig,@email,@epochSize,@tier,@createdAt,@dataToken,@boardToken)')
            .run({ ...m, email: m.email ?? null });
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

    private toManifest(r: ManifestRow): ManifestRecord {
        return { manifestId: r.manifestId, manifest: r.manifest, ownerPubkey: r.ownerPubkey, ownerSig: r.ownerSig, email: r.email ?? undefined, epochSize: r.epochSize, tier: r.tier as LedgerTier, createdAt: r.createdAt, dataToken: r.dataToken, boardToken: r.boardToken };
    }
    private toBlock(r: BlockRow): BlockRecord {
        return { block: JSON.parse(r.block) as SignedBlock, blockId: r.blockId, firstPoster: r.firstPoster, firstPostedAt: r.firstPostedAt, confirmers: JSON.parse(r.confirmers) as BlockRecord['confirmers'] };
    }
}
