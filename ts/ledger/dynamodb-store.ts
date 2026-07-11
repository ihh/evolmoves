/**
 * dynamodb-store.ts — the AWS (serverless) production {@link StoragePort}, backed by DynamoDB via AWS SDK v3.
 * Same 13-method interface as {@link InMemoryStore} / {@link SqliteStore}, so the pure handlers
 * (`./ledger-handlers`) and the shared route dispatch (`./dispatch`) run against it with NO change — the
 * whole point of the StoragePort abstraction (doc/archive/ledger-server.md §1, §7).  Semantics MUST match
 * SqliteStore exactly; the contract test (`ts/__tests__/ledger-dynamodb-store.test.ts`) pins that against
 * DynamoDB Local.
 *
 * ── Table design (four per-entity tables — the clearest mapping of the access patterns) ──────────────────
 *
 *  Manifests   PK manifestId
 *                GSI DataTokenIndex  (PK dataToken)   ─┐ getManifestByToken resolves EITHER capability token
 *                GSI BoardTokenIndex (PK boardToken)  ─┘ with a single-partition query (kind = which index hit)
 *  Blocks      PK blockId
 *                GSI ManifestIndex   (PK manifestId, SK blockId)  → listBlocksByManifest = one query
 *                confirmers stored as a MAP (signer → {postedAt, attestation?}) so addConfirmer is an ATOMIC
 *                UpdateExpression with a dedup ConditionExpression — never a read-modify-write (race-free).
 *  KeyClaims   PK id (generated)          — append-only; listKeyClaims = Scan
 *  Reputation  PK signerId                — getReputation = GetItem; putReputations = BatchWrite (chunk 25)
 *
 * `listManifests` / `listAllBlocks` / `listKeyClaims` are Scans — acceptable at the expected ledger scale
 * (thousands of manifests/blocks; the recompute is a periodic cron, not a hot path).  Every OTHER method is a
 * single-partition GetItem / Query / atomic Update, exactly as the interface's query shapes were chosen for.
 *
 * The DocumentClient is injected (constructor) so the same store runs against real DynamoDB (Lambda, from
 * env) and against DynamoDB Local (tests, via a custom endpoint).  Nested objects (`block`, `confirmers`,
 * attestations) are stored as native maps — `marshallOptions.removeUndefinedValues` drops absent optional
 * fields (code/platform/attestation) so the round-trip matches the InMemory store's `undefined` semantics.
 */
import type {
    DynamoDBDocumentClient,
} from '@aws-sdk/lib-dynamodb';
import {
    GetCommand, PutCommand, UpdateCommand, QueryCommand, ScanCommand, BatchWriteCommand,
} from '@aws-sdk/lib-dynamodb';
import { randomBytes, bytesToHex } from '@noble/hashes/utils.js';
import type { StoragePort, ManifestRecord, BlockRecord, KeyClaimRecord, ReputationRecord, PostAttestation, BurnRecord } from './storage';
import type { SignedBlock, KeyClaim } from './block';

/** The four table names — injected so tests (DynamoDB Local) and prod (SAM-provisioned) name them freely. */
export interface DynamoTableNames {
    manifests: string;
    blocks: string;
    keyClaims: string;
    reputation: string;
    burns: string;
}

/** GSI names — fixed (the SAM template creates them with these names); centralised so store + template agree. */
export const GSI = {
    dataToken: 'DataTokenIndex',
    boardToken: 'BoardTokenIndex',
    manifest: 'ManifestIndex',
} as const;

/** Default table names given a prefix (e.g. `evolbrew-ledger`) — the SAM template uses the same convention. */
export function defaultTableNames(prefix: string): DynamoTableNames {
    return {
        manifests: `${prefix}-manifests`,
        blocks: `${prefix}-blocks`,
        keyClaims: `${prefix}-keyclaims`,
        reputation: `${prefix}-reputation`,
        burns: `${prefix}-burns`,
    };
}

/** One confirmer's stored value (keyed by signer in the block item's `confirmers` map). */
interface ConfirmerValue { postedAt: number; attestation?: PostAttestation; }

/** The stored block item shape — `confirmers` is a MAP (see the module doc) so adds are atomic + deduped. */
interface BlockItem {
    blockId: string;
    manifestId: string;                                  // = block.manifestHash (the ManifestIndex PK)
    block: SignedBlock;
    firstPoster: string;
    firstPostedAt: number;
    confirmers: Record<string, ConfirmerValue>;
}

export class DynamoDbStore implements StoragePort {
    constructor(
        private readonly doc: DynamoDBDocumentClient,
        private readonly tables: DynamoTableNames,
    ) {}

    // --- manifests ---

    async putManifest(m: ManifestRecord): Promise<void> {
        // email is optional; removeUndefinedValues (client config) drops it if absent.
        await this.doc.send(new PutCommand({ TableName: this.tables.manifests, Item: { ...m } }));
    }

    async getManifest(manifestId: string): Promise<ManifestRecord | null> {
        const r = await this.doc.send(new GetCommand({ TableName: this.tables.manifests, Key: { manifestId } }));
        return (r.Item as ManifestRecord | undefined) ?? null;
    }

    async listManifests(): Promise<ManifestRecord[]> {
        return this.scanAll<ManifestRecord>(this.tables.manifests);
    }

    async getManifestByToken(token: string): Promise<{ manifest: ManifestRecord; kind: 'data' | 'board' } | null> {
        // Resolve either capability surface with a single-partition GSI query; data index first (kind check
        // mirrors SqliteStore's `dataToken === token ? 'data' : 'board'`).
        const data = await this.queryIndex<ManifestRecord>(this.tables.manifests, GSI.dataToken, 'dataToken', token);
        if (data.length > 0) return { manifest: data[0], kind: 'data' };
        const board = await this.queryIndex<ManifestRecord>(this.tables.manifests, GSI.boardToken, 'boardToken', token);
        if (board.length > 0) return { manifest: board[0], kind: 'board' };
        return null;
    }

    // --- blocks ---

    async getBlock(blockId: string): Promise<BlockRecord | null> {
        const r = await this.doc.send(new GetCommand({ TableName: this.tables.blocks, Key: { blockId } }));
        return r.Item ? this.toBlock(r.Item as BlockItem) : null;
    }

    async putBlock(b: BlockRecord): Promise<void> {
        // Store confirmers as a map (keyed by signer) — the atomic-add representation.  At put time the list
        // is empty (the handler only puts a freshly-discovered block), but convert faithfully regardless.
        const confirmers: Record<string, ConfirmerValue> = {};
        for (const c of b.confirmers) confirmers[c.signer] = c.attestation ? { postedAt: c.postedAt, attestation: c.attestation } : { postedAt: c.postedAt };
        const item: BlockItem = {
            blockId: b.blockId,
            manifestId: b.block.manifestHash,
            block: b.block,
            firstPoster: b.firstPoster,
            firstPostedAt: b.firstPostedAt,
            confirmers,
        };
        await this.doc.send(new PutCommand({ TableName: this.tables.blocks, Item: item }));
    }

    async addConfirmer(blockId: string, signer: string, postedAt: number, attestation?: PostAttestation): Promise<void> {
        // ATOMIC append with dedup — no read-modify-write.  The ConditionExpression replicates SqliteStore's
        // `firstPoster !== signer && !confirmers.some(c => c.signer === signer)` guard server-side; a failed
        // condition (block gone, self-confirm, or already a confirmer) is a silent no-op, matching sqlite.
        const value: ConfirmerValue = attestation ? { postedAt, attestation } : { postedAt };
        try {
            await this.doc.send(new UpdateCommand({
                TableName: this.tables.blocks,
                Key: { blockId },
                UpdateExpression: 'SET confirmers.#s = :v',
                ConditionExpression: 'attribute_exists(blockId) AND firstPoster <> :signer AND attribute_not_exists(confirmers.#s)',
                ExpressionAttributeNames: { '#s': signer },
                ExpressionAttributeValues: { ':v': value, ':signer': signer },
            }));
        } catch (e) {
            if ((e as { name?: string }).name === 'ConditionalCheckFailedException') return;   // no-op (dedup / self / missing)
            throw e;
        }
    }

    async listBlocksByManifest(manifestId: string): Promise<BlockRecord[]> {
        const items = await this.queryIndex<BlockItem>(this.tables.blocks, GSI.manifest, 'manifestId', manifestId);
        return items.map((it) => this.toBlock(it));
    }

    async listAllBlocks(): Promise<BlockRecord[]> {
        return (await this.scanAll<BlockItem>(this.tables.blocks)).map((it) => this.toBlock(it));
    }

    // --- key claims ---

    async putKeyClaim(k: KeyClaimRecord): Promise<void> {
        // Append-only; a generated id is the PK (sqlite uses an autoincrement rowid — same "just distinct").
        const id = bytesToHex(randomBytes(16));
        await this.doc.send(new PutCommand({ TableName: this.tables.keyClaims, Item: { id, claim: k.claim, createdAt: k.createdAt } }));
    }

    async listKeyClaims(): Promise<KeyClaimRecord[]> {
        const items = await this.scanAll<{ claim: KeyClaim; createdAt: number }>(this.tables.keyClaims);
        return items.map((it) => ({ claim: it.claim, createdAt: it.createdAt }));
    }

    // --- reputation ---

    async getReputation(signerId: string): Promise<number> {
        const r = await this.doc.send(new GetCommand({ TableName: this.tables.reputation, Key: { signerId } }));
        return (r.Item as ReputationRecord | undefined)?.reputation ?? 0;
    }

    async putReputations(rs: ReputationRecord[]): Promise<void> {
        // BatchWrite in chunks of 25 (the DynamoDB per-request cap).  Reputations for the same signer are
        // unique in `rs` (one per representative), so no in-batch key collision.
        for (let i = 0; i < rs.length; i += 25) {
            const chunk = rs.slice(i, i + 25);
            if (chunk.length === 0) continue;
            await this.doc.send(new BatchWriteCommand({
                RequestItems: { [this.tables.reputation]: chunk.map((r) => ({ PutRequest: { Item: { ...r } } })) },
            }));
        }
    }

    // --- burns ---

    async putBurn(b: BurnRecord): Promise<void> {
        // Append-only; a generated id is the PK (like keyClaims — "just distinct").
        const id = bytesToHex(randomBytes(16));
        await this.doc.send(new PutCommand({ TableName: this.tables.burns, Item: { id, ...b } }));
    }

    async listBurns(): Promise<BurnRecord[]> {
        const items = await this.scanAll<{ id: string } & BurnRecord>(this.tables.burns);
        return items.map(({ signer, blockId, reason, at }) => ({ signer, blockId, reason, at }));
    }

    // --- helpers ---

    /** Materialise a stored block item (confirmers MAP) back to a {@link BlockRecord} (confirmers LIST).
     *  Sorted by (postedAt, signer) for a deterministic order — every consumer (board tally, reputation
     *  edges) is order-independent, so this only affects reproducibility of the list itself. */
    private toBlock(it: BlockItem): BlockRecord {
        const confirmers = Object.entries(it.confirmers ?? {})
            .map(([signer, v]) => (v.attestation ? { signer, postedAt: v.postedAt, attestation: v.attestation } : { signer, postedAt: v.postedAt }))
            .sort((a, b) => a.postedAt - b.postedAt || (a.signer < b.signer ? -1 : a.signer > b.signer ? 1 : 0));
        return { block: it.block, blockId: it.blockId, firstPoster: it.firstPoster, firstPostedAt: it.firstPostedAt, confirmers };
    }

    /** Query a GSI by its (string) partition key, paginating fully. */
    private async queryIndex<T>(table: string, indexName: string, keyName: string, keyValue: string): Promise<T[]> {
        const out: T[] = [];
        let ExclusiveStartKey: Record<string, unknown> | undefined;
        do {
            const r = await this.doc.send(new QueryCommand({
                TableName: table,
                IndexName: indexName,
                KeyConditionExpression: '#k = :v',
                ExpressionAttributeNames: { '#k': keyName },
                ExpressionAttributeValues: { ':v': keyValue },
                ExclusiveStartKey,
            }));
            for (const it of r.Items ?? []) out.push(it as T);
            ExclusiveStartKey = r.LastEvaluatedKey as Record<string, unknown> | undefined;
        } while (ExclusiveStartKey);
        return out;
    }

    /** Scan an entire table, paginating fully.  Used only for the whole-table list methods (see module doc). */
    private async scanAll<T>(table: string): Promise<T[]> {
        const out: T[] = [];
        let ExclusiveStartKey: Record<string, unknown> | undefined;
        do {
            const r = await this.doc.send(new ScanCommand({ TableName: table, ExclusiveStartKey }));
            for (const it of r.Items ?? []) out.push(it as T);
            ExclusiveStartKey = r.LastEvaluatedKey as Record<string, unknown> | undefined;
        } while (ExclusiveStartKey);
        return out;
    }
}

/** Build a {@link DynamoDBDocumentClient} configured for the ledger (drops undefined optionals on write).
 *  `endpoint` targets DynamoDB Local in tests; omit it for real AWS (the SDK resolves region/creds from env). */
export async function makeLedgerDocClient(opts: { region?: string; endpoint?: string } = {}): Promise<DynamoDBDocumentClient> {
    // Imported lazily so the browser bundle never pulls the AWS SDK (this module is server/Lambda only).
    const { DynamoDBClient } = await import('@aws-sdk/client-dynamodb');
    const { DynamoDBDocumentClient } = await import('@aws-sdk/lib-dynamodb');
    const base = new DynamoDBClient({
        ...(opts.region ? { region: opts.region } : {}),
        ...(opts.endpoint ? { endpoint: opts.endpoint } : {}),
    });
    return DynamoDBDocumentClient.from(base, { marshallOptions: { removeUndefinedValues: true } });
}
