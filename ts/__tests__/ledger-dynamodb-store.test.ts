/**
 * DynamoDbStore contract test — the DynamoDB StoragePort must match SqliteStore SEMANTICS exactly.  Mirrors
 * `ledger-sqlite-store.test.ts` (the pure handlers run unchanged) PLUS the DynamoDB-specific edge cases
 * (atomic addConfirmer dedup, both capability-token GSIs, batch reputation, whole-table scans).
 *
 * Runs against **DynamoDB Local** (`amazon/dynamodb-local`) via the `DYNAMODB_ENDPOINT` env var.  When it is
 * unset (no local endpoint / no Docker in the sandbox) the whole suite SKIPS with a console note and NEVER
 * touches real AWS.  To run it:
 *
 *   docker run -d -p 8000:8000 amazon/dynamodb-local
 *   DYNAMODB_ENDPOINT=http://localhost:8000 AWS_REGION=us-east-1 \
 *     AWS_ACCESS_KEY_ID=dummy AWS_SECRET_ACCESS_KEY=dummy \
 *     npx jest --testPathIgnorePatterns '/node_modules/' --testPathPattern ledger-dynamodb-store
 */
import { utf8ToBytes } from '@noble/hashes/utils.js';
import {
    CreateTableCommand, DeleteTableCommand, DynamoDBClient, waitUntilTableExists,
} from '@aws-sdk/client-dynamodb';
import { DynamoDBDocumentClient } from '@aws-sdk/lib-dynamodb';
import { DynamoDbStore, GSI, type DynamoTableNames } from '../ledger/dynamodb-store';
import { submitManifest, postBlock, recomputeReputation, getLeaderboard, getData, getBoard, getWork } from '../ledger/ledger-handlers';
import { generateIdentity, signBytes, toHex } from '../ledger/identity';
import { signBlock, type BlockClaim } from '../ledger/block';

const ENDPOINT = process.env.DYNAMODB_ENDPOINT;
const REGION = process.env.AWS_REGION ?? 'us-east-1';
const MID = 'aa'.repeat(32);

const mkClaim = (o: Partial<BlockClaim> = {}): BlockClaim => ({
    chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01',
    steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64', ...o,
});
const ownerSig = (id: ReturnType<typeof generateIdentity>) => toHex(signBytes(id, utf8ToBytes(MID)));

// The suite is gated on a local endpoint; describe.skip when absent (never hits real AWS).
const maybe = ENDPOINT ? describe : describe.skip;
if (!ENDPOINT) {
    // eslint-disable-next-line no-console
    console.warn('[ledger-dynamodb-store] SKIPPED — set DYNAMODB_ENDPOINT (e.g. http://localhost:8000, via `docker run -p 8000:8000 amazon/dynamodb-local`) to run this contract test against DynamoDB Local.');
}

maybe('DynamoDbStore (against DynamoDB Local)', () => {
    let base: DynamoDBClient;
    let doc: DynamoDBDocumentClient;
    let tables: DynamoTableNames;
    let store: DynamoDbStore;

    beforeAll(async () => {
        base = new DynamoDBClient({ region: REGION, endpoint: ENDPOINT, credentials: { accessKeyId: 'dummy', secretAccessKey: 'dummy' } });
        doc = DynamoDBDocumentClient.from(base, { marshallOptions: { removeUndefinedValues: true } });
    });

    beforeEach(async () => {
        const uniq = `t${Date.now()}${Math.floor(Math.random() * 1e6)}`;
        tables = { manifests: `${uniq}-manifests`, blocks: `${uniq}-blocks`, keyClaims: `${uniq}-keyclaims`, reputation: `${uniq}-reputation`, burns: `${uniq}-burns` };
        await createTables(base, tables);
        store = new DynamoDbStore(doc, tables);
    });

    afterEach(async () => {
        for (const t of Object.values(tables)) { try { await base.send(new DeleteTableCommand({ TableName: t })); } catch { /* best effort */ } }
    });

    it('the pure handlers run against DynamoDbStore unchanged (veteran lifts newbie)', async () => {
        const owner = generateIdentity(), newbie = generateIdentity(), veteran = generateIdentity();
        await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSig(owner), epochSize: 1000 }, 0);
        expect((await postBlock(store, signBlock(newbie, mkClaim()), 0)).status).toBe('discovery');
        expect((await postBlock(store, signBlock(veteran, mkClaim()), 1)).status).toBe('confirmation');
        await recomputeReputation(store, new Map([[toHex(veteran.publicKey), 1]]), 2);
        const lb = await getLeaderboard(store);
        expect(lb.find((r) => r.signerId === toHex(newbie.publicKey))!.repCpu).toBeGreaterThan(0);
    });

    it('addConfirmer is atomic + deduped (self-confirm ignored, repeat confirmer ignored)', async () => {
        const owner = generateIdentity(), disc = generateIdentity(), conf = generateIdentity();
        await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSig(owner), epochSize: 1000 }, 0);
        await postBlock(store, signBlock(disc, mkClaim()), 0);                 // discovery
        await postBlock(store, signBlock(disc, mkClaim()), 1);                 // same signer re-post ⇒ still a confirmation result but NOT a confirmer edge
        await postBlock(store, signBlock(conf, mkClaim()), 2);                 // a real confirmer
        await postBlock(store, signBlock(conf, mkClaim()), 3);                 // repeat confirmer ⇒ deduped
        const blocks = await store.listAllBlocks();
        expect(blocks).toHaveLength(1);
        expect(blocks[0].firstPoster).toBe(toHex(disc.publicKey));
        expect(blocks[0].confirmers.map((c) => c.signer)).toEqual([toHex(conf.publicKey)]);   // exactly one, deduped
    });

    it('getManifestByToken resolves BOTH capability surfaces (data vs board) via their GSIs', async () => {
        const owner = generateIdentity();
        const r = await submitManifest(store, { manifest: '{"x":1}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSig(owner), epochSize: 1000 }, 0);
        const dataToken = r.dataUrl!.split('/').pop()!, boardToken = r.boardUrl!.split('/').pop()!;
        expect((await store.getManifestByToken(dataToken))?.kind).toBe('data');
        expect((await store.getManifestByToken(boardToken))?.kind).toBe('board');
        expect(await store.getManifestByToken('deadbeef')).toBeNull();
        // a board token cannot open the DATA view and vice-versa (kind discrimination)
        expect((await getData(store, boardToken)).ok).toBe(false);
        expect((await getBoard(store, dataToken)).ok).toBe(false);
        expect((await getData(store, dataToken)).ok).toBe(true);
    });

    it('listBlocksByManifest queries only the manifest partition (ManifestIndex GSI)', async () => {
        const owner = generateIdentity(), a = generateIdentity();
        const OTHER = 'bb'.repeat(32);
        await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSig(owner), epochSize: 1000 }, 0);
        await submitManifest(store, { manifest: '{}', manifestId: OTHER, ownerPubkey: toHex(owner.publicKey), ownerSig: toHex(signBytes(owner, utf8ToBytes(OTHER))), epochSize: 1000 }, 0);
        await postBlock(store, signBlock(a, mkClaim()), 0);
        await postBlock(store, signBlock(a, mkClaim({ manifestHash: OTHER })), 0);
        expect(await store.listBlocksByManifest(MID)).toHaveLength(1);
        expect(await store.listBlocksByManifest(OTHER)).toHaveLength(1);
        expect(await store.listAllBlocks()).toHaveLength(2);
        // and the scheduler serves work off it
        const w = await getWork(store, MID, { threshold: 1, cooldownMs: 0 }, 100);
        expect(w).not.toBeNull();
    });

    it('the admin owner-policy fields round-trip (closed/allowlist/banlist/maxIterations)', async () => {
        const owner = generateIdentity();
        await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSig(owner), epochSize: 1000 }, 0);
        // un-administered manifest ⇒ every admin field absent (matches the InMemory `undefined` semantics)
        const bare = (await store.getManifest(MID))!;
        expect(bare.closed).toBeUndefined();
        expect(bare.allowlist).toBeUndefined();
        expect(bare.banlist).toBeUndefined();
        expect(bare.maxIterations).toBeUndefined();
        // set them all and confirm the round-trip preserves values + types (bool / string[] / number)
        await store.putManifest({ ...bare, closed: true, allowlist: ['aa', 'bb'], banlist: ['cc'], maxIterations: 5000 });
        const admin = (await store.getManifest(MID))!;
        expect(admin.closed).toBe(true);
        expect(admin.allowlist).toEqual(['aa', 'bb']);
        expect(admin.banlist).toEqual(['cc']);
        expect(admin.maxIterations).toBe(5000);
    });

    it('reputation round-trips (getReputation default 0, putReputations batch)', async () => {
        expect(await store.getReputation('nobody')).toBe(0);
        await store.putReputations([{ signerId: 'x', reputation: 0.5, updatedAt: 1 }, { signerId: 'y', reputation: 0.25, updatedAt: 1 }]);
        expect(await store.getReputation('x')).toBeCloseTo(0.5);
        expect(await store.getReputation('y')).toBeCloseTo(0.25);
    });
});

/** Create the four tables + their GSIs (PAY_PER_REQUEST — same as the SAM template) and wait until active. */
async function createTables(base: DynamoDBClient, t: DynamoTableNames): Promise<void> {
    await base.send(new CreateTableCommand({
        TableName: t.manifests,
        BillingMode: 'PAY_PER_REQUEST',
        AttributeDefinitions: [
            { AttributeName: 'manifestId', AttributeType: 'S' },
            { AttributeName: 'dataToken', AttributeType: 'S' },
            { AttributeName: 'boardToken', AttributeType: 'S' },
        ],
        KeySchema: [{ AttributeName: 'manifestId', KeyType: 'HASH' }],
        GlobalSecondaryIndexes: [
            { IndexName: GSI.dataToken, KeySchema: [{ AttributeName: 'dataToken', KeyType: 'HASH' }], Projection: { ProjectionType: 'ALL' } },
            { IndexName: GSI.boardToken, KeySchema: [{ AttributeName: 'boardToken', KeyType: 'HASH' }], Projection: { ProjectionType: 'ALL' } },
        ],
    }));
    await base.send(new CreateTableCommand({
        TableName: t.blocks,
        BillingMode: 'PAY_PER_REQUEST',
        AttributeDefinitions: [
            { AttributeName: 'blockId', AttributeType: 'S' },
            { AttributeName: 'manifestId', AttributeType: 'S' },
        ],
        KeySchema: [{ AttributeName: 'blockId', KeyType: 'HASH' }],
        GlobalSecondaryIndexes: [
            { IndexName: GSI.manifest, KeySchema: [{ AttributeName: 'manifestId', KeyType: 'HASH' }, { AttributeName: 'blockId', KeyType: 'RANGE' }], Projection: { ProjectionType: 'ALL' } },
        ],
    }));
    await base.send(new CreateTableCommand({
        TableName: t.keyClaims,
        BillingMode: 'PAY_PER_REQUEST',
        AttributeDefinitions: [{ AttributeName: 'id', AttributeType: 'S' }],
        KeySchema: [{ AttributeName: 'id', KeyType: 'HASH' }],
    }));
    await base.send(new CreateTableCommand({
        TableName: t.reputation,
        BillingMode: 'PAY_PER_REQUEST',
        AttributeDefinitions: [{ AttributeName: 'signerId', AttributeType: 'S' }],
        KeySchema: [{ AttributeName: 'signerId', KeyType: 'HASH' }],
    }));
    await base.send(new CreateTableCommand({
        TableName: t.burns,
        BillingMode: 'PAY_PER_REQUEST',
        AttributeDefinitions: [{ AttributeName: 'id', AttributeType: 'S' }],
        KeySchema: [{ AttributeName: 'id', KeyType: 'HASH' }],
    }));
    for (const name of Object.values(t)) await waitUntilTableExists({ client: base, maxWaitTime: 30 }, { TableName: name });
}
