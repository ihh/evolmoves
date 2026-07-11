/**
 * lambda.ts — the AWS Lambda adapter for the EvolBrew ledger, behind an API Gateway HTTP API (v2).
 *
 * `handler` maps an API-GW-v2 proxy event → {@link dispatchLedgerRequest} (the SAME shared route table the
 * node:http server uses) over a {@link DynamoDbStore}, then serialises the reply back to a proxy response.
 * `scheduledHandler` is the EventBridge cron entry that runs the reputation recompute (the `/recompute` route
 * has no external caller in production — it is a scheduled job, not a public endpoint).
 *
 * The store + config are built ONCE at module scope (`getStore()` memoises) so warm invocations reuse the
 * DynamoDB connection + parsed env — the standard Lambda cold/warm pattern.  Env config mirrors the server's
 * `anchorsFromEnv` so the two hosts read identical knobs.
 *
 * Minimal API-GW-v2 event/response types are declared inline (no `@types/aws-lambda` dependency) — only the
 * fields this adapter reads/writes.
 */
import { dispatchLedgerRequest, anchorsFromEnv, type LedgerDispatchConfig, type LedgerRequest } from './dispatch';
import { DynamoDbStore, defaultTableNames, makeLedgerDocClient, type DynamoTableNames } from './dynamodb-store';
import type { StoragePort } from './storage';

// --- minimal API Gateway HTTP API (v2) proxy event/response shapes (only the fields we touch) ---

/** The subset of the API-GW-v2 proxy event this adapter reads. */
export interface ApiGatewayV2Event {
    version?: string;
    rawPath?: string;
    rawQueryString?: string;
    queryStringParameters?: Record<string, string | undefined> | null;
    headers?: Record<string, string | undefined>;
    body?: string | null;
    isBase64Encoded?: boolean;
    requestContext?: { http?: { method?: string; path?: string }; stage?: string };
}

/** The API-GW-v2 proxy response shape. */
export interface ApiGatewayV2Response {
    statusCode: number;
    headers: Record<string, string>;
    body: string;
}

// --- config + store (built once, reused across warm invocations) ---

/** Parse the ledger dispatch config from env (same knobs as the node:http server's entry point). */
export function configFromEnv(env: NodeJS.ProcessEnv = process.env): LedgerDispatchConfig {
    return {
        anchors: anchorsFromEnv(env.LEDGER_ANCHORS),
        scheduler: {
            threshold: Number(env.LEDGER_THRESHOLD ?? 1),
            cooldownMs: Number(env.LEDGER_COOLDOWN_MS ?? 30_000),
        },
        alphaGpu: Number(env.LEDGER_GPU_ALPHA ?? 0.5),
        powBits: Number(env.LEDGER_POW_BITS ?? 0),          // anti-spam PoW difficulty (0 ⇒ disabled)
        burnPenalty: Number(env.LEDGER_BURN_PENALTY ?? 0),  // rank forfeit multiplier per burn (0 ⇒ total forfeit)
    };
}

/** Table names from env — `LEDGER_TABLE_PREFIX` (default `evolbrew-ledger`) or the four explicit overrides. */
export function tableNamesFromEnv(env: NodeJS.ProcessEnv = process.env): DynamoTableNames {
    const d = defaultTableNames(env.LEDGER_TABLE_PREFIX ?? 'evolbrew-ledger');
    return {
        manifests: env.LEDGER_TABLE_MANIFESTS ?? d.manifests,
        blocks: env.LEDGER_TABLE_BLOCKS ?? d.blocks,
        keyClaims: env.LEDGER_TABLE_KEYCLAIMS ?? d.keyClaims,
        reputation: env.LEDGER_TABLE_REPUTATION ?? d.reputation,
        burns: env.LEDGER_TABLE_BURNS ?? d.burns,
    };
}

let cachedStore: Promise<StoragePort> | undefined;
let cachedCfg: LedgerDispatchConfig | undefined;

/** Memoised store (warm-invocation reuse).  Overridable in tests via {@link setStoreForTest}. */
function getStore(): Promise<StoragePort> {
    if (!cachedStore) {
        const tables = tableNamesFromEnv();
        cachedStore = makeLedgerDocClient({ region: process.env.AWS_REGION }).then((doc) => new DynamoDbStore(doc, tables));
    }
    return cachedStore;
}

function getCfg(): LedgerDispatchConfig {
    if (!cachedCfg) cachedCfg = configFromEnv();
    return cachedCfg;
}

/** Inject a store + config for unit tests (bypasses the real DynamoDB client). */
export function setStoreForTest(store: StoragePort, cfg?: LedgerDispatchConfig): void {
    cachedStore = Promise.resolve(store);
    cachedCfg = cfg ?? getCfg();
}

// --- event translation ---

/** Normalise an API-GW-v2 event into the shared {@link LedgerRequest} (method/path/query/parsed-body). */
export function eventToRequest(event: ApiGatewayV2Event): LedgerRequest {
    const method = event.requestContext?.http?.method ?? 'GET';
    // API-GW-v2 NAMED stages (non-$default) prefix rawPath with the stage — e.g. /prod/health — so strip it
    // to recover the bare route (/health) dispatch matches.  $default stages carry no prefix.
    const stage = event.requestContext?.stage;
    let path = event.rawPath ?? event.requestContext?.http?.path ?? '/';
    if (stage && stage !== '$default' && (path === `/${stage}` || path.startsWith(`/${stage}/`))) {
        path = path.slice(stage.length + 1) || '/';
    }
    const query: Record<string, string | undefined> = { ...(event.queryStringParameters ?? {}) };
    let body: unknown;
    if (event.body != null && event.body !== '') {
        const raw = event.isBase64Encoded ? Buffer.from(event.body, 'base64').toString('utf8') : event.body;
        try { body = JSON.parse(raw); } catch { body = {}; }
    }
    return { method, path, query, body };
}

// --- handlers ---

/** The API Gateway HTTP API (v2) proxy handler — all ledger routes flow through here. */
export async function handler(event: ApiGatewayV2Event): Promise<ApiGatewayV2Response> {
    const store = await getStore();
    const req = eventToRequest(event);
    try {
        const { status, body } = await dispatchLedgerRequest(req, store, getCfg(), Date.now());
        return { statusCode: status, headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) };
    } catch (e) {
        return { statusCode: 500, headers: { 'content-type': 'application/json' }, body: JSON.stringify({ error: String((e as Error)?.message ?? e) }) };
    }
}

/** The scheduled (EventBridge cron) handler — runs the reputation recompute.  Returns the #signers updated. */
export async function scheduledHandler(): Promise<{ updated: number }> {
    const store = await getStore();
    const { status, body } = await dispatchLedgerRequest({ method: 'POST', path: '/recompute', query: {} }, store, getCfg(), Date.now());
    if (status !== 200) throw new Error(`recompute failed: ${JSON.stringify(body)}`);
    return body as { updated: number };
}
