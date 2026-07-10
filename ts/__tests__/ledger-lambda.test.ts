/**
 * ledger Lambda adapter (ts/ledger/lambda.ts) — a mock API-Gateway-v2 proxy event → the handler → asserted
 * status/body, over an INJECTED in-memory store (no DynamoDB / no AWS).  Confirms the event→dispatch→response
 * translation for a couple of routes + the scheduled recompute handler.
 */
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { handler, scheduledHandler, setStoreForTest, eventToRequest, type ApiGatewayV2Event } from '../ledger/lambda';
import { InMemoryStore } from '../ledger/storage';
import { generateIdentity, signBytes, toHex } from '../ledger/identity';
import { signBlock, type BlockClaim } from '../ledger/block';

const mkEvent = (method: string, path: string, opts: { body?: unknown; query?: Record<string, string> } = {}): ApiGatewayV2Event => ({
    version: '2.0',
    rawPath: path,
    queryStringParameters: opts.query ?? null,
    body: opts.body !== undefined ? JSON.stringify(opts.body) : null,
    isBase64Encoded: false,
    requestContext: { http: { method, path } },
});

describe('ledger Lambda adapter', () => {
    beforeEach(() => {
        setStoreForTest(new InMemoryStore(), { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 }, alphaGpu: 0.5 });
    });

    it('GET /health → 200 {ok:true}', async () => {
        const res = await handler(mkEvent('GET', '/health'));
        expect(res.statusCode).toBe(200);
        expect(JSON.parse(res.body)).toEqual({ ok: true });
    });

    it('strips a NAMED API-GW stage prefix from rawPath (the /prod/health routing bug)', () => {
        // A named (non-$default) stage prefixes rawPath: /prod/health.  dispatch matches the bare /health.
        const staged = { ...mkEvent('GET', '/prod/health'), requestContext: { http: { method: 'GET', path: '/prod/health' }, stage: 'prod' } };
        expect(eventToRequest(staged).path).toBe('/health');
        // stage root + $default (no prefix) both pass through untouched
        expect(eventToRequest({ ...mkEvent('GET', '/prod'), requestContext: { http: { method: 'GET', path: '/prod' }, stage: 'prod' } }).path).toBe('/');
        expect(eventToRequest({ ...mkEvent('GET', '/health'), requestContext: { http: { method: 'GET', path: '/health' }, stage: '$default' } }).path).toBe('/health');
    });

    it('POST /manifest then POST /block then GET /leaderboard round-trip through the proxy', async () => {
        const owner = generateIdentity(), MID = 'aa'.repeat(32);
        const man = await handler(mkEvent('POST', '/manifest', {
            body: { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: toHex(signBytes(owner, utf8ToBytes(MID))), epochSize: 1000 },
        }));
        expect(man.statusCode).toBe(200);
        expect(JSON.parse(man.body).ok).toBe(true);

        const a = generateIdentity();
        const claim: BlockClaim = { chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01', steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64' };
        const blk = await handler(mkEvent('POST', '/block', { body: signBlock(a, claim) }));
        expect(blk.statusCode).toBe(200);
        expect(JSON.parse(blk.body).status).toBe('discovery');

        const lb = await handler(mkEvent('GET', '/leaderboard'));
        expect(lb.statusCode).toBe(200);
        expect((JSON.parse(lb.body) as { signerId: string }[]).map((r) => r.signerId)).toContain(toHex(a.publicKey));
    });

    it('a bad block signature → 400', async () => {
        const owner = generateIdentity(), MID = 'aa'.repeat(32);
        await handler(mkEvent('POST', '/manifest', { body: { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: toHex(signBytes(owner, utf8ToBytes(MID))), epochSize: 1000 } }));
        const a = generateIdentity();
        const claim: BlockClaim = { chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01', steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64' };
        const res = await handler(mkEvent('POST', '/block', { body: { ...signBlock(a, claim), signature: '00'.repeat(64) } }));
        expect(res.statusCode).toBe(400);
    });

    it('unknown route → 404', async () => {
        const res = await handler(mkEvent('GET', '/nope'));
        expect(res.statusCode).toBe(404);
    });

    it('scheduledHandler runs the recompute (EventBridge cron entry)', async () => {
        const out = await scheduledHandler();
        expect(out).toHaveProperty('updated');
        expect(typeof out.updated).toBe('number');
    });

    it('eventToRequest normalises method/path/query/body + query-string params reach /work', async () => {
        const req = eventToRequest(mkEvent('GET', '/work', { query: { manifestId: 'abc' } }));
        expect(req).toMatchObject({ method: 'GET', path: '/work', query: { manifestId: 'abc' } });
        const res = await handler(mkEvent('GET', '/work', { query: { manifestId: 'missing' } }));
        expect(res.statusCode).toBe(404);   // unknown manifest ⇒ getWork null ⇒ 404
    });
});
