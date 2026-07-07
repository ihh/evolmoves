/**
 * server.ts — the thin HTTP shell for the EvolBrew ledger (doc/plans/ledger-server.md §1).  Routing + JSON
 * only: every endpoint dispatches to a PURE handler in ./ledger-handlers over a StoragePort, injecting the
 * clock (Date.now — this is the index/server, NOT the deterministic MCMC kernel).  Zero-dependency
 * (node:http) so it runs anywhere; each route maps 1:1 to a future API-Gateway→Lambda.  The store is
 * injected — InMemoryStore for dev, a SqliteStore/DynamoDbStore in production, no route change.
 *
 * Run: `tsx ts/ledger/server.ts` (PORT, LEDGER_ANCHORS="pubkeyHex:weight,..." env).
 */
import { createServer, type Server, type IncomingMessage, type ServerResponse } from 'node:http';
import { InMemoryStore, type StoragePort } from './storage';
import { SqliteStore } from './sqlite-store';
import {
    submitManifest, postBlock, postKeyClaim, getWork, getLeaderboard, recomputeReputation, getData, getBoard,
    type SchedulerOpts, type ManifestInput,
} from './ledger-handlers';
import type { SignedBlock, KeyClaim } from './block';

export interface LedgerServerConfig { anchors: Map<string, number>; scheduler: SchedulerOpts; alphaGpu?: number; }

/** Build (do not start) the ledger HTTP server over an injected store.  `now()` is injected for testability. */
export function createLedgerServer(store: StoragePort, cfg: LedgerServerConfig, now: () => number = Date.now): Server {
    return createServer((req, res) => { void handle(req, res); });

    async function handle(req: IncomingMessage, res: ServerResponse) {
        const send = (code: number, body: unknown) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
        try {
            const url = new URL(req.url ?? '/', 'http://localhost');
            const t = now();
            const p = url.pathname, m = req.method;
            if (m === 'POST' && p === '/manifest') { const r = await submitManifest(store, await readJson(req) as unknown as ManifestInput, t); return send(r.ok ? 200 : 400, r); }
            if (m === 'POST' && p === '/block')    { const r = await postBlock(store, await readJson(req) as unknown as SignedBlock, t);    return send(r.status === 'rejected' ? 400 : 200, r); }
            if (m === 'POST' && p === '/keyclaim') { const r = await postKeyClaim(store, await readJson(req) as unknown as KeyClaim, t); return send(r.ok ? 200 : 400, r); }
            if (m === 'GET'  && p === '/work')     { const w = await getWork(store, url.searchParams.get('manifestId') ?? '', cfg.scheduler, t); return send(w ? 200 : 404, w ?? { reason: 'no work available' }); }
            if (m === 'GET'  && p === '/leaderboard') return send(200, await getLeaderboard(store, cfg.alphaGpu));
            if (m === 'GET'  && p.startsWith('/data/'))  { const r = await getData(store, p.slice('/data/'.length));   return send(r.ok ? 200 : 404, r); }
            if (m === 'GET'  && p.startsWith('/board/')) { const r = await getBoard(store, p.slice('/board/'.length)); return send(r.ok ? 200 : 404, r); }
            if (m === 'POST' && p === '/recompute')   return send(200, { updated: await recomputeReputation(store, cfg.anchors, t) });   // the cron entry (→ EventBridge Lambda)
            if (m === 'GET'  && p === '/health')       return send(200, { ok: true });
            send(404, { reason: 'not found' });
        } catch (e) { send(500, { error: String((e as Error)?.message ?? e) }); }
    }
}

async function readJson(req: IncomingMessage): Promise<Record<string, unknown>> {
    const chunks: Buffer[] = [];
    await new Promise<void>((resolve, reject) => {
        req.on('data', (c: Buffer) => chunks.push(c));
        req.on('end', () => resolve());
        req.on('error', () => reject(new Error('read error')));
    });
    const raw = Buffer.concat(chunks).toString('utf8');
    return raw ? JSON.parse(raw) : {};
}

/** Parse LEDGER_ANCHORS="pubkeyHex:weight,pubkeyHex:weight" (the pre-trusted maintainer/verified-id set). */
export function anchorsFromEnv(spec: string | undefined): Map<string, number> {
    const m = new Map<string, number>();
    for (const pair of (spec ?? '').split(',').map((s) => s.trim()).filter(Boolean)) {
        const [key, w] = pair.split(':'); if (key) m.set(key, Number(w ?? 1) || 1);
    }
    return m;
}

// --- entry point (only when run directly, not when imported by a test) ---
if (typeof process !== 'undefined' && process.argv[1] && /server\.[tj]s$/.test(process.argv[1])) {
    const port = Number(process.env.PORT ?? 8787);
    const cfg: LedgerServerConfig = {
        anchors: anchorsFromEnv(process.env.LEDGER_ANCHORS),
        scheduler: { threshold: Number(process.env.LEDGER_THRESHOLD ?? 1), cooldownMs: Number(process.env.LEDGER_COOLDOWN_MS ?? 30_000) },
        alphaGpu: Number(process.env.LEDGER_GPU_ALPHA ?? 0.5),   // CPU→GPU reputation discount
    };
    // LEDGER_DB=path ⇒ persistent SQLite; unset ⇒ in-memory (dev).
    const store: StoragePort = process.env.LEDGER_DB ? new SqliteStore(process.env.LEDGER_DB) : new InMemoryStore();
    createLedgerServer(store, cfg).listen(port, () => console.error(`[ledger] listening on :${port} (${process.env.LEDGER_DB ? 'sqlite' : 'in-memory'})`));
}
