/**
 * server.ts — the thin HTTP shell for the EvolBrew ledger (doc/archive/ledger-server.md §1).  Routing + JSON
 * only: every endpoint dispatches to a PURE handler in ./ledger-handlers over a StoragePort, injecting the
 * clock (Date.now — this is the index/server, NOT the deterministic MCMC kernel).  Zero-dependency
 * (node:http) so it runs anywhere; each route maps 1:1 to a future API-Gateway→Lambda.  The store is
 * injected — InMemoryStore for dev, a SqliteStore/DynamoDbStore in production, no route change.
 *
 * Run: `tsx ts/ledger/server.ts` (PORT, LEDGER_ANCHORS="pubkeyHex:weight,..." env).
 */
import '../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { createServer, type Server, type IncomingMessage, type ServerResponse } from 'node:http';
import { InMemoryStore, type StoragePort } from './storage';
import { SqliteStore } from './sqlite-store';
import { dispatchLedgerRequest, anchorsFromEnv, type LedgerDispatchConfig } from './dispatch';

// Re-exported for back-compat: `anchorsFromEnv` moved to `dispatch.ts` (so the Lambda can use it without
// dragging SqliteStore/better-sqlite3 into its bundle); existing importers of `../ledger/server` still work.
export { anchorsFromEnv };

/** Config for the HTTP shell — identical to {@link LedgerDispatchConfig} (the shell only forwards it). */
export type LedgerServerConfig = LedgerDispatchConfig;

/** Build (do not start) the ledger HTTP server over an injected store.  `now()` is injected for testability.
 *  The shell is now a THIN transport: it normalises the node:http request → {@link dispatchLedgerRequest}
 *  (the shared route table, also used by the Lambda adapter) → an HTTP response. */
export function createLedgerServer(store: StoragePort, cfg: LedgerServerConfig, now: () => number = Date.now): Server {
    return createServer((req, res) => { void handle(req, res); });

    async function handle(req: IncomingMessage, res: ServerResponse) {
        const send = (code: number, body: unknown) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
        try {
            const url = new URL(req.url ?? '/', 'http://localhost');
            const method = req.method ?? 'GET';
            const hasBody = method === 'POST' || method === 'PUT' || method === 'PATCH';
            const body = hasBody ? await readJson(req) : undefined;
            const query = Object.fromEntries(url.searchParams.entries());
            const { status, body: out } = await dispatchLedgerRequest({ method, path: url.pathname, query, body }, store, cfg, now());
            send(status, out);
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
