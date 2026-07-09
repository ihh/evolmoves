/**
 * dispatch.ts — the EvolBrew ledger's route table as ONE pure function, host-agnostic.
 *
 * Both the node:http shell (`./server`) and the AWS Lambda adapter (`./lambda`) call {@link dispatchLedgerRequest}
 * with a normalised request (method, path, query, parsed body) over a {@link StoragePort}, and translate the
 * `{status, body}` result into their host's response.  Keeping the routing here (not in `server.ts`) means the
 * HTTP shell and Lambda are byte-for-byte the SAME behaviour — one route table, two transports.
 *
 * The clock is injected (`now`) exactly as the handlers require it (deterministic + testable); the shells pass
 * `Date.now`.  This module has ZERO node/AWS imports, so it stays trivially unit-testable and reusable.
 */
import {
    submitManifest, postBlock, postKeyClaim, getWork, getLeaderboard, recomputeReputation, getData, getBoard,
    type SchedulerOpts, type ManifestInput,
} from './ledger-handlers';
import type { StoragePort } from './storage';
import type { SignedBlock, KeyClaim } from './block';

/** Config the dispatch needs — the anchors + scheduler tuning + the GPU reputation discount. */
export interface LedgerDispatchConfig { anchors: Map<string, number>; scheduler: SchedulerOpts; alphaGpu?: number; }

/** A transport-normalised request.  `body` is the already-parsed JSON (or `{}` for a bodyless GET). */
export interface LedgerRequest {
    method: string;
    path: string;
    query: Record<string, string | undefined>;
    body?: unknown;
}

/** The transport-normalised response the shell serialises.  `body` is a plain object → JSON. */
export interface LedgerReply { status: number; body: unknown; }

/**
 * The single ledger route table.  Mirrors the original `server.ts` handler 1:1 (same status codes, same
 * bodies), so the existing server test stays green and the Lambda inherits identical semantics.
 */
export async function dispatchLedgerRequest(
    req: LedgerRequest,
    store: StoragePort,
    cfg: LedgerDispatchConfig,
    now: number,
): Promise<LedgerReply> {
    const { method: m, path: p, query } = req;

    if (m === 'POST' && p === '/manifest') {
        const r = await submitManifest(store, req.body as ManifestInput, now);
        return { status: r.ok ? 200 : 400, body: r };
    }
    if (m === 'POST' && p === '/block') {
        const r = await postBlock(store, req.body as SignedBlock, now);
        return { status: r.status === 'rejected' ? 400 : 200, body: r };
    }
    if (m === 'POST' && p === '/keyclaim') {
        const r = await postKeyClaim(store, req.body as KeyClaim, now);
        return { status: r.ok ? 200 : 400, body: r };
    }
    if (m === 'GET' && p === '/work') {
        const w = await getWork(store, query.manifestId ?? '', cfg.scheduler, now);
        return w ? { status: 200, body: w } : { status: 404, body: { reason: 'no work available' } };
    }
    if (m === 'GET' && p === '/leaderboard') {
        return { status: 200, body: await getLeaderboard(store, cfg.alphaGpu) };
    }
    if (m === 'GET' && p.startsWith('/data/')) {
        const r = await getData(store, p.slice('/data/'.length));
        return { status: r.ok ? 200 : 404, body: r };
    }
    if (m === 'GET' && p.startsWith('/board/')) {
        const r = await getBoard(store, p.slice('/board/'.length));
        return { status: r.ok ? 200 : 404, body: r };
    }
    if (m === 'POST' && p === '/recompute') {
        return { status: 200, body: { updated: await recomputeReputation(store, cfg.anchors, now) } };
    }
    if (m === 'GET' && p === '/health') {
        return { status: 200, body: { ok: true } };
    }
    return { status: 404, body: { reason: 'not found' } };
}

/** Parse LEDGER_ANCHORS="pubkeyHex:weight,pubkeyHex:weight" (the pre-trusted maintainer/verified-id set).
 *  Lives here (not in `server.ts`) so the Lambda adapter can read it WITHOUT pulling `server.ts`'s node:http
 *  + SqliteStore (→ better-sqlite3 native addon) into its bundle. */
export function anchorsFromEnv(spec: string | undefined): Map<string, number> {
    const m = new Map<string, number>();
    for (const pair of (spec ?? '').split(',').map((s) => s.trim()).filter(Boolean)) {
        const [key, w] = pair.split(':'); if (key) m.set(key, Number(w ?? 1) || 1);
    }
    return m;
}
