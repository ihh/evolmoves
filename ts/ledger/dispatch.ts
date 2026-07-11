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
    closeChain, reopenChain, setAllowlist, setBanlist, setMaxIterations, getChainStatus,
    type SchedulerOpts, type ManifestInput,
} from './ledger-handlers';
import { getRank, getRankboard } from './rank';
import type { StoragePort } from './storage';
import type { SignedBlock, KeyClaim } from './block';

/** Config the dispatch needs — the anchors + scheduler tuning + the GPU reputation discount + the anti-spam
 *  PoW difficulty + the rank burn-forfeit multiplier. */
export interface LedgerDispatchConfig {
    anchors: Map<string, number>;
    scheduler: SchedulerOpts;
    alphaGpu?: number;
    /** Anti-spam proof-of-work difficulty (leading zero bits) required to POST a block; 0 ⇒ disabled. */
    powBits?: number;
    /** Rank forfeit multiplier per burn event; 0 (default) ⇒ a burn TOTALLY forfeits accrued rank. */
    burnPenalty?: number;
}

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
        const r = await postBlock(store, req.body as SignedBlock, now, { powBits: cfg.powBits });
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
    // Rank = EigenTrust reputation × verified-work accrual × forfeit-on-burn (see `./rank`). Pure read.
    if (m === 'GET' && p === '/rankboard') {
        return { status: 200, body: await getRankboard(store, { burnPenalty: cfg.burnPenalty }) };
    }
    if (m === 'GET' && p === '/rank') {
        return { status: 200, body: await getRank(store, query.signer ?? '', { burnPenalty: cfg.burnPenalty }) };
    }
    if (m === 'GET' && p.startsWith('/data/')) {
        const r = await getData(store, p.slice('/data/'.length));
        return { status: r.ok ? 200 : 404, body: r };
    }
    if (m === 'GET' && p.startsWith('/board/')) {
        const r = await getBoard(store, p.slice('/board/'.length));
        return { status: r.ok ? 200 : 404, body: r };
    }
    // --- admin: owner-authenticated chain policy (doc/proposals/ledger-admin-page.md). Each mutation body
    //     carries { manifestId, ownerSig, ...arg }; the handler verifies the ownerSig against the manifest's
    //     stored owner key (see `authOwnerAction`). Wired here so the node:http server AND the Lambda inherit
    //     them from the ONE route table (no lambda.ts change needed). ---
    if (m === 'POST' && p === '/admin/close') {
        const b = (req.body ?? {}) as { manifestId?: string; ownerSig?: string };
        const r = await closeChain(store, b.manifestId ?? '', b.ownerSig ?? '');
        return { status: r.ok ? 200 : 400, body: r };
    }
    if (m === 'POST' && p === '/admin/reopen') {
        const b = (req.body ?? {}) as { manifestId?: string; ownerSig?: string };
        const r = await reopenChain(store, b.manifestId ?? '', b.ownerSig ?? '');
        return { status: r.ok ? 200 : 400, body: r };
    }
    if (m === 'POST' && p === '/admin/allowlist') {
        const b = (req.body ?? {}) as { manifestId?: string; signers?: string[]; ownerSig?: string };
        const r = await setAllowlist(store, b.manifestId ?? '', b.signers ?? [], b.ownerSig ?? '');
        return { status: r.ok ? 200 : 400, body: r };
    }
    if (m === 'POST' && p === '/admin/banlist') {
        const b = (req.body ?? {}) as { manifestId?: string; signers?: string[]; ownerSig?: string };
        const r = await setBanlist(store, b.manifestId ?? '', b.signers ?? [], b.ownerSig ?? '');
        return { status: r.ok ? 200 : 400, body: r };
    }
    if (m === 'POST' && p === '/admin/max-iterations') {
        const b = (req.body ?? {}) as { manifestId?: string; maxIterations?: number; ownerSig?: string };
        const r = await setMaxIterations(store, b.manifestId ?? '', Number(b.maxIterations), b.ownerSig ?? '');
        return { status: r.ok ? 200 : 400, body: r };
    }
    // PUBLIC read: /chain/<manifestId>/status (path-encoded id, like /data/<token>).
    if (m === 'GET' && p.startsWith('/chain/') && p.endsWith('/status')) {
        const id = p.slice('/chain/'.length, p.length - '/status'.length);
        const r = await getChainStatus(store, id);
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
