/**
 * owned-chains.ts — the browser's persistent list of ledger chains THIS device's contributor identity
 * created (i.e. whose manifest was submitted under our key).  The contribute flow (`useSampler` →
 * `postEpochToLedger`) records one on each successful epoch post; the admin page (`AdminPanel`) reads it
 * so a maintainer sees "chains I own" across sessions on this device.  Purely a convenience cache — the
 * server is the source of truth for ownership (an admin action still fails if we are not the manifest's
 * owner), so a manually-entered manifestId works too (a chain owned from another device).
 *
 * Kept separate from the contributor KEY (which is the identity itself) so clearing owned-chains never
 * touches the key, and vice-versa.
 */
const LS_KEY = 'evolbrew.ownedChains.v1';

/** One owned chain, as tracked in localStorage.  URLs are the capability links the manifest-submit
 *  returned (absolute, rooted at the ledger API base); absent for a manually-entered chain. */
export interface OwnedChain {
    /** the manifest hash = the chain's stable id (what the admin/status endpoints key on). */
    manifestId: string;
    /** absolute DATA capability URL (reveals sequences + blocks), when known. */
    dataUrl?: string;
    /** absolute BOARD capability URL (reveals contributors), when known. */
    boardUrl?: string;
    /** epoch-ms this chain was first recorded on this device. */
    createdAt: number;
}

function safeLocalStorage(): Storage | null {
    try { return typeof localStorage !== 'undefined' ? localStorage : null; } catch { return null; }
}

/** Load the owned-chain list (most-recent first).  Never throws — a corrupt/absent entry ⇒ []. */
export function loadOwnedChains(): OwnedChain[] {
    const raw = safeLocalStorage()?.getItem(LS_KEY);
    if (!raw) return [];
    try {
        const arr = JSON.parse(raw) as OwnedChain[];
        return Array.isArray(arr) ? arr.filter((c) => c && typeof c.manifestId === 'string') : [];
    } catch { return []; }
}

function save(chains: OwnedChain[]): void {
    try { safeLocalStorage()?.setItem(LS_KEY, JSON.stringify(chains)); } catch { /* quota / private mode — best-effort */ }
}

/**
 * Upsert an owned chain (dedup by `manifestId`).  Keeps the earliest `createdAt` but refreshes the
 * capability URLs when newly known (an idempotent manifest re-submit returns them every epoch).  New
 * chains sort to the front (most-recent first).  Returns the updated list.
 */
export function recordOwnedChain(entry: OwnedChain): OwnedChain[] {
    const chains = loadOwnedChains();
    const existing = chains.find((c) => c.manifestId === entry.manifestId);
    if (existing) {
        existing.dataUrl = entry.dataUrl ?? existing.dataUrl;
        existing.boardUrl = entry.boardUrl ?? existing.boardUrl;
        save(chains);
        return chains;
    }
    const next = [{ ...entry, createdAt: entry.createdAt || Date.now() }, ...chains];
    save(next);
    return next;
}

/** Record a manually-entered manifestId (a chain owned from another device — no capability URLs). No-op
 *  if it is already tracked. Returns the updated list. */
export function addManualOwnedChain(manifestId: string): OwnedChain[] {
    const id = manifestId.trim();
    if (!id) return loadOwnedChains();
    return recordOwnedChain({ manifestId: id, createdAt: Date.now() });
}

/** Drop a chain from the local list (does not touch the server). Returns the updated list. */
export function removeOwnedChain(manifestId: string): OwnedChain[] {
    const next = loadOwnedChains().filter((c) => c.manifestId !== manifestId);
    save(next);
    return next;
}
