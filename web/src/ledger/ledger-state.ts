/**
 * ledger-state.ts — the aggregated, render-ready status of a contributing run's ledger activity.
 * `useSampler` holds one of these while a run contributes; the {@link LedgerPanel} renders it.  The
 * folding is a PURE reducer ({@link applyEpochResult}) so it is unit-testable off React.
 */
import type { PostEpochResult } from './post-epoch';

/** One epoch's contribution outcome, as shown in the per-epoch list. */
export interface LedgerEpochEntry {
    height: number;
    /** `discovery` / `confirmation` / `rejected` / `declined` / `error`. */
    status: string;
    posted: boolean;
    reason?: string;
}

/** The live ledger status for one contributing run (chain). */
export interface LedgerRunState {
    /** the API base this run posts to (also the root of the capability + leaderboard URLs). */
    apiBase: string;
    /** the contributor's public key (hex) — the rank label. */
    contributorId: string;
    /** the chain id (= the run seed), known once the first epoch posts. */
    chainId: string | null;
    /** absolute DATA capability URL (reveals sequences + blocks), once the manifest is submitted. */
    dataUrl: string | null;
    /** absolute BOARD capability URL (reveals contributors). */
    boardUrl: string | null;
    /** the live leaderboard endpoint. */
    leaderboardUrl: string;
    /** the highest posted block height (chain height). */
    height: number;
    /** per-epoch post outcomes, in order. */
    epochs: LedgerEpochEntry[];
    /** the most recent failure / decline note, if any (non-fatal — the run continues). */
    error: string | null;
}

/** A fresh ledger status for a run about to contribute (before any epoch posts). */
export function initLedgerState(apiBase: string, contributorId: string): LedgerRunState {
    const root = apiBase.replace(/\/$/, '');
    return {
        apiBase: root, contributorId, chainId: null, dataUrl: null, boardUrl: null,
        leaderboardUrl: `${root}/leaderboard`, height: 0, epochs: [], error: null,
    };
}

/** Fold one epoch's {@link PostEpochResult} into the running status.  Pure — returns a new object. */
export function applyEpochResult(prev: LedgerRunState, chainId: string, height: number, r: PostEpochResult): LedgerRunState {
    return {
        ...prev,
        chainId,
        dataUrl: r.dataUrl ?? prev.dataUrl,
        boardUrl: r.boardUrl ?? prev.boardUrl,
        height: r.posted ? Math.max(prev.height, height) : prev.height,
        epochs: [...prev.epochs, { height: r.height, status: r.status, posted: r.posted, reason: r.reason }],
        error: r.posted ? prev.error : (r.reason ?? r.status),
    };
}

/** Fold a thrown ledger error (network etc.) into the status — never crashes the run. */
export function applyEpochError(prev: LedgerRunState, err: unknown): LedgerRunState {
    return { ...prev, error: String((err as Error)?.message ?? err) };
}
