/**
 * admin-client.ts — the browser side of the owner-authenticated ledger ADMIN surface (the AdminPanel).
 * Each mutation is signed with THIS device's contributor identity — the same key the contribute flow
 * submits manifests with, so it can administer only the chains it owns — over the canonical admin message
 * {@link adminActionMessage} (reused from the kernel handlers so the client + server agree byte-for-byte on
 * what is signed).  Crypto is reused from `ts/ledger/identity`; NOTHING is reimplemented here.
 *
 * The message BINDS (action, manifestId, arg): a captured "ban alice" signature can't be replayed as "ban
 * bob" (different arg) nor against another chain (manifestId in the message).  For the list mutations the
 * signed `arg` is the canonical `sortedUnique(signers).join(',')` — the SAME list is sent as the body, so
 * the server's re-derivation matches (whole-list replace: `[]` clears).
 */
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { adminActionMessage, type ChainStatus, type AdminResult } from '../../../ts/ledger/ledger-handlers';
import { signBytes, toHex, type LedgerIdentity } from '../../../ts/ledger/identity';
import { loadOrCreateContributorKey } from './contributor-key';

/** Canonical sorted, de-duplicated signer list — matches the server's `sortedUnique` so the signed `arg`
 *  (its `.join(',')`) and the body `signers` commit to the SAME set regardless of input order/dupes. */
export function sortedUniqueSigners(signers: string[]): string[] {
    return [...new Set(signers.map((s) => s.trim()).filter(Boolean))].sort();
}

export type { ChainStatus } from '../../../ts/ledger/ledger-handlers';

/** A client for the owner-authenticated admin endpoints + the public status read.  `identity` defaults to
 *  this device's contributor key (the owner of chains it created); `fetchImpl` is injectable for tests
 *  (an in-process `createLedgerServer`, NEVER the live API). */
export class LedgerAdminClient {
    constructor(
        private readonly baseUrl: string,
        private readonly identity: LedgerIdentity = loadOrCreateContributorKey(),
        private readonly fetchImpl: typeof fetch = fetch,
    ) {}

    /** The contributor/owner public key (hex) administering with this client. */
    ownerPublicKeyHex(): string { return toHex(this.identity.publicKey); }

    /** Sign the canonical admin message for (action, manifestId, arg) with the owner identity → hex sig. */
    signAction(action: string, manifestId: string, arg = ''): string {
        return toHex(signBytes(this.identity, utf8ToBytes(adminActionMessage(action, manifestId, arg))));
    }

    private async postAdmin(path: string, body: Record<string, unknown>): Promise<AdminResult> {
        try {
            const r = await this.fetchImpl(`${this.baseUrl}${path}`, {
                method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
            });
            return (await r.json()) as AdminResult;
        } catch (e) {
            return { ok: false, reason: String((e as Error)?.message ?? e) };
        }
    }

    /** Close a chain (no further blocks accepted / no work served). */
    close(manifestId: string): Promise<AdminResult> {
        return this.postAdmin('/admin/close', { manifestId, ownerSig: this.signAction('close', manifestId) });
    }

    /** Reopen a closed chain. */
    reopen(manifestId: string): Promise<AdminResult> {
        return this.postAdmin('/admin/reopen', { manifestId, ownerSig: this.signAction('reopen', manifestId) });
    }

    /** Replace the signer allowlist (empty ⇒ open to all). Signs the canonical sorted-unique list. */
    setAllowlist(manifestId: string, signers: string[]): Promise<AdminResult> {
        const list = sortedUniqueSigners(signers);
        return this.postAdmin('/admin/allowlist', { manifestId, signers: list, ownerSig: this.signAction('set-allowlist', manifestId, list.join(',')) });
    }

    /** Replace the signer banlist (overrides the allowlist; empty ⇒ clears). Signs the sorted-unique list. */
    setBanlist(manifestId: string, signers: string[]): Promise<AdminResult> {
        const list = sortedUniqueSigners(signers);
        return this.postAdmin('/admin/banlist', { manifestId, signers: list, ownerSig: this.signAction('set-banlist', manifestId, list.join(',')) });
    }

    /** Set the scheduler "finished" threshold (in MCMC iterations). The body field is `maxIterations`
     *  (see `dispatch.ts`); the signed arg is `String(n)`. */
    setMaxIterations(manifestId: string, n: number): Promise<AdminResult> {
        return this.postAdmin('/admin/max-iterations', { manifestId, maxIterations: n, ownerSig: this.signAction('set-max-iterations', manifestId, String(n)) });
    }

    /** PUBLIC read: live chain status/progress (no auth). Returns `{ok:false, reason}` on an unknown chain
     *  or a network error, so the UI can surface it without throwing. */
    async status(manifestId: string): Promise<ChainStatus> {
        try {
            const r = await this.fetchImpl(`${this.baseUrl}/chain/${encodeURIComponent(manifestId)}/status`);
            return (await r.json()) as ChainStatus;
        } catch (e) {
            return { ok: false, reason: String((e as Error)?.message ?? e) };
        }
    }
}
