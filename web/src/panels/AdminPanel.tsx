/**
 * AdminPanel — the owner-authenticated ledger ADMIN surface (a distinct app view, not the runner panel).
 * A maintainer sees the chains THIS device's contributor identity created ("chains I own", tracked in
 * localStorage by the contribute flow), can add a chain by manifest id (owned from another device), and per
 * chain sees live public status + owner-only controls (close/reopen, allow/ban lists, finished-threshold).
 *
 * Every mutation is signed with the contributor identity via {@link LedgerAdminClient} and POSTed to the live
 * admin endpoints; the panel surfaces success/failure inline (incl. the server's rejection reason on a
 * non-owner/invalid action).  Pure presentation over the client — no sampling/runner state is touched.
 */
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Panel } from './ui';
import { LedgerAdminClient, sortedUniqueSigners, type ChainStatus } from '../ledger/admin-client';
import { shortKey } from '../ledger/contributor-key';
import {
    loadOwnedChains, addManualOwnedChain, removeOwnedChain, type OwnedChain,
} from '../ledger/owned-chains';

export function AdminPanel({ apiBase }: { apiBase: string }) {
    const client = useMemo(() => new LedgerAdminClient(apiBase), [apiBase]);
    const [chains, setChains] = useState<OwnedChain[]>(() => loadOwnedChains());
    const [manualId, setManualId] = useState('');

    const addManual = useCallback(() => {
        const id = manualId.trim();
        if (!id) return;
        setChains(addManualOwnedChain(id));
        setManualId('');
    }, [manualId]);

    const remove = useCallback((manifestId: string) => setChains(removeOwnedChain(manifestId)), []);

    return (
        <Panel title="Chain administration">
            <div className="admin-view">
                <div className="ledger-row">
                    <span className="ledger-key">administering as</span>
                    <code title={client.ownerPublicKeyHex()}>{shortKey(client.ownerPublicKeyHex())}</code>
                    <span className="small muted">— you can only administer chains this key owns.</span>
                </div>

                <div className="admin-add">
                    <input
                        type="text"
                        className="admin-add-input"
                        placeholder="Manage a chain by manifest id (e.g. owned from another device)…"
                        value={manualId}
                        onChange={(e) => setManualId(e.target.value)}
                        onKeyDown={(e) => { if (e.key === 'Enter') addManual(); }}
                        spellCheck={false}
                    />
                    <button type="button" onClick={addManual} disabled={!manualId.trim()}>Add chain</button>
                </div>

                {chains.length === 0 ? (
                    <p className="admin-empty small muted">
                        No chains yet. Contribute a run to the ledger (the “Contribute” toggle on the builder) to
                        start one you own, or paste a manifest id above to manage a chain you own from another
                        device.
                    </p>
                ) : (
                    <ul className="admin-chain-list">
                        {chains.map((c) => (
                            <ChainAdminCard key={c.manifestId} chain={c} client={client} onRemove={() => remove(c.manifestId)} />
                        ))}
                    </ul>
                )}
            </div>
        </Panel>
    );
}

/** One line of a status readout. */
function Stat({ label, value }: { label: string; value: string | number }) {
    return (
        <div className="admin-stat">
            <span className="admin-stat-label">{label}</span>
            <span className="admin-stat-value">{value}</span>
        </div>
    );
}

type Note = { kind: 'ok' | 'err'; text: string } | null;

function ChainAdminCard({ chain, client, onRemove }: { chain: OwnedChain; client: LedgerAdminClient; onRemove: () => void }) {
    const [status, setStatus] = useState<ChainStatus | null>(null);
    const [loading, setLoading] = useState(false);
    const [note, setNote] = useState<Note>(null);
    const [busy, setBusy] = useState(false);
    // editable list drafts (newline/space/comma-separated hex keys) + the finished-threshold draft.
    const [allow, setAllow] = useState('');
    const [ban, setBan] = useState('');
    const [maxIters, setMaxIters] = useState('');
    const [confirmClose, setConfirmClose] = useState(false);

    const refresh = useCallback(async () => {
        setLoading(true);
        const s = await client.status(chain.manifestId);
        setStatus(s);
        setLoading(false);
    }, [client, chain.manifestId]);

    useEffect(() => { void refresh(); }, [refresh]);

    // Run one admin mutation: show a spinner, surface the server verdict, then refresh the live status.
    const run = useCallback(async (label: string, action: () => Promise<{ ok: boolean; reason?: string }>) => {
        setBusy(true);
        setNote(null);
        const r = await action();
        setNote(r.ok ? { kind: 'ok', text: `${label} ✓` } : { kind: 'err', text: `${label} failed: ${r.reason ?? 'unknown error'}` });
        setBusy(false);
        await refresh();
    }, [refresh]);

    const parseKeys = (s: string): string[] => sortedUniqueSigners(s.split(/[\s,]+/));

    const id = chain.manifestId;
    const closed = status?.closed ?? false;

    return (
        <li className="admin-chain">
            <div className="admin-chain-head">
                <code className="admin-chain-id" title={id}>{shortKey(id)}</code>
                <div className="admin-chain-badges">
                    {status?.tier && <span className="admin-badge tier">{status.tier}</span>}
                    {closed && <span className="admin-badge closed">closed</span>}
                    {status?.finished && <span className="admin-badge finished">finished</span>}
                </div>
                <div className="admin-chain-actions">
                    <button type="button" className="admin-mini" onClick={() => void refresh()} disabled={loading}>{loading ? '…' : 'refresh'}</button>
                    <button type="button" className="admin-mini ghost" onClick={onRemove} title="Remove from this device's list (does not touch the server)">remove</button>
                </div>
            </div>

            {(chain.dataUrl || chain.boardUrl) && (
                <div className="ledger-row ledger-links admin-links">
                    {chain.dataUrl && <a href={chain.dataUrl} target="_blank" rel="noopener noreferrer">data URL ↗</a>}
                    {chain.boardUrl && <a href={chain.boardUrl} target="_blank" rel="noopener noreferrer">contributors ↗</a>}
                </div>
            )}

            {status && !status.ok && <p className="small admin-note err">⚠ {status.reason ?? 'chain not found'}</p>}

            {status?.ok && (
                <div className="admin-stats">
                    <Stat label="height" value={status.height ?? -1} />
                    <Stat label="blocks" value={status.totalBlocks ?? 0} />
                    <Stat label="confirmed" value={`${status.confirmedBlocks ?? 0} / ${status.totalBlocks ?? 0}`} />
                    <Stat label="contributors" value={status.contributors ?? 0} />
                    <Stat label="chains" value={status.chains ?? 0} />
                    <Stat label="epoch size" value={status.epochSize ?? 0} />
                    {status.maxIterations !== undefined && <Stat label="max iters" value={status.maxIterations} />}
                    <Stat label="allowlist" value={status.allowlistSize ?? 0} />
                    <Stat label="banlist" value={status.banlistSize ?? 0} />
                    {status.tierMix && Object.keys(status.tierMix).length > 0 &&
                        <Stat label="tier mix" value={Object.entries(status.tierMix).map(([t, n]) => `${t}:${n}`).join('  ')} />}
                </div>
            )}

            <div className="admin-controls">
                {/* Close / reopen (destructive close ⇒ explicit confirm). */}
                <div className="admin-control">
                    {closed ? (
                        <button type="button" onClick={() => void run('reopen', () => client.reopen(id))} disabled={busy}>Reopen chain</button>
                    ) : !confirmClose ? (
                        <button type="button" className="danger" onClick={() => setConfirmClose(true)} disabled={busy}>Close chain…</button>
                    ) : (
                        <span className="admin-confirm">
                            <span className="small">Close this chain? No further blocks will be accepted.</span>
                            <button type="button" className="danger" onClick={() => { setConfirmClose(false); void run('close', () => client.close(id)); }} disabled={busy}>Confirm close</button>
                            <button type="button" className="admin-mini ghost" onClick={() => setConfirmClose(false)}>cancel</button>
                        </span>
                    )}
                </div>

                {/* Allowlist editor (whole-list replace; empty ⇒ open). */}
                <div className="admin-control">
                    <label className="admin-control-label">Signer allowlist <span className="small muted">(restrict who may contribute; blank = open)</span></label>
                    <textarea className="admin-keys" rows={2} placeholder="hex pubkeys, whitespace/comma separated" value={allow} onChange={(e) => setAllow(e.target.value)} spellCheck={false} />
                    <div className="admin-control-actions">
                        <button type="button" onClick={() => void run('set allowlist', () => client.setAllowlist(id, parseKeys(allow)))} disabled={busy}>Save allowlist ({parseKeys(allow).length})</button>
                        <button type="button" className="admin-mini ghost" onClick={() => { setAllow(''); void run('clear allowlist', () => client.setAllowlist(id, [])); }} disabled={busy}>Clear</button>
                    </div>
                </div>

                {/* Banlist editor (whole-list replace; overrides allowlist). */}
                <div className="admin-control">
                    <label className="admin-control-label">Signer banlist <span className="small muted">(always rejected; overrides allowlist)</span></label>
                    <textarea className="admin-keys" rows={2} placeholder="hex pubkeys, whitespace/comma separated" value={ban} onChange={(e) => setBan(e.target.value)} spellCheck={false} />
                    <div className="admin-control-actions">
                        <button type="button" className="danger" onClick={() => void run('set banlist', () => client.setBanlist(id, parseKeys(ban)))} disabled={busy}>Save banlist ({parseKeys(ban).length})</button>
                        <button type="button" className="admin-mini ghost" onClick={() => { setBan(''); void run('clear banlist', () => client.setBanlist(id, [])); }} disabled={busy}>Clear</button>
                    </div>
                </div>

                {/* Finished threshold (max iterations). */}
                <div className="admin-control">
                    <label className="admin-control-label">Finished threshold <span className="small muted">(stop serving work at this MCMC iteration count)</span></label>
                    <div className="admin-control-actions">
                        <input type="number" min={1} className="admin-num" placeholder="max iterations" value={maxIters} onChange={(e) => setMaxIters(e.target.value)} />
                        <button
                            type="button"
                            onClick={() => void run('set max iterations', () => client.setMaxIterations(id, Number(maxIters)))}
                            disabled={busy || !(Number(maxIters) > 0)}
                        >Set</button>
                    </div>
                </div>
            </div>

            {note && <p className={`small admin-note ${note.kind}`}>{note.text}</p>}
        </li>
    );
}
