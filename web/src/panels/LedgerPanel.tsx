/**
 * LedgerPanel — the live crowdsourcing-ledger status for a CONTRIBUTING run.  Shown only when the
 * opt-in "Contribute" mode is on (a reproducible CPU/WASM run): it surfaces the contributor id, the
 * chain + its shareable capability URLs, the per-epoch post outcomes, the current chain height, and a
 * link to the live leaderboard.  Pure — it renders whatever {@link LedgerRunState} it is handed.
 */
import { Panel } from './ui';
import { shortKey } from '../ledger/contributor-key';
import type { LedgerRunState } from '../ledger/ledger-state';

const STATUS_LABEL: Record<string, string> = {
    discovery: 'discovery ✓', confirmation: 'confirmation ✓', rejected: 'rejected', declined: 'declined', error: 'error',
};

export function LedgerPanel({ ledger }: { ledger: LedgerRunState }) {
    const { contributorId, chainId, dataUrl, boardUrl, leaderboardUrl, height, epochs, error } = ledger;
    return (
        <Panel title="Contributing to the ledger">
            <div className="ledger-status" style={{ fontVariantNumeric: 'tabular-nums' }}>
                <div className="ledger-row">
                    <span className="ledger-key">contributor</span>
                    <code title={contributorId}>{shortKey(contributorId)}</code>
                </div>
                <div className="ledger-row">
                    <span className="ledger-key">chain</span>
                    {chainId ? <code>{chainId}</code> : <span className="small muted">pending first epoch…</span>}
                    <span className="ledger-key" style={{ marginLeft: '.75rem' }}>height</span>
                    <code>{height}</code>
                </div>

                {(dataUrl || boardUrl) && (
                    <div className="ledger-row ledger-links">
                        {dataUrl && <a href={dataUrl} target="_blank" rel="noopener noreferrer" title="Shareable capability URL: the run's data + blocks">data URL ↗</a>}
                        {boardUrl && <a href={boardUrl} target="_blank" rel="noopener noreferrer" title="Shareable capability URL: who contributed">contributors ↗</a>}
                        <a href={leaderboardUrl} target="_blank" rel="noopener noreferrer" title="The live contributor leaderboard">leaderboard ↗</a>
                    </div>
                )}

                {epochs.length > 0 && (
                    <ul className="ledger-epochs">
                        {epochs.map((e, i) => (
                            <li key={i} className={`ledger-epoch ${e.posted ? 'ok' : 'no'}`} title={e.reason ?? ''}>
                                <span className="small muted">epoch {e.height}</span>
                                <span className="ledger-epoch-status">{STATUS_LABEL[e.status] ?? e.status}</span>
                            </li>
                        ))}
                    </ul>
                )}

                {error && <p className="small ledger-error" title={error}>⚠ {error}</p>}
                <p className="small muted">
                    Only bit-exact CPU/WASM runs contribute to the verifiable chain. Posting is a pure sink —
                    your sampling trajectory is identical whether or not you contribute.
                </p>
            </div>
        </Panel>
    );
}
