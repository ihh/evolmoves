/**
 * ContributorKey — the device's ledger contributor identity: a compact footer badge (public key + copy)
 * that opens an "Identity" manager for the three security-sensitive operations on the key that IS this
 * contributor's ledger identity + accrued reputation:
 *   • Back up  — reveal the SECRET key (hidden by default) so it can be copied and stored/transferred.
 *   • Import   — adopt a key transferred from another machine (replaces the current key, confirmation-gated).
 *   • New key  — an explicit, irrevocable ERASE of the current key (type-to-confirm; back-up affordance).
 * The crypto/persistence is in `../ledger/contributor-key`; nothing here ever logs the secret or hits the network.
 */
import { useState } from 'react';
import {
    contributorPublicKeyHex, shortKey, resetContributorKey,
    exportContributorKeyHex, importContributorKeyHex,
} from '../ledger/contributor-key';
import { toHex } from '../../../ts/ledger/identity';

const btn: React.CSSProperties = { fontSize: '.68rem', padding: '.05rem .4rem', marginLeft: '.35rem', cursor: 'pointer' };

/** Copy `text` to the clipboard; returns whether it succeeded (clipboard API, with an execCommand fallback). */
async function copyToClipboard(text: string): Promise<boolean> {
    try {
        if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(text); return true; }
    } catch { /* fall through to legacy path */ }
    try {
        const ta = document.createElement('textarea');
        ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
        document.body.appendChild(ta); ta.focus(); ta.select();
        const ok = document.execCommand('copy');
        document.body.removeChild(ta);
        return ok;
    } catch { return false; }
}

/** A copy button that briefly shows "copied ✓". */
function CopyButton({ text, label = 'copy', style }: { text: string; label?: string; style?: React.CSSProperties }) {
    const [copied, setCopied] = useState(false);
    return (
        <button type="button" style={style ?? btn} onClick={async () => {
            if (await copyToClipboard(text)) { setCopied(true); setTimeout(() => setCopied(false), 1200); }
        }}>{copied ? 'copied ✓' : label}</button>
    );
}

/** The Identity manager modal: back up · import · new-key(erase), grouped under the current contributor id. */
function IdentityModal({ pub, onPub, onClose }: { pub: string; onPub: (p: string) => void; onClose: () => void }) {
    const [secret, setSecret] = useState<string | null>(null);      // revealed backup secret (null = hidden)
    const [importText, setImportText] = useState('');
    const [importArmed, setImportArmed] = useState(false);          // confirm gate for the destructive import
    const [importMsg, setImportMsg] = useState<{ ok: boolean; text: string } | null>(null);
    const [eraseText, setEraseText] = useState('');                 // type-to-confirm for erase
    const [eraseArmed, setEraseArmed] = useState(false);

    const reveal = () => setSecret(exportContributorKeyHex());
    const hide = () => setSecret(null);

    const doImport = () => {
        if (!importArmed) { setImportArmed(true); setImportMsg(null); return; }   // first click arms the confirm
        const res = importContributorKeyHex(importText);
        setImportArmed(false);
        if (res.ok) {
            onPub(contributorPublicKeyHex());
            setImportText(''); setSecret(null);
            setImportMsg({ ok: true, text: 'Imported ✓ — now posting as the imported identity.' });
        } else {
            setImportMsg({ ok: false, text: res.reason ?? 'Import failed.' });
        }
    };

    const doErase = () => {
        onPub(toHex(resetContributorKey().publicKey));
        setEraseText(''); setEraseArmed(false); setSecret(null);
        setImportMsg(null);
    };
    const eraseReady = eraseText.trim().toUpperCase() === 'ERASE';

    return (
        <div className="idk-overlay" role="dialog" aria-modal="true" aria-label="Manage contributor identity" onClick={onClose}>
            <div className="idk-modal" onClick={(e) => e.stopPropagation()}>
                <div className="idk-head">
                    <strong>Contributor identity</strong>
                    <button type="button" style={btn} onClick={onClose} aria-label="Close">close ✕</button>
                </div>
                <p className="small muted" style={{ margin: '.2rem 0 .6rem' }}>
                    This key IS your ledger identity and reputation. It lives only in this browser — there is no
                    server copy and no password reset. Back it up before you replace or erase it.
                </p>

                {/* Current id — the public key is safe to share */}
                <div className="idk-section">
                    <div className="idk-label">contributor id (public key — safe to share)</div>
                    <div className="idk-row">
                        <code className="idk-code idk-code-wrap">{pub}</code>
                        <CopyButton text={pub} label="copy id" />
                    </div>
                </div>

                {/* Back up — reveal the secret */}
                <div className="idk-section">
                    <div className="idk-label">Back up key</div>
                    {secret === null ? (
                        <>
                            <button type="button" className="danger" style={btn} onClick={reveal}>Reveal secret key</button>
                            <span className="small muted" style={{ marginLeft: '.5rem' }}>hidden until you click</span>
                        </>
                    ) : (
                        <>
                            <div className="idk-danger">
                                ⚠ This is your SECRET key. Anyone with it can post as you and claim your reputation.
                                Store it privately (a password manager) — never share or email it in the clear.
                            </div>
                            <div className="idk-row">
                                <code className="idk-code idk-code-wrap idk-secret">{secret}</code>
                            </div>
                            <div className="idk-row">
                                <CopyButton text={secret} label="copy secret" />
                                <button type="button" style={btn} onClick={hide}>hide</button>
                            </div>
                        </>
                    )}
                </div>

                {/* Import — adopt a transferred key */}
                <div className="idk-section">
                    <div className="idk-label">Import key (adopt an identity from another machine)</div>
                    <textarea
                        className="idk-input" rows={2} spellCheck={false} autoComplete="off"
                        placeholder="Paste a 64-character hex secret key…"
                        value={importText}
                        onChange={(e) => { setImportText(e.target.value); setImportArmed(false); setImportMsg(null); }}
                    />
                    {importArmed && (
                        <div className="idk-danger">
                            ⚠ Importing REPLACES your current key. If you haven't backed up the current key, it is
                            lost. <button type="button" className="danger" style={btn} onClick={reveal}>Back up current key first</button>
                        </div>
                    )}
                    <div className="idk-row">
                        <button type="button" className={importArmed ? 'danger' : undefined} style={btn} onClick={doImport}>
                            {importArmed ? 'Confirm replace & import' : 'Import key'}
                        </button>
                        {importArmed && <button type="button" style={btn} onClick={() => setImportArmed(false)}>cancel</button>}
                    </div>
                    {importMsg && (
                        <div className={importMsg.ok ? 'small idk-ok' : 'small idk-err'}>{importMsg.text}</div>
                    )}
                </div>

                {/* New key — irrevocable erase */}
                <div className="idk-section idk-section-danger">
                    <div className="idk-label">New key — erase current identity</div>
                    {!eraseArmed ? (
                        <>
                            <p className="small muted" style={{ margin: '.1rem 0 .35rem' }}>
                                Generating a new key <strong>permanently erases</strong> the current key and its accrued
                                reputation. It <strong>cannot be recovered</strong> unless you backed it up.
                            </p>
                            <button type="button" className="danger" style={btn} onClick={reveal}>Back up current key first</button>
                            <button type="button" style={btn} onClick={() => setEraseArmed(true)}>Erase &amp; make new key…</button>
                        </>
                    ) : (
                        <>
                            <div className="idk-danger">
                                ⚠ This is irreversible. Type <code>ERASE</code> to confirm you have backed up (or accept
                                losing) the current key.
                            </div>
                            <div className="idk-row">
                                <input
                                    className="idk-input idk-input-inline" type="text" spellCheck={false} autoComplete="off"
                                    placeholder="type ERASE" value={eraseText} onChange={(e) => setEraseText(e.target.value)}
                                />
                                <button type="button" className="danger" style={btn} disabled={!eraseReady} onClick={doErase}>
                                    Erase &amp; generate
                                </button>
                                <button type="button" style={btn} onClick={() => { setEraseArmed(false); setEraseText(''); }}>cancel</button>
                            </div>
                        </>
                    )}
                </div>
            </div>
        </div>
    );
}

export function ContributorKey() {
    const [pub, setPub] = useState(contributorPublicKeyHex);
    const [open, setOpen] = useState(false);

    return (
        <div className="small muted" title="Your device's ledger contributor key (public). Crowdsourced contributions accrue rank under it; keep the same key to keep your rank." style={{ fontVariantNumeric: 'tabular-nums' }}>
            contributor <code style={{ background: 'var(--surface-2, #f0f0f3)', padding: '.05rem .3rem', borderRadius: 4 }}>{shortKey(pub)}</code>
            <CopyButton text={pub} label="copy" />
            <button type="button" style={btn} onClick={() => setOpen(true)}>manage ⚙</button>
            {open && <IdentityModal pub={pub} onPub={setPub} onClose={() => setOpen(false)} />}
        </div>
    );
}
