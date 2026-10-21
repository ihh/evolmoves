/**
 * LlmKeyPanel — the pasted-LLM-API-key manager for the in-browser agent (Host B; `doc/archive/
 * evolbrew-agentic-interface.md` §10). It mirrors the secret-handling discipline of `ContributorKey.tsx`:
 * the key lives ONLY in this browser's localStorage (`../agent/llm-key`), is hidden by default (reveal is
 * an explicit action), Clear is confirmation-gated, and it is never logged and never networked except to
 * its LLM provider's endpoint (`../agent/llm-client`).
 *
 * Remains available alongside the assistant transcript so a rejected key can be replaced or cleared.
 */
import { useState } from 'react';
import {
    getLlmKey, setLlmKey, clearLlmKey, hasLlmKey,
    getLlmProvider, setLlmProvider, SUPPORTED_LLM_PROVIDERS, type LlmProvider,
} from '../agent/llm-key';

const btn: React.CSSProperties = { fontSize: '.68rem', padding: '.05rem .4rem', marginLeft: '.35rem', cursor: 'pointer' };

/** Human-readable provider names for the select. */
const PROVIDER_LABEL: Record<LlmProvider, string> = {
    anthropic: 'Anthropic (Claude)',
    openai: 'OpenAI (coming soon)',
};

export function LlmKeyPanel({ onChange }: { onChange?: () => void }) {
    const [provider, setProvider] = useState<LlmProvider>(getLlmProvider);
    const [stored, setStored] = useState<boolean>(hasLlmKey);
    const [paste, setPaste] = useState('');
    const [revealed, setRevealed] = useState<string | null>(null);   // the shown key (null = hidden)
    const [clearArmed, setClearArmed] = useState(false);             // confirm gate for erase
    const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

    const onProvider = (p: LlmProvider) => {
        setProvider(p);
        setLlmProvider(p);
    };

    const onSave = () => {
        const res = setLlmKey(paste);
        if (res.ok) {
            setStored(true);
            setPaste('');
            setRevealed(null);
            setClearArmed(false);
            setMsg({ ok: true, text: 'Saved ✓ — stored only in this browser.' });
            onChange?.();
        } else {
            setMsg({ ok: false, text: res.reason ?? 'Could not save the key.' });
        }
    };

    const onReveal = () => setRevealed(getLlmKey());
    const onHide = () => setRevealed(null);

    const onClear = () => {
        if (!clearArmed) { setClearArmed(true); setMsg(null); return; }   // first click arms the confirm
        const res = clearLlmKey();
        if (!res.ok) { setMsg({ ok: false, text: res.reason! }); return; }
        setStored(false);
        setRevealed(null);
        setClearArmed(false);
        setMsg({ ok: true, text: 'Cleared — the key is gone from this browser.' });
        onChange?.();
    };

    const providerName = PROVIDER_LABEL[provider].replace(/ \(.*\)$/, '');

    return (
        <section className="panel">
            <h2>LLM API key</h2>
            <div className="panel-body">
                <p className="small muted" style={{ margin: '.1rem 0 .6rem' }}>
                    Paste your own LLM-provider API key to let the in-browser agent drive your runs. Your key is
                    stored <strong>only in this browser</strong> (localStorage) and is sent <strong>only to {providerName}</strong>—
                    never to EvolBrew's servers. There is no server copy and no password reset.
                    Anyone with access to this browser can use it, so treat this device as trusted.
                </p>

                {/* Provider */}
                <div className="idk-section" style={{ borderTop: 'none', paddingTop: 0 }}>
                    <div className="idk-label">provider</div>
                    <select
                        className="admin-num" style={{ width: 'auto' }} value={provider}
                        aria-label="LLM provider"
                        onChange={(e) => onProvider(e.target.value as LlmProvider)}
                    >
                        {SUPPORTED_LLM_PROVIDERS.map((p) => (
                            <option key={p} value={p}>{PROVIDER_LABEL[p]}</option>
                        ))}
                    </select>
                </div>

                {/* Paste + save */}
                <div className="idk-section">
                    <div className="idk-label">{stored ? 'replace key' : 'paste key'}</div>
                    <input
                        className="idk-input" type="password" spellCheck={false} autoComplete="off"
                        aria-label={stored ? 'Replace API key' : 'Paste API key'}
                        placeholder="Paste your API key…"
                        value={paste}
                        onChange={(e) => { setPaste(e.target.value); setMsg(null); }}
                    />
                    <div className="idk-row">
                        <button type="button" style={btn} onClick={onSave} disabled={paste.trim() === ''}>
                            {stored ? 'Replace key' : 'Save key'}
                        </button>
                    </div>
                </div>

                {/* Stored-key controls: reveal (explicit) + clear (confirmation-gated) */}
                {stored && (
                    <div className="idk-section idk-section-danger">
                        <div className="idk-label">stored key</div>
                        {revealed === null ? (
                            <div className="idk-row">
                                <span className="small muted">A key is stored (hidden).</span>
                                <button type="button" className="danger" style={btn} onClick={onReveal}>Reveal key</button>
                            </div>
                        ) : (
                            <>
                                <div className="idk-danger">
                                    ⚠ This is your secret API key. Anyone who reads it can spend on your provider account.
                                </div>
                                <div className="idk-row">
                                    <code className="idk-code idk-code-wrap idk-secret">{revealed}</code>
                                </div>
                                <div className="idk-row">
                                    <button type="button" style={btn} onClick={onHide}>Hide</button>
                                </div>
                            </>
                        )}
                        <div className="idk-row">
                            {clearArmed && (
                                <span className="idk-danger" style={{ flex: '1 1 100%' }}>
                                    ⚠ This removes the key from this browser. It cannot be recovered — you'll have to paste it again.
                                </span>
                            )}
                            <button type="button" className={clearArmed ? 'danger' : undefined} style={btn} onClick={onClear}>
                                {clearArmed ? 'Confirm clear' : 'Clear key'}
                            </button>
                            {clearArmed && <button type="button" style={btn} onClick={() => setClearArmed(false)}>cancel</button>}
                        </div>
                    </div>
                )}

                {msg && <div role="status" className={msg.ok ? 'small idk-ok' : 'small idk-err'}>{msg.text}</div>}
            </div>
        </section>
    );
}
