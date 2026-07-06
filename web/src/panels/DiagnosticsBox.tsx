/**
 * DiagnosticsBox — copyable, on-screen prod diagnostics for debugging on devices without a console
 * (e.g. iPhone). Shows the worker breadcrumbs + any error message/stack + URL/UA, in a read-only
 * textarea (tap → Select All → Copy) with a Copy button. Auto-opens on error.
 */
import { useState } from 'react';
import type { SamplerState } from '../useSampler';

export function DiagnosticsBox({ s }: { s: SamplerState }) {
    const [copied, setCopied] = useState(false);
    if (s.status === 'idle' || (!s.error && s.diagnostics.length === 0)) return null;

    const text = [
        'EvolBrew diagnostics',
        `build: ${__BUILD_SHA__}`,
        `time: ${new Date().toISOString()}`,
        `url:  ${location.href}`,
        `ua:   ${navigator.userAgent}`,
        `status: ${s.status} · iter ${s.progress.iter}/${s.progress.total}${s.seedInfo ? ' · ' + s.seedInfo : ''}`,
        s.error ? `\nERROR: ${s.error}` : '',
        s.errorStack ? `STACK:\n${s.errorStack}` : '',
        `\n--- breadcrumbs (${s.diagnostics.length}) ---`,
        ...s.diagnostics,
    ].filter(Boolean).join('\n');

    const copy = async () => {
        try { await navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1500); }
        catch { /* clipboard blocked — the textarea is selectable as a fallback */ }
    };

    return (
        <details open={!!s.error} style={{ margin: '.5rem 0', border: '1px solid var(--border)', borderRadius: 8, padding: '.4rem .6rem', background: '#fcfcfd' }}>
            <summary style={{ cursor: 'pointer', fontSize: '.72rem', textTransform: 'uppercase', letterSpacing: '.05em', color: 'var(--text-3)' }}>
                diagnostics {s.error ? '⚠' : ''}{' '}
                <button type="button" onClick={copy} style={{ marginLeft: '.5rem', fontSize: '.72rem', padding: '.1rem .5rem', cursor: 'pointer' }}>
                    {copied ? 'copied ✓' : 'copy'}
                </button>
            </summary>
            <textarea
                readOnly
                value={text}
                onFocus={(e) => e.currentTarget.select()}
                rows={Math.min(18, text.split('\n').length + 1)}
                style={{ width: '100%', marginTop: '.4rem', fontFamily: 'ui-monospace, monospace', fontSize: '.7rem', lineHeight: 1.35, whiteSpace: 'pre', overflowX: 'auto', border: '1px solid var(--border)', borderRadius: 6, padding: 6, background: '#fff', color: 'var(--text)' }}
            />
        </details>
    );
}
