/**
 * ContributorKey — a small badge showing this device's ledger contributor key (public key), with copy +
 * regenerate.  The crypto/persistence is in `../ledger/contributor-key`.  Contributions accrue rank under
 * this public label; regenerating abandons the old key's rank (unless linked to a home key).
 */
import { useState } from 'react';
import { contributorPublicKeyHex, shortKey, resetContributorKey } from '../ledger/contributor-key';
import { toHex } from '../../../ts/ledger/identity';

const btn: React.CSSProperties = { fontSize: '.68rem', padding: '.05rem .4rem', marginLeft: '.35rem', cursor: 'pointer' };

export function ContributorKey() {
    const [pub, setPub] = useState(contributorPublicKeyHex);
    const [copied, setCopied] = useState(false);
    const [arming, setArming] = useState(false);

    const copy = async () => {
        try { await navigator.clipboard.writeText(pub); setCopied(true); setTimeout(() => setCopied(false), 1200); } catch { /* clipboard blocked */ }
    };
    const regen = () => {
        if (!arming) { setArming(true); setTimeout(() => setArming(false), 3000); return; }   // two-click confirm
        setPub(toHex(resetContributorKey().publicKey));
        setArming(false);
    };

    return (
        <div className="small muted" title="Your device's ledger contributor key (public). Crowdsourced contributions accrue rank under it; keep the same key to keep your rank." style={{ fontVariantNumeric: 'tabular-nums' }}>
            contributor <code style={{ background: 'var(--surface-2, #f0f0f3)', padding: '.05rem .3rem', borderRadius: 4 }}>{shortKey(pub)}</code>
            <button type="button" style={btn} onClick={copy}>{copied ? 'copied ✓' : 'copy'}</button>
            <button type="button" style={btn} onClick={regen}>{arming ? 'confirm new key?' : 'new key'}</button>
        </div>
    );
}
