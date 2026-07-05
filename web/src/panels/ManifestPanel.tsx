/**
 * ManifestPanel — the live `manifest.json` preview + download.  Shows the build error when the config
 * is incomplete; otherwise renders the pretty-printed manifest and a download button (the file runs
 * unchanged via `evolmoves launch manifest.json`).
 */
import type { RunManifest } from '../../../ts/evolbrew/manifest-builder';
import type { PluginDescriptor } from '../registry';
import { Panel } from './ui';
import { SPEC_BY_KEY, humanizeOptionLabel } from './model-helpers';

/**
 * (M12) Turn a raw builder throw into user-facing text — ONE generic pass, no per-error strings: drop the
 * internal `manifest-builder:` prefix, replace every internal plugin id with its display name, and replace
 * `option 'key'` with the humanized field label.  Works for any builder error (M8 required-option, M9
 * alphabet, M10 required-input, M2 conflict).
 */
function humanizeManifestError(raw: string, plugins: PluginDescriptor[]): string {
    let msg = raw.replace(/^manifest-builder:\s*/, '');
    for (const p of plugins) msg = msg.split(`'${p.name}'`).join(`“${p.displayName}”`);
    msg = msg.replace(/option '([^']+)'/g, (_, key) => {
        const spec = SPEC_BY_KEY.get(key);
        return `field “${spec ? humanizeOptionLabel(spec) : key}”`;
    });
    return msg;
}

export function ManifestPanel({ built, inputReady, plugins }: {
    built: { manifest: RunManifest | null; err: string | null } | null;
    /** True once an input alignment is available — a typed run-machine path OR data prepared in the
     *  browser (embedded inline as `inputData`).  Gates the download so a placeholder-only manifest
     *  can't be shipped. */
    inputReady: boolean;
    plugins: PluginDescriptor[];
}) {
    const download = () => {
        if (!built?.manifest || !inputReady) return;
        const blob = new Blob([JSON.stringify(built.manifest, null, 2) + '\n'], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'manifest.json';
        a.click();
        URL.revokeObjectURL(url);
    };

    return (
        <Panel title="manifest.json">
            {built?.err ? (
                <div className="build-error">⚠ {humanizeManifestError(built.err, plugins)}</div>
            ) : (
                <>
                    <div className="actions">
                        <button onClick={download} disabled={!inputReady}>Download manifest.json</button>
                        <span className="run-hint">then <code>evolmoves launch manifest.json</code></span>
                    </div>
                    {!inputReady && (
                        <p className="muted small">Set the input alignment above before downloading — the manifest currently
                            carries a placeholder input path and would fail at launch.</p>
                    )}
                    <pre className="manifest">{JSON.stringify(built?.manifest, null, 2)}</pre>
                </>
            )}
        </Panel>
    );
}
