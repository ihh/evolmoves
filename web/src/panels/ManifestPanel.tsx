/**
 * ManifestPanel — the live `manifest.json` preview + download.  Shows the build error when the config
 * is incomplete (e.g. a value-flag plugin missing its value); otherwise renders the pretty-printed
 * manifest and a download button (the file runs unchanged via `evolmoves launch manifest.json`).
 */
import type { RunManifest } from '../../../ts/evolbrew/manifest-builder';
import { Panel } from './ui';

export function ManifestPanel({ built, inputPath }: {
    built: { manifest: RunManifest | null; err: string | null } | null;
    inputPath: string;
}) {
    const download = () => {
        if (!built?.manifest) return;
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
                <div className="build-error">⚠ {built.err}</div>
            ) : (
                <>
                    <div className="actions">
                        <button onClick={download}>Download manifest.json</button>
                        <span className="run-hint">then <code>evolmoves launch manifest.json</code></span>
                    </div>
                    {!inputPath && (
                        <p className="muted small">The input path shown is a placeholder — set the input alignment before running.</p>
                    )}
                    <pre className="manifest">{JSON.stringify(built?.manifest, null, 2)}</pre>
                </>
            )}
        </Panel>
    );
}
