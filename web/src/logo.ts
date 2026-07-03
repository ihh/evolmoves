/**
 * Logo assets — the "organisms falling into the potion" header motif.  A pool of PhyloPic
 * silhouettes is synced by `npm run sync-phylopic` into `public/phylopic/` with an `index.json`
 * manifest carrying attribution.  The header shows THREE random pool entries per load, falling into
 * the potion pot (`public/pot.svg` — a separate public-domain asset, not synced, no credit needed).
 * Loading is best-effort: if the manifest is absent (never synced), the wordmark stands alone.
 */

/** The potion pot (public domain, OpenClipart via freesvg.org) — a static asset under public/. */
export const POT_FILE = 'pot.svg';

export interface PhylopicEntry {
    uuid: string;
    file: string;        // path under public/, e.g. "phylopic/<uuid>.svg"
    taxon: string;
    contributor: string;
    license: string;
    imageUrl: string;
    /** Intrinsic SVG dimensions (from viewBox) — passed as the <img> width/height so the browser
     *  reserves the aspect box BEFORE the SVG loads (no width-pop / layout shift on load). */
    w?: number;
    h?: number;
}

export interface LogoManifest {
    source: string;      // "PhyloPic"
    sourceUrl: string;
    creator: string;     // "T. Michael Keesey"
    note: string;
    pool: PhylopicEntry[];
}

/** Fetch the synced logo manifest, or null if it hasn't been generated yet. */
export async function loadLogo(): Promise<LogoManifest | null> {
    try {
        const res = await fetch(`${import.meta.env.BASE_URL}phylopic/index.json`);
        if (!res.ok) return null;
        return (await res.json()) as LogoManifest;
    } catch {
        return null;
    }
}

/** Pick `n` distinct random entries from the pool (fewer if the pool is smaller). */
export function pickRandom<T>(items: T[], n: number): T[] {
    const copy = [...items];
    for (let i = copy.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy.slice(0, Math.min(n, copy.length));
}
