/**
 * Logo assets — the "critters into the cauldron" header motif.  The pool of PhyloPic silhouettes +
 * the cauldron are synced by `npm run sync-phylopic` into `public/phylopic/` with an `index.json`
 * manifest carrying attribution.  The header shows THREE random pool entries per load, then the
 * cauldron.  Loading is best-effort: if the manifest is absent (never synced), the wordmark stands
 * alone.
 */
export interface PhylopicEntry {
    uuid: string;
    file: string;        // path under public/, e.g. "phylopic/<uuid>.svg"
    taxon: string;
    contributor: string;
    license: string;
    imageUrl: string;
}

export interface CauldronCredit {
    file: string;
    title: string;
    source: string;
    sourceUrl: string;
    license: string;
    licenseUrl: string;
}

export interface LogoManifest {
    source: string;      // "PhyloPic"
    sourceUrl: string;
    creator: string;     // "T. Michael Keesey"
    note: string;
    pool: PhylopicEntry[];
    cauldron: CauldronCredit;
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
