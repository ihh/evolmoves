#!/usr/bin/env node
/**
 * sync-phylopic — download a pool of random PhyloPic silhouette SVGs into web/public/phylopic/,
 * with an index.json carrying attribution.
 *
 *   node scripts/sync-phylopic.mjs            # default pool of 12
 *   node scripts/sync-phylopic.mjs 50         # custom pool size
 *
 * The header renders three RANDOM entries from the pool per page load, falling into the potion pot
 * (`public/pot.svg`, a separate public-domain asset — NOT synced here).  We filter to
 * NO-OBLIGATION licences (CC0 / Public Domain Mark) so the silhouettes carry no per-image
 * attribution/share-alike/NC constraints; the footer credits PhyloPic + its creator T. Michael
 * Keesey (courtesy).
 *
 * PhyloPic API: https://api.phylopic.org (v2, HAL+JSON).
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const POOL_SIZE = Number(process.argv[2] ?? 12);
const OUT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'public', 'phylopic');
const API = 'https://api.phylopic.org';

// Licences with NO downstream obligation — safe to show unattributed on a product site.
const NO_OBLIGATION = [
    'creativecommons.org/publicdomain/zero',
    'creativecommons.org/publicdomain/mark',
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function getJSON(url) {
    const res = await fetch(url, { redirect: 'follow' });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
    return res.json();
}

async function download(url, dest) {
    const res = await fetch(url, { redirect: 'follow' });
    if (!res.ok) throw new Error(`${res.status} for ${url}`);
    const buf = Buffer.from(await res.arrayBuffer());
    fs.writeFileSync(dest, buf);
    return buf.length;
}

function isNoObligation(licenseHref) {
    return NO_OBLIGATION.some((l) => (licenseHref ?? '').includes(l));
}

async function main() {
    fs.mkdirSync(OUT_DIR, { recursive: true });
    // Clean the previous pool so a re-sync doesn't accumulate stale UUID SVGs (pot.svg lives in
    // public/, not here, so it is untouched).
    for (const f of fs.readdirSync(OUT_DIR)) {
        if (f.endsWith('.svg') || f === 'index.json') fs.rmSync(path.join(OUT_DIR, f));
    }

    const root = await getJSON(`${API}/?build=`);
    const build = root.build;
    const index = await getJSON(`${API}/images?build=${build}`);
    const totalPages = index.totalPages;
    console.error(`PhyloPic build ${build}: ${index.totalItems} images / ${totalPages} pages. Collecting ${POOL_SIZE} CC0/PDM silhouettes…`);

    const pool = [];
    const seen = new Set();
    // Visit random pages until the pool is full (each page has ~48 items, mostly CC0).
    const pageOrder = Array.from({ length: totalPages }, (_, i) => i).sort(() => Math.random() - 0.5);
    for (const page of pageOrder) {
        if (pool.length >= POOL_SIZE) break;
        const coll = await getJSON(`${API}/images?build=${build}&page=${page}&embed_items=true`);
        const items = (coll._embedded?.items ?? []).sort(() => Math.random() - 0.5);
        for (const im of items) {
            if (pool.length >= POOL_SIZE) break;
            const licenseHref = im._links?.license?.href;
            const vector = im._links?.vectorFile?.href;
            if (!vector || !isNoObligation(licenseHref) || seen.has(im.uuid)) continue;
            seen.add(im.uuid);
            const file = `phylopic/${im.uuid}.svg`;
            try {
                const bytes = await download(vector, path.join(OUT_DIR, `${im.uuid}.svg`));
                pool.push({
                    uuid: im.uuid,
                    file,
                    taxon: im._links?.specificNode?.title ?? im._links?.generalNode?.title ?? 'organism',
                    contributor: im._links?.contributor?.title ?? 'unknown',
                    license: licenseHref,
                    imageUrl: `https://www.phylopic.org/images/${im.uuid}`,
                });
                console.error(`  + ${pool.length}/${POOL_SIZE} ${im._links?.specificNode?.title ?? im.uuid} (${bytes} B)`);
            } catch (e) {
                console.error(`  ! skip ${im.uuid}: ${e.message}`);
            }
            await sleep(60);   // be polite to images.phylopic.org
        }
    }

    const manifest = {
        generatedAt: new Date().toISOString(),
        phylopicBuild: build,
        source: 'PhyloPic',
        sourceUrl: 'https://www.phylopic.org/',
        creator: 'T. Michael Keesey',
        note: 'Silhouettes filtered to CC0 / Public Domain (no per-image attribution required).',
        pool,
    };
    fs.writeFileSync(path.join(OUT_DIR, 'index.json'), JSON.stringify(manifest, null, 2) + '\n');
    console.error(`Wrote ${pool.length} silhouettes + index.json → ${OUT_DIR}`);
}

main().catch((e) => {
    console.error(`sync-phylopic failed: ${e.message}`);
    process.exit(1);
});
