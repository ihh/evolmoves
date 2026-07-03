#!/usr/bin/env node
/**
 * phylopic-select — finalise the header critter pool from a gallery SELECTION.
 *
 *   node scripts/phylopic-select.mjs <candidatesDir> <selection.tsv>
 *
 * <candidatesDir> is the output of phylopic-candidates.mjs (SVGs + candidates.json).
 * <selection.tsv> is one "<uuid>\t<taxon>" line per chosen silhouette (the gallery's Copy output).
 * Copies the chosen SVGs into web/public/phylopic/ and rewrites index.json (same shape sync-phylopic
 * emits, minus generatedAt), replacing the previous pool.  Re-run any time you re-curate.
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const CAND_DIR = path.resolve(process.argv[2]);
const SEL_TSV = path.resolve(process.argv[3]);
const OUT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'public', 'phylopic');

const uuids = fs.readFileSync(SEL_TSV, 'utf8').trim().split('\n')
    .map((l) => l.split('\t')[0].trim()).filter(Boolean);

const { build, groups } = JSON.parse(fs.readFileSync(path.join(CAND_DIR, 'candidates.json'), 'utf8'));
const byUuid = new Map();
for (const g of groups) for (const e of g.entries) byUuid.set(e.uuid, e);

fs.mkdirSync(OUT_DIR, { recursive: true });
for (const f of fs.readdirSync(OUT_DIR)) {
    if (f.endsWith('.svg') || f === 'index.json') fs.rmSync(path.join(OUT_DIR, f));
}

const pool = [];
const missing = [];
for (const uuid of uuids) {
    const e = byUuid.get(uuid);
    if (!e) { missing.push(uuid); continue; }
    fs.copyFileSync(path.join(CAND_DIR, e.file), path.join(OUT_DIR, `${uuid}.svg`));
    pool.push({
        uuid,
        file: `phylopic/${uuid}.svg`,
        taxon: e.taxon,
        contributor: e.contributor,
        license: e.license,
        imageUrl: `https://www.phylopic.org/images/${uuid}`,
    });
}

const manifest = {
    phylopicBuild: build,
    source: 'PhyloPic',
    sourceUrl: 'https://www.phylopic.org/',
    creator: 'T. Michael Keesey',
    note: 'Curated selection (CC0 / Public Domain) spanning the tree of life.',
    pool,
};
fs.writeFileSync(path.join(OUT_DIR, 'index.json'), JSON.stringify(manifest, null, 2) + '\n');
console.error(`Wrote ${pool.length} silhouettes → ${OUT_DIR}`);
if (missing.length) console.error(`WARNING: ${missing.length} uuid(s) not in candidates: ${missing.join(', ')}`);
