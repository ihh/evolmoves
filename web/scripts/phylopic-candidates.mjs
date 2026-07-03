#!/usr/bin/env node
/**
 * phylopic-candidates — build a PHYLOGENETICALLY DIVERSE candidate pool of PhyloPic silhouettes by
 * sampling CC0/Public-Domain images from a curated list of clades spanning the tree of life (rather
 * than uniform-random, which over-weights arthropods + dinosaurs).  Downloads the SVGs + a
 * candidates.json into an output dir for review (e.g. a selection gallery); NOT the final web pool.
 *
 *   node scripts/phylopic-candidates.mjs <outDir> [perClade]
 *
 * Once the good ones are chosen, copy them into web/public/phylopic/ + regenerate index.json.
 */
import * as fs from 'node:fs';
import * as path from 'node:path';

const OUT_DIR = path.resolve(process.argv[2] ?? '/tmp/phylopic-candidates');
const PER_CLADE = Number(process.argv[3] ?? 2);
const API = 'https://api.phylopic.org';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Curated clades spanning the tree of life.  Grouped for the gallery; names PhyloPic resolves.
const CLADES = [
    ['Vertebrates — mammals', ['Primates', 'Carnivora', 'Cetacea', 'Chiroptera', 'Rodentia', 'Proboscidea', 'Marsupialia', 'Perissodactyla']],
    ['Vertebrates — other tetrapods', ['Aves', 'Crocodylia', 'Testudines', 'Serpentes', 'Lacertilia', 'Anura', 'Caudata', 'Dinosauria', 'Pterosauria']],
    ['Vertebrates — fish', ['Actinopterygii', 'Chondrichthyes', 'Dipnoi', 'Petromyzontida', 'Coelacanthimorpha']],
    ['Arthropods', ['Coleoptera', 'Lepidoptera', 'Hymenoptera', 'Diptera', 'Odonata', 'Orthoptera', 'Arachnida', 'Malacostraca', 'Myriapoda', 'Trilobita']],
    ['Other invertebrates', ['Gastropoda', 'Cephalopoda', 'Bivalvia', 'Annelida', 'Nematoda', 'Platyhelminthes', 'Cnidaria', 'Echinodermata', 'Porifera', 'Tardigrada', 'Ctenophora', 'Rotifera']],
    ['Plants & algae', ['Magnoliopsida', 'Pinopsida', 'Polypodiopsida', 'Bryophyta', 'Chlorophyta', 'Rhodophyta', 'Phaeophyceae']],
    ['Fungi, protists & microbes', ['Basidiomycota', 'Ascomycota', 'Amoebozoa', 'Ciliophora', 'Dinoflagellata', 'Foraminifera', 'Radiolaria', 'Euglenozoa', 'Bacteria', 'Archaea', 'Cyanobacteria']],
];

async function getJSON(u) {
    const r = await fetch(u, { redirect: 'follow' });
    if (!r.ok) throw new Error(`${r.status} ${u}`);
    return r.json();
}
function isCC0(href) { return (href ?? '').includes('publicdomain'); }

async function main() {
    fs.mkdirSync(OUT_DIR, { recursive: true });
    const build = (await getJSON(`${API}/?build=`)).build;
    const groups = [];
    const seen = new Set();

    for (const [groupName, clades] of CLADES) {
        const entries = [];
        for (const clade of clades) {
            try {
                const nodes = await getJSON(`${API}/nodes?build=${build}&filter_name=${encodeURIComponent(clade.toLowerCase())}&page=0&embed_items=true`);
                const node = (nodes._embedded?.items ?? [])[0];
                if (!node) { console.error(`  ? ${clade}: no node`); continue; }
                const cladeHref = node._links.cladeImages.href;
                // Index first (for page count), then a random page for variety.
                const idx = await getJSON(`${API}${cladeHref}&page=0`);
                const pages = idx.totalPages ?? 1;
                const page = Math.floor(Math.random() * pages);
                const coll = await getJSON(`${API}${cladeHref}&page=${page}&embed_items=true`);
                const cc0 = (coll._embedded?.items ?? [])
                    .filter((im) => isCC0(im._links?.license?.href) && im._links?.vectorFile && !seen.has(im.uuid))
                    .sort(() => Math.random() - 0.5)
                    .slice(0, PER_CLADE);
                for (const im of cc0) {
                    seen.add(im.uuid);
                    const file = `${im.uuid}.svg`;
                    const res = await fetch(im._links.vectorFile.href, { redirect: 'follow' });
                    if (!res.ok) continue;
                    fs.writeFileSync(path.join(OUT_DIR, file), Buffer.from(await res.arrayBuffer()));
                    entries.push({
                        uuid: im.uuid,
                        file,
                        clade,
                        taxon: im._links?.specificNode?.title ?? clade,
                        contributor: im._links?.contributor?.title ?? 'unknown',
                        license: im._links?.license?.href,
                    });
                    await sleep(50);
                }
                console.error(`  + ${clade}: ${cc0.length}`);
            } catch (e) {
                console.error(`  ! ${clade}: ${e.message}`);
            }
        }
        if (entries.length) groups.push({ group: groupName, entries });
    }

    const total = groups.reduce((n, g) => n + g.entries.length, 0);
    fs.writeFileSync(path.join(OUT_DIR, 'candidates.json'), JSON.stringify({ build, groups }, null, 2) + '\n');
    console.error(`\nWrote ${total} candidate silhouettes across ${groups.length} groups → ${OUT_DIR}`);
}

main().catch((e) => { console.error(`failed: ${e.message}`); process.exit(1); });
