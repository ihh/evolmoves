// Native I/O layer parse-parity gate (rust-port §I5 / #71): the Rust Stockholm annotation decoder
// (`crate::stockholm_annotations::decode_stockholm_annotations`, via `engine_decode_stockholm_annotations`)
// must reproduce TS `decodeStockholmAnnotations` (ts/io/stockholm-annotations.ts) — the same four grains
// (`gf`/`gc`/`gs`/`gr`), the same per-feature values (space-join for repeat `#=GF`/`#=GS`, concat for repeat
// `#=GC`/`#=GR`), the reserved `#=GF NH` tree carrier skipped, and malformed lines ignored.  Compared
// order-insensitively (deep object equality): the maps are content-keyed, and values fold in line order on
// both sides, so values match regardless of key iteration order.

import '../wasm/node-preload';
import { decodeStockholmAnnotations, StockholmAnnotations } from '../io/stockholm-annotations';
import { getWasmModuleSync } from '../wasm/wasm-loader';

const mod = getWasmModuleSync() as unknown as {
  engine_decode_stockholm_annotations?: (text: string) => string;
} | null;

// Convert the TS Map-based annotations to the same plain-object shape the Rust JSON uses (grain OMITTED
// when absent, matching the `??=`-created maps and the Rust `is_empty()` omit).
function toPlain(ann: StockholmAnnotations): Record<string, unknown> {
  const o: Record<string, unknown> = {};
  if (ann.gf) o.gf = Object.fromEntries(ann.gf);
  if (ann.gc) o.gc = Object.fromEntries(ann.gc);
  if (ann.gs) o.gs = Object.fromEntries([...ann.gs].map(([k, m]) => [k, Object.fromEntries(m)]));
  if (ann.gr) o.gr = Object.fromEntries([...ann.gr].map(([k, m]) => [k, Object.fromEntries(m)]));
  return o;
}

const FIXTURES: Array<{ name: string; txt: string }> = [
  { name: 'all four grains + NH skipped',
    txt: '# STOCKHOLM 1.0\n#=GF DE a description\n#=GF NH (a,b);\n#=GS seqA DATE 2020.5\n#=GS seqA DEME london\n#=GS seqB DATE 2019\n#=GC RF xxyy\n#=GR seqA SS ..,,\nseqA ACGT\nseqB ACGT\n//\n' },
  { name: 'repeat features: #=GF/#=GS join, #=GC/#=GR concat',
    txt: '#=GF CC line one\n#=GF CC line two\n#=GS s DESC alpha\n#=GS s DESC beta\n#=GC RF xx\n#=GC RF yy\n#=GR s PP 00\n#=GR s PP 11\n' },
  { name: 'empty text',
    txt: '' },
  { name: 'only sequence rows + NH (no annotations)',
    txt: '#=GF NH ((a,b),c);\nseqA ACGT\nseqB ACGT\n' },
  { name: 'malformed / too-few-token lines ignored',
    txt: '#=GS onlyone\n#=GS a b\n#=GC feat\n#=GR s f extra token here\n#=GF\n#=GF feat val\n' },
  { name: 'multi-space separators + value with internal spaces',
    txt: '#=GF   AC    multi   word   value\n#=GS   seqX   NOTE   has spaces in it  \n' },
  { name: 'CRLF line endings',
    txt: '#=GF DE desc\r\n#=GS s DATE 2021.0\r\n' },
  { name: 'date + deme annotations (tip-dating / phylogeo input)',
    txt: '#=GS taxon1 DATE 2020-03-15\n#=GS taxon1 DEME A\n#=GS taxon2 DATE 2020-04-01\n#=GS taxon2 DEME B\n' },
];

describe('P3 §I5 — Rust engine_decode_stockholm_annotations == TS decodeStockholmAnnotations', () => {
  if (!mod || typeof mod.engine_decode_stockholm_annotations !== 'function') {
    test.skip('WASM engine_decode_stockholm_annotations unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const f of FIXTURES) {
    test(`${f.name}`, () => {
      const ts = toPlain(decodeStockholmAnnotations(f.txt));
      const eng = JSON.parse(mod.engine_decode_stockholm_annotations!(f.txt)) as Record<string, unknown>;
      expect(eng).toEqual(ts);
    });
  }
});
