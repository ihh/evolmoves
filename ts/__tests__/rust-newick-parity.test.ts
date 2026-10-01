// Native I/O layer parse-parity gate (rust-port §I5 / #71, first increment): the Rust Newick parser
// (`crate::newick::parse_newick`, via `engine_parse_newick`) must reproduce TS `parseNewick` (ts/tree.ts)
// BIT-IDENTICALLY — the same branch set (decoded lo,hi), the same per-branch length (Object.is, so the
// JS-`parseFloat`/f64-parse of each `:length` agrees to the bit), and the same node-name-by-id array
// (first-appearance id order + `*N` unnamed-internal naming).
//
// Validated standalone (no runner needed): parse the same Newick on both sides and compare the parsed
// structure.  Covers the project's 4/6/8-taxon fixtures + named/unnamed internals + lengths in several
// formats + missing-length branches.

import '../wasm/node-preload';
import { parseNewick, parseBranch, treeToNewick } from '../tree';
import { getWasmModuleSync } from '../wasm/wasm-loader';

const mod = getWasmModuleSync() as unknown as {
  engine_parse_newick?: (nwk: string) => string;
  engine_newick_roundtrip?: (nwk: string) => string;
} | null;

const FIXTURES: Array<{ name: string; nwk: string }> = [
  { name: '8-taxon balanced, named internals + lengths',
    nwk: '(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;' },
  { name: '4-taxon, named internals + lengths',
    nwk: '((A:0.3,B:0.7)X:0.2,(C:0.5,D:0.9)Y:0.25)Z;' },
  { name: 'unnamed internal nodes (*N)',
    nwk: '((A:1,B:1):1,(C:1,D:1):1);' },
  { name: 'scientific-notation + integer + decimal lengths',
    nwk: '((A:1.5e-3,B:2):0.125,C:1e2)R;' },
  { name: 'some branches without lengths',
    nwk: '((A,B:0.5)P,C:0.9)R;' },
  { name: 'deep ladder (caterpillar)',
    nwk: '(A:0.1,(B:0.2,(C:0.3,(D:0.4,E:0.5)I3:0.05)I2:0.06)I1:0.07)R;' },
  { name: 'whitespace between tokens',
    nwk: '(  (A : 0.6 , B : 0.5) P : 0.4 , C : 0.9 ) R ;' },
  { name: 'two-leaf minimal',
    nwk: '(A:0.5,B:0.5)R;' },
];

describe('P3 §I5 — Rust engine_parse_newick == TS parseNewick (bit-identical parse)', () => {
  if (!mod || typeof mod.engine_parse_newick !== 'function') {
    test.skip('WASM engine_parse_newick unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const f of FIXTURES) {
    test(`${f.name}`, () => {
      const ts = parseNewick(f.nwk);
      // TS branches → sorted [lo,hi,len|null].
      const tsBranches = [...ts.tree]
        .map((bk) => { const [lo, hi] = parseBranch(bk); return { lo, hi, len: ts.branchLengths.has(bk) ? ts.branchLengths.get(bk)! : null }; })
        .sort((a, b) => (a.lo - b.lo) || (a.hi - b.hi));

      const eng = JSON.parse(mod.engine_parse_newick!(f.nwk)) as { branches: Array<[number, number, number | null]>; names: string[] };

      // Branch set + lengths bit-identical.
      expect(eng.branches.length).toBe(tsBranches.length);
      for (let i = 0; i < tsBranches.length; i++) {
        const [elo, ehi, elen] = eng.branches[i];
        expect(elo).toBe(tsBranches[i].lo);
        expect(ehi).toBe(tsBranches[i].hi);
        // length: both null, or Object.is-equal (bit-identical f64).
        if (tsBranches[i].len === null) {
          expect(elen).toBeNull();
        } else {
          expect(Object.is(elen, tsBranches[i].len)).toBe(true);
        }
      }
      // Node-name-by-id array identical (first-appearance order + *N internals).
      expect(eng.names).toEqual(ts.nodeNames);
    });
  }
});

describe('P3 §I5 — Rust tree_to_newick == TS treeToNewick (bit-identical write, rooted at max node)', () => {
  if (!mod || typeof mod.engine_newick_roundtrip !== 'function') {
    test.skip('WASM engine_newick_roundtrip unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const f of FIXTURES) {
    test(`${f.name}`, () => {
      const ts = parseNewick(f.nwk);
      // Root at the max node id (= Rust `canonical_root`); node ids match (parser is gated bit-identical).
      let root = -1;
      for (const bk of ts.tree) { const [lo, hi] = parseBranch(bk); if (hi > root) root = hi; if (lo > root) root = lo; }
      const tsWritten = treeToNewick(ts.tree, ts.branchLengths, ts.nodeNames, root);
      const engWritten = mod.engine_newick_roundtrip!(f.nwk);
      expect(engWritten).toBe(tsWritten);
    });
  }
});
