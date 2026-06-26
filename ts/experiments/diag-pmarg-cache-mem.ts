/**
 * Memory + performance benchmark for the cap-2 TKF-DP pPmarg per-class-pair cache
 * (`ts/cluster/reassign.ts` / `ts/cluster/pair-marginal.ts`).  Answers: how much RAM does the
 * cache cost per entry, what does making it collision-EXACT (lossless keys) cost in memory and
 * speed, and what does LRU winnowing buy.
 *
 * The hot loop keys each entry `${uk}|${tHash}|${n1}|${n2}|${hHash}` where the per-PAIR pieces
 * (uk = columnPairDataHash, tHash = treeHash, hHash = pottsHash) are computed ONCE per
 * (pair, epoch) and reused across the C² class-pairs (reassign.ts:211-226).  We mirror that:
 * build the per-pair-epoch pieces with the REAL functions, then vary (n1,n2) cheaply — so the
 * key lengths/shapes are faithful and generation is O(pairs·epochs), not O(entries).
 *
 * Variants:
 *   current    1-level Map<string,number>, hashed key (the production scheme).
 *   lossless1  1-level Map, FULLY-lossless key per entry (residues + lossless tree + lossless
 *              H + classes).  Demonstrates the H-repetition blow-up: H is C×C and is repeated
 *              in every entry's key.
 *   lossless2  2-level Map<epochKey, Map<innerKey,number>>: lossless tree+H live ONCE per epoch
 *              (outer), only the lossless (residues,n1,n2) inner key is per-entry.  The realistic
 *              exact design — exactness via the Map's own key-equality (no separate verify step).
 *   currentLRU current scheme wrapped in ColumnCache LRU at a fixed capacity; shows memory is
 *              bounded by the cap and measures LRU overhead vs a plain Map.
 *
 * Run (GC must be exposed for clean heap deltas):
 *   NODE_OPTIONS='--expose-gc' npx tsx ts/experiments/diag-pmarg-cache-mem.ts \
 *       --variant current --entries 1000000 --classes 60 --leaves 20 --epochs 50 [--cap 500000]
 * Prints one JSON line of results.
 */
import { canonicalizeTree, treeHash, columnPairDataHash, columnDataHash, columnCoordsKey } from '../cache/canonical-hash';
import { pottsHash } from '../cache/canonical-hash';
import { ColumnCache } from '../cache/column-cache';
import { Tree, makeBranchKey, parseBranch, Node, BranchLengthMap } from '../tree';
import { NodeSymMap, SymIndex } from '../sequence';

function arg(name: string, dflt: number): number {
  const i = process.argv.indexOf('--' + name);
  return i >= 0 && i + 1 < process.argv.length ? Number(process.argv[i + 1]) : dflt;
}
function argStr(name: string, dflt: string): string {
  const i = process.argv.indexOf('--' + name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : dflt;
}

const variant = argStr('variant', 'current');
const ENTRIES = arg('entries', 1_000_000);
const C = arg('classes', 60);                 // site classes ⇒ C² class-pairs, H is C×C
const LEAVES = arg('leaves', 20);             // present leaves per column (residue-key length driver)
const EPOCHS = arg('epochs', 50);             // distinct (tree,H) over the cache's life
const CAP = arg('cap', Math.floor(ENTRIES / 2));

function gc2() { if (global.gc) { global.gc(); global.gc(); } }

// ---- Build a faithful star tree of `LEAVES` leaves + a root, with branch lengths. ----
function buildTree(nLeaves: number): { tree: Tree; bl: BranchLengthMap; canon: Map<Node, number>; leaves: Node[] } {
  const tree: Tree = new Set<string>();
  const bl: BranchLengthMap = new Map<string, number>();
  const root = nLeaves;                        // root id after the leaves 0..nLeaves-1
  const leaves: Node[] = [];
  for (let i = 0; i < nLeaves; i++) {
    const bk = makeBranchKey(i, root);
    tree.add(bk); bl.set(bk, 0.1 + i * 1e-3); leaves.push(i);
  }
  const canon = canonicalizeTree(tree, root);
  return { tree, bl, canon, leaves };
}

// ---- Lossless H key (upper triangle, like pottsToSlot) — float64 bits to hex. ----
const _f = new Float64Array(1), _u = new Uint32Array(_f.buffer);
function losslessHKey(k: number): string {
  let s = 'H' + k;
  for (let i = 0; i < k; i++) for (let j = i; j < k; j++) {
    _f[0] = 0.01 * (i + 1) + 1e-4 * (j + 1);   // arbitrary deterministic entry
    s += ',' + _u[0].toString(16) + _u[1].toString(16);
  }
  return s;
}
// ---- Lossless tree key — branch (canonicalParent.child) + length bits. ----
function losslessTreeKey(tree: Tree, bl: BranchLengthMap, canon: Map<Node, number>): string {
  const parts: string[] = [];
  for (const bk of tree) {
    const [a, b] = parseBranch(bk);
    _f[0] = bl.get(bk)!;
    parts.push(`${canon.get(a)}.${canon.get(b)}.${_u[0].toString(16)}${_u[1].toString(16)}`);
  }
  parts.sort();
  return 'T' + parts.join(',');
}

// A column present at `LEAVES` leaves, with a per-pair-varying residue pattern (`salt`).
function makeColumn(salt: number, leaves: Node[]): { res: NodeSymMap; coords: Map<Node, number> } {
  const res: NodeSymMap = new Map();
  const coords = new Map<Node, number>();
  // Base-20 encoding of `salt` across the leaves ⇒ the residue pattern is INJECTIVE in salt
  // (distinct salts ⇒ distinct uk), so liveEntries ≈ entries rather than collapsing on a
  // short generator period.  Mix in a per-leaf stride so adjacent salts differ in many leaves.
  let s = salt >>> 0;
  for (let i = 0; i < leaves.length; i++) {
    res.set(leaves[i], (((s + i * 6151) % 20) >>> 0) as SymIndex);   // protein-ish residue 0..19
    coords.set(leaves[i], (salt + i) % 4096);
    s = Math.floor(s / 20);
  }
  return { res, coords };
}

// Per-pair-epoch pieces, built with the REAL functions (as the hot loop does, once per pair).
interface PairPieces { uk: string; resIkey: string; resJkey: string; }
function pairPieces(pairSalt: number, leaves: Node[], canon: Map<Node, number>): PairPieces {
  const a = makeColumn(pairSalt * 2, leaves);
  const b = makeColumn(pairSalt * 2 + 1, leaves);
  const uk = columnPairDataHash(a.res, b.res, canon);
  // lossless residue keys (sorted canonicalId.sym) for the exact variants
  const resIkey = losslessResKey(a.res, canon);
  const resJkey = losslessResKey(b.res, canon);
  return { uk, resIkey, resJkey };
}
function losslessResKey(res: NodeSymMap, canon: Map<Node, number>): string {
  const e: { id: number; s: number }[] = [];
  for (const [n, s] of res) { const c = canon.get(n); if (c !== undefined) e.push({ id: c, s }); }
  e.sort((x, y) => x.id - y.id);
  let out = 'r' + e.length;
  for (const x of e) out += ',' + x.id + '.' + x.s;
  return out;
}

interface EpochPieces { tHash: string; hHash: string; tKey: string; hKey: string; }
function epochPieces(epoch: number, tree: Tree, bl: BranchLengthMap, canon: Map<Node, number>): EpochPieces {
  // vary one branch length + H by epoch so tHash/hHash actually differ per epoch
  const bl2 = new Map(bl); const first = tree.values().next().value as string;
  bl2.set(first, bl.get(first)! + epoch * 1e-3);
  const H = Array.from({ length: C }, (_r, i) => Array.from({ length: C }, (_c, j) => 0.01 * (i + 1) + 1e-4 * (j + 1) + epoch * 1e-5));
  return {
    tHash: treeHash(tree, bl2, canon),
    hHash: pottsHash(H),
    tKey: losslessTreeKey(tree, bl2, canon) + '#e' + epoch,
    hKey: losslessHKey(C) + '#e' + epoch,
  };
}

// ============================================================================
// Build each variant to exactly ENTRIES entries, distributed over EPOCHS epochs.
// Returns the structure (held so GC measures it) + build time.
// ============================================================================
type AnyCache = Map<string, number> | Map<string, Map<string, number>> | ColumnCache<number>;

// For lossless2, sampling holds [innerMap, innerKey] so lookup timing does a plain inner.get
// (NOT slicing the 30k-char epoch key per op, which was a pure harness artifact).
const sampleL2: Array<[Map<string, number>, string]> = [];

function build(): { cache: AnyCache; sampleKeys: string[]; buildMs: number } {
  const { tree, bl, canon, leaves } = buildTree(LEAVES);
  const perEpoch = Math.ceil(ENTRIES / EPOCHS);
  // pairs per epoch so that pairs * C^2 ≈ perEpoch
  const pairsPerEpoch = Math.max(1, Math.ceil(perEpoch / (C * C)));
  const sampleKeys: string[] = [];
  const t0 = process.hrtime.bigint();

  if (variant === 'current' || variant === 'currentLRU') {
    const cache: Map<string, number> | ColumnCache<number> =
      variant === 'currentLRU' ? new ColumnCache<number>(CAP) : new Map<string, number>();
    let n = 0;
    for (let e = 0; e < EPOCHS && n < ENTRIES; e++) {
      const ep = epochPieces(e, tree, bl, canon);
      for (let p = 0; p < pairsPerEpoch && n < ENTRIES; p++) {
        const pp = pairPieces(e * 100003 + p, leaves, canon);
        for (let n1 = 0; n1 < C && n < ENTRIES; n1++)
          for (let n2 = 0; n2 < C && n < ENTRIES; n2++) {
            const key = `${pp.uk}|${ep.tHash}|${n1}|${n2}|${ep.hHash}`;
            if (cache instanceof ColumnCache) cache.store(key, n * 1e-6 + 0.5);
            else cache.set(key, n * 1e-6 + 0.5);
            if (sampleKeys.length < 1000) sampleKeys.push(key);
            n++;
          }
      }
    }
    const buildMs = Number(process.hrtime.bigint() - t0) / 1e6;
    return { cache, sampleKeys, buildMs };
  }

  if (variant === 'lossless1') {
    const cache = new Map<string, number>();
    let n = 0;
    for (let e = 0; e < EPOCHS && n < ENTRIES; e++) {
      const ep = epochPieces(e, tree, bl, canon);
      for (let p = 0; p < pairsPerEpoch && n < ENTRIES; p++) {
        const pp = pairPieces(e * 100003 + p, leaves, canon);
        for (let n1 = 0; n1 < C && n < ENTRIES; n1++)
          for (let n2 = 0; n2 < C && n < ENTRIES; n2++) {
            const key = `${pp.resIkey}#${pp.resJkey}|${ep.tKey}|${n1}|${n2}|${ep.hKey}`;
            cache.set(key, n * 1e-6 + 0.5);
            if (sampleKeys.length < 1000) sampleKeys.push(key);
            n++;
          }
      }
    }
    const buildMs = Number(process.hrtime.bigint() - t0) / 1e6;
    return { cache, sampleKeys, buildMs };
  }

  if (variant === 'lossless2') {
    const cache = new Map<string, Map<string, number>>();
    let n = 0;
    for (let e = 0; e < EPOCHS && n < ENTRIES; e++) {
      const ep = epochPieces(e, tree, bl, canon);
      const epochKey = ep.tKey + '|' + ep.hKey;
      let inner = cache.get(epochKey);
      if (!inner) { inner = new Map<string, number>(); cache.set(epochKey, inner); }
      for (let p = 0; p < pairsPerEpoch && n < ENTRIES; p++) {
        const pp = pairPieces(e * 100003 + p, leaves, canon);
        for (let n1 = 0; n1 < C && n < ENTRIES; n1++)
          for (let n2 = 0; n2 < C && n < ENTRIES; n2++) {
            const key = `${pp.resIkey}#${pp.resJkey}|${n1}|${n2}`;
            inner.set(key, n * 1e-6 + 0.5);
            if (sampleL2.length < 1000) sampleL2.push([inner, key]);
            n++;
          }
      }
    }
    const buildMs = Number(process.hrtime.bigint() - t0) / 1e6;
    return { cache, sampleKeys, buildMs };
  }

  throw new Error('unknown variant ' + variant);
}

// ---- lookup timing: L random hits.  Each lookup rebuilds a FRESH equal key string (as the
//      production hot loop does — it never re-uses the stored key object), so the Map hit path
//      must compare strings, which is where V8 may flatten a ConsString key. ----
function timeLookups(cache: AnyCache, sampleKeys: string[]): { lookupNsPerOp: number; checksum: number } {
  const L = 200_000;
  let cs = 0;
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < L; i++) {
    if (variant === 'lossless2') {
      const [inner, key] = sampleL2[(i * 2654435761) % sampleL2.length];
      const v = inner.get((' ' + key).slice(1)); if (v !== undefined) cs += v;
    } else {
      const k0 = sampleKeys[(i * 2654435761) % sampleKeys.length];
      const k = (' ' + k0).slice(1);                           // fresh equal string (force compare)
      if (cache instanceof ColumnCache) { const v = cache.lookup(k); if (v !== undefined) cs += v; }
      else { const v = (cache as Map<string, number>).get(k); if (v !== undefined) cs += v; }
    }
  }
  const lookupNsPerOp = Number(process.hrtime.bigint() - t0) / L;
  return { lookupNsPerOp, checksum: cs };
}

// ---- hit-flatten probe: does retained heap GROW after many fresh-key hits?  If V8 flattens
//      ConsString keys on comparison, hitting every key 3x forces it. ----
function probeFlatten(cache: AnyCache, sampleKeys: string[]): number {
  if (variant === 'lossless2') {
    for (let pass = 0; pass < 3; pass++) for (const [inner, key] of sampleL2) inner.get((' ' + key).slice(1));
  } else {
    for (let pass = 0; pass < 3; pass++) for (const k0 of sampleKeys) {
      const k = (' ' + k0).slice(1);
      if (cache instanceof ColumnCache) cache.lookup(k); else (cache as Map<string, number>).get(k);
    }
  }
  gc2();
  return process.memoryUsage().heapUsed;
}

// ============================================================================
gc2();
const heapBefore = process.memoryUsage().heapUsed;
const { cache, sampleKeys, buildMs } = build();
gc2();
const heapAfter = process.memoryUsage().heapUsed;
const retained = heapAfter - heapBefore;

const sizeOf = cache instanceof ColumnCache ? cache.size()
  : variant === 'lossless2' ? Array.from((cache as Map<string, Map<string, number>>).values()).reduce((a, m) => a + m.size, 0)
  : (cache as Map<string, number>).size;

const { lookupNsPerOp, checksum } = timeLookups(cache, sampleKeys);
const PROBE = arg('probeHits', 0) > 0;
const heapAfterHits = PROBE ? probeFlatten(cache, sampleKeys) : heapAfter;

const lastKeyLen = variant === 'lossless2'
  ? (sampleL2.length ? sampleL2[sampleL2.length - 1][1].length : 0)
  : (sampleKeys.length ? sampleKeys[sampleKeys.length - 1].length : 0);

console.log(JSON.stringify({
  variant, entries: ENTRIES, classes: C, leaves: LEAVES, epochs: EPOCHS,
  cap: variant === 'currentLRU' ? CAP : null,
  liveEntries: sizeOf,
  retainedBytes: retained,
  retainedMB: +(retained / 1048576).toFixed(1),
  bytesPerLiveEntry: +(retained / Math.max(1, sizeOf)).toFixed(1),
  innerKeyLen: lastKeyLen,
  buildMs: +buildMs.toFixed(0),
  insertNsPerEntry: +(buildMs * 1e6 / ENTRIES).toFixed(0),
  lookupNsPerOp: +lookupNsPerOp.toFixed(0),
  hitFlattenGrowthMB: PROBE ? +((heapAfterHits - heapAfter) / 1048576).toFixed(1) : null,
  hitFlattenBytesPerEntry: PROBE ? +((heapAfterHits - heapAfter) / Math.max(1, sizeOf)).toFixed(1) : null,
  checksum: +checksum.toFixed(3),
  rssMB: +(process.memoryUsage().rss / 1048576).toFixed(0),
}));

