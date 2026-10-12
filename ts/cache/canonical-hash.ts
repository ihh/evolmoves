/**
 * F5.10 v1 — canonical hashes for trees and columns.  Enables
 * content-addressable caching of column likelihoods (and other
 * tree+column-valued quantities) across MCMC iterations: two columns
 * with the same residue pattern at the same set of leaves under the
 * same tree-topology + branch-length-bit pattern hash identically,
 * regardless of the project-specific `Node` numbering.
 *
 * Three hash families (all return 16-hex-char strings):
 *
 *   - {@link canonicalizeTree}: produces a `canonicalIds: Map<Node, number>`
 *     assigning 1, 2, 3, … in a fixed traversal order; the tree's
 *     observed-node ids become irrelevant to downstream hashes.
 *
 *   - {@link columnDataHash}: hashes `Map<Node, SymIndex>` (the
 *     residue at each non-gap node) using the canonical ids; gaps are
 *     encoded by omission, matching the project's `NodeSymMap`
 *     convention.
 *
 *   - {@link treeHash}: hashes `(canonicalParent, canonicalChild,
 *     branchLengthBits)` triples.  Bit-exact: same trees with
 *     numerically-different branch lengths hash differently.  Same
 *     trees with bit-identical lengths hash the same.
 *
 * The hash function is FNV-1a 64-bit (non-cryptographic, fast,
 * adequate collision rate for cache keys).  We don't need
 * cryptographic strength here — only false-collision avoidance at the
 * cache layer.
 *
 * NOT YET in this v1: cross-tree caching with quantised branch
 * lengths (the roadmap's option-(a) `--cache-quantise` mode).  All
 * branch-length comparisons here are bit-exact (option (b)).
 */
import { Real, Integer } from '../mathutil';
import { BranchLength, BranchLengthMap, Node, Tree, parseBranch, postorderTraversal } from '../tree';
import { SymIndex } from '../sequence';
import { NodeSymMap, NodeSeqMap } from '../sequence';
import { RateMatrix } from '../submat';

// ============================================================================
// FNV-1a 64-bit hash
// ============================================================================

// Two 32-bit halves to keep arithmetic exact in JS (no BigInt overhead).
// FNV offset basis (64-bit): 0xcbf29ce484222325 = (0xcbf29ce4 << 32) | 0x84222325
// FNV prime (64-bit):        0x100000001b3      = (0x00000001 << 32) | 0x000001b3
const FNV_OFFSET_LO = 0x84222325;
const FNV_OFFSET_HI = 0xcbf29ce4;
const FNV_PRIME_LO  = 0x000001b3;
const FNV_PRIME_HI  = 0x00000001;

interface Fnv64 { lo: number; hi: number; }

function fnvInit(): Fnv64 { return { lo: FNV_OFFSET_LO, hi: FNV_OFFSET_HI }; }

/** Multiply 64-bit (h.hi, h.lo) by 64-bit (FNV_PRIME_HI, FNV_PRIME_LO),
 *  modulo 2^64.  Implemented as a 4-way 32-bit multiplication chain. */
function fnvMulPrime(h: Fnv64): Fnv64 {
    // (hi · 2^32 + lo) · (PRIME_HI · 2^32 + PRIME_LO)
    //   = hi · PRIME_HI · 2^64                       (drops mod 2^64)
    //   + hi · PRIME_LO · 2^32
    //   + lo · PRIME_HI · 2^32
    //   + lo · PRIME_LO
    const a = Math.imul(h.lo, FNV_PRIME_LO) >>> 0;          // 32-bit
    const b = Math.imul(h.lo, FNV_PRIME_HI) >>> 0;          // 32-bit
    const c = Math.imul(h.hi, FNV_PRIME_LO) >>> 0;          // 32-bit
    // Carry from full multiplication of lo · PRIME_LO into the high half.
    // (Using Math.imul gives only the low 32 bits; we recompute the high
    //  via unsigned multiplication-then-shift in floating point — exact
    //  for products up to 2^53.)
    const carry = Math.floor((h.lo * FNV_PRIME_LO) / 0x100000000);
    const newHi = (b + c + carry) >>> 0;
    return { lo: a, hi: newHi };
}

function fnvXorByte(h: Fnv64, byte: number): Fnv64 {
    return { lo: (h.lo ^ (byte & 0xff)) >>> 0, hi: h.hi };
}

function fnvAppendString(h: Fnv64, s: string): Fnv64 {
    for (let i = 0; i < s.length; i++) {
        // UTF-16 code units; we just hash the low byte and high byte
        // separately.  ASCII (the common case for our inputs) hashes
        // one byte per code unit.
        const c = s.charCodeAt(i);
        h = fnvXorByte(h, c & 0xff);
        h = fnvMulPrime(h);
        if (c > 0xff) {
            h = fnvXorByte(h, (c >> 8) & 0xff);
            h = fnvMulPrime(h);
        }
    }
    return h;
}

function fnvAppendInt(h: Fnv64, x: number): Fnv64 {
    // Append a 32-bit signed/unsigned integer in little-endian bytes.
    const v = x | 0;
    for (let b = 0; b < 4; b++) {
        h = fnvXorByte(h, (v >> (b * 8)) & 0xff);
        h = fnvMulPrime(h);
    }
    return h;
}

function fnvAppendF64(h: Fnv64, x: number): Fnv64 {
    // Bit-exact float64 hash: write to an 8-byte buffer and hash bytes.
    const buf = new ArrayBuffer(8);
    new Float64Array(buf)[0] = x;
    const bytes = new Uint8Array(buf);
    for (let i = 0; i < 8; i++) {
        h = fnvXorByte(h, bytes[i]);
        h = fnvMulPrime(h);
    }
    return h;
}

function fnvDigest(h: Fnv64): string {
    return h.hi.toString(16).padStart(8, '0') + h.lo.toString(16).padStart(8, '0');
}

// ============================================================================
// Tree canonicalisation
// ============================================================================

/**
 * Assign canonical ids 1, 2, 3, … to nodes.  Leaves come first (sorted
 * by leaf NAME if provided, else by `Node` id) so leaf identity is
 * preserved across hash calls — critical for column caching, where
 * "which leaf has residue X" determines the column likelihood.
 * Internal nodes get canonical ids `numLeaves+1, …, numNodes` in
 * post-order from `root`.
 *
 * @param tree       The tree topology (set of branch keys).
 * @param root       Root node for the post-order traversal.
 * @param leafNames  Optional name map for leaves.  When provided,
 *                   leaves are sorted by `(name, nodeId)` (name primary,
 *                   nodeId tiebreak) — so two trees with the same leaf
 *                   names but different observed `Node` ids produce the
 *                   same canonical labelling for those leaves.  When
 *                   omitted, leaves are sorted by `Node` id (stable for
 *                   intra-chain caching where ids don't change between
 *                   iterations).
 */
export function canonicalizeTree(
    tree: Tree,
    root: Node,
    leafNames?: Map<Node, string>,
): Map<Node, number> {
    const adjacency = new Map<Node, Node[]>();
    // CANONICAL (content-derived) adjacency order: iterate the branches in SORTED BranchKey order, NOT the
    // `Tree` Set's INSERTION order.  The post-order walk below pushes each node's children in adjacency-build
    // order, so a Set-insertion-order build makes the canonical node numbering depend on HOW the history was
    // built (the move sequence), not on its CONTENT — two runs reaching the same tree via different move orders
    // then get different canonical ids ⇒ different coord-keys / cache hashes (a LEDGER-reproducibility bug).
    // This is the SAME non-canonical-order class the #12 fix gave `computeDirectedTopology` (sort adjacency
    // ascending); `canonicalizeTree` was never given the same treatment.  BranchKey = min·2²⁶+max sorts
    // min-major/max-minor, matching the Rust engine's `canonicalize_tree` (which already sorts) ⇒ the engine
    // was already content-derived, and sorting here makes TS match it (the #109 alignNode/alignSubtree-CAT
    // multi-branch-realign divergence: the rebuilt history re-inserted edges in a different Set order).
    for (const bk of [...tree].sort((a, b) => a - b)) {
        const [u, v] = parseBranch(bk);
        if (!adjacency.has(u)) adjacency.set(u, []);
        if (!adjacency.has(v)) adjacency.set(v, []);
        adjacency.get(u)!.push(v);
        adjacency.get(v)!.push(u);
    }
    // Identify leaves (degree 1) and internal nodes; root may or may
    // not be a leaf (single-node trees / pendant roots).
    const leaves: Node[] = [];
    for (const [n, neigh] of adjacency) {
        if (neigh.length === 1) leaves.push(n);
    }
    // Single-node corner case: the root with no branches.
    if (leaves.length === 0 && adjacency.size === 0) {
        return new Map([[root, 1]]);
    }
    // Sort leaves: by name primary if provided, else by Node id.
    const cmp = leafNames
        ? (a: Node, b: Node) => {
            const na = leafNames.get(a) ?? '';
            const nb = leafNames.get(b) ?? '';
            if (na < nb) return -1;
            if (na > nb) return 1;
            return a - b;
        }
        : (a: Node, b: Node) => a - b;
    leaves.sort(cmp);
    const canonical = new Map<Node, number>();
    let nextId = 1;
    for (const leaf of leaves) canonical.set(leaf, nextId++);
    // Internal nodes: post-order from root, skipping leaves already labelled.
    function visit(n: Node, parent: Node | null): void {
        const children = (adjacency.get(n) ?? []).filter(nb => nb !== parent);
        for (const c of children) visit(c, n);
        if (!canonical.has(n)) canonical.set(n, nextId++);
    }
    visit(root, null);
    return canonical;
}

// ============================================================================
// Column hashes
// ============================================================================

/**
 * Hash a column of residues (`NodeSymMap` = `Map<Node, SymIndex>`)
 * keyed by canonical node ids.  Two columns with the same residue
 * pattern at the same canonical nodes hash identically.  Gaps are
 * encoded by node omission (matching the project's `NodeSymMap`
 * convention).
 */
export function columnDataHash(
    colResidues: NodeSymMap,
    canonicalIds: Map<Node, number>,
): string {
    // Build a sorted list of (canonicalId, symIndex) pairs.  Sorting by
    // canonical id makes the hash insensitive to map iteration order.
    const entries: { id: number; sym: SymIndex }[] = [];
    for (const [node, sym] of colResidues) {
        const cid = canonicalIds.get(node);
        // Nodes outside the tree (shouldn't happen but be defensive):
        // skip them rather than crash.
        if (cid === undefined) continue;
        entries.push({ id: cid, sym });
    }
    entries.sort((a, b) => a.id - b.id);
    let h = fnvInit();
    h = fnvAppendString(h, 'col:');
    h = fnvAppendInt(h, entries.length);
    for (const e of entries) {
        h = fnvAppendInt(h, e.id);
        h = fnvAppendInt(h, e.sym);
    }
    return fnvDigest(h);
}

/**
 * Cross-eval-stable hash of a coevolving column PAIR's data, for the TKF-DP
 * per-class-pair likelihood cache (DP-1, `\secref{tkfdp-pair-ctmc}`).  The pair
 * likelihood is determined by the joint leaf→(res_i, res_j) pattern; for
 * identical-presence pairs (DP-0/DP-1 scope) the two single-column
 * {@link columnDataHash}es capture it exactly.  ORDER-SENSITIVE in (i, j) — the
 * sweep queries each pair in a consistent order; canonical-order de-duplication
 * (with the matching (n₁,n₂) swap) is a later optimisation.
 */
export function columnPairDataHash(
    resI: NodeSymMap,
    resJ: NodeSymMap,
    canonicalIds: Map<Node, number>,
): string {
    return columnDataHash(resI, canonicalIds) + '#' + columnDataHash(resJ, canonicalIds);
}

// latin1 maps bytes 0..255 to U+0000..U+00FF one-to-one, so decoding a byte
// vector to a string is lossless and reversible — a property fromCharCode also
// has, but TextDecoder is native and has no apply()-argument-count ceiling, so
// it is safe for arbitrarily large trees.  Stateless for one-shot decode() of a
// whole array, so a single shared instance is reused across all columns.
const PACK_DECODER = new TextDecoder('latin1');

/** Marker byte in {@link columnLeafKeyPacked} for a node PRESENT in the column but with no observed
 *  residue (an internal node the column passes through, or a present-gap leaf).  Distinct from 0
 *  (absent) and from every `residue+1` (1..254), so the packed key losslessly encodes the present-node
 *  set.  Observed residue indices must be `< 254` (DNA 4 / protein 20 / codon 61 all fit). */
export const COLKEY_PRESENT_NO_RESIDUE = 255;

/**
 * Cheap, lossless **within-eval** column-dedup key (#98).
 *
 * Counterpart to {@link columnDataHash}: that function builds a canonical,
 * cross-eval-stable FNV-1a hash — the right tool for a *persistent* cache that
 * must hash identically across iterations regardless of `Node` numbering.  This
 * function instead builds a raw-`Node`-id packed byte string for dedup *within a
 * single likelihood evaluation*, where the `Node` ids are already fixed and
 * distinct so no canonicalisation is needed.  It is ~6× cheaper to build (no
 * per-leaf object, no sort, no FNV arithmetic, no hex digest) and skips the
 * {@link canonicalizeTree} pass entirely.  Being a lossless packing rather than
 * a hash, it cannot false-collide (FNV can, if rarely).
 *
 * Encoding: `scratch[node] = residue + 1` for every present leaf (slot 0 marks
 * "absent/gap"); the whole `scratch` byte vector is then decoded latin1 to a
 * string.  Because the *position* in `scratch` encodes node identity, two
 * columns with the same leaf-residue pattern produce the same string regardless
 * of `Map` iteration order — exactly the grouping {@link columnDataHash} gives,
 * verified bit-identical end-to-end (`ts/experiments/benchmarks/column-key-bench.ts`).
 *
 * The caller owns `scratch` (a `Uint8Array` of length ≥ `maxNode + 1`) and
 * reuses it across columns; this routine zeroes it on entry (a native memset
 * over the small node-count vector) so each call starts clean.
 *
 * Internal nodes carry no entry in `seqs` (leaves only — the simulator strips
 * internal sequences), so they are skipped, matching `ColumnResidues`.  Observed
 * residue indices (DNA 4, protein 20, codon 61) all fit a byte after the `+1`
 * offset; a residue ≥ 255 throws rather than silently collide.
 *
 * @param col      MSA column = `Map<Node, SeqPos>` (positions; only keys + the
 *                 looked-up residue matter here).
 * @param seqs     Per-node sequences (leaves only).
 * @param scratch  Caller-owned reusable byte buffer, length ≥ maxNode + 1.
 */
export function columnLeafKeyPacked(
    col: Map<Node, number>,
    seqs: NodeSeqMap,
    scratch: Uint8Array,
): string {
    scratch.fill(0);                              // 0 = absent (node not present in this column)
    for (const [node, pos] of col) {
        const s = seqs.get(node);
        if (s !== undefined && pos < s.length) {
            const sym = s[pos];
            if (sym + 1 >= COLKEY_PRESENT_NO_RESIDUE) {
                throw new Error(`columnLeafKeyPacked: residue index ${sym} (packed ${sym + 1}) collides with the present-no-residue marker ${COLKEY_PRESENT_NO_RESIDUE}`);
            }
            scratch[node] = sym + 1;              // present + observed: 1 .. COLKEY_PRESENT_NO_RESIDUE-1
        } else {
            // Present in the column but WITHOUT an observed residue — an internal node the column
            // passes through, OR a present-gap leaf.  It is NOT absent: `ColumnLogProb`
            // (`columnLogProbRescaled`) peels over the full present-node set (`msaColumn.has(node)`
            // sets the node restriction + rescale order), so it depends on this node's presence.
            // Marking it distinctly (NOT 0=absent) keeps the key a LOSSLESS encoding of the
            // (present-node-set, residues) pair, so the column-dedup collapses two columns ONLY when
            // their ColumnLogProb is provably bit-identical.  A residues-only key wrongly deduped
            // same-observed-residue columns with different present-node sets, whose ColumnLogProb
            // differ by ~1 ULP — the DNA-4 target-logSub ~1e-14 residual (and a ledger-repro bug:
            // the reused value depended on the first-seen representative ⇒ column-order-dependent).
            // See doc/findings/rust-port-residual-elimination-2026-09-27.md Class A.
            scratch[node] = COLKEY_PRESENT_NO_RESIDUE;
        }
    }
    return PACK_DECODER.decode(scratch);
}

/**
 * OBSERVED-LEAF-ONLY column key — like {@link columnLeafKeyPacked} but DROPS present-no-residue nodes
 * (internal nodes the column passes through, present-gap leaves) instead of marking them 255.
 *
 * Used ONLY by the reattach EDGE PEEL (`reattach-marginal.ts` `leafKey`), which maps an m-column of the
 * SPLIT history `h_m` onto a column of the CONTRACTED tree.  `h_m` and the contracted tree are DIFFERENT
 * trees (m spliced on edge (l,n)), so their internal-node sets differ; a key that included present-no-
 * residue INTERNAL nodes could not map between them (the internal annotation is a per-tree build artifact,
 * and TS `BuildMSA` vs the Rust engine `build_msa` do not annotate it identically).  The edge-peel MESSAGE
 * is a pure function of the column's OBSERVED-LEAF residues (fixed tree + branch lengths ⇒ internal nodes
 * are summed out identically), so keying on the observed leaves is the CORRECT tree-independent grouping.
 * This is the documented `leafKey` intent; the lossless {@link columnLeafKeyPacked} is for the felsenstein
 * ColumnLogProb dedup (a DIFFERENT, single-tree use where present-node-set DOES change the value).
 * See doc/findings/rust-port-residual-elimination-2026-09-27.md Class D.
 */
export function columnObservedResidueKeyPacked(
    col: Map<Node, number>,
    seqs: NodeSeqMap,
    scratch: Uint8Array,
): string {
    scratch.fill(0);                              // 0 = absent OR present-no-residue (both dropped here)
    for (const [node, pos] of col) {
        const s = seqs.get(node);
        if (s !== undefined && pos < s.length) {
            const sym = s[pos];
            if (sym + 1 >= COLKEY_PRESENT_NO_RESIDUE) {
                throw new Error(`columnObservedResidueKeyPacked: residue index ${sym} (packed ${sym + 1}) collides with the marker ${COLKEY_PRESENT_NO_RESIDUE}`);
            }
            scratch[node] = sym + 1;              // observed residue only
        }
        // present-no-residue (internal / gap-leaf): left at 0 — dropped
    }
    return PACK_DECODER.decode(scratch);
}

/**
 * Hash a column's coordinate map (`Map<Node, SeqPos>` — which nodes
 * have a residue at which sequence position).  Two columns with the
 * same node-set and matching positions hash identically.  Gaps are
 * by omission.  Used by indel-pattern caching and column-DAG
 * operations (see `ts/consensus.ts:columnKey` for a string-keyed
 * precursor).
 */
export function columnCoordsHash(
    colCoords: Map<Node, number>,
    canonicalIds: Map<Node, number>,
): string {
    const entries: { id: number; pos: number }[] = [];
    for (const [node, pos] of colCoords) {
        const cid = canonicalIds.get(node);
        if (cid === undefined) continue;
        entries.push({ id: cid, pos });
    }
    entries.sort((a, b) => a.id - b.id);
    let h = fnvInit();
    h = fnvAppendString(h, 'coords:');
    h = fnvAppendInt(h, entries.length);
    for (const e of entries) {
        h = fnvAppendInt(h, e.id);
        h = fnvAppendInt(h, e.pos);
    }
    return fnvDigest(h);
}

/**
 * LOSSLESS canonical key for a column's coordinate map — the injective counterpart of
 * {@link columnCoordsHash}.  Where the 64-bit hash is collision-*improbable* (≈n²/2⁶⁵, not
 * impossible), the string returned here IS a faithful encoding of the column's sorted
 * `(canonicalId, seqPos)` content, so two distinct columns can NEVER share a key:
 * uniqueness is *definitional*, requires no table of assigned keys to maintain, and is
 * identical across runs, `Map`-iteration orders, and cache flushes (an interning counter
 * would assign order-dependent keys and so break that content-addressable stability — and
 * would have to remember flushed entries to stay injective).  Use this where a collision
 * would silently corrupt *persisted* state, e.g. the cap-2 TKF-DP partition slot, as
 * opposed to a merely recomputable cache miss.
 *
 * Encoding: `'K' + count` then `,canonicalId.seqPos` per entry (sorted by canonicalId).
 * The separators (`K`, `,`, `.`) are digit-free and `:`-free, so a higher layer can still
 * join two such keys with `:` (e.g. {@link ../cluster/cluster-likelihood.pairClusterId})
 * unambiguously.  `canonicalId`/`seqPos` are non-negative integers (canonical ids ≥ 1,
 * positions ≥ 0), so the decimal forms never themselves contain a separator.
 */
export function columnCoordsKey(
    colCoords: Map<Node, number>,
    canonicalIds: Map<Node, number>,
): string {
    const entries: { id: number; pos: number }[] = [];
    for (const [node, pos] of colCoords) {
        const cid = canonicalIds.get(node);
        if (cid === undefined) continue;
        entries.push({ id: cid, pos });
    }
    entries.sort((a, b) => a.id - b.id);
    let s = 'K' + entries.length;
    for (const e of entries) s += ',' + e.id + '.' + e.pos;
    return s;
}

// ============================================================================
// Tree hash
// ============================================================================

/**
 * Hash a tree (topology + branch lengths) using canonical node ids.
 * Branches hash as `(canonicalParent, canonicalChild, branchLengthBits)`
 * triples, sorted by `(canonicalParent, canonicalChild)` for
 * iteration-order independence.  Bit-exact in branch lengths: two
 * trees differing only in branch-length rounding hash differently.
 *
 * @param tree           The tree (set of canonical-form branch keys).
 * @param branchLengths  Per-branch lengths.
 * @param canonicalIds   Mapping from `Node` ids to canonical ids 1..n.
 */
export function treeHash(
    tree: Tree,
    branchLengths: BranchLengthMap,
    canonicalIds: Map<Node, number>,
): string {
    const triples: { p: number; c: number; l: BranchLength }[] = [];
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        const cu = canonicalIds.get(u);
        const cv = canonicalIds.get(v);
        if (cu === undefined || cv === undefined) continue;
        // Order each pair (smaller, larger) so the hash is invariant
        // to which endpoint we call "parent" — the tree itself is
        // undirected at the BranchKey level.
        const p = Math.min(cu, cv);
        const c = Math.max(cu, cv);
        triples.push({ p, c, l: branchLengths.get(bk) ?? 0 });
    }
    triples.sort((a, b) => a.p - b.p || a.c - b.c);
    let h = fnvInit();
    h = fnvAppendString(h, 'tree:');
    h = fnvAppendInt(h, triples.length);
    for (const t of triples) {
        h = fnvAppendInt(h, t.p);
        h = fnvAppendInt(h, t.c);
        h = fnvAppendF64(h, t.l);
    }
    return fnvDigest(h);
}

/**
 * Like {@link treeHash} but hashes the RAW `Node` ids directly — no
 * {@link canonicalizeTree} pass.  Used by the cross-eval column memo (#35),
 * whose context key is only ever compared WITHIN a single chain run, where the
 * `Node` numbering is stable; the canonical (name-stable, cross-run-portable)
 * ids `treeHash` provides are unnecessary there and cost an O(N) adjacency +
 * post-order build per evaluation.
 *
 * Bit-exact in branch lengths (`fnvAppendF64`).  Branches hash as ordered
 * `(min(u,v), max(u,v), lengthBits)` triples sorted for iteration-order
 * independence, so the digest is a pure function of (topology, branch-length
 * bits).  A different `'rawtree:'` salt keeps it from colliding with
 * `treeHash`'s `'tree:'`-salted digest space.
 */
export function rawTreeHash(
    tree: Tree,
    branchLengths: BranchLengthMap,
): string {
    const triples: { p: number; c: number; l: BranchLength }[] = [];
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        triples.push({ p: Math.min(u, v), c: Math.max(u, v), l: branchLengths.get(bk) ?? 0 });
    }
    triples.sort((a, b) => a.p - b.p || a.c - b.c);
    let h = fnvInit();
    h = fnvAppendString(h, 'rawtree:');
    h = fnvAppendInt(h, triples.length);
    for (const t of triples) {
        h = fnvAppendInt(h, t.p);
        h = fnvAppendInt(h, t.c);
        h = fnvAppendF64(h, t.l);
    }
    return fnvDigest(h);
}

// ============================================================================
// Parameter hash
// ============================================================================

/**
 * Hash a substitution `RateMatrix` (Dense, Blocky, or any
 * implementation).  Captures the substitution-side parameters that
 * affect the column likelihood — the entries of Q, the equilibrium
 * frequencies, the alphabet size, and the connected-components
 * partition (so a `BlockyRateMatrix` whose blocks change rates produces
 * a different hash even though the topology stays C blocks of size A).
 *
 * Bit-exact in f64 entries.  For block-diagonal Q (mixture/CAT) only
 * the within-block entries are hashed — off-block entries are
 * guaranteed zero by the BlockyRateMatrix construction so hashing them
 * is wasted work for codon (k=61) × mixture (K=4..8) sizes.
 *
 * **Note**: this hash covers `params.sub` ONLY.  The TKF92 indel
 * parameters (`λ`, `μ`, `r`) affect the per-pair pair-HMM term in
 * `makeTKFLogLikelihood` but NOT the column Felsenstein — so for
 * column-level caching, hashing just `sub` is sufficient.  Per-pair-
 * level caching (a F5.10 follow-on) would also hash the indel params.
 */
export function paramsHash(rateMatrix: RateMatrix): string {
    let h = fnvInit();
    h = fnvAppendString(h, 'params:');
    const size = rateMatrix.getSize();
    h = fnvAppendInt(h, size);
    // Connected-components partition.
    const components = rateMatrix.getConnectedComponents();
    h = fnvAppendInt(h, components.length);
    for (const c of components) {
        h = fnvAppendInt(h, c.length);
        // Sort for iteration-order independence.
        const sorted = [...c].sort((a, b) => a - b);
        for (const s of sorted) h = fnvAppendInt(h, s);
    }
    // Equilibrium frequencies (one per augmented state).
    const eqm = rateMatrix.getEqmProbs();
    h = fnvAppendInt(h, eqm.length);
    for (const p of eqm) h = fnvAppendF64(h, p);
    // Within-block rate-matrix entries.  We grab the whole matrix once
    // (the getMatrix() call is the per-call expense) then iterate.
    const m = rateMatrix.getMatrix();
    for (const block of components) {
        const sorted = [...block].sort((a, b) => a - b);
        for (const i of sorted) {
            for (const j of sorted) {
                h = fnvAppendF64(h, m.get([i, j]) as number);
            }
        }
    }
    return fnvDigest(h);
}

// ============================================================================
// LOSSLESS content keys (injective counterparts of the FNV hashes above)
// ============================================================================
//
// A 64-bit FNV digest is collision-IMPROBABLE (≈ n²/2⁶⁵), not collision-IMPOSSIBLE.  For a NAME or a
// within-eval dedup that is fine.  But for a CACHE whose value would be silently WRONG on a false
// collision — the persistent `exp(Q·ℓ)` cache and the cross-eval column-logprob memo, both on the
// always-on likelihood path — an improbable wrong answer is still a non-zero chance of a corrupted
// chain (and a TS-vs-WASM audit mismatch, since the accelerated tiers don't share these caches).  The
// keys below fold the SAME content as `paramsHash` / `rawTreeHash` but emit it as a delimited
// bit-exact string, so two DISTINCT inputs can NEVER share a key — uniqueness is definitional.  The
// distinct-key count on these caches is tiny (LRU-capped: ≤8 params, ≤4 contexts), so the longer keys
// are cheap.  ([[checkpoint-resume-safety-class]].)

/** Bit-exact `f64` → 16-hex-char string (big-endian: high word then low). */
function f64ToHex(x: number): string {
    const u = new Uint32Array(new Float64Array([x]).buffer);
    return u[1].toString(16).padStart(8, '0') + u[0].toString(16).padStart(8, '0');
}

/** LOSSLESS content key for a rate matrix — the injective counterpart of {@link paramsHash}.  Same
 *  content coverage (size, connected-components partition, eqm, within-block entries), emitted as a
 *  delimited bit-exact string; distinct matrices can never share it. */
export function losslessParamsKey(rateMatrix: RateMatrix): string {
    const parts: string[] = ['P', String(rateMatrix.getSize())];
    const components = rateMatrix.getConnectedComponents();
    parts.push(String(components.length));
    for (const c of components) {
        const sorted = [...c].sort((a, b) => a - b);
        parts.push(String(sorted.length), sorted.join('.'));
    }
    const eqm = rateMatrix.getEqmProbs();
    parts.push('e', String(eqm.length));
    for (const p of eqm) parts.push(f64ToHex(p));
    const m = rateMatrix.getMatrix();
    for (const block of components) {
        const sorted = [...block].sort((a, b) => a - b);
        for (const i of sorted) for (const j of sorted) parts.push(f64ToHex(m.get([i, j]) as number));
    }
    return parts.join('|');
}

/** LOSSLESS content key for a tree + branch lengths — the injective counterpart of {@link rawTreeHash}.
 *  Same sorted `(minNode, maxNode, branchLengthBits)` triples, emitted bit-exact; distinct trees can
 *  never share it. */
export function losslessRawTreeKey(tree: Tree, branchLengths: BranchLengthMap): string {
    const triples: { p: number; c: number; l: BranchLength }[] = [];
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        triples.push({ p: Math.min(u, v), c: Math.max(u, v), l: branchLengths.get(bk) ?? 0 });
    }
    triples.sort((a, b) => a.p - b.p || a.c - b.c);
    const parts: string[] = ['T', String(triples.length)];
    for (const t of triples) parts.push(`${t.p},${t.c},${f64ToHex(t.l)}`);
    return parts.join('|');
}

/**
 * 64-bit FNV-1a hash of a symmetric Potts coupling matrix `H` (the cap-2 TKF-DP
 * coevolution field), bit-exact over the float64 entries.  Used as part of the
 * `pPmarg` per-class-pair cache key (`pairHash|treeHash|n₁|n₂|H_hash`): a stale
 * cache hit on a colliding `H` returns a wrong pair likelihood, so we want the
 * full 64-bit width here (the earlier 32-bit version collided ~m²/2³³ over a
 * Potts-sampling run of m distinct matrices).  The leading dimension is hashed
 * first so matrices of different size never alias.
 */
export function pottsHash(H: number[][]): string {
    let h = fnvInit();
    h = fnvAppendString(h, 'potts:');
    h = fnvAppendInt(h, H.length);
    for (const row of H) {
        h = fnvAppendInt(h, row.length);
        for (const x of row) h = fnvAppendF64(h, x);
    }
    return 'H' + fnvDigest(h);
}

// ============================================================================
// Grid-quantised tree hash (F5.10 tabulated likelihood)
// ============================================================================

/**
 * Variant of {@link treeHash} that quantises each branch length to its
 * cell index on a fixed grid before hashing.  Two trees whose
 * branches all fall in the same grid cells (per the supplied
 * `gridPoints`) hash identically — the cross-iteration cache hit
 * condition for the F5.10 tabulated likelihood.
 *
 * Out-of-range branch lengths clamp to the nearest grid endpoint (so
 * extremely long or short branches still hash deterministically; the
 * caller is responsible for choosing a grid that covers the chain's
 * expected branch-length range).
 */
export function gridTreeHash(
    tree: Tree,
    branchLengths: BranchLengthMap,
    canonicalIds: Map<Node, number>,
    gridPoints: Real[],
): string {
    if (gridPoints.length < 2) {
        throw new Error(`gridTreeHash: gridPoints must have ≥ 2 entries`);
    }
    // Bisection-based nearest-neighbour quantiser (inlined to avoid
    // pulling in submat.ts here).
    function quantise(t: Real): Integer {
        if (t < gridPoints[0]) return 0;
        if (t >= gridPoints[gridPoints.length - 1]) return gridPoints.length - 1;
        let lo = 0;
        let hi = gridPoints.length - 1;
        while (hi - lo > 1) {
            const mid = (lo + hi) >> 1;
            if (gridPoints[mid] <= t) lo = mid;
            else hi = mid;
        }
        const dLo = t - gridPoints[lo];
        const dHi = gridPoints[lo + 1] - t;
        return dLo <= dHi ? lo : lo + 1;
    }
    const triples: { p: number; c: number; k: Integer }[] = [];
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        const cu = canonicalIds.get(u);
        const cv = canonicalIds.get(v);
        if (cu === undefined || cv === undefined) continue;
        const p = Math.min(cu, cv);
        const c = Math.max(cu, cv);
        triples.push({ p, c, k: quantise(branchLengths.get(bk) ?? 0) });
    }
    triples.sort((a, b) => a.p - b.p || a.c - b.c);
    let h = fnvInit();
    h = fnvAppendString(h, 'gridTree:');
    h = fnvAppendInt(h, triples.length);
    h = fnvAppendInt(h, gridPoints.length);
    // Salt with the grid so two trees on different grids hash differently
    // (defensive — caller bug if the same cache is fed grids of different sizes).
    for (const g of gridPoints) h = fnvAppendF64(h, g);
    for (const t of triples) {
        h = fnvAppendInt(h, t.p);
        h = fnvAppendInt(h, t.c);
        h = fnvAppendInt(h, t.k);
    }
    return fnvDigest(h);
}

// Re-export for external use (e.g. tests).
export { postorderTraversal };
