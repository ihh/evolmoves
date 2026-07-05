/**
 * WASM-accelerated FSA initial-alignment kernels with TS fallback.
 *
 * Mirrors the per-function TS API in `ts/fsa/` exactly.  When the
 * `rust/pkg/evolmoves.js` WASM artifact is present, calls into Rust;
 * otherwise (e.g. fresh checkout without `wasm-pack build`) falls back
 * to the in-process TS implementation.
 *
 * Opt out of WASM at runtime by setting `EVOLMOVES_DISABLE_WASM=1`.
 *
 * Marshalling convention (matches `rust/src/wasm_api.rs` FSA bindings):
 *
 * - 2D `f64` matrices cross the boundary row-major.
 * - 5×5 transition-count matrices are flat length-25 row-major.
 * - Sequence / column lists cross as CSR-flat `Uint32Array` + offsets.
 * - Sparse posteriors come back as three parallel arrays.
 */
import { getWasmModuleSync } from './wasm-loader';
import { Real } from '../mathutil';
import {
    pairPosteriors as tsPairPosteriors,
    PairPosteriorsResult as TsPairPosteriorsResult,
} from '../fsa/pair_posteriors';
import {
    buildPairHMMParams, forwardBackward, forwardBackwardLinearSpace,
    PairFBResult, ForwardBackwardLinearSpaceOpts, PairHMMParams,
} from '../fsa/pair_fb';
import { newtonOnLogTau } from '../fsa/newton';
import { pairViterbi, PairCol, ViterbiResult } from '../fsa/viterbi_sl';
import { pairViterbiLinearSpace } from '../fsa/viterbi_linspace';
import {
    distancesFromMSA, DistanceMatrix, matchedColumnCounts,
    DEFAULT_MIN_ALIGNED_SITES, DEFAULT_FALLBACK_DISTANCE,
} from '../fsa/distance';
import { bionj as tsBionj, BioNJResult } from '../fsa/bionj';
import { fitchPresence } from '../fsa/fitch';
import { sequenceAnnealing, AnnealingResult, PairPosterior } from '../fsa/amap';
import { Tree, Node, BranchLengthMap, makeBranchKey, parseBranch } from '../tree';
import { NodeNameMap } from '../msa';
import {
    FSAPipelineBackend, FSAPipelineInput, FSAPipelineOutput,
    initialAlignmentPipeline, defaultFsaBackend,
} from '../fsa/pipeline';

interface FsaPairPosteriorsResultWasm {
    tau_star(): number;
    log_z(): number;
    log_z_init(): number;
    match_post_is(): Uint32Array;
    match_post_js(): Uint32Array;
    match_post_ps(): Float64Array;
    n_match_post(): number;
    free?(): void;
}

interface FsaBionjResultWasm {
    branch_endpoints(): Uint32Array;
    branch_lengths(): Float64Array;
    node_names_joined(): string;
    n_branches(): number;
    free?(): void;
}

interface FsaAmapResultWasm {
    col_assignments_flat(): Uint32Array;
    col_offsets(): Uint32Array;
    n_cols(): number;
    free?(): void;
}

interface FsaPairFbResultWasm {
    log_z(): number;
    n_flat(): Float64Array;
    w_flat(): Float64Array;
    match_post_is(): Uint32Array;
    match_post_js(): Uint32Array;
    match_post_ps(): Float64Array;
    n_match_post(): number;
    free?(): void;
}

interface FsaPairViterbiResultWasm {
    log_joint(): number;
    kinds(): Uint8Array;   // per column: 1 = M, 2 = I, 3 = D
    n_cols(): number;
    free?(): void;
}

interface FsaWasmModule {
    fsa_pair_posteriors_wasm(
        x: Uint32Array,
        y: Uint32Array,
        lambda: number,
        mu: number,
        r: number,
        qsubFlat: Float64Array,
        pi: Float64Array,
        aSize: number,
        tauInit: number,
        threshold: number,
        nNewtonIters: number,
        topKFactor: number,
    ): FsaPairPosteriorsResultWasm | undefined;

    fsa_pair_fb_logz_wasm(
        x: Uint32Array,
        y: Uint32Array,
        lambda: number,
        mu: number,
        r: number,
        tau: number,
        qsubFlat: Float64Array,
        pi: Float64Array,
        aSize: number,
        threshold: number,
    ): number;

    fsa_pair_fb_linear_space_wasm(
        x: Uint32Array,
        y: Uint32Array,
        lambda: number,
        mu: number,
        r: number,
        tau: number,
        qsubFlat: Float64Array,
        pi: Float64Array,
        aSize: number,
        threshold: number,
        budgetCells: number,   // 0 = library default
        noTranspose: boolean,
    ): FsaPairFbResultWasm | undefined;

    fsa_pair_viterbi_wasm(
        x: Uint32Array,
        y: Uint32Array,
        chiFlat: Float64Array,    // 5×5 row-major
        pFlat: Float64Array,      // A×A row-major P(τ)
        pi: Float64Array,
        aSize: number,
    ): FsaPairViterbiResultWasm | undefined;

    fsa_pair_viterbi_linear_space_wasm(
        x: Uint32Array,
        y: Uint32Array,
        chiFlat: Float64Array,    // 5×5 row-major
        pFlat: Float64Array,      // A×A row-major P(τ)
        pi: Float64Array,
        aSize: number,
        budgetCells: number,      // 0 = library default
    ): FsaPairViterbiResultWasm | undefined;

    fsa_newton_log_tau_wasm(
        lambda: number,
        mu: number,
        r: number,
        tauInit: number,
        qsubFlat: Float64Array,
        nFlat: Float64Array,
        wFlat: Float64Array,
        aSize: number,
        nIters: number,
    ): number;

    fsa_distances_from_msa_wasm(
        sequencesFlat: Uint32Array,
        seqOffsets: Uint32Array,
        colAssignmentsFlat: Uint32Array,
        colOffsets: Uint32Array,
        nCols: number,
        lambda: number,
        mu: number,
        r: number,
        qsubFlat: Float64Array,
        pi: Float64Array,
        aSize: number,
        tauInit: number,
        nNewtonIters: number,
    ): Float64Array;

    fsa_bionj_wasm(
        distancesFlat: Float64Array,
        n: number,
        taxonNamesJoined: string,
    ): FsaBionjResultWasm | undefined;

    fsa_fitch_presence_wasm(
        treeEndpointsFlat: Uint32Array,
        leafNodes: Uint32Array,
        internalPostorder: Uint32Array,
        root: number,
        leafPresenceFlat: Uint8Array,
        nCols: number,
        nLeaves: number,
        nNodes: number,
    ): Uint8Array;

    fsa_amap_wasm(
        seqLengths: Uint32Array,
        posteriorKeysFlat: Uint32Array,
        posteriorLiLjFlat: Uint32Array,
        matchOffsets: Uint32Array,
        matchKeysFlat: Uint32Array,
        matchProbsFlat: Float64Array,
        gapFactor: number,
        edgeWeightThreshold: number,
        matchProbThreshold: number,
    ): FsaAmapResultWasm | undefined;
}

let forceTsFallback = false;

export function setForceTsFallbackFsa(v: boolean): void { forceTsFallback = v; }

/** The shared loader, narrowed to this shim's kernel surface.  Node: lazily
 *  requires rust/pkg on first call.  Browser: returns the module initialised by
 *  initBrowserWasm() (throws if called pre-init — see wasm-loader). */
function tryLoadWasm(): FsaWasmModule | null {
    return getWasmModuleSync() as unknown as FsaWasmModule | null;
}

export function fsaWasmAvailable(): boolean {
    if (forceTsFallback) return false;
    if (typeof process !== 'undefined' && process.env.EVOLMOVES_DISABLE_WASM === '1') return false;
    return tryLoadWasm() !== null;
}

// ============================================================================
// Pair posteriors: WASM-accelerated FB → NR → FB
// ============================================================================

export function pairPosteriorsWasm(args: {
    X: number[];
    Y: number[];
    lambda: Real;
    mu: Real;
    r: Real;
    Qsub: Real[][];
    pi: Real[];
    tauInit?: Real;
    threshold?: Real;
    nNewtonIters?: Real;
    topKFactor?: Real;
}): TsPairPosteriorsResult {
    const tauInit = args.tauInit ?? 1.0;
    const threshold = args.threshold ?? 1e-2;
    const nIters = (args.nNewtonIters ?? 5) as number;
    if (!fsaWasmAvailable()) {
        return tsPairPosteriors({ ...args, tauInit, threshold, nNewtonIters: nIters });
    }
    const mod = tryLoadWasm()!;
    const A = args.pi.length;
    const qsubFlat = new Float64Array(A * A);
    for (let i = 0; i < A; i++)
        for (let j = 0; j < A; j++)
            qsubFlat[i * A + j] = args.Qsub[i][j];
    const piArr = new Float64Array(args.pi);
    const x = new Uint32Array(args.X);
    const y = new Uint32Array(args.Y);
    const res = mod.fsa_pair_posteriors_wasm(
        x, y, args.lambda, args.mu, args.r, qsubFlat, piArr, A, tauInit, threshold, nIters,
        args.topKFactor ?? 0,   // <=0 ⇒ fixed-threshold sparsification (unset)
    );
    if (!res) {
        return tsPairPosteriors({ ...args, tauInit, threshold, nNewtonIters: nIters });
    }
    const is = res.match_post_is();
    const js = res.match_post_js();
    const ps = res.match_post_ps();
    const matchPost = new Map<string, Real>();
    for (let k = 0; k < is.length; k++) matchPost.set(`${is[k]},${js[k]}`, ps[k]);
    const out: TsPairPosteriorsResult = {
        matchPost,
        tauStar: res.tau_star(),
        logZ: res.log_z(),
        logZInit: res.log_z_init(),
    };
    res.free?.();
    return out;
}

// ============================================================================
// Distances from MSA: WASM-accelerated
// ============================================================================

export function distancesFromMSAWasm(args: {
    sequences: number[][];
    colAssignments: number[][];
    nCols: number;
    lambda: Real;
    mu: Real;
    r: Real;
    Qsub: Real[][];
    pi: Real[];
    tauInit?: Real;
    nNewtonIters?: Real;
    /** See {@link distancesFromMSA}.  Default FALSE (substitution-only). */
    useIndels?: boolean;
    /** See {@link distancesFromMSA}.  Default {@link DEFAULT_MIN_ALIGNED_SITES}. */
    minAlignedSites?: number;
    /** See {@link distancesFromMSA}.  Default {@link DEFAULT_FALLBACK_DISTANCE}. */
    fallbackDistance?: Real;
}): DistanceMatrix {
    const tauInit = args.tauInit ?? 1.0;
    const nIters = (args.nNewtonIters ?? 5) as number;
    const useIndels = args.useIndels ?? false;
    const minAlignedSites = args.minAlignedSites ?? DEFAULT_MIN_ALIGNED_SITES;
    const fallbackDistance = args.fallbackDistance ?? DEFAULT_FALLBACK_DISTANCE;
    // The Rust kernel implements ONLY the joint (indel+substitution) Newton
    // distance — there is no subs-only or fallback code path in Rust.  So the
    // default substitution-only distance (and the WASM-absent case) route
    // through the TS reference; only the opt-in joint distance uses Rust.
    if (!useIndels || !fsaWasmAvailable()) {
        return distancesFromMSA({ ...args, tauInit, nNewtonIters: nIters, useIndels, minAlignedSites, fallbackDistance });
    }
    const mod = tryLoadWasm()!;
    const n = args.sequences.length;
    const A = args.pi.length;

    // CSR-flatten sequences and column assignments
    const seqOffsets = new Uint32Array(n + 1);
    const colOffsets = new Uint32Array(n + 1);
    let cumSeq = 0, cumCol = 0;
    for (let i = 0; i < n; i++) {
        seqOffsets[i] = cumSeq;
        colOffsets[i] = cumCol;
        cumSeq += args.sequences[i].length;
        cumCol += args.colAssignments[i].length;
    }
    seqOffsets[n] = cumSeq;
    colOffsets[n] = cumCol;
    const seqFlat = new Uint32Array(cumSeq);
    const colFlat = new Uint32Array(cumCol);
    for (let i = 0; i < n; i++) {
        seqFlat.set(args.sequences[i], seqOffsets[i]);
        colFlat.set(args.colAssignments[i], colOffsets[i]);
    }
    const qsubFlat = new Float64Array(A * A);
    for (let i = 0; i < A; i++)
        for (let j = 0; j < A; j++)
            qsubFlat[i * A + j] = args.Qsub[i][j];
    const piArr = new Float64Array(args.pi);

    const dFlat = mod.fsa_distances_from_msa_wasm(
        seqFlat, seqOffsets, colFlat, colOffsets, args.nCols,
        args.lambda, args.mu, args.r, qsubFlat, piArr, A, tauInit, nIters,
    );
    const d: Real[][] = Array.from({ length: n }, () => new Array<Real>(n).fill(0));
    for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++)
            d[i][j] = dFlat[i * n + j];
    // The Rust kernel has no sparse-overlap fallback; apply the same one the TS
    // path applies so both backends agree for every input.
    if (minAlignedSites > 0) {
        const matched = matchedColumnCounts(args.sequences, args.colAssignments, args.nCols);
        for (let i = 0; i < n; i++)
            for (let j = i + 1; j < n; j++)
                if (matched[i][j] < minAlignedSites) {
                    d[i][j] = fallbackDistance;
                    d[j][i] = fallbackDistance;
                }
    }
    return { d, Qstar: d };
}

// ============================================================================
// BioNJ: WASM-accelerated
// ============================================================================

export function bionjWasm(args: { distances: Real[][]; taxonNames: string[] }): BioNJResult {
    if (!fsaWasmAvailable()) {
        return tsBionj(args);
    }
    const mod = tryLoadWasm()!;
    const n = args.distances.length;
    const dFlat = new Float64Array(n * n);
    for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++)
            dFlat[i * n + j] = args.distances[i][j];
    const namesJoined = args.taxonNames.join('\n');
    const res = mod.fsa_bionj_wasm(dFlat, n, namesJoined);
    if (!res) return tsBionj(args);

    const eps = res.branch_endpoints();
    const bls = res.branch_lengths();
    const tree: Tree = new Set();
    const branchLengths: BranchLengthMap = new Map();
    for (let k = 0; k < bls.length; k++) {
        const lo = eps[k * 2], hi = eps[k * 2 + 1];
        const key = makeBranchKey(lo, hi);
        tree.add(key);
        branchLengths.set(key, bls[k]);
    }
    const nodeToName = new Map<Node, string>();
    const nameToNode = new Map<string, Node>();
    const nameLines = res.node_names_joined().split('\n');
    for (let nid = 0; nid < nameLines.length; nid++) {
        if (nameLines[nid].length === 0) continue;
        nodeToName.set(nid as Node, nameLines[nid]);
        nameToNode.set(nameLines[nid], nid as Node);
    }
    res.free?.();
    return { tree, branchLengths, nodeNames: { nodeToName, nameToNode } };
}

// ============================================================================
// Fitch parsimony: WASM-accelerated
// ============================================================================

export function fitchPresenceWasm(args: {
    leafPresence: boolean[][];
    leafNodes: Node[];
    internalNodes: Node[];
    tree: Tree;
    root: Node;
}): { presence: boolean[][] } {
    if (!fsaWasmAvailable()) {
        return fitchPresence(args);
    }
    const mod = tryLoadWasm()!;
    const nCols = args.leafPresence.length;
    const nLeaves = args.leafNodes.length;

    // n_nodes = max node id + 1
    let maxId = args.root;
    for (const n of args.leafNodes) if (n > maxId) maxId = n;
    for (const n of args.internalNodes) if (n > maxId) maxId = n;
    const nNodes = (maxId as number) + 1;

    // Tree as flat endpoints
    const endpoints = new Uint32Array(args.tree.size * 2);
    let k = 0;
    for (const b of args.tree) {
        const [lo, hi] = parseBranch(b);
        endpoints[k * 2] = lo;
        endpoints[k * 2 + 1] = hi;
        k++;
    }
    const leafNodesU = new Uint32Array(args.leafNodes as unknown as number[]);
    const internalsU = new Uint32Array(args.internalNodes as unknown as number[]);
    const lp = new Uint8Array(nCols * nLeaves);
    for (let c = 0; c < nCols; c++)
        for (let li = 0; li < nLeaves; li++)
            lp[c * nLeaves + li] = args.leafPresence[c][li] ? 1 : 0;

    const out = mod.fsa_fitch_presence_wasm(
        endpoints, leafNodesU, internalsU, args.root as number, lp, nCols, nLeaves, nNodes,
    );
    const presence: boolean[][] = Array.from({ length: nCols }, () => new Array<boolean>(nNodes).fill(false));
    for (let c = 0; c < nCols; c++)
        for (let n = 0; n < nNodes; n++)
            presence[c][n] = out[c * nNodes + n] !== 0;
    return { presence };
}

// ============================================================================
// AMAP: WASM-accelerated
// ============================================================================

export function sequenceAnnealingWasm(args: {
    seqLengths: number[];
    pairPosteriors: Map<string, PairPosterior>;
    gapFactor?: Real;
    edgeWeightThreshold?: Real;
    matchProbThreshold?: Real;
}): AnnealingResult {
    const gapFactor = args.gapFactor ?? 1.0;
    const edgeWeightThreshold = args.edgeWeightThreshold ?? 0.0;
    const matchProbThreshold = args.matchProbThreshold ?? 0.01;
    if (!fsaWasmAvailable()) {
        return sequenceAnnealing(args);
    }
    const mod = tryLoadWasm()!;
    const nSeqs = args.seqLengths.length;
    const seqLengthsU = new Uint32Array(args.seqLengths);

    // CSR pack the pair posteriors
    const pairs: { i: number; j: number; li: number; lj: number; matches: [number, number, number][] }[] = [];
    for (const [key, post] of args.pairPosteriors) {
        const [ii, jj] = key.split(',').map(Number);
        const m: [number, number, number][] = [];
        for (const [mk, mp] of post.matches) {
            const [a, b] = mk.split(',').map(Number);
            m.push([a, b, mp]);
        }
        // TS PairPosterior uses Li/Lj (uppercase); Rust uses li/lj.
        pairs.push({ i: ii, j: jj, li: post.Li, lj: post.Lj, matches: m });
    }
    const nPairs = pairs.length;
    const posteriorKeys = new Uint32Array(nPairs * 2);
    const posteriorLiLj = new Uint32Array(nPairs * 2);
    const matchOffsets = new Uint32Array(nPairs + 1);
    let totMatch = 0;
    for (let p = 0; p < nPairs; p++) {
        posteriorKeys[p * 2] = pairs[p].i;
        posteriorKeys[p * 2 + 1] = pairs[p].j;
        posteriorLiLj[p * 2] = pairs[p].li;
        posteriorLiLj[p * 2 + 1] = pairs[p].lj;
        matchOffsets[p] = totMatch;
        totMatch += pairs[p].matches.length;
    }
    matchOffsets[nPairs] = totMatch;
    const matchKeys = new Uint32Array(totMatch * 2);
    const matchProbs = new Float64Array(totMatch);
    let mi = 0;
    for (const p of pairs) {
        for (const [a, b, prob] of p.matches) {
            matchKeys[mi * 2] = a;
            matchKeys[mi * 2 + 1] = b;
            matchProbs[mi] = prob;
            mi++;
        }
    }

    const res = mod.fsa_amap_wasm(
        seqLengthsU, posteriorKeys, posteriorLiLj, matchOffsets, matchKeys, matchProbs,
        gapFactor, edgeWeightThreshold, matchProbThreshold,
    );
    if (!res) return sequenceAnnealing(args);
    const flat = res.col_assignments_flat();
    const offsets = res.col_offsets();
    const colAssignments: number[][] = [];
    for (let i = 0; i < nSeqs; i++) {
        const start = offsets[i];
        const end = offsets[i + 1];
        const row: number[] = new Array(end - start);
        for (let k = 0; k < row.length; k++) row[k] = flat[start + k];
        colAssignments.push(row);
    }
    const nCols = res.n_cols();
    res.free?.();
    return { colAssignments, nCols };
}

// ============================================================================
// Standalone helpers (logZ-only FB, NR-only).  Useful for tests and tools.
// ============================================================================

/** WASM-accelerated linear-space Forward-Backward.  Returns the same
 *  outputs as the dense {@link forwardBackward} (logZ, N, W, sparse
 *  matchPost) — peak DP memory O((Ly+1)·5·log Lx) instead of O(Lx·Ly·5).
 *  TS fallback delegates to {@link forwardBackwardLinearSpace}.
 *
 *  `budgetCells` controls the base-case strip size:
 *    `undefined` ⇒ library default (`max(256, 8·(Ly+1))`)
 *    `Infinity`  ⇒ single base case (equivalent to dense FB)
 */
export function forwardBackwardLinearSpaceWasm(args: {
    X: number[]; Y: number[];
    lambda: Real; mu: Real; r: Real; tau: Real;
    Qsub: Real[][]; pi: Real[];
    threshold?: Real;
    budgetCells?: Real;
    noTranspose?: boolean;
}): PairFBResult {
    const threshold = args.threshold ?? 1e-2;
    const opts: ForwardBackwardLinearSpaceOpts = {
        budgetCells: args.budgetCells,
        noTranspose: args.noTranspose,
    };
    if (!fsaWasmAvailable()) {
        const params = buildPairHMMParams({ ...args });
        return forwardBackwardLinearSpace(args.X, args.Y, params, threshold, opts);
    }
    const mod = tryLoadWasm()!;
    const A = args.pi.length;
    const qsubFlat = new Float64Array(A * A);
    for (let i = 0; i < A; i++)
        for (let j = 0; j < A; j++)
            qsubFlat[i * A + j] = args.Qsub[i][j];

    // Encode the budget: undefined → 0 ("default"); finite → its value clamped to
    // u32 range; Infinity → 0xFFFFFFFF (forces a single base case in Rust, matching
    // `Infinity`'s effect in TS).
    let budgetU32 = 0;
    if (args.budgetCells !== undefined) {
        if (!isFinite(args.budgetCells)) budgetU32 = 0xFFFFFFFF;
        else budgetU32 = Math.min(0xFFFFFFFE, Math.max(1, Math.floor(args.budgetCells)));
    }
    const noTranspose = !!args.noTranspose;

    const res = mod.fsa_pair_fb_linear_space_wasm(
        new Uint32Array(args.X), new Uint32Array(args.Y),
        args.lambda, args.mu, args.r, args.tau,
        qsubFlat, new Float64Array(args.pi), A, threshold,
        budgetU32, noTranspose,
    );
    if (!res) {
        // Argument-shape failure inside Rust (caller bug) — fall back loudly to TS.
        const params = buildPairHMMParams({ ...args });
        return forwardBackwardLinearSpace(args.X, args.Y, params, threshold, opts);
    }

    // Unpack flat outputs back into the TS interface shape.
    const nFlat = res.n_flat();
    const N: Real[][] = Array.from({ length: 5 }, (_, s) =>
        Array.from({ length: 5 }, (_, t) => nFlat[s * 5 + t]));
    const wFlat = res.w_flat();
    const W: Real[][] = Array.from({ length: A }, (_, a) =>
        Array.from({ length: A }, (_, b) => wFlat[a * A + b]));
    const is = res.match_post_is();
    const js = res.match_post_js();
    const ps = res.match_post_ps();
    const matchPost = new Map<string, Real>();
    for (let k = 0; k < is.length; k++) matchPost.set(`${is[k]},${js[k]}`, ps[k]);
    const logZ = res.log_z();
    res.free?.();
    return { logZ, N, W, matchPost };
}

/**
 * WASM-accelerated pairwise Viterbi (most-probable alignment).  Drop-in for the
 * TS {@link pairViterbi} / {@link pairViterbiLinearSpace} — takes the same
 * pre-built {@link PairHMMParams} and returns the same {@link ViterbiResult}.
 * Sync (wasm-bindgen is sync); falls back to the TS reference when the WASM
 * artifact is absent or `setForceTsFallbackFsa(true)` / `EVOLMOVES_DISABLE_WASM`.
 *
 * `opts.linearSpace` selects the Hirschberg D&C kernel (O((Ly+1)·log Lx)
 * working memory, for long sequences); the default is the full-matrix kernel.
 * `opts.budgetCells` (linear-space only): `undefined` ⇒ library default,
 * `Infinity` ⇒ single base case (dense).
 */
export function pairViterbiWasm(
    X: number[], Y: number[], params: PairHMMParams,
    opts: { linearSpace?: boolean; budgetCells?: Real } = {},
): ViterbiResult {
    const tsFallback = (): ViterbiResult => opts.linearSpace
        ? pairViterbiLinearSpace(X, Y, params, { budgetCells: opts.budgetCells })
        : pairViterbi(X, Y, params);
    if (!fsaWasmAvailable()) return tsFallback();

    const mod = tryLoadWasm()!;
    const A = params.pi.length;
    const chiFlat = new Float64Array(25);
    for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) chiFlat[s * 5 + t] = params.chi[s][t];
    const pFlat = new Float64Array(A * A);
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) pFlat[a * A + b] = params.P[a][b];
    const piArr = new Float64Array(params.pi);
    const xa = new Uint32Array(X), ya = new Uint32Array(Y);

    let res: FsaPairViterbiResultWasm | undefined;
    if (opts.linearSpace) {
        let budgetU32 = 0;   // 0 = library default
        if (opts.budgetCells !== undefined) {
            if (!isFinite(opts.budgetCells)) budgetU32 = 0xFFFFFFFF;
            else budgetU32 = Math.min(0xFFFFFFFE, Math.max(1, Math.floor(opts.budgetCells)));
        }
        res = mod.fsa_pair_viterbi_linear_space_wasm(xa, ya, chiFlat, pFlat, piArr, A, budgetU32);
    } else {
        res = mod.fsa_pair_viterbi_wasm(xa, ya, chiFlat, pFlat, piArr, A);
    }
    if (!res) return tsFallback();

    const logJoint = res.log_joint();
    const kinds = res.kinds();
    res.free?.();
    const columns: PairCol[] = [];
    let ai = 0, bj = 0;
    for (let k = 0; k < kinds.length; k++) {
        const knd = kinds[k];
        if (knd === 1) { columns.push({ a: ai, b: bj }); ai++; bj++; }
        else if (knd === 2) { columns.push({ b: bj }); bj++; }
        else if (knd === 3) { columns.push({ a: ai }); ai++; }
    }
    return { columns, logJoint };
}

/** Three-tier auto dispatcher for the linear-space Forward-Backward.
 *
 *  Selection rule (analogous to {@link import('./smide-wasm').makeSmideForwardAsync}):
 *    1. WGSL — if a WebGPU adapter is available AND not opted out by
 *       `EVOLMOVES_DISABLE_WGSL=1`.  f32 + log-rescale precision; ~1e-5 typical
 *       logZ delta vs the f64 references.
 *    2. WASM — the Rust port at f64 precision (loaded by
 *       {@link forwardBackwardLinearSpaceWasm}).
 *    3. TS   — the pure-TS reference at f64 precision
 *       (via the WASM dispatcher's own fallback).
 *
 *  Tier 2 is selected when WGSL is unavailable; tier 3 when neither is
 *  available (or when `forceTsFallback` is set).  Async because tier 1
 *  is async; tiers 2 and 3 are wrapped in `Promise.resolve(...)`.
 *
 *  Opt-outs:
 *    - `EVOLMOVES_DISABLE_WGSL=1` skips tier 1.
 *    - `EVOLMOVES_DISABLE_WASM=1` (or {@link setForceTsFallbackFsa}(true))
 *      skips tier 2.
 *
 *  Returns the same {@link PairFBResult} shape (logZ, N, W, sparse
 *  matchPost) regardless of which tier ran.  At GPU precision the per-cell
 *  matchPost / W deltas vs f64 are ~1e-5; the matchPost key set may
 *  differ by one or two entries near the threshold boundary at large
 *  pairs — callers that depend on exact key sets should pin a tier via
 *  the tier-specific functions.
 */
export async function forwardBackwardLinearSpaceAuto(args: {
    X: number[]; Y: number[];
    lambda: Real; mu: Real; r: Real; tau: Real;
    Qsub: Real[][]; pi: Real[];
    threshold?: Real;
    budgetCells?: Real;
    noTranspose?: boolean;
}): Promise<PairFBResult> {
    const wgslDisabled = typeof process !== 'undefined'
        && process.env && process.env.EVOLMOVES_DISABLE_WGSL === '1';
    if (!wgslDisabled) {
        try {
            const [{ forwardBackwardLinearSpaceWgsl }, { tryGetHost }] = await Promise.all([
                import('../webgpu/dispatchers/fsa-pair-fb'),
                import('../webgpu/host'),
            ]);
            const host = await tryGetHost();
            if (host) {
                const params = buildPairHMMParams({ ...args });
                const result = await forwardBackwardLinearSpaceWgsl(
                    args.X, args.Y, params, args.threshold ?? 1e-2,
                    { budgetCells: args.budgetCells, noTranspose: args.noTranspose },
                );
                if (result) return result;
            }
        } catch (e) {
            if (typeof process !== 'undefined' && process.env && process.env.EVOLMOVES_WEBGPU_DEBUG === '1') {
                console.error('[fsa-wasm auto] WGSL path failed; falling back:', e);
            }
        }
    }
    // Tier 2 (WASM) — internally falls back to tier 3 (TS) when wasm is unavailable.
    return forwardBackwardLinearSpaceWasm(args);
}

/**
 * Three-tier auto dispatcher for the pairwise Viterbi (most-probable alignment),
 * analogous to {@link forwardBackwardLinearSpaceAuto}:
 *   1. WGSL — the linear-space (Hirschberg) D&C on the GPU (f32 strips), unless
 *      `EVOLMOVES_DISABLE_WGSL=1`.
 *   2. WASM — the Rust port at f64 (full-matrix or linear-space per `opts`).
 *   3. TS   — the pure-TS reference (via {@link pairViterbiWasm}'s fallback).
 *
 * Async because tier 1 is async.  Returns the same {@link ViterbiResult} shape
 * regardless of tier; the GPU tier yields an optimal alignment at f32 strip
 * precision (logJoint within ~1e-3 of f64).  Always emits the linear-space
 * alignment on the GPU tier (the GPU kernel is the D&C strip pair).
 */
export async function pairViterbiAuto(
    X: number[], Y: number[], params: PairHMMParams,
    opts: { linearSpace?: boolean; budgetCells?: Real } = {},
): Promise<ViterbiResult> {
    const wgslDisabled = typeof process !== 'undefined'
        && process.env && process.env.EVOLMOVES_DISABLE_WGSL === '1';
    if (!wgslDisabled) {
        try {
            const [{ pairViterbiLinearSpaceWgsl }, { tryGetHost }] = await Promise.all([
                import('../webgpu/dispatchers/fsa-viterbi'),
                import('../webgpu/host'),
            ]);
            const host = await tryGetHost();
            if (host) {
                const budgetCells = opts.budgetCells === undefined || !isFinite(opts.budgetCells)
                    ? undefined : opts.budgetCells;
                const result = await pairViterbiLinearSpaceWgsl(X, Y, params, { budgetCells });
                if (result) return result;
            }
        } catch (e) {
            if (typeof process !== 'undefined' && process.env && process.env.EVOLMOVES_WEBGPU_DEBUG === '1') {
                console.error('[fsa-wasm viterbi auto] WGSL path failed; falling back:', e);
            }
        }
    }
    // Tier 2 (WASM, sync) — internally falls back to tier 3 (TS).
    return pairViterbiWasm(X, Y, params, opts);
}

// ============================================================================
// Warm-start pipeline backends (Fitch + BioNJ + AMAP + distances + pair-FB).
// ============================================================================

/** Backend that routes every kernel call through the WASM port (with each
 *  individual wrapper falling back to TS when the WASM module is absent).
 *  Suitable for {@link FSAPipelineInput.backend}. */
export const wasmFsaBackend: FSAPipelineBackend = {
    pairPosteriors: pairPosteriorsWasm,
    sequenceAnnealing: sequenceAnnealingWasm,
    distancesFromMSA: distancesFromMSAWasm,
    bionj: bionjWasm,
    fitchPresence: fitchPresenceWasm,
    // Warm-start Viterbi via the Rust/WASM port.  Use the linear-space
    // (Hirschberg) kernel only when the full matrix would be large (≳1000²);
    // below that, the full-matrix kernel is faster (no recursion overhead).
    pairViterbi: (X, Y, params) => pairViterbiWasm(X, Y, params, { linearSpace: X.length * Y.length > 1_000_000 }),
};

/** Run the initial-alignment pipeline with WASM acceleration when available,
 *  falling back to the pure-TS reference path otherwise.  Returns a complete
 *  `History` ready for MCMC initialisation.  Sync because every component is
 *  sync at the WASM tier — per-pair WGSL acceleration is deferred (would
 *  require routing the FB tier into `pairPosteriorsWasm`, which is one
 *  Rust call today). */
export function initialAlignmentPipelineAuto(input: FSAPipelineInput): FSAPipelineOutput {
    const backend = fsaWasmAvailable() ? wasmFsaBackend : defaultFsaBackend;
    return initialAlignmentPipeline({ ...input, backend: input.backend ?? backend });
}

/** WASM-accelerated logZ from one FB pass at fixed τ.  TS fallback runs the
 *  full TS FB and discards the count matrices. */
export function pairFbLogZWasm(args: {
    X: number[]; Y: number[];
    lambda: Real; mu: Real; r: Real; tau: Real;
    Qsub: Real[][]; pi: Real[];
    threshold?: Real;
}): Real {
    const threshold = args.threshold ?? 1e-6;
    if (!fsaWasmAvailable()) {
        const params = buildPairHMMParams({ ...args });
        return forwardBackward(args.X, args.Y, params, threshold).logZ;
    }
    const mod = tryLoadWasm()!;
    const A = args.pi.length;
    const qsubFlat = new Float64Array(A * A);
    for (let i = 0; i < A; i++)
        for (let j = 0; j < A; j++)
            qsubFlat[i * A + j] = args.Qsub[i][j];
    return mod.fsa_pair_fb_logz_wasm(
        new Uint32Array(args.X), new Uint32Array(args.Y),
        args.lambda, args.mu, args.r, args.tau,
        qsubFlat, new Float64Array(args.pi), A, threshold,
    );
}

/** WASM-accelerated NR on log(τ).  TS fallback delegates to `newtonOnLogTau`. */
export function newtonOnLogTauWasm(args: {
    lambda: Real; mu: Real; r: Real;
    tauInit: Real;
    Qsub: Real[][];
    N: Real[][];   // 5×5
    W: Real[][];   // A×A
    nIters?: Real;
}): Real {
    const nIters = (args.nIters ?? 5) as number;
    if (!fsaWasmAvailable()) {
        return newtonOnLogTau({ ...args, nIters }).tau;
    }
    const mod = tryLoadWasm()!;
    const A = args.W.length;
    const qsubFlat = new Float64Array(A * A);
    for (let i = 0; i < A; i++)
        for (let j = 0; j < A; j++)
            qsubFlat[i * A + j] = args.Qsub[i][j];
    const nFlat = new Float64Array(25);
    for (let i = 0; i < 5; i++)
        for (let j = 0; j < 5; j++)
            nFlat[i * 5 + j] = args.N[i][j];
    const wFlat = new Float64Array(A * A);
    for (let i = 0; i < A; i++)
        for (let j = 0; j < A; j++)
            wFlat[i * A + j] = args.W[i][j];
    return mod.fsa_newton_log_tau_wasm(
        args.lambda, args.mu, args.r, args.tauInit,
        qsubFlat, nFlat, wFlat, A, nIters,
    );
}
