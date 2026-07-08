/**
 * LF-6 — the dynfield moment-matching field-pruning kernel as a PURE function over flat
 * precomputed tables (the port boundary for the Rust/WASM f64 + WGSL f32 acceleration tiers).
 *
 * The production scorer `dynfieldTreeBlockLogLikMM` / `dynfieldHistoryBlockLogLikMM`
 * (`ts/cluster/dynfield-emission.ts`) is split, mirroring the MixDom 3-tier port (#239), into:
 *   - a HOST-side precompute ({@link dynfieldTreePrecompute}): the per-(class,field) matrix
 *     exponentials `branchP(c,θ;t·η)=exp(Q^{(c,θ)}·t·η)` (mathjs `expm`, the TS reference tier) +
 *     the postorder tree flatten; and
 *   - this PURE kernel ({@link dynfieldMMKernel}): the moment-matching `(rank-1 + scalar)`
 *     field-pruning recursion (mmEdge / mmCombine / mmRescale / mmMass) over those flat tables.
 *
 * The kernel is pure arithmetic on the precompute, so the parity tests feed the SAME precompute to
 * the TS reference, the Rust/WASM kernel, and the WGSL kernel — isolating the port from the
 * (unported) `expm` precompute, exactly as the MixDom parity test does for its Felsenstein/TKF91
 * precompute.  Op order mirrors `dynfield-emission.ts` element-for-element (same accumulation order,
 * same per-node combine sequence) so the f64 parity holds to round-off (1e-9) and the f32 WGSL tier
 * to 1e-3 after log-rescale.
 */
import { Real , Util } from '../mathutil';
import {
    DynfieldTreeNode, perClassFieldQ,
    dynfieldHistoryToKernelInputs, dynfieldHistoryBlockLogLikMM,
} from './dynfield-emission';
import { History } from '../history';
import { Node } from '../tree';
import { MSAColumn } from '../msa';
import { dynfieldMMKernelWasmOrNull } from '../wasm/dynfield-wasm';
import { recordTier } from '../tier-usage';
import { getBackend } from '../backend-policy';
import { RateBins, SINGLE_SITE_RATE_BIN, siteRateBinSig, mixedBranchP, expmScaledFromQ } from './dynfield-site-rate';

/**
 * Flat, host-precomputed inputs for the MM field-pruning kernel.  All multi-dim arrays are
 * row-major `Float64Array`s; the tree is a flattened postorder of nodes.
 *
 * Node layout (postorder, leaves and internals interleaved; the LAST node is the root):
 *   - `isLeaf[n]`           : 1 if node `n` is a leaf (carries observations), else 0.
 *   - `residue[n*m + si]`   : leaf observation for column `si` (`-1` = absent/missing ⇒ all-ones axis).
 *   - `childOffsets[n]`,`childCount[n]` : node `n`'s children are `childIds[childOffsets[n] ..]`.
 *   - `childIds[]`          : flattened child-node ids (each `< n`, postorder).
 *   - `childEdge[]`         : parallel to `childIds`; the edge id of the (node→child) branch, used
 *                             to index `branchP` and `beta`.
 *
 * Per-edge precompute (one entry per directed parent→child edge, id `0..nEdges`):
 *   - `branchP[((e*m + si)*L + th)*A*A + a*A + b]` : exp(Q^{(classes[si],th)}·t_e·η)[a][b].
 *   - `beta[e*L + th]`      : β_full(θ,t_e) = exp(−ρ_chain·(1−ρ_θ)·t_e)  (the no-jump weight).
 *   - `pfRow[(e*L + thv)*L + thu]` : field transition P_F(θv→θu; t_e) = ρ_θu+(δ−ρ_θu)e^{−ρ_chain t_e}.
 *
 * Model:
 *   - `rho[L]`, `piField[(c*L + th)*A + a]`  (the `Kc·L·A` stationary tensor, flat).
 *   - `classes[si]`         : site class of column `si`  (indexes `piField`'s `c`).
 */
export interface DynfieldKernelInputs {
    L: number; A: number; m: number;
    nNodes: number; nEdges: number;
    rootNode: number;
    isLeaf: Uint8Array;
    residue: Int32Array;        // nNodes*m
    childOffsets: Int32Array;   // nNodes
    childCount: Int32Array;     // nNodes
    childIds: Int32Array;       // sum(childCount)
    childEdge: Int32Array;      // sum(childCount)
    branchP: Float64Array;      // nEdges*m*L*A*A
    beta: Float64Array;         // nEdges*L
    pfRow: Float64Array;        // nEdges*L*L
    rho: Float64Array;          // L
    piField: Float64Array;      // Kc*L*A  (only `classes[si]` rows are read)
    classes: Int32Array;        // m
}

/** Internal MM CLV (mirrors `dynfield-emission.ts:MMClv`): rank-1 amplitude `rho1[θ]`, per-column
 *  per-field normalised axes `A[si][θ][a]`, scalar `s[θ]`, and a running `logScale`. */
interface KClv { rho1: Float64Array; A: Float64Array[]; s: Float64Array; logScale: number; }

/** Pure MM field-pruning over the flat tables (`{@link DynfieldKernelInputs}`).  Returns the block
 *  log-likelihood `log P(block)`.  Mirrors `dynfieldTreeBlockLogLikMM` op-for-op. */
export function dynfieldMMKernel(inp: DynfieldKernelInputs): Real {
    const { L, A, m, nNodes, rootNode } = inp;
    const { isLeaf, residue, childOffsets, childCount, childIds, childEdge } = inp;
    const { branchP, beta, pfRow, rho, piField, classes } = inp;

    const piAt = (c: number, th: number, a: number): number => piField[(c * L + th) * A + a];

    // Leaf CLV: rho1[θ] = ∏_si π^{c,θ}(x_si); A[si][θ] = e_x/π^{c,θ}(x) (absent ⇒ all-ones).
    const leafClv = (node: number): KClv => {
        const rho1 = new Float64Array(L).fill(1), s = new Float64Array(L);
        const Aa: Float64Array[] = [];
        for (let si = 0; si < m; si++) {
            const c = classes[si], x = residue[node * m + si];
            const perTh = new Float64Array(L * A);
            for (let th = 0; th < L; th++) {
                if (x < 0) { for (let a = 0; a < A; a++) perTh[th * A + a] = 1; }      // absent ⇒ ones
                else { const px = piAt(c, th, x); perTh[th * A + x] = 1 / px; rho1[th] *= px; }
            }
            Aa.push(perTh);
        }
        return { rho1, A: Aa, s, logScale: 0 };
    };

    // Edge message: propagate child CLV up its branch (edge id `e`).
    const mmEdge = (child: KClv, e: number): KClv => {
        const rho1 = new Float64Array(L), s = new Float64Array(L);
        const Aa: Float64Array[] = []; for (let si = 0; si < m; si++) Aa.push(new Float64Array(L * A));
        const margChild = new Float64Array(L);
        for (let thu = 0; thu < L; thu++) margChild[thu] = child.rho1[thu] + child.s[thu];
        for (let thv = 0; thv < L; thv++) {
            const b = beta[e * L + thv];
            rho1[thv] = b * child.rho1[thv];
            for (let si = 0; si < m; si++) {
                const Pbase = ((e * m + si) * L + thv) * A * A;
                const cvBase = thv * A, cv = child.A[si], nvBase = thv * A;
                for (let a = 0; a < A; a++) {
                    let acc = 0; const row = Pbase + a * A;
                    for (let bb = 0; bb < A; bb++) acc += branchP[row + bb] * cv[cvBase + bb];
                    Aa[si][nvBase + a] = acc;
                }
            }
            let jump = 0;
            const pfBase = (e * L + thv) * L;
            for (let thu = 0; thu < L; thu++) { const w = pfRow[pfBase + thu] - (thu === thv ? b : 0); jump += w * margChild[thu]; }
            s[thv] = b * child.s[thv] + jump;
        }
        return { rho1, A: Aa, s, logScale: child.logScale };
    };

    // Internal-node combine of two messages: project the exact 4-term product to (rank-1 + scalar).
    const mmCombine = (X: KClv, Y: KClv): KClv => {
        const rho1 = new Float64Array(L), s = new Float64Array(L);
        const Aa: Float64Array[] = []; for (let si = 0; si < m; si++) Aa.push(new Float64Array(L * A));
        const dotAB = new Float64Array(m);
        for (let th = 0; th < L; th++) {
            let prodDot = 1;
            for (let si = 0; si < m; si++) {
                const c = classes[si], xb = th * A; let d = 0;
                for (let a = 0; a < A; a++) d += piAt(c, th, a) * X.A[si][xb + a] * Y.A[si][xb + a];
                dotAB[si] = d; prodDot *= d;
            }
            const rA = X.rho1[th], rB = Y.rho1[th], sA = X.s[th], sB = Y.s[th];
            const M = rA * rB * prodDot + rA * sB + sA * rB + sA * sB;
            const sv = sA * sB, r1 = M - sv;
            s[th] = sv; rho1[th] = r1;
            for (let si = 0; si < m; si++) {
                const restDot = dotAB[si] > 0 ? prodDot / dotAB[si] : 0;
                const xb = th * A;
                for (let a = 0; a < A; a++) {
                    const ma = rA * rB * restDot * (X.A[si][xb + a] * Y.A[si][xb + a]) + rA * sB * X.A[si][xb + a] + sA * rB * Y.A[si][xb + a] + sA * sB;
                    Aa[si][xb + a] = r1 > 0 ? (ma - sv) / r1 : 0;
                }
            }
        }
        return { rho1, A: Aa, s, logScale: X.logScale + Y.logScale };
    };

    // Felsenstein rescale: factor max(rho1,s) into logScale.
    const mmRescale = (clv: KClv): KClv => {
        let mx = 0; for (let th = 0; th < L; th++) { if (clv.rho1[th] > mx) mx = clv.rho1[th]; if (clv.s[th] > mx) mx = clv.s[th]; }
        if (!(mx > 0) || !Number.isFinite(mx)) return clv;
        for (let th = 0; th < L; th++) { clv.rho1[th] /= mx; clv.s[th] /= mx; }
        clv.logScale += Util.log(mx);
        return clv;
    };

    // EXACT root masses (no projection).
    const mmMassTwo = (X: KClv, Y: KClv): { mass: number; logScale: number } => {
        let total = 0;
        for (let th = 0; th < L; th++) {
            let prodDot = 1;
            for (let si = 0; si < m; si++) { const c = classes[si], xb = th * A; let d = 0; for (let a = 0; a < A; a++) d += piAt(c, th, a) * X.A[si][xb + a] * Y.A[si][xb + a]; prodDot *= d; }
            total += rho[th] * (X.rho1[th] * Y.rho1[th] * prodDot + X.rho1[th] * Y.s[th] + X.s[th] * Y.rho1[th] + X.s[th] * Y.s[th]);
        }
        return { mass: total, logScale: X.logScale + Y.logScale };
    };
    const mmMassOne = (X: KClv): { mass: number; logScale: number } => {
        let total = 0;
        for (let th = 0; th < L; th++) {
            let prod = 1; for (let si = 0; si < m; si++) { const c = classes[si], xb = th * A; let d = 0; for (let a = 0; a < A; a++) d += piAt(c, th, a) * X.A[si][xb + a]; prod *= d; }
            total += rho[th] * (X.rho1[th] * prod + X.s[th]);
        }
        return { mass: total, logScale: X.logScale };
    };

    // Postorder CLV (children precede parents in the flat order, so a forward loop suffices).
    const clv: KClv[] = new Array(nNodes);
    let answer = 0;
    for (let node = 0; node < nNodes; node++) {
        if (node === rootNode) {
            // ROOT: gather child edge-messages (+ the root's own observation if it is a leaf), then
            // marginalise the product EXACTLY (no projection) — depth-1 cherries are exact.
            const off = childOffsets[node], cnt = childCount[node];
            const msgs: KClv[] = [];
            if (isLeaf[node]) msgs.push(leafClv(node));
            for (let ci = 0; ci < cnt; ci++) msgs.push(mmRescale(mmEdge(clv[childIds[off + ci]], childEdge[off + ci])));
            if (msgs.length === 1) { const r = mmMassOne(msgs[0]); answer = Util.log(r.mass) + r.logScale; break; }
            let acc = msgs[0];
            for (let i = 1; i < msgs.length - 1; i++) acc = mmRescale(mmCombine(acc, msgs[i]));
            const r = mmMassTwo(acc, msgs[msgs.length - 1]);
            answer = Util.log(r.mass) + r.logScale; break;
        }
        const cnt = childCount[node];
        if (cnt === 0) { clv[node] = leafClv(node); continue; }     // observed leaf
        const off = childOffsets[node];
        const msgs: KClv[] = [];
        for (let ci = 0; ci < cnt; ci++) msgs.push(mmRescale(mmEdge(clv[childIds[off + ci]], childEdge[off + ci])));
        let acc = msgs[0];
        for (let i = 1; i < msgs.length; i++) acc = mmRescale(mmCombine(acc, msgs[i]));
        clv[node] = acc;
    }
    return answer;
}

/** A scratch tree node used while flattening a {@link DynfieldTreeNode}. */
interface FlatBuild { id: number; isLeaf: boolean; residues: number[]; children: { id: number; edge: number; t: Real }[]; }

/**
 * Build the flat {@link DynfieldKernelInputs} for a {@link DynfieldTreeNode}: postorder-flatten the
 * tree and precompute every edge's per-(class,field) `branchP=exp(Q^{(c,θ)}·t·η)` (mathjs `expm`),
 * `β_full`, and `P_F` row.  The expensive (unported) `expm` lives here; the kernel
 * ({@link dynfieldMMKernel}) is pure arithmetic over the result, so the parity tests share this
 * precompute across all three tiers.
 */
export function dynfieldTreePrecompute(
    root: DynfieldTreeNode, classes: number[], rho: Real[], piField: Real[][][], S: Real[][],
    eta: Real = 1, rhoChain: Real = 1, siteRateBins: RateBins = SINGLE_SITE_RATE_BIN,
): DynfieldKernelInputs {
    const L = rho.length, A = piField[0][0].length, m = classes.length, Kc = piField.length;

    // Postorder flatten: children-before-parents.  Assign each node an id and each parent→child edge
    // an id; record each edge's branch length.
    const nodes: FlatBuild[] = [];
    const edgeLen: Real[] = [];
    const visit = (n: DynfieldTreeNode): number => {
        const kids: { id: number; edge: number; t: Real }[] = [];
        if (n.children) for (const { child, t } of n.children) {
            const cid = visit(child);
            const eid = edgeLen.length; edgeLen.push(t);
            kids.push({ id: cid, edge: eid, t });
        }
        const id = nodes.length;
        nodes.push({ id, isLeaf: !!n.residues, residues: n.residues ?? new Array(m).fill(-1), children: kids });
        return id;
    };
    const rootNode = visit(root);
    const nNodes = nodes.length, nEdges = edgeLen.length;

    // Per-(class,field) generator (only `classes[si]` rows are read by the kernel, but build all).
    const Qcf = perClassFieldQ(piField, S);

    // Flat outputs.
    const isLeaf = new Uint8Array(nNodes);
    const residue = new Int32Array(nNodes * m);
    const childOffsets = new Int32Array(nNodes);
    const childCount = new Int32Array(nNodes);
    let totalChildren = 0; for (const nd of nodes) totalChildren += nd.children.length;
    const childIds = new Int32Array(totalChildren);
    const childEdge = new Int32Array(totalChildren);
    let cursor = 0;
    for (let n = 0; n < nNodes; n++) {
        const nd = nodes[n];
        isLeaf[n] = nd.isLeaf ? 1 : 0;
        for (let si = 0; si < m; si++) residue[n * m + si] = nd.isLeaf ? nd.residues[si] : -1;
        childOffsets[n] = cursor; childCount[n] = nd.children.length;
        for (const ch of nd.children) { childIds[cursor] = ch.id; childEdge[cursor] = ch.edge; cursor++; }
    }

    // Per-edge precompute: branchP, β_full, P_F row.
    const branchP = new Float64Array(nEdges * m * L * A * A);
    const beta = new Float64Array(nEdges * L);
    const pfRow = new Float64Array(nEdges * L * L);
    // Increment C — HOST-PRECOMPUTE: bake the per-column rate-bin mixture Σ_b w_b·exp(Q·t·η·m_b) into
    // branchP (the pure kernel + Rust/WASM/WGSL stay untouched).  Cache keyed by (class,field,length,
    // site-rate-bin-sig); the single-bin default gives a byte-identical key + exactly exp(Q·t·η).
    const srSig = siteRateBinSig(siteRateBins);
    const expCache = new Map<string, number[][]>();
    const branchPExp = (c: number, th: number, t: Real): number[][] => {
        const key = `${c}|${th}|${t}${srSig}`; let P = expCache.get(key);
        if (!P) { const Qbase = Qcf[c][th].map((r) => r.map((q) => q * t * eta)); P = mixedBranchP(siteRateBins, expmScaledFromQ(Qbase)); expCache.set(key, P); }
        return P;
    };
    for (let e = 0; e < nEdges; e++) {
        const t = edgeLen[e];
        const decay = Util.exp(-rhoChain * t);
        for (let th = 0; th < L; th++) {
            beta[e * L + th] = Util.exp(-rhoChain * (1 - rho[th]) * t);
            // P_F(θ→θ') = ρ_θ' + (δ−ρ_θ')·e^{−ρ_chain·t}; row indexed by (thv → thu).
            const rb = (e * L + th) * L;
            for (let thu = 0; thu < L; thu++) pfRow[rb + thu] = rho[thu] + ((th === thu ? 1 : 0) - rho[thu]) * decay;
        }
        for (let si = 0; si < m; si++) {
            const c = classes[si];
            for (let th = 0; th < L; th++) {
                const P = branchPExp(c, th, t);
                const base = ((e * m + si) * L + th) * A * A;
                for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) branchP[base + a * A + b] = P[a][b];
            }
        }
    }

    const piFieldFlat = new Float64Array(Kc * L * A);
    for (let c = 0; c < Kc; c++) for (let th = 0; th < L; th++) for (let a = 0; a < A; a++) piFieldFlat[(c * L + th) * A + a] = piField[c][th][a];

    return {
        L, A, m, nNodes, nEdges, rootNode,
        isLeaf, residue, childOffsets, childCount, childIds, childEdge,
        branchP, beta, pfRow,
        rho: Float64Array.from(rho), piField: piFieldFlat, classes: Int32Array.from(classes),
    };
}

// ===========================================================================
// LF-6 (production wiring) — the accelerated `dynfieldHistoryBlockLogLikMM`.
// Routes the production scorer through the host precompute + the f64 kernel,
// preferring the Rust/WASM tier (bit-faithful to ~1e-15) with the pure-TS
// `dynfieldMMKernel` as the reference fallback.  Mirrors the smide-wasm
// `setForceTsFallback` / `recordTier` pattern.
//
// The f64 WASM tier is the DEFAULT acceleration (bit-faithful, so DB-safe as a
// drop-in for the TS reference).  The WGSL f32 tier is NOT bit-faithful and is
// therefore NOT routed here — it stays opt-in for batch scoring via the GPU
// dispatcher.
// ===========================================================================

let dynfieldForceTsFallback = false;
/** Force the pure-TS `dynfieldMMKernel` even when WASM is available (parity tests,
 *  and a runner escape hatch).  Run-scoped like smide-wasm's `setForceTsFallback`. */
export function setDynfieldForceTsFallback(v: boolean): void { dynfieldForceTsFallback = v; }
export function getDynfieldForceTsFallback(): boolean { return dynfieldForceTsFallback; }

let dynfieldParityAssert = false;
/** Enable the pure-TS re-score parity tripwire in {@link dynfieldHistoryBlockLogLikMMWired}
 *  (the former `EVOLMOVES_DYNFIELD_PARITY_ASSERT` env gate).  Off by default (zero cost);
 *  a diagnostic test flips it in a try/finally.  It caught the single-node zero-edge WASM-guard
 *  NaN — keep it as the permanent kernel-drift tripwire. */
export function setDynfieldParityAssert(v: boolean): void { dynfieldParityAssert = v; }
export function getDynfieldParityAssert(): boolean { return dynfieldParityAssert; }

/** Whether the WASM dynfield path will be used for the next scorer call (WASM
 *  loadable AND not force-disabled AND not TS-backend). */
export function dynfieldKernelWasmActive(): boolean {
    if (dynfieldForceTsFallback) return false;
    if (getBackend() === 'ts') return false;
    return true;   // dynfieldMMKernelWasmOrNull returns null when the artifact is genuinely missing
}

/**
 * Accelerated drop-in for {@link dynfieldHistoryBlockLogLikMM}: builds the flat
 * kernel inputs from the `History` (Steiner-tree / partial-presence prune) and
 * runs them through the Rust/WASM f64 kernel, falling back to the pure-TS
 * `dynfieldMMKernel` when WASM is unavailable / force-disabled.  Bit-faithful to
 * the TS reference (≤1e-9; f64 both tiers), so it is a DB-safe replacement for the
 * scorer in the production callers (`dynfield-moves`, `covariation-model`).
 */
export function dynfieldHistoryBlockLogLikMMWired(
    history: History, root: Node, cols: MSAColumn[], classes: number[],
    rho: Real[], piField: Real[][][], S: Real[][], eta: Real = 1, rhoChain: Real = 1,
    siteRateBins: RateBins = SINGLE_SITE_RATE_BIN,
): Real {
    const inp = dynfieldHistoryToKernelInputs(history, root, cols, classes, rho, piField, S, eta, rhoChain, siteRateBins);
    if (inp === null) return 0;                                // empty block ⇒ log 1 (reference parity)
    let result: Real;
    if (!dynfieldForceTsFallback && getBackend() !== 'ts') {
        const w = dynfieldMMKernelWasmOrNull(inp);
        if (w !== null) { recordTier('dynfield', 'wasm'); result = w; }
        else { recordTier('dynfield', 'ts'); result = dynfieldMMKernel(inp); }
    } else { recordTier('dynfield', 'ts'); result = dynfieldMMKernel(inp); }
    // Opt-in footgun guard: when the parity-assert flag is set (setDynfieldParityAssert), re-score via
    // the pure-TS reference and throw (with the flat tables) on any divergence.  Off by default (zero
    // cost); it caught the single-node zero-edge WASM-guard NaN.  Keep it as the permanent kernel-drift
    // tripwire.
    if (dynfieldParityAssert) {
        const ref = dynfieldHistoryBlockLogLikMM(history, root, cols, classes, rho, piField, S, eta, rhoChain, siteRateBins);
        const dev = Math.abs(result - ref);
        if (!(dev <= 1e-7) || (Number.isFinite(ref) !== Number.isFinite(result))) {
            // eslint-disable-next-line no-console
            console.error('[dynfield parity assert] DIVERGE wired=%s ref=%s dev=%s nNodes=%d nEdges=%d m=%d L=%d A=%d root=%d',
                result, ref, dev, inp.nNodes, inp.nEdges, inp.m, inp.L, inp.A, inp.rootNode);
            // eslint-disable-next-line no-console
            console.error('[dynfield parity assert] isLeaf=%j residue=%j childOffsets=%j childCount=%j childIds=%j childEdge=%j',
                Array.from(inp.isLeaf), Array.from(inp.residue), Array.from(inp.childOffsets), Array.from(inp.childCount), Array.from(inp.childIds), Array.from(inp.childEdge));
            throw new Error(`dynfield parity assert failed: dev=${dev}`);
        }
    }
    return result;
}

// Keep the reference reachable from this module for callers that want the exact
// TS scorer regardless of WASM (e.g. the parity test compares against it).
export { dynfieldHistoryBlockLogLikMM };
