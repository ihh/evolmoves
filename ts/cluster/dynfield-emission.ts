/**
 * F2.8 dynfield (LF-3) — the cap>2 dynamic-latent-field CHERRY emission kernel
 * (`\secref{tkfdp-dynfield}`, `eq:dynfield-block-{J,Jprime,4case}`).
 *
 * Faithful TypeScript port of the reference
 * `~/tkf-dp/src/tkfdp/coupling/dynfield/emission.py` — the **Interp-2**
 * (no-self-jump, textbook F81-on-DP) closed form for a 2-leaf cherry of diameter
 * `t`, generalised to a block of `m` coupled columns by per-column products (the
 * landed LaTeX `eq:dynfield-block-4case`).  This is the smallest case of the
 * Hierarchical-Felsenstein field pruning (`eq:dynfield-clv-factor`) — used as the
 * `m`-leaf-pair scorer and as the parity reference for the tree-level pruning.
 *
 * Ported ONLY from the Interp-2 code paths that route through {@link jumpWeights}
 * (the reference's `state.py`, the `cherry_doublet_4case` docstring `p_nj` line,
 * and `dp_field.no_jump_prob` carry STALE Interp-1 forms — do not use them).
 *
 * Pinned against the live Python reference (deterministic-input fixture) by
 * `ts/__tests__/dynfield-emission-parity.test.ts`.  Reference values captured via:
 *   cd ~/tkf-dp && PYTHONPATH=src ~/subby/.venv/bin/python -c "<fixture+print>"
 * (the deterministic π_field/S fixture is mirrored in the parity test).
 *
 * Tier note: `math.expm` (mathjs) is the TS reference tier; Rust/WASM + WGSL perf
 * tiers (the field-pruning kernel) are LF-6, mirroring the cap-2 `felsenstein_paired`
 * three-tier port (TS → Rust f64 → WGSL f32+log-rescale).
 */
import * as math from 'mathjs';
import { Real, logSumExp } from '../mathutil';
import { History } from '../history';
import { Node, makeBranchKey, Children, Parent, postorderTraversal } from '../tree';
import { MSAColumn, ColumnResidues } from '../msa';

/** Per-(class, field) GTR generator `Q^{(c,θ)} = S_off · π^{(c,θ)}[None,:]`,
 *  diagonal set to the negative row sum (reference `per_class_field_Q`).  `S` is
 *  a symmetric exchangeability matrix (its diagonal is ignored). */
export function perClassFieldQ(piField: Real[][][], S: Real[][]): Real[][][][] {
    const Kc = piField.length, L = piField[0].length, A = piField[0][0].length;
    const out: Real[][][][] = [];
    for (let c = 0; c < Kc; c++) {
        out.push([]);
        for (let th = 0; th < L; th++) {
            const pi = piField[c][th];
            const Q: Real[][] = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
            for (let i = 0; i < A; i++) {
                let rowsum = 0;
                for (let j = 0; j < A; j++) if (i !== j) { const q = S[i][j] * pi[j]; Q[i][j] = q; rowsum += q; }
                Q[i][i] = -rowsum;
            }
            out[c].push(Q);
        }
    }
    return out;
}

/** Per-(c,θ) half-edge transition `P_half = exp(Q^{(c,θ)} · t/2 · η)`
 *  (reference `per_class_field_P_half`). */
export function perClassFieldPHalf(Qcf: Real[][][][], t: Real, eta: Real = 1): Real[][][][] {
    const half = 0.5 * t * eta;
    return Qcf.map((perClass) => perClass.map((Q) => {
        const scaled = Q.map((row) => row.map((q) => q * half));
        return (math.expm(math.matrix(scaled)).toArray() as number[][]);
    }));
}

/** Per-(c,θ) cherry joint `Σ^{(c,θ)}(a,b) = Σ_p π^{(c,θ)}(p) P_half(p→a) P_half(p→b)`
 *  (reference `per_class_field_cherry_sigma`). */
export function perClassFieldCherrySigma(PHalf: Real[][][][], piField: Real[][][]): Real[][][][] {
    const Kc = piField.length, L = piField[0].length, A = piField[0][0].length;
    const out: Real[][][][] = [];
    for (let c = 0; c < Kc; c++) {
        out.push([]);
        for (let th = 0; th < L; th++) {
            const pi = piField[c][th], P = PHalf[c][th];
            const Sig: Real[][] = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
            for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) {
                let s = 0; for (let p = 0; p < A; p++) s += pi[p] * P[p][a] * P[p][b];
                Sig[a][b] = s;
            }
            out[c].push(Sig);
        }
    }
    return out;
}

/** Interp-2 per-θ_P weights (reference `jump_weights`):
 *  `α = exp(−ρ_chain·t/2)`, `β(θ) = exp(−ρ_chain·(1−ρ_θ)·t/2)`,
 *  `w_J(θ) = (1−α)/(1−β)`, `w_π(θ) = (α−β)/(1−β)`; the boundary `ρ_θ=1 ⇒ β=1`
 *  sets `(w_J,w_π)=(1,0)` (the ≥1-jump weight is itself 0 there). */
export function jumpWeights(rho: Real[], t: Real, rhoChain: Real = 1): { alpha: Real; beta: Real[]; wJ: Real[]; wPi: Real[] } {
    const s = t / 2, r = rhoChain;
    const alpha = Math.exp(-r * s);
    const beta: Real[] = [], wJ: Real[] = [], wPi: Real[] = [];
    for (const rho_th of rho) {
        const b = Math.exp(-r * (1 - rho_th) * s);
        beta.push(b);
        const denom = 1 - b;
        if (denom > 1e-15) { wJ.push((1 - alpha) / denom); wPi.push((alpha - b) / denom); }
        else { wJ.push(1); wPi.push(0); }
    }
    return { alpha, beta, wJ, wPi };
}

/** Field-marginal joint `J^{(u,v)}(a,b) = Σ_θ ρ_θ π^{(u,θ)}(a) π^{(v,θ)}(b)`
 *  (reference `field_marginal_joint`).  Returned as `J[u][v][a][b]`. */
export function fieldMarginalJoint(rho: Real[], piField: Real[][][]): Real[][][][] {
    const Kc = piField.length, L = piField[0].length, A = piField[0][0].length;
    const out: Real[][][][] = [];
    for (let u = 0; u < Kc; u++) {
        out.push([]);
        for (let v = 0; v < Kc; v++) {
            const J: Real[][] = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
            for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) {
                let sum = 0; for (let th = 0; th < L; th++) sum += rho[th] * piField[u][th][a] * piField[v][th][b];
                J[a][b] = sum;
            }
            out[u].push(J);
        }
    }
    return out;
}

/** Precomputed per-`t` quantities shared across all blocks (the reference caches
 *  `Σ` once per branch length). */
export interface DynfieldCherryPrecompute {
    Sigma: Real[][][][];       // Σ[c][θ][a][b]
    beta: Real[]; wJ: Real[]; wPi: Real[];
}

/** Precompute the per-(c,θ) cherry `Σ` and the Interp-2 weights for a cherry of
 *  diameter `t`. */
export function dynfieldCherryPrecompute(
    t: Real, rho: Real[], piField: Real[][][], S: Real[][], eta: Real = 1, rhoChain: Real = 1,
): DynfieldCherryPrecompute {
    const Q = perClassFieldQ(piField, S);
    const PHalf = perClassFieldPHalf(Q, t, eta);
    const Sigma = perClassFieldCherrySigma(PHalf, piField);
    const { beta, wJ, wPi } = jumpWeights(rho, t, rhoChain);
    return { Sigma, beta, wJ, wPi };
}

/**
 * Block (cherry) emission log-likelihood for an `m`-column block on a 2-leaf
 * cherry — the size-`m` Interp-2 4-case sum of the landed LaTeX
 * `eq:dynfield-block-4case`, marginalised over the parent field θ_P under ρ
 * (`eq:dynfield-cherry-marg`).  Reference `cluster_emission_per_theta`.
 *
 * `classes[s]`, `X[s]`, `Y[s]` are the class label and the two leaf residues of
 * block column `s = 0..m-1`.  `m = 1` is the singleton (`p_s-marg`). */
export function dynfieldCherryBlockLogLik(
    rho: Real[], piField: Real[][][], pre: DynfieldCherryPrecompute,
    classes: number[], X: number[], Y: number[],
): Real {
    const L = rho.length, m = classes.length;
    const { Sigma, beta, wJ, wPi } = pre;
    // Per-θ products over the block columns.
    const piProdX = new Array<Real>(L).fill(1), piProdY = new Array<Real>(L).fill(1), sigProd = new Array<Real>(L).fill(1);
    for (let s = 0; s < m; s++) {
        const c = classes[s], xs = X[s], ys = Y[s];
        for (let th = 0; th < L; th++) {
            piProdX[th] *= piField[c][th][xs];
            piProdY[th] *= piField[c][th][ys];
            sigProd[th] *= Sigma[c][th][xs][ys];
        }
    }
    // J^(classes)(X) = Σ_θ ρ_θ piProdX[θ]  (scalar); same for Y.
    let JX = 0, JY = 0;
    for (let th = 0; th < L; th++) { JX += rho[th] * piProdX[th]; JY += rho[th] * piProdY[th]; }
    // Σ_θ Σ_case ρ_θ · case-weight · case-value.
    let total = 0;
    for (let th = 0; th < L; th++) {
        const JpX = wJ[th] * JX + wPi[th] * piProdX[th];
        const JpY = wJ[th] * JY + wPi[th] * piProdY[th];
        const b = beta[th], omb = 1 - b;
        const T1 = b * b * sigProd[th];                  // [no-jump, no-jump]
        const T2 = b * omb * (piProdX[th] * JpY);        // [no-jump, jump]
        const T3 = omb * b * (JpX * piProdY[th]);        // [jump, no-jump]
        const T4 = omb * omb * (JpX * JpY);              // [jump, jump]
        total += rho[th] * (T1 + T2 + T3 + T4);
    }
    return Math.log(total);
}

// ===========================================================================
// LF-3(b) — exact FULL-TREE field pruning (`\secref{tkfdp-dynfield}`,
// `eq:dynfield-clv-factor`).  The reference is cherry-only; this is the new
// general-tree scorer.  A Felsenstein over the AUGMENTED state `(θ, r_1..r_m)`
// (the SHARED field × the per-column residue), with the per-branch kernel
//   no-jump (θ_v=θ_u, weight β_full(θ_u)=exp(−ρ_chain·(1−ρ_θu)·t)):
//        every column evolves under exp(Q^{(c_s,θ_u)}·t)            [factors]
//   ≥1-jump (weight P_F(θ_u→θ_v) − β_full·δ):
//        every column re-equilibrates to π^{(c_s,θ_v)}    [rank-1, decoupled]
// The jump STATUS is shared across the block's columns (one field trajectory),
// so the joint (θ, r_1..r_m) state is pruned exactly — the strict ∏_s clv_s
// product holds only for cherries.  Reduces to {@link dynfieldCherryBlockLogLik}
// on a 2-leaf cherry (the 2×2 jump status = the 4 cases).  Cost L·A^m: practical
// at the cap; the no-jump tensor-product + ≥1-jump rank-1 keep the per-branch
// application linear in A^m per column.
// ===========================================================================

/** A node of the (fully-present) block cherry/tree for the field pruning: a
 *  list of child subtrees with branch lengths, or — at a leaf — the `m`
 *  observed residues (one per block column). */
export interface DynfieldTreeNode {
    children?: { child: DynfieldTreeNode; t: Real }[];
    residues?: number[];   // (m,) leaf observation
}

/** F81-on-DP field transition `P_F(θ→θ'; t) = ρ_θ' + (δ−ρ_θ')·e^{−ρ_chain·t}`
 *  (`eq:dynfield-transition`). */
function fieldTransitionRow(rho: Real[], thFrom: number, t: Real, rhoChain: Real): Real[] {
    const decay = Math.exp(-rhoChain * t);
    return rho.map((rp, thp) => rp + ((thFrom === thp ? 1 : 0) - rp) * decay);
}

/** exp(Q^{(c,θ)}·t) for one (class, field) at branch length t. */
function branchTransition(piField: Real[][][], S: Real[][], c: number, th: number, t: Real, eta: Real): Real[][] {
    const A = piField[0][0].length;
    const pi = piField[c][th];
    const half = t * eta;   // full branch length here (the cherry uses t/2 per half-edge)
    const Q: Real[][] = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
    for (let i = 0; i < A; i++) { let rs = 0; for (let j = 0; j < A; j++) if (i !== j) { const q = S[i][j] * pi[j]; Q[i][j] = q; rs += q; } Q[i][i] = -rs; }
    const scaled = Q.map((row) => row.map((q) => q * half));
    return math.expm(math.matrix(scaled)).toArray() as number[][];
}

/**
 * Exact full-tree block log-likelihood for a fully-present block of `m` columns
 * on a cherry/tree (the augmented (θ, residue) pruning).  `classes[s]` is column
 * s's site class; leaf `residues` are length-`m` observation tuples.  Reduces to
 * {@link dynfieldCherryBlockLogLik} on a 2-leaf cherry. */
export function dynfieldTreeBlockLogLik(
    root: DynfieldTreeNode, classes: number[], rho: Real[], piField: Real[][][], S: Real[][],
    eta: Real = 1, rhoChain: Real = 1,
): Real {
    const L = rho.length, A = piField[0][0].length, m = classes.length;
    const Am = A ** m;
    const flat = (rt: number[]): number => { let f = 0; for (let s = 0; s < m; s++) f = f * A + rt[s]; return f; };
    // ∏_s π^{(c_s,θ)}(rt_s), per (θ, rt) — the residue prior / reset distribution.
    const piTuple = (th: number, rtFlat: number): Real => { let p = 1, f = rtFlat; for (let s = m - 1; s >= 0; s--) { p *= piField[classes[s]][th][f % A]; f = Math.floor(f / A); } return p; };

    // Post-order CLV: clv[θ][rtFlat].
    function clvOf(node: DynfieldTreeNode): Real[][] {
        if (node.residues) {
            const obs = flat(node.residues);
            return Array.from({ length: L }, () => { const v = new Array<Real>(Am).fill(0); v[obs] = 1; return v; });
        }
        // internal: product over children of each branch contribution.
        const clv: Real[][] = Array.from({ length: L }, () => new Array<Real>(Am).fill(1));
        for (const { child, t } of node.children!) {
            const childCLV = clvOf(child);
            // β_full(θ,t) and the per-(c,θ) branch transitions.
            const betaFull = rho.map((rp) => Math.exp(-rhoChain * (1 - rp) * t));
            const P: Real[][][] = []; // P[c-index? no, per (s,θ)] — index by [s][θ]
            const Ps: Real[][][][] = classes.map((c) => rho.map((_, th) => branchTransition(piField, S, c, th, t, eta)));
            void P;
            // marg(childCLV[θ_c]) = Σ_rt π^{(·,θ_c)}(rt)·childCLV[θ_c][rt]  (the ≥1-jump consume).
            const marg = rho.map((_, thc) => { let s = 0; for (let rt = 0; rt < Am; rt++) s += piTuple(thc, rt) * childCLV[thc][rt]; return s; });
            for (let thp = 0; thp < L; thp++) {
                // ≥1-jump scalar: Σ_θc [P_F(θp→θc) − βfull·δ]·marg(θc), independent of rt_p.
                const pfRow = fieldTransitionRow(rho, thp, t, rhoChain);
                let jump = 0; for (let thc = 0; thc < L; thc++) jump += (pfRow[thc] - (thc === thp ? betaFull[thp] : 0)) * marg[thc];
                // no-jump: βfull(θp)·(∏_s P_s(θp) applied to childCLV[θp]) — tensor-product over columns.
                const nj = applyColumnMatrices(childCLV[thp], Ps.map((perTh) => perTh[thp]), A, m);
                for (let rt = 0; rt < Am; rt++) clv[thp][rt] *= betaFull[thp] * nj[rt] + jump;
            }
        }
        return clv;
    }

    const rootCLV = clvOf(root);
    let total = 0;
    for (let th = 0; th < L; th++) { let s = 0; for (let rt = 0; rt < Am; rt++) s += piTuple(th, rt) * rootCLV[th][rt]; total += rho[th] * s; }
    return Math.log(total);
}

/** Apply per-column A×A matrices to an A^m tensor (flat): out[rt_p] = Σ_rt_c
 *  ∏_s M_s[rt_p_s][rt_c_s] · v[rt_c] — m sequential single-axis contractions. */
function applyColumnMatrices(v: Real[], Ms: Real[][][], A: number, m: number): Real[] {
    const Am = A ** m;
    let cur = v.slice();
    for (let s = 0; s < m; s++) {
        const M = Ms[s];
        const stride = A ** (m - 1 - s);      // distance between consecutive values of axis s
        const block = stride * A;             // size of one full axis-s span
        const out = new Array<Real>(Am).fill(0);
        for (let base = 0; base < Am; base += block) {
            for (let off = 0; off < stride; off++) {
                for (let ip = 0; ip < A; ip++) {
                    let acc = 0; for (let ic = 0; ic < A; ic++) acc += M[ip][ic] * cur[base + ic * stride + off];
                    out[base + ip * stride + off] = acc;
                }
            }
        }
        cur = out;
    }
    return cur;
}

/** Log-space analogue of {@link applyColumnMatrices}: `logMs[s]` are log A×A matrices,
 *  `v` a log A^m tensor; `out[rt_p] = logΣ_rt_c Σ_s logM_s + v[rt_c]`. */
function logApplyColumnMatrices(v: Real[], logMs: Real[][][], A: number, m: number): Real[] {
    const Am = A ** m;
    let cur = v.slice();
    for (let s = 0; s < m; s++) {
        const M = logMs[s];
        const stride = A ** (m - 1 - s);
        const block = stride * A;
        const out = new Array<Real>(Am).fill(-Infinity);
        for (let base = 0; base < Am; base += block) {
            for (let off = 0; off < stride; off++) {
                for (let ip = 0; ip < A; ip++) {
                    const terms: Real[] = [];
                    for (let ic = 0; ic < A; ic++) terms.push(M[ip][ic] + cur[base + ic * stride + off]);
                    out[base + ip * stride + off] = logSumExp(terms);
                }
            }
        }
        cur = out;
    }
    return cur;
}

// ===========================================================================
// LF-3 (BlockScorer wiring) — exact PARTIAL-PRESENCE block log-likelihood over a
// real `History` tree.  The augmented (θ, r_1..r_m) field pruning of
// {@link dynfieldTreeBlockLogLik}, generalised to:
//   (i) prune over the actual `History` tree (postorder + branch lengths), with
//       observed residues read from the MSA columns at the nodes that carry them
//       (leaf OR internal);
//   (ii) handle PARTIAL PRESENCE — a column absent at a node is treated as MISSING
//       DATA there (its residue axis is all-ones, i.e. summed out).  This is EXACT
//       for the dynfield model because the field-marginal joint J is marginal-
//       consistent by construction (`eq:dynfield-marginal-consistency`): summing
//       out an absent column returns the reduced joint, so an absent column needs
//       no special insertion/birth handling (contrast the cap-2 Potts pair, whose
//       direct residue–residue coupling needs the A1 conditional-Boltzmann
//       insertion in `pairColumnLogProbPartial`).  In dynfield the columns are
//       INDEPENDENT given the field, so "born at a node" = "drawn from π^{c,θ}" =
//       the marginalised all-ones axis, automatically.
// Pruned in LOG-SPACE (the linear-space {@link dynfieldTreeBlockLogLik} is the
// fully-present small-tree reference; this is the production scorer on real
// histories where linear-space CLVs would underflow).  Reduces to
// {@link dynfieldTreeBlockLogLik} on a fully-present leaf-only tree.
// ===========================================================================

/** MRCA of a node set `U` in the tree rooted at `root` (the deepest node whose
 *  rooted subtree contains all of `U`).  Computed by intersecting root→node
 *  ancestor paths. */
function mrcaOf(U: Iterable<Node>, root: Node, tree: History['tree']): Node {
    const rootPath = (n: Node): Node[] => {
        const path = [n];
        let cur = n;
        while (cur !== root) { const p = Parent(cur, tree, root); if (p === null) break; cur = p; path.push(cur); }
        return path.reverse();   // root … n
    };
    let common: Node[] | null = null;
    for (const u of U) {
        const p = rootPath(u);
        if (common === null) { common = p; continue; }
        let i = 0;
        while (i < common.length && i < p.length && common[i] === p[i]) i++;
        common = common.slice(0, i);
    }
    if (!common || common.length === 0) throw new Error('mrcaOf: empty node set');
    return common[common.length - 1];
}

/**
 * Exact partial-presence block log-likelihood of `cols` (a block of `m` columns
 * with fixed site-classes `classes`) over the `History` tree — the dynfield
 * analogue of `pairColumnLogProbPartial` for the latent-field model.
 *
 * The pruning domain is the Steiner tree connecting the OBSERVED residues (∪
 * `ColumnResidues(cols[s])`): present-but-unobserved internal nodes and pure
 * connecting nodes carry only the field (their residue axes are all-ones).
 * Returns `-Infinity`-safe `log p(block)`; an empty block (no observed residues)
 * returns `0` (log 1).
 */
export function dynfieldHistoryBlockLogLik(
    history: History, root: Node, cols: MSAColumn[], classes: number[],
    rho: Real[], piField: Real[][][], S: Real[][], eta: Real = 1, rhoChain: Real = 1,
): Real {
    const m = cols.length, L = rho.length, A = piField[0][0].length, Am = A ** m;
    const tree = history.tree;
    const Res = cols.map((col) => ColumnResidues(col, history.seqs));

    // Observed-residue nodes = the only constraints; everything else is field-only.
    const U = new Set<Node>();
    for (const r of Res) for (const n of r.keys()) U.add(n);
    if (U.size === 0) return 0;                                   // empty block ⇒ log 1
    const mrca = mrcaOf(U, root, tree);

    // Steiner domain D = union of paths from each observed node up to the MRCA.
    const D = new Set<Node>();
    for (const u of U) { let n = u; D.add(n); while (n !== mrca) { const p = Parent(n, tree, root)!; D.add(p); n = p; } }

    // log π^{c_s,θ}(a) and the per-(θ,rt) residue prior ∏_s π^{c_s,θ}(rt_s).
    const logPi = piField.map((perC) => perC.map((row) => row.map((p) => Math.log(p))));
    const logPiTuple = (th: number, rtFlat: number): Real => {
        let lp = 0, f = rtFlat;
        for (let s = m - 1; s >= 0; s--) { lp += logPi[classes[s]][th][f % A]; f = Math.floor(f / A); }
        return lp;
    };

    // Per-(class,θ) generator (all classes built; only `classes` used) + per-branch
    // log exp(Q^{c,θ}·t·η) cache keyed by (class, field, length).
    const Qcf = perClassFieldQ(piField, S);
    const logExpCache = new Map<string, Real[][]>();
    const logBranchP = (c: number, th: number, t: Real): Real[][] => {
        const key = `${c}|${th}|${t}`;
        let P = logExpCache.get(key);
        if (P === undefined) {
            const scaled = Qcf[c][th].map((row) => row.map((q) => q * t * eta));
            const lin = math.expm(math.matrix(scaled)).toArray() as number[][];
            P = lin.map((row) => row.map((v) => Math.log(v)));
            logExpCache.set(key, P);
        }
        return P;
    };

    // Postorder CLV over D: clv[node] = log Real[L][Am].
    const clv = new Map<Node, Real[][]>();
    for (const node of postorderTraversal(tree, root)) {
        if (!D.has(node)) continue;

        // Observation indicator: -∞ where a present column's residue mismatches rt,
        // 0 elsewhere (absent columns impose no constraint).  Same for every θ.
        const present: boolean[] = [], obs: number[] = [];
        let anyObs = false;
        for (let s = 0; s < m; s++) { const r = Res[s].get(node); if (r !== undefined) { present.push(true); obs.push(r); anyObs = true; } else { present.push(false); obs.push(-1); } }
        const obsLog = new Array<Real>(Am).fill(0);
        if (anyObs) for (let rt = 0; rt < Am; rt++) {
            let ok = true, f = rt;
            for (let s = m - 1; s >= 0; s--) { const rs = f % A; f = Math.floor(f / A); if (present[s] && obs[s] !== rs) { ok = false; break; } }
            obsLog[rt] = ok ? 0 : -Infinity;
        }
        const nodeCLV: Real[][] = Array.from({ length: L }, () => obsLog.slice());

        for (const child of Children(node, tree, root)) {
            if (!D.has(child)) continue;
            const childCLV = clv.get(child)!;
            const t = history.branchLength.get(makeBranchKey(node, child))!;
            const betaFull = rho.map((rp) => Math.exp(-rhoChain * (1 - rp) * t));
            const logBeta = betaFull.map((b) => Math.log(b));
            // log P_s(θ) per (column s, field θ).
            const logPs: Real[][][][] = classes.map((c) => rho.map((_, th) => logBranchP(c, th, t)));
            // logMarg(θc) = logΣ_rt [logPiTuple(θc,rt) + childCLV[θc][rt]]  (≥1-jump consume).
            const logMarg = rho.map((_, thc) => {
                const terms: Real[] = [];
                for (let rt = 0; rt < Am; rt++) terms.push(logPiTuple(thc, rt) + childCLV[thc][rt]);
                return logSumExp(terms);
            });
            for (let thp = 0; thp < L; thp++) {
                const pfRow = fieldTransitionRow(rho, thp, t, rhoChain);
                // ≥1-jump scalar: logΣ_θc log[P_F(θp→θc) − βfull·δ] + logMarg[θc].
                const jumpTerms: Real[] = [];
                for (let thc = 0; thc < L; thc++) { const w = pfRow[thc] - (thc === thp ? betaFull[thp] : 0); if (w > 0) jumpTerms.push(Math.log(w) + logMarg[thc]); }
                const logJump = jumpTerms.length ? logSumExp(jumpTerms) : -Infinity;
                // no-jump: logβfull(θp) + per-column tensor-product applied to childCLV[θp].
                const logNJ = logApplyColumnMatrices(childCLV[thp], logPs.map((perTh) => perTh[thp]), A, m);
                for (let rt = 0; rt < Am; rt++) nodeCLV[thp][rt] += logSumExp([logBeta[thp] + logNJ[rt], logJump]);
            }
        }
        clv.set(node, nodeCLV);
    }

    // Root prior at the MRCA: field ~ ρ (stationary), residues ~ ∏π^{c,θ}.
    const rootCLV = clv.get(mrca)!;
    const terms: Real[] = [];
    for (let th = 0; th < L; th++) { const lr = Math.log(rho[th]); for (let rt = 0; rt < Am; rt++) terms.push(lr + logPiTuple(th, rt) + rootCLV[th][rt]); }
    return logSumExp(terms);
}
