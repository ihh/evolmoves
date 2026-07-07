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
import { Real, logSumExp , Util } from '../mathutil';
import { History } from '../history';
import { Node, makeBranchKey, Children, Parent, postorderTraversal } from '../tree';
import { MSAColumn, ColumnResidues } from '../msa';
import type { DynfieldKernelInputs } from './dynfield-kernel';
import { RateBins, SINGLE_SITE_RATE_BIN, siteRateBinSig, mixedBranchP, expmScaledFromQ } from './dynfield-site-rate';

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
    const alpha = Util.exp(-r * s);
    const beta: Real[] = [], wJ: Real[] = [], wPi: Real[] = [];
    for (const rho_th of rho) {
        const b = Util.exp(-r * (1 - rho_th) * s);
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
    return Util.log(total);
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
    const decay = Util.exp(-rhoChain * t);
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
            const betaFull = rho.map((rp) => Util.exp(-rhoChain * (1 - rp) * t));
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
    return Util.log(total);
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

// ===========================================================================
// LF-3 (variational) — the MOMENT-MATCHING ELBO tree scorer (linear in cluster
// size C, the production path; `\secref{tkfdp-dynfield}`, ~/tkf-dp
// docs/dynfield_variational_elbo.md).
//
// The EXACT dynfield tree likelihood ({@link dynfieldTreeBlockLogLik}) is
// exponential in tree DEPTH: the per-node CLV's "rank-1 + scalar" form is
// preserved by per-edge propagation but the internal-node multiplicative combine
// of two `(rank-1 + scalar)` CLVs yields 3 rank-1 + 1 scalar, so the rank squares
// at every internal node.  The variational ELBO restricts every node's CLV to the
// `(rank-1 + scalar)` family and PROJECTS the combine back by MOMENT MATCHING
// (match per-site marginals + total mass), giving O(N·C·F²·A²) — LINEAR in C.
//
// EXACT at:  (a) cap-2 cherries (depth 1 — the ROOT is marginalised exactly, no
// projection); (b) ρ_chain → 0 (no field events; all-tracking, s≡0); (c) ρ_chain →
// ∞ (every edge regenerates; all-scalar).  A principled approximation in between
// on deeper trees.  The exact {@link dynfieldTreeBlockLogLik} is retained as the
// validation oracle (small clusters) — this MM scorer is what the BlockScorer uses.
//
// CLV representation per node, per field θ: `(rho1, {A_n}, s)` with
//   clv(θ)[r_1..r_C] = rho1·∏_n A_n[r_n] + s,    each A_n NORMALISED so ⟨π^{c_n,θ}, A_n⟩ = 1.
// ===========================================================================

interface MMClv { rho1: Real[]; A: Real[][][]; s: Real[]; logScale: number; }

/** Field transition P_F(θ→·;t) helper is {@link fieldTransitionRow}; β(θ,t) = exp(−ρ_chain(1−ρ_θ)t). */
function mmEdge(
    child: MMClv, classes: number[], t: Real, rho: Real[], piField: Real[][][],
    branchP: (c: number, th: number, t: Real) => Real[][], rhoChain: Real,
): MMClv {
    const L = rho.length, A = piField[0][0].length, m = classes.length;
    const rho1 = new Array<Real>(L).fill(0), s = new Array<Real>(L).fill(0);
    const Aa: Real[][][] = classes.map(() => [] as Real[][]);
    // marg_u(θ_u) = rho1_u + s_u  (each A normalised ⟨π,A⟩=1).
    const margChild = rho.map((_unused, thu) => child.rho1[thu] + child.s[thu]);
    for (let thv = 0; thv < L; thv++) {
        const b = Util.exp(-rhoChain * (1 - rho[thv]) * t);
        rho1[thv] = b * child.rho1[thv];
        for (let si = 0; si < m; si++) {
            const P = branchP(classes[si], thv, t), cv = child.A[si][thv];
            const nv = new Array<Real>(A).fill(0);
            for (let a = 0; a < A; a++) { let acc = 0; for (let bb = 0; bb < A; bb++) acc += P[a][bb] * cv[bb]; nv[a] = acc; }
            Aa[si][thv] = nv;
        }
        const pfRow = fieldTransitionRow(rho, thv, t, rhoChain);
        let jump = 0; for (let thu = 0; thu < L; thu++) { const w = pfRow[thu] - (thu === thv ? b : 0); jump += w * margChild[thu]; }
        s[thv] = b * child.s[thv] + jump;
    }
    return { rho1, A: Aa, s, logScale: child.logScale };
}

/** Combine two edge-messages into a projected (rank-1 + scalar) parent CLV (internal,
 *  non-root node): the exact 4-term product is moment-matched (per-site marginals +
 *  total mass; s_v = s_X·s_Y so every A_n stays ≥ 0). */
function mmCombine(X: MMClv, Y: MMClv, classes: number[], rho: Real[], piField: Real[][][]): MMClv {
    const L = rho.length, A = piField[0][0].length, m = classes.length;
    const rho1 = new Array<Real>(L).fill(0), s = new Array<Real>(L).fill(0);
    const Aa: Real[][][] = classes.map(() => [] as Real[][]);
    for (let th = 0; th < L; th++) {
        const dotAB = new Array<Real>(m); let prodDot = 1;
        for (let si = 0; si < m; si++) {
            const pi = piField[classes[si]][th]; let d = 0;
            for (let a = 0; a < A; a++) d += pi[a] * X.A[si][th][a] * Y.A[si][th][a];
            dotAB[si] = d; prodDot *= d;
        }
        const rA = X.rho1[th], rB = Y.rho1[th], sA = X.s[th], sB = Y.s[th];
        const M = rA * rB * prodDot + rA * sB + sA * rB + sA * sB;
        const sv = sA * sB, r1 = M - sv;
        s[th] = sv; rho1[th] = r1;
        for (let si = 0; si < m; si++) {
            const restDot = dotAB[si] > 0 ? prodDot / dotAB[si] : 0;
            const av = new Array<Real>(A).fill(0);
            for (let a = 0; a < A; a++) {
                const ma = rA * rB * restDot * (X.A[si][th][a] * Y.A[si][th][a]) + rA * sB * X.A[si][th][a] + sA * rB * Y.A[si][th][a] + sA * sB;
                av[a] = r1 > 0 ? (ma - sv) / r1 : 0;
            }
            Aa[si][th] = av;
        }
    }
    return { rho1, A: Aa, s, logScale: X.logScale + Y.logScale };
}

/** Re-scale a CLV: factor max(rho1, s) into logScale (Felsenstein scaling; A_n stay
 *  normalised so are untouched).  Keeps rho1/s in range on deep trees. */
function mmRescale(clv: MMClv): MMClv {
    let mx = 0; for (let th = 0; th < clv.rho1.length; th++) mx = Math.max(mx, clv.rho1[th], clv.s[th]);
    if (!(mx > 0) || !Number.isFinite(mx)) return clv;
    for (let th = 0; th < clv.rho1.length; th++) { clv.rho1[th] /= mx; clv.s[th] /= mx; }
    clv.logScale += Util.log(mx);
    return clv;
}

/** EXACT mass of the product of two edge-messages against ρ·∏π (the ROOT
 *  combine — NO projection, so depth-1 cherries are exact). */
function mmMassTwo(X: MMClv, Y: MMClv, classes: number[], rho: Real[], piField: Real[][][]): { mass: Real; logScale: number } {
    const L = rho.length, A = piField[0][0].length, m = classes.length;
    let total = 0;
    for (let th = 0; th < L; th++) {
        let prodDot = 1;
        for (let si = 0; si < m; si++) { const pi = piField[classes[si]][th]; let d = 0; for (let a = 0; a < A; a++) d += pi[a] * X.A[si][th][a] * Y.A[si][th][a]; prodDot *= d; }
        total += rho[th] * (X.rho1[th] * Y.rho1[th] * prodDot + X.rho1[th] * Y.s[th] + X.s[th] * Y.rho1[th] + X.s[th] * Y.s[th]);
    }
    return { mass: total, logScale: X.logScale + Y.logScale };
}

/** EXACT mass of a single edge-message against ρ·∏π (degenerate single-child root). */
function mmMassOne(X: MMClv, classes: number[], rho: Real[], piField: Real[][][]): { mass: Real; logScale: number } {
    const L = rho.length, A = piField[0][0].length, m = classes.length;
    let total = 0;
    for (let th = 0; th < L; th++) {
        let prod = 1; for (let si = 0; si < m; si++) { const pi = piField[classes[si]][th]; let d = 0; for (let a = 0; a < A; a++) d += pi[a] * X.A[si][th][a]; prod *= d; }
        total += rho[th] * (X.rho1[th] * prod + X.s[th]);
    }
    return { mass: total, logScale: X.logScale };
}

/**
 * Moment-matching variational ELBO block log-likelihood on a (fully-present)
 * cherry/tree — the LINEAR production scorer.  Reduces EXACTLY to
 * {@link dynfieldCherryBlockLogLik} on a 2-leaf cherry and to
 * {@link dynfieldTreeBlockLogLik} in the ρ_chain→0/∞ limits; a principled
 * moment-matched approximation on deeper trees at intermediate ρ_chain. */
export function dynfieldTreeBlockLogLikMM(
    root: DynfieldTreeNode, classes: number[], rho: Real[], piField: Real[][][], S: Real[][],
    eta: Real = 1, rhoChain: Real = 1, siteRateBins: RateBins = SINGLE_SITE_RATE_BIN,
): Real {
    const A = piField[0][0].length;
    const Qcf = perClassFieldQ(piField, S);
    const expCache = new Map<string, Real[][]>();
    const srSig = siteRateBinSig(siteRateBins);   // Increment C: '' at the single-bin default ⇒ same key
    const branchP = (c: number, th: number, t: Real): Real[][] => {
        const key = `${c}|${th}|${t}${srSig}`; let P = expCache.get(key);
        // Increment C: the per-column mixture Σ_b w_b·exp(Q·t·η·m_b) (a linear matrix sum).  At the
        // single-bin default this is exactly exp(Q·t·η) — bit-identical to Increment A.
        if (!P) { const Qbase = Qcf[c][th].map((r) => r.map((q) => q * t * eta)); P = mixedBranchP(siteRateBins, expmScaledFromQ(Qbase)); expCache.set(key, P); }
        return P;
    };
    const m = classes.length, L = rho.length;
    const leafClv = (res: number[]): MMClv => {
        const rho1 = new Array<Real>(L).fill(1), s = new Array<Real>(L).fill(0);
        const Aa: Real[][][] = [];
        for (let si = 0; si < m; si++) {
            const c = classes[si], x = res[si]; const perTh: Real[][] = [];
            for (let th = 0; th < L; th++) { const v = new Array<Real>(A).fill(0); const px = piField[c][th][x]; v[x] = 1 / px; perTh.push(v); rho1[th] *= px; }
            Aa.push(perTh);
        }
        return { rho1, A: Aa, s, logScale: 0 };
    };
    const nodeClv = (node: DynfieldTreeNode): MMClv => {
        if (node.residues) return leafClv(node.residues as number[]);
        const msgs = node.children!.map(({ child, t }) => mmRescale(mmEdge(nodeClv(child), classes, t, rho, piField, branchP, rhoChain)));
        let acc = msgs[0]; for (let i = 1; i < msgs.length; i++) acc = mmRescale(mmCombine(acc, msgs[i], classes, rho, piField));
        return acc;
    };

    if (!root.children) { const r = mmMassOne(leafClv(root.residues as number[]), classes, rho, piField); return Util.log(r.mass) + r.logScale; }
    const rootMsgs = root.children.map(({ child, t }) => mmRescale(mmEdge(nodeClv(child), classes, t, rho, piField, branchP, rhoChain)));
    if (rootMsgs.length === 1) { const r = mmMassOne(rootMsgs[0], classes, rho, piField); return Util.log(r.mass) + r.logScale; }
    let acc = rootMsgs[0];
    for (let i = 1; i < rootMsgs.length - 1; i++) acc = mmRescale(mmCombine(acc, rootMsgs[i], classes, rho, piField));
    const r = mmMassTwo(acc, rootMsgs[rootMsgs.length - 1], classes, rho, piField);
    return Util.log(r.mass) + r.logScale;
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
    siteRateBins: RateBins = SINGLE_SITE_RATE_BIN,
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
    const logPi = piField.map((perC) => perC.map((row) => row.map((p) => Util.log(p))));
    const logPiTuple = (th: number, rtFlat: number): Real => {
        let lp = 0, f = rtFlat;
        for (let s = m - 1; s >= 0; s--) { lp += logPi[classes[s]][th][f % A]; f = Math.floor(f / A); }
        return lp;
    };

    // Per-(class,θ) generator (all classes built; only `classes` used) + per-branch
    // log exp(Q^{c,θ}·t·η) cache keyed by (class, field, length).
    const Qcf = perClassFieldQ(piField, S);
    const srSig = siteRateBinSig(siteRateBins);   // Increment C: '' at the single-bin default ⇒ same key
    const logExpCache = new Map<string, Real[][]>();
    const logBranchP = (c: number, th: number, t: Real): Real[][] => {
        const key = `${c}|${th}|${t}${srSig}`;
        let P = logExpCache.get(key);
        if (P === undefined) {
            // Increment C landmine: assemble the LINEAR mixture Σ_b w_b·exp(Q·t·η·m_b) FIRST, then a
            // single elementwise Util.log.  The dense w_{b>0}·P_b terms make the summed matrix strictly
            // positive everywhere even at the m_0=0 witness atom (exp(0)=I has exact-zero off-diagonals),
            // so log is clean — a per-bin-log-then-logSumExp path would drag −∞ into every off-diagonal.
            const Qbase = Qcf[c][th].map((row) => row.map((q) => q * t * eta));
            const lin = mixedBranchP(siteRateBins, expmScaledFromQ(Qbase));
            P = lin.map((row) => row.map((v) => Util.log(v)));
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
            const betaFull = rho.map((rp) => Util.exp(-rhoChain * (1 - rp) * t));
            const logBeta = betaFull.map((b) => Util.log(b));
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
                for (let thc = 0; thc < L; thc++) { const w = pfRow[thc] - (thc === thp ? betaFull[thp] : 0); if (w > 0) jumpTerms.push(Util.log(w) + logMarg[thc]); }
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
    for (let th = 0; th < L; th++) { const lr = Util.log(rho[th]); for (let rt = 0; rt < Am; rt++) terms.push(lr + logPiTuple(th, rt) + rootCLV[th][rt]); }
    return logSumExp(terms);
}

/**
 * MOMENT-MATCHING variational ELBO block log-likelihood over a real `History` —
 * the LINEAR (`O(N·C·F²·A²)`) PRODUCTION scorer the BlockScorer uses (the exact
 * {@link dynfieldHistoryBlockLogLik} is the A^m oracle for tests / small clusters).
 * Same Steiner-tree / partial-presence handling as the exact scorer, but each
 * node's CLV is the `(rank-1 + scalar)` variational form; internal-node combines
 * project by moment matching ({@link mmCombine}) and the ROOT (MRCA) is
 * marginalised EXACTLY ⇒ EXACT at depth-1 cherries + ρ_chain→0/∞ limits.
 */
export function dynfieldHistoryBlockLogLikMM(
    history: History, root: Node, cols: MSAColumn[], classes: number[],
    rho: Real[], piField: Real[][][], S: Real[][], eta: Real = 1, rhoChain: Real = 1,
    siteRateBins: RateBins = SINGLE_SITE_RATE_BIN,
): Real {
    const m = cols.length, L = rho.length, A = piField[0][0].length;
    const tree = history.tree;
    const Res = cols.map((col) => ColumnResidues(col, history.seqs));
    const U = new Set<Node>();
    for (const r of Res) for (const n of r.keys()) U.add(n);
    if (U.size === 0) return 0;
    const mrca = mrcaOf(U, root, tree);
    const D = new Set<Node>();
    for (const u of U) { let n = u; D.add(n); while (n !== mrca) { const p = Parent(n, tree, root)!; D.add(p); n = p; } }

    const Qcf = perClassFieldQ(piField, S);
    const srSig = siteRateBinSig(siteRateBins);   // Increment C: '' at the single-bin default
    const expCache = new Map<string, Real[][]>();
    const branchP = (c: number, th: number, t: Real): Real[][] => {
        const key = `${c}|${th}|${t}${srSig}`; let P = expCache.get(key);
        // Increment C: per-column linear mixture Σ_b w_b·exp(Q·t·η·m_b) (single-bin ⇒ exp(Q·t·η)).
        if (!P) { const Qbase = Qcf[c][th].map((rrow) => rrow.map((q) => q * t * eta)); P = mixedBranchP(siteRateBins, expmScaledFromQ(Qbase)); expCache.set(key, P); }
        return P;
    };
    const blen = (a: Node, b: Node): Real => history.branchLength.get(makeBranchKey(a, b))!;

    // MM leaf CLV at an observed node (partial presence: an absent column ⇒ all-ones axis).
    const leafClv = (node: Node): MMClv => {
        const rho1 = new Array<Real>(L).fill(1), s = new Array<Real>(L).fill(0);
        const Aa: Real[][][] = [];
        for (let si = 0; si < m; si++) {
            const c = classes[si], x = Res[si].get(node); const perTh: Real[][] = [];
            for (let th = 0; th < L; th++) {
                if (x === undefined) perTh.push(new Array<Real>(A).fill(1));            // absent ⇒ ones (⟨π,1⟩=1)
                else { const v = new Array<Real>(A).fill(0); const px = piField[c][th][x]; v[x] = 1 / px; perTh.push(v); rho1[th] *= px; }
            }
            Aa.push(perTh);
        }
        return { rho1, A: Aa, s, logScale: 0 };
    };

    const hasObs = (node: Node): boolean => Res.some((r) => r.has(node));
    const clv = new Map<Node, MMClv>();
    let answer = 0;
    for (const node of postorderTraversal(tree, root)) {
        if (!D.has(node)) continue;
        const stChildren = Children(node, tree, root).filter((c) => D.has(c));
        if (node === mrca) {
            // The MRCA may itself be an OBSERVED node (the root happens to be a leaf — then it carries
            // BOTH its observation AND a subtree, like cap-2 pairColumnLogProbPartial).  Include its
            // observation as a message, then marginalise the product EXACTLY (no projection).
            const msgs = stChildren.map((c) => mmRescale(mmEdge(clv.get(c)!, classes, blen(node, c), rho, piField, branchP, rhoChain)));
            if (hasObs(node)) msgs.unshift(leafClv(node));
            if (msgs.length === 1) { const r = mmMassOne(msgs[0], classes, rho, piField); answer = Util.log(r.mass) + r.logScale; break; }
            let acc = msgs[0];
            for (let i = 1; i < msgs.length - 1; i++) acc = mmRescale(mmCombine(acc, msgs[i], classes, rho, piField));
            const r = mmMassTwo(acc, msgs[msgs.length - 1], classes, rho, piField);
            answer = Util.log(r.mass) + r.logScale; break;
        }
        if (stChildren.length === 0) { clv.set(node, leafClv(node)); continue; }         // observed leaf
        // Connector / internal node: combine children edge-messages (project).  (No EvolMoves
        // internal node carries an observation — seqs hold only leaves — so no obs factor here.)
        const msgs = stChildren.map((c) => mmRescale(mmEdge(clv.get(c)!, classes, blen(node, c), rho, piField, branchP, rhoChain)));
        let acc = msgs[0];
        for (let i = 1; i < msgs.length; i++) acc = mmRescale(mmCombine(acc, msgs[i], classes, rho, piField));
        clv.set(node, acc);
    }
    return answer;
}

// ===========================================================================
// LF-6 (kernel wiring) — the `History`→flat adapter + the accelerated production
// scorer.  `dynfieldHistoryBlockLogLikMM` (above) is the TS REFERENCE; the wired
// scorer below builds the SAME Steiner-tree / partial-presence prune as a flat
// `DynfieldKernelInputs` and runs it through the Rust/WASM f64 kernel (default
// acceleration) with the pure-TS `dynfieldMMKernel` as the bit-faithful fallback
// — mirroring the smide-wasm `forceTsFallback` / `recordTier` pattern.
//
// Faithfulness contract (DB-critical): the flat tree the kernel receives must
// reproduce the reference's exact recursion — same Steiner domain `D`, same MRCA
// root, same per-node leaf/internal classification, same child-message order
// (`Children()` order), same partial-presence axes (absent column ⇒ `-1` ⇒
// all-ones), same edge branch lengths.  The flat node ids are assigned by a
// postorder over `D` (children before parents; the MRCA is last) so the kernel's
// single forward loop visits a node only after its `D`-children.
// ===========================================================================

/**
 * Build the flat {@link DynfieldKernelInputs} that the kernel (`dynfieldMMKernel`)
 * scores into EXACTLY the value `dynfieldHistoryBlockLogLikMM` computes for the
 * same arguments, or `null` when the block is empty (no observed residues — the
 * reference returns `log 1 = 0`, which the caller short-circuits).
 *
 * The construction mirrors the reference op-for-op: the Steiner domain `D` (paths
 * from every observed node up to the MRCA), the MRCA as the prune root, prune-leaf
 * nodes (no `D`-children) carrying their per-column observations (absent ⇒ `-1`),
 * connector/internal nodes carrying no observation, edges with `blen(parent,child)`
 * lengths, and children stored in `Children()` order.
 */
export function dynfieldHistoryToKernelInputs(
    history: History, root: Node, cols: MSAColumn[], classes: number[],
    rho: Real[], piField: Real[][][], S: Real[][], eta: Real = 1, rhoChain: Real = 1,
    siteRateBins: RateBins = SINGLE_SITE_RATE_BIN,
): DynfieldKernelInputs | null {
    const m = cols.length, L = rho.length, A = piField[0][0].length, Kc = piField.length;
    const tree = history.tree;
    const Res = cols.map((col) => ColumnResidues(col, history.seqs));

    const U = new Set<Node>();
    for (const r of Res) for (const n of r.keys()) U.add(n);
    if (U.size === 0) return null;                               // empty block ⇒ reference returns 0
    const mrca = mrcaOf(U, root, tree);

    const D = new Set<Node>();
    for (const u of U) { let n = u; D.add(n); while (n !== mrca) { const p = Parent(n, tree, root)!; D.add(p); n = p; } }

    // Postorder over D rooted at the MRCA: assign each D-node a flat id with all of
    // its D-children preceding it (the MRCA therefore gets the LAST id).  `Children()`
    // order is preserved so the kernel's per-node combine sequence matches the reference.
    const flatId = new Map<Node, number>();
    const flatChildren: number[][] = [];   // flat child ids per flat node, in Children() order
    const flatNodeOf: Node[] = [];          // flat id → History Node
    const assign = (node: Node): number => {
        const kids = Children(node, tree, root).filter((c) => D.has(c));
        const childFlat = kids.map((c) => assign(c));
        const id = flatNodeOf.length;
        flatId.set(node, id); flatNodeOf.push(node); flatChildren.push(childFlat);
        return id;
    };
    const rootNode = assign(mrca);
    const nNodes = flatNodeOf.length;

    // A node is a prune-leaf (carries observations) iff it has no D-children.  Such a
    // node feeds the kernel its per-column residue (or -1 when the column is absent
    // there — the partial-presence all-ones axis).  The MRCA may ALSO be observed (a
    // leaf that happens to be the prune root): the kernel reads `isLeaf[rootNode]`.
    const isLeaf = new Uint8Array(nNodes);
    const residue = new Int32Array(nNodes * m).fill(-1);
    const hasObs = (node: Node): boolean => Res.some((r) => r.has(node));
    for (let f = 0; f < nNodes; f++) {
        const node = flatNodeOf[f];
        const leaf = flatChildren[f].length === 0;
        // The kernel only consults `isLeaf` at the root (to add the root's own
        // observation message); non-root leaf/internal is decided by childCount.
        // A non-root prune-leaf is observed by construction; the MRCA is observed
        // iff `hasObs`.  Setting isLeaf = (leaf OR observed) keeps both consistent.
        isLeaf[f] = (leaf || hasObs(node)) ? 1 : 0;
        if (leaf || hasObs(node)) {
            for (let si = 0; si < m; si++) { const x = Res[si].get(node); residue[f * m + si] = x === undefined ? -1 : x; }
        }
    }

    // Edges: one directed parent→child edge per (flat node, child slot), id in the
    // order children are stored, with branch length blen(parentNode, childNode).
    const childOffsets = new Int32Array(nNodes);
    const childCount = new Int32Array(nNodes);
    let totalChildren = 0; for (const cs of flatChildren) totalChildren += cs.length;
    const childIds = new Int32Array(totalChildren);
    const childEdge = new Int32Array(totalChildren);
    const edgeLen: Real[] = [];
    let cursor = 0;
    for (let f = 0; f < nNodes; f++) {
        childOffsets[f] = cursor; childCount[f] = flatChildren[f].length;
        for (const childFlat of flatChildren[f]) {
            const eid = edgeLen.length;
            edgeLen.push(history.branchLength.get(makeBranchKey(flatNodeOf[f], flatNodeOf[childFlat]))!);
            childIds[cursor] = childFlat; childEdge[cursor] = eid; cursor++;
        }
    }
    const nEdges = edgeLen.length;

    // Per-(class,field) generator + the per-edge precompute, identical to the
    // reference's `branchP` / β_full / P_F (same expm cache keyed by class,field,len).
    const Qcf = perClassFieldQ(piField, S);
    const branchP = new Float64Array(nEdges * m * L * A * A);
    const beta = new Float64Array(nEdges * L);
    const pfRow = new Float64Array(nEdges * L * L);
    // Increment C — HOST-PRECOMPUTE strategy: bake the per-column rate-bin mixture
    // Σ_b w_b·exp(Q·t·η·m_b) into the flat `branchP` here, so the pure kernel + Rust/WASM/WGSL see
    // ONE A×A matrix per (edge,column,field) and stay BYTE-IDENTICAL (no WASM rebuild).  The single-bin
    // default returns exactly exp(Q·t·η) with a byte-identical cache key (`siteRateBinSig` = '').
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
