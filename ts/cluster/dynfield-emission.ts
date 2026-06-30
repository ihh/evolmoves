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
import { Real } from '../mathutil';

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
