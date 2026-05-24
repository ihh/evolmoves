/**
 * Marginal log-likelihood `log P(leaves | tree, params)` via
 * Felsenstein-over-alignments.
 *
 * For a 2-leaf tree (A:t_A, B:t_B); the marginal is the sum
 *
 *   P(seq_A, seq_B) = sum_root P_root(root) *
 *                     P(seq_A | root, t_A) *
 *                     P(seq_B | root, t_B)
 *
 * where each per-branch term is the conditional pair HMM Forward
 * likelihood (sum over branch alignments) for ancestor `root` and
 * descendant `seq_X`.  For the unary alphabet there is exactly one
 * sequence per length, so the outer sum reduces to a sum over the
 * root *length*; this is what `unaryMarginal2LeafLogZ` computes.
 *
 * The root distribution is supplied by the caller because evolmoves'
 * spec (`\rootlengthprob`, TKF92 ν-modified geometric) and Machine
 * Boss's `--tkf92-root-unary-id` (TKF91 κ-geometric) disagree; this
 * module is deliberately neutral about which one is "right" and lets
 * tests dial in either.  See `tkf91RootLengthDist` and
 * `tkf92RootLengthDist` below.
 *
 * The general non-unary 2-leaf case (sum over root sequences) and the
 * multi-leaf case (Felsenstein pruning + alignment marginalisation
 * jointly) are not implemented here — both are open work.
 */
import { TKF92CondPairHMM, CondPairStateIndex, TKF92Params } from './tkf';
import { SmideForwardMatrix } from './smide';
import { FullEnvelope } from './envelope';
import { Real, Integer, RandomNumberGenerator } from './mathutil';
import * as Util from './mathutil';

/**
 * Root length distribution function: returns P(L_root = k).
 */
export type RootLengthDist = (k: Integer) => Real;

/**
 * TKF91-style geometric root length distribution:
 *   P(L=k) = κ^k * (1-κ),  κ = λ/μ.
 *
 * This is the distribution Machine Boss's `--tkf92-root-unary-id`
 * uses for the TKF92 fork.
 */
export function tkf91RootLengthDist(
    lambda: Real, mu: Real,
): RootLengthDist {
    if (!(lambda > 0 && mu > 0 && lambda < mu)) {
        throw new Error(
            `tkf91RootLengthDist: require 0 < lambda < mu; got `
            + `lambda=${lambda}, mu=${mu}`,
        );
    }
    const kappa = lambda / mu;
    return (k: Integer) => Math.pow(kappa, k) * (1 - kappa);
}

/**
 * Non-zero-inflated ν-geometric singlet
 * (LaTeX `\regularizedsinglet`, used by boss's `--evolmoves-root-*`
 * preset and by the regularized conditional pair HMM as the divisor):
 *   P(L=k) = ν^k * (1-ν),  ν = r + (1-r)κ.
 */
export function regularizedSingletDist(
    lambda: Real, mu: Real, r: Real,
): RootLengthDist {
    if (!(lambda > 0 && mu > 0 && lambda < mu)) {
        throw new Error(
            `regularizedSingletDist: require 0 < lambda < mu; got `
            + `lambda=${lambda}, mu=${mu}`,
        );
    }
    if (!(r >= 0 && r < 1)) {
        throw new Error(
            `regularizedSingletDist: require 0 <= r < 1; got r=${r}`,
        );
    }
    const kappa = lambda / mu;
    const nu = r + (1 - r) * kappa;
    return (k: Integer) => Math.pow(nu, k) * (1 - nu);
}

/**
 * TKF92 ν-modified geometric root length distribution
 * (LaTeX `\rootlengthprob`):
 *   P(L=0)   = 1 - κ
 *   P(L=k>0) = κ * ν^(k-1) * (1-ν),  ν = r + (1-r)κ.
 */
export function tkf92RootLengthDist(
    lambda: Real, mu: Real, r: Real,
): RootLengthDist {
    if (!(lambda > 0 && mu > 0 && lambda < mu)) {
        throw new Error(
            `tkf92RootLengthDist: require 0 < lambda < mu; got `
            + `lambda=${lambda}, mu=${mu}`,
        );
    }
    if (!(r >= 0 && r < 1)) {
        throw new Error(
            `tkf92RootLengthDist: require 0 <= r < 1; got r=${r}`,
        );
    }
    const kappa = lambda / mu;
    const nu = r + (1 - r) * kappa;
    return (k: Integer) => {
        if (k === 0) return 1 - kappa;
        return kappa * Math.pow(nu, k - 1) * (1 - nu);
    };
}

/**
 * Build a delta log-emission profile for a known residue-index
 * sequence: profile[i] is `[-Infinity, …, 0, …, -Infinity]` with the
 * `0` at the residue's alphabet index.  Used to drive
 * `SmideForwardMatrix` on a fully-known sequence (vs. a PSWM).
 */
function deltaLogProfile(
    seq: Integer[], alphSize: Integer,
): Real[][] {
    return seq.map(r => {
        const p: Real[] = new Array(alphSize).fill(-Infinity);
        p[r] = 0;
        return p;
    });
}

/**
 * Forward log P(seq_desc | seq_anc, t, params) on a single TKF92
 * branch.  Both sequences are residue-index arrays.  For unary
 * alphabets (alphSize = 1), every residue is residue 0; for arbitrary
 * alphabets the substitution model in `params.sub` provides the
 * per-pair emission factors.
 */
function condForwardLogProb(
    params: TKF92Params,
    t: Real,
    seqAnc: Integer[],
    seqDesc: Integer[],
    alphSize: Integer,
): Real {
    // TODO: migrate to the proper 6-state cond pair HMM and re-bake
    // the oracle fixtures (`--evolmoves-*`).  For now we use the
    // lumped 5x5 (regularized ν-singlet) matrix to keep numerical
    // agreement with the existing boss `--evolmoves-*` oracle.
    void alphSize;
    const T = TKF92CondPairHMM.buildLumpedRegularized5x5(params, t);
    const eqm = params.sub.getEqmProbs();
    const expQt = params.sub.exp(t).toArray() as Real[][];

    const Lx = seqAnc.length;
    const Ly = seqDesc.length;

    const S = 0, M = 1, I = 2, D = 3, E = 4;
    const logT: Real[][] = T.map(row => row.map(w => w > 0 ? Math.log(w) : -Infinity));
    const NEG_INF = -Infinity;

    const lseAll = (...vals: Real[]): Real => {
        const m = Math.max(...vals);
        if (!Number.isFinite(m)) return NEG_INF;
        let sum = 0;
        for (const v of vals) sum += Math.exp(v - m);
        return m + Math.log(sum);
    };

    // logF[i][j][k] for k ∈ {S, M, I, D}.  E computed at end.
    const logF: Real[][][] = new Array(Lx + 1);
    for (let i = 0; i <= Lx; i++) {
        logF[i] = new Array(Ly + 1);
        for (let j = 0; j <= Ly; j++) {
            logF[i][j] = [NEG_INF, NEG_INF, NEG_INF, NEG_INF];
        }
    }
    logF[0][0][S] = 0;

    for (let i = 0; i <= Lx; i++) {
        for (let j = 0; j <= Ly; j++) {
            if (i === 0 && j === 0) continue;

            if (i >= 1 && j >= 1) {
                const p = logF[i - 1][j - 1];
                const emit = Math.log(expQt[seqAnc[i - 1]][seqDesc[j - 1]]);
                logF[i][j][M] = lseAll(
                    p[S] + logT[S][M],
                    p[M] + logT[M][M],
                    p[I] + logT[I][M],
                    p[D] + logT[D][M],
                ) + emit;
            }
            if (j >= 1) {
                const p = logF[i][j - 1];
                const emit = Math.log(eqm[seqDesc[j - 1]]);
                logF[i][j][I] = lseAll(
                    p[S] + logT[S][I],
                    p[M] + logT[M][I],
                    p[I] + logT[I][I],
                    p[D] + logT[D][I],
                ) + emit;
            }
            if (i >= 1) {
                const p = logF[i - 1][j];
                logF[i][j][D] = lseAll(
                    p[S] + logT[S][D],
                    p[M] + logT[M][D],
                    p[I] + logT[I][D],
                    p[D] + logT[D][D],
                );
            }
        }
    }

    const p = logF[Lx][Ly];
    return lseAll(
        p[S] + logT[S][E],
        p[M] + logT[M][E],
        p[I] + logT[I][E],
        p[D] + logT[D][E],
    );
}

/**
 * Convenience wrapper: Forward log-likelihood of a length-`lenDesc`
 * unary descendant given a length-`lenAnc` unary ancestor on a single
 * TKF92 branch.  Equivalent to `condForwardLogProb` with both
 * sequences set to all-zero arrays of the requested lengths.
 */
export function unaryCondForwardLogProb(
    params: TKF92Params,
    t: Real,
    lenAnc: Integer,
    lenDesc: Integer,
): Real {
    const seqAnc: Integer[] = new Array(lenAnc).fill(0);
    const seqDesc: Integer[] = new Array(lenDesc).fill(0);
    return condForwardLogProb(params, t, seqAnc, seqDesc, 1);
}

/**
 * SMIDE state indices (mirror of `SmideStateIndex` from `smide.ts`,
 * inlined here to avoid pulling that enum's full TS surface into
 * marginal.ts).
 */
const S = 0, M = 1, I = 2, D = 3, E = 4;
const SMIDE_NONEND = [S, M, I, D];

/**
 * Marginal log P(seq_A, seq_B | (A:t_A, B:t_B);, params) for an
 * arbitrary alphabet via a synchronised 2-branch phylo-transducer
 * Forward DP.
 *
 * For each root length `k_total ≤ kMax`, runs a 5D Forward DP over
 * `(k, i, j, s_A, s_B)` (root pointer, leaf pointers, per-branch
 * SMIDE states) summing over all paths that consume `k_total` root
 * residues and emit the leaves; the per-step emission factor
 * integrates over the root residue identity at "match" steps via
 * Felsenstein pruning.  The marginal is the `P_root(k_total)`-
 * weighted sum.
 *
 * Cost: `O(kMax × len_A × len_B × 25 × T)` with `T` ≈ 4 transitions
 * out of each cell — independent of alphabet size σ (the Felsenstein
 * column-likelihood is precomputed once per `(i, j)` pair).  This is
 * the algorithm used as the boss cross-check oracle for non-unary
 * alphabets.
 *
 * Synchronisation rule (TKF92 conditional pair HMM × 2 with shared
 * root tape):
 *   - Sync step: both branches transition to M or D simultaneously,
 *     consuming the same next root residue (k → k+1).
 *   - A-insert: branch A transitions to I, k unchanged; emit yA[i+1].
 *   - B-insert: branch B transitions to I, k unchanged; emit yB[j+1].
 *   - End: at `(k_total, lenA, lenB, s_A, s_B)`, fold in the joint
 *     `s_A→E, s_B→E` transition probabilities.
 *
 * Canonical ordering: between consecutive sync events the DP enforces
 * "A-inserts before B-inserts" via a `phase` bit (0 = A may still
 * insert, 1 = A is done for this window).  Without this rule each
 * (path_A, path_B) pair with independent inserts would be counted
 * multiple times by interleaving — the binomial overcount pinpointed
 * by the unary-DP-vs-explicit-root-length-sum self-consistency test.
 *
 * Emission factors (using TKF92 reversibility, sum over root residue r):
 *   - (M_A, M_B): sum_r π(r) · exp(Qt_A)[r][yA] · exp(Qt_B)[r][yB]
 *   - (M_A, D_B): π(yA)              (M_B only):     π(yB)
 *   - (D_A, D_B): 1
 *   - I (A or B): π(yX[idx])
 */
export function marginal2LeafLogZ(
    params: TKF92Params,
    tA: Real,
    tB: Real,
    seqA: Integer[],
    seqB: Integer[],
    eqmProbs: Real[],
    rootDist: RootLengthDist,
    kMax: Integer = seqA.length + seqB.length + 30,
): Real {
    const lenA = seqA.length;
    const lenB = seqB.length;
    const alphSize = eqmProbs.length;
    const logEqm = eqmProbs.map(p => Math.log(p));

    // TODO: migrate this DP to the proper 6-state cond pair HMM and
    // re-bake the boss `--evolmoves-*` fixtures.  For now, use the
    // backward-compat 5x5 lumped matrix that matches the existing
    // (ν-singlet) oracle.
    const TA = TKF92CondPairHMM.buildLumpedRegularized5x5(params, tA);
    const TB = TKF92CondPairHMM.buildLumpedRegularized5x5(params, tB);
    const expQtA = params.sub.exp(tA).toArray() as Real[][];
    const expQtB = params.sub.exp(tB).toArray() as Real[][];

    const logTA: Real[][] = TA.map(row => row.map(p => Math.log(p)));
    const logTB: Real[][] = TB.map(row => row.map(p => Math.log(p)));

    // Pre-compute log emission factors for synchronised M-M moves at
    // each (i, j) leaf-residue pair.
    //   logEmitMM[i][j] = log sum_r π(r) · exp(Qt_A)[r][yA[i]] · exp(Qt_B)[r][yB[j]]
    const logEmitMM: Real[][] = [];
    for (let i = 0; i < lenA; i++) {
        const row: Real[] = [];
        for (let j = 0; j < lenB; j++) {
            let sum = 0;
            for (let r = 0; r < alphSize; r++) {
                sum += eqmProbs[r] * expQtA[r][seqA[i]] * expQtB[r][seqB[j]];
            }
            row.push(sum > 0 ? Math.log(sum) : -Infinity);
        }
        logEmitMM.push(row);
    }

    const totalTerms: Real[] = [];

    // F[k][i][j][s_A][s_B][phase].  phase = 0: A may still insert in
    // current pre-sync window; phase = 1: A done, B may insert.  The
    // phase bit prevents over-counting of A-B-insert interleavings.
    for (let kTotal = 0; kTotal <= kMax; kTotal++) {
        const pRoot = rootDist(kTotal);
        if (!(pRoot > 0)) continue;
        const logPRoot = Math.log(pRoot);

        const F: Real[][][][][][] = [];
        for (let k = 0; k <= kTotal; k++) {
            const fk: Real[][][][][] = [];
            for (let i = 0; i <= lenA; i++) {
                const fi: Real[][][][] = [];
                for (let j = 0; j <= lenB; j++) {
                    const fj: Real[][][] = [];
                    for (let sa = 0; sa < 5; sa++) {
                        const fsa: Real[][] = [];
                        for (let sb = 0; sb < 5; sb++) {
                            fsa.push([-Infinity, -Infinity]);
                        }
                        fj.push(fsa);
                    }
                    fi.push(fj);
                }
                fk.push(fi);
            }
            F.push(fk);
        }
        F[0][0][0][S][S][0] = 0;

        const accumulate = (
            k: Integer, i: Integer, j: Integer,
            sa: Integer, sb: Integer, phase: Integer, value: Real,
        ): void => {
            const cur = F[k][i][j][sa][sb][phase];
            F[k][i][j][sa][sb][phase] = cur === -Infinity
                ? value
                : Util.logSumExp([cur, value]);
        };

        for (let k = 0; k <= kTotal; k++) {
            for (let i = 0; i <= lenA; i++) {
                for (let j = 0; j <= lenB; j++) {
                    for (const sa of SMIDE_NONEND) {
                        for (const sb of SMIDE_NONEND) {
                            for (const phase of [0, 1]) {
                                const cur = F[k][i][j][sa][sb][phase];
                                if (cur === -Infinity) continue;

                                // A-insert: only in phase 0 (A still
                                // allowed to insert in current window).
                                if (phase === 0 && i < lenA) {
                                    const tr = logTA[sa][I];
                                    if (tr > -Infinity) {
                                        accumulate(
                                            k, i + 1, j, I, sb, 0,
                                            cur + tr + logEqm[seqA[i]],
                                        );
                                    }
                                }
                                // B-insert: any phase, but the move
                                // commits us to phase 1 (no more
                                // A-inserts in this window).
                                if (j < lenB) {
                                    const tr = logTB[sb][I];
                                    if (tr > -Infinity) {
                                        accumulate(
                                            k, i, j + 1, sa, I, 1,
                                            cur + tr + logEqm[seqB[j]],
                                        );
                                    }
                                }

                                // Synchronised M/D step, consume root.
                                // Sync is allowed in either phase; it
                                // ends the current window and resets
                                // the phase bit for the next window.
                                if (k < kTotal) {
                                    for (const newA of [M, D]) {
                                        if (newA === M && i >= lenA) continue;
                                        const trA = logTA[sa][newA];
                                        if (trA === -Infinity) continue;
                                        for (const newB of [M, D]) {
                                            if (newB === M && j >= lenB) continue;
                                            const trB = logTB[sb][newB];
                                            if (trB === -Infinity) continue;
                                            const di = newA === M ? 1 : 0;
                                            const dj = newB === M ? 1 : 0;
                                            let logEmit: Real;
                                            if (newA === M && newB === M) {
                                                logEmit = logEmitMM[i][j];
                                            } else if (newA === M) {
                                                logEmit = logEqm[seqA[i]];
                                            } else if (newB === M) {
                                                logEmit = logEqm[seqB[j]];
                                            } else {
                                                logEmit = 0;
                                            }
                                            if (logEmit === -Infinity) continue;
                                            accumulate(
                                                k + 1, i + di, j + dj,
                                                newA, newB, 0,
                                                cur + trA + trB + logEmit,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Final boundary: both branches transition to E.  Phases 0 and
        // 1 both reach the end (B may have done all/none/some inserts).
        const endTerms: Real[] = [];
        for (const sa of SMIDE_NONEND) {
            for (const sb of SMIDE_NONEND) {
                for (const phase of [0, 1]) {
                    const cur = F[kTotal][lenA][lenB][sa][sb][phase];
                    if (cur === -Infinity) continue;
                    const trEnd = logTA[sa][E] + logTB[sb][E];
                    if (!Number.isFinite(trEnd)) continue;
                    endTerms.push(cur + trEnd);
                }
            }
        }
        if (endTerms.length === 0) continue;
        const logZAtK = Util.logSumExp(endTerms);
        if (Number.isFinite(logZAtK)) {
            totalTerms.push(logPRoot + logZAtK);
        }
    }

    if (totalTerms.length === 0) return -Infinity;
    return Util.logSumExp(totalTerms);
}

/**
 * Marginal log P(seq_A, seq_B | (A:t_A, B:t_B);, params) for a unary
 * alphabet, summing over root length.
 *
 * The infinite root-length sum is truncated at `kMax`; default is
 * `lenA + lenB + 30`, which gives many orders of magnitude of
 * convergence headroom for typical TKF92 parameter regimes.  Increase
 * `kMax` if your κ or ν is pathologically close to 1.
 */
export function unaryMarginal2LeafLogZ(
    params: TKF92Params,
    tA: Real,
    tB: Real,
    lenA: Integer,
    lenB: Integer,
    rootDist: RootLengthDist,
    kMax: Integer = lenA + lenB + 30,
): Real {
    const terms: Real[] = [];
    for (let k = 0; k <= kMax; k++) {
        const pRoot = rootDist(k);
        if (pRoot <= 0) continue;
        const logPRoot = Math.log(pRoot);
        const logFA = unaryCondForwardLogProb(params, tA, k, lenA);
        const logFB = unaryCondForwardLogProb(params, tB, k, lenB);
        const term = logPRoot + logFA + logFB;
        if (Number.isFinite(term)) terms.push(term);
    }
    if (terms.length === 0) return -Infinity;
    return Util.logSumExp(terms);
}

// =====================================================================
// Stochastic traceback over the synchronised 2-branch phylo Forward DP.
// Used by the Tier 1.3 stationarity test as a Gibbs-from-DP sampler.
// =====================================================================

type PhyloDPCells = Real[][][][][][];

function runPhyloForwardForKTotal(
    kTotal: Integer,
    lenA: Integer, lenB: Integer,
    seqA: Integer[], seqB: Integer[],
    logTA: Real[][], logTB: Real[][],
    logEqm: Real[], logEmitMM: Real[][],
): { F: PhyloDPCells; logZAtK: Real } {
    const F: PhyloDPCells = [];
    for (let k = 0; k <= kTotal; k++) {
        const fk: Real[][][][][] = [];
        for (let i = 0; i <= lenA; i++) {
            const fi: Real[][][][] = [];
            for (let j = 0; j <= lenB; j++) {
                const fj: Real[][][] = [];
                for (let sa = 0; sa < 5; sa++) {
                    const fsa: Real[][] = [];
                    for (let sb = 0; sb < 5; sb++) {
                        fsa.push([-Infinity, -Infinity]);
                    }
                    fj.push(fsa);
                }
                fi.push(fj);
            }
            fk.push(fi);
        }
        F.push(fk);
    }
    F[0][0][0][S][S][0] = 0;

    const accumulate = (
        k: Integer, i: Integer, j: Integer,
        sa: Integer, sb: Integer, phase: Integer, value: Real,
    ): void => {
        const cur = F[k][i][j][sa][sb][phase];
        F[k][i][j][sa][sb][phase] = cur === -Infinity
            ? value
            : Util.logSumExp([cur, value]);
    };

    for (let k = 0; k <= kTotal; k++) {
        for (let i = 0; i <= lenA; i++) {
            for (let j = 0; j <= lenB; j++) {
                for (const sa of SMIDE_NONEND) {
                    for (const sb of SMIDE_NONEND) {
                        for (const phase of [0, 1]) {
                            const cur = F[k][i][j][sa][sb][phase];
                            if (cur === -Infinity) continue;
                            if (phase === 0 && i < lenA) {
                                const tr = logTA[sa][I];
                                if (tr > -Infinity) {
                                    accumulate(
                                        k, i + 1, j, I, sb, 0,
                                        cur + tr + logEqm[seqA[i]],
                                    );
                                }
                            }
                            if (j < lenB) {
                                const tr = logTB[sb][I];
                                if (tr > -Infinity) {
                                    accumulate(
                                        k, i, j + 1, sa, I, 1,
                                        cur + tr + logEqm[seqB[j]],
                                    );
                                }
                            }
                            if (k < kTotal) {
                                for (const newA of [M, D]) {
                                    if (newA === M && i >= lenA) continue;
                                    const trA = logTA[sa][newA];
                                    if (trA === -Infinity) continue;
                                    for (const newB of [M, D]) {
                                        if (newB === M && j >= lenB) continue;
                                        const trB = logTB[sb][newB];
                                        if (trB === -Infinity) continue;
                                        const di = newA === M ? 1 : 0;
                                        const dj = newB === M ? 1 : 0;
                                        let logEmit: Real;
                                        if (newA === M && newB === M) {
                                            logEmit = logEmitMM[i][j];
                                        } else if (newA === M) {
                                            logEmit = logEqm[seqA[i]];
                                        } else if (newB === M) {
                                            logEmit = logEqm[seqB[j]];
                                        } else {
                                            logEmit = 0;
                                        }
                                        if (logEmit === -Infinity) continue;
                                        accumulate(
                                            k + 1, i + di, j + dj,
                                            newA, newB, 0,
                                            cur + trA + trB + logEmit,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const endTerms: Real[] = [];
    for (const sa of SMIDE_NONEND) {
        for (const sb of SMIDE_NONEND) {
            for (const phase of [0, 1]) {
                const cur = F[kTotal][lenA][lenB][sa][sb][phase];
                if (cur === -Infinity) continue;
                const trEnd = logTA[sa][E] + logTB[sb][E];
                if (!Number.isFinite(trEnd)) continue;
                endTerms.push(cur + trEnd);
            }
        }
    }
    const logZAtK = endTerms.length === 0
        ? -Infinity
        : Util.logSumExp(endTerms);
    return { F, logZAtK };
}

function sampleCategoricalLog(
    rng: RandomNumberGenerator, logWeights: Real[],
): Integer {
    const m = Math.max(...logWeights);
    if (!Number.isFinite(m)) {
        throw new Error('sampleCategoricalLog: all weights -Infinity');
    }
    const probs = logWeights.map(w => Math.exp(w - m));
    const total = probs.reduce((a, b) => a + b, 0);
    const u = rng() * total;
    let acc = 0;
    for (let i = 0; i < probs.length; i++) {
        acc += probs[i];
        if (u < acc) return i;
    }
    return probs.length - 1;
}

export interface PhyloSampleState {
    lenA: Integer;
    lenB: Integer;
    seqA: Integer[];
    seqB: Integer[];
    alphabet: string[];
    logTA: Real[][];
    logTB: Real[][];
    logEqm: Real[];
    logEmitMM: Real[][];
    perK: Array<{ kTotal: Integer; F: PhyloDPCells; logContrib: Real }>;
}

export function preparePhyloSampleState(
    params: TKF92Params,
    tA: Real, tB: Real,
    seqA: Integer[], seqB: Integer[],
    alphabet: string[],
    eqmProbs: Real[],
    rootDist: RootLengthDist,
    kMax: Integer = seqA.length + seqB.length + 30,
): PhyloSampleState {
    const lenA = seqA.length;
    const lenB = seqB.length;
    const alphSize = eqmProbs.length;
    const logEqm = eqmProbs.map(p => Math.log(p));
    // TODO: migrate to proper 6-state cond pair HMM; for now use the
    // lumped 5x5 form to match the existing `--evolmoves-*` oracle.
    const TA = TKF92CondPairHMM.buildLumpedRegularized5x5(params, tA);
    const TB = TKF92CondPairHMM.buildLumpedRegularized5x5(params, tB);
    const expQtA = params.sub.exp(tA).toArray() as Real[][];
    const expQtB = params.sub.exp(tB).toArray() as Real[][];
    const logTA: Real[][] = TA.map(row => row.map(p => Math.log(p)));
    const logTB: Real[][] = TB.map(row => row.map(p => Math.log(p)));
    const logEmitMM: Real[][] = [];
    for (let i = 0; i < lenA; i++) {
        const row: Real[] = [];
        for (let j = 0; j < lenB; j++) {
            let sum = 0;
            for (let r = 0; r < alphSize; r++) {
                sum += eqmProbs[r] * expQtA[r][seqA[i]] * expQtB[r][seqB[j]];
            }
            row.push(sum > 0 ? Math.log(sum) : -Infinity);
        }
        logEmitMM.push(row);
    }
    const perK: Array<{ kTotal: Integer; F: PhyloDPCells; logContrib: Real }> = [];
    for (let kTotal = 0; kTotal <= kMax; kTotal++) {
        const pRoot = rootDist(kTotal);
        if (!(pRoot > 0)) continue;
        const { F, logZAtK } = runPhyloForwardForKTotal(
            kTotal, lenA, lenB, seqA, seqB,
            logTA, logTB, logEqm, logEmitMM,
        );
        if (!Number.isFinite(logZAtK)) continue;
        perK.push({
            kTotal, F,
            logContrib: Math.log(pRoot) + logZAtK,
        });
    }
    return {
        lenA, lenB, seqA, seqB, alphabet,
        logTA, logTB, logEqm, logEmitMM, perK,
    };
}

/**
 * Stochastic-traceback Gibbs sampler over the synchronised 2-branch
 * phylo Forward DP.  Returns an i.i.d. draw from the exact posterior
 * `P(alignment | seq_A, seq_B, params, tree, root distribution)` —
 * "alignment" being the leaf-tape column-token sequence in boss's
 * `<a>:<b>` encoding.
 *
 * Caveat: the canonical-form ordering ("A-inserts before B-inserts in
 * each pre-sync window") matches `marginal2LeafLogZ`'s forward DP, but
 * does NOT exactly mirror boss's `--phylo-tree-string` canonicalisation.
 * For per-alignment frequencies this means symmetric problems
 * (`seqA == seqB`, equal lengths) match boss to within Monte Carlo
 * noise, but asymmetric problems can show ~1.3× residual bias on the
 * highest-Z tail alignment.  The total marginal log Z is unaffected
 * (the overcount on AABB-canonical paths is exactly compensated by
 * undercount on BBAA-canonical paths the DP cannot reach).  See the
 * open issue note in `doc/plans/experimental-plan.md` §0.
 */
export function sampleAlignmentFromState(
    rng: RandomNumberGenerator,
    state: PhyloSampleState,
): { alignment: string[]; logProb: Real } {
    const {
        lenA, lenB, seqA, seqB, alphabet,
        logTA, logTB, logEqm, logEmitMM, perK,
    } = state;
    if (perK.length === 0) {
        throw new Error('sampleAlignmentFromState: total log Z is -Infinity');
    }
    const idx = sampleCategoricalLog(rng, perK.map(p => p.logContrib));
    const { kTotal, F } = perK[idx];

    const endStates: Array<[Integer, Integer, Integer, Real]> = [];
    for (const sa of SMIDE_NONEND) {
        for (const sb of SMIDE_NONEND) {
            for (const phase of [0, 1]) {
                const cur = F[kTotal][lenA][lenB][sa][sb][phase];
                if (cur === -Infinity) continue;
                const trEnd = logTA[sa][E] + logTB[sb][E];
                if (!Number.isFinite(trEnd)) continue;
                endStates.push([sa, sb, phase, cur + trEnd]);
            }
        }
    }
    const ei = sampleCategoricalLog(rng, endStates.map(s => s[3]));
    let curState: [Integer, Integer, Integer] = [
        endStates[ei][0], endStates[ei][1], endStates[ei][2],
    ];
    let curK = kTotal, curI = lenA, curJ = lenB;

    const tokensReversed: string[] = [];
    while (curK > 0 || curI > 0 || curJ > 0
           || curState[0] !== S || curState[1] !== S) {
        const [sa, sb, phase] = curState;
        const preds: Array<{
            kPrev: Integer; iPrev: Integer; jPrev: Integer;
            saPrev: Integer; sbPrev: Integer; phasePrev: Integer;
            kind: 'A-ins' | 'B-ins' | 'sync';
            logWeight: Real;
        }> = [];

        if (sa === I && phase === 0 && curI > 0) {
            for (const saPrev of SMIDE_NONEND) {
                const fp = F[curK][curI - 1][curJ][saPrev][sb][0];
                if (fp === -Infinity) continue;
                const tr = logTA[saPrev][I];
                if (tr === -Infinity) continue;
                preds.push({
                    kPrev: curK, iPrev: curI - 1, jPrev: curJ,
                    saPrev, sbPrev: sb, phasePrev: 0,
                    kind: 'A-ins',
                    logWeight: fp + tr + logEqm[seqA[curI - 1]],
                });
            }
        }
        if (sb === I && phase === 1 && curJ > 0) {
            for (const sbPrev of SMIDE_NONEND) {
                for (const phasePrev of [0, 1]) {
                    const fp = F[curK][curI][curJ - 1][sa][sbPrev][phasePrev];
                    if (fp === -Infinity) continue;
                    const tr = logTB[sbPrev][I];
                    if (tr === -Infinity) continue;
                    preds.push({
                        kPrev: curK, iPrev: curI, jPrev: curJ - 1,
                        saPrev: sa, sbPrev, phasePrev,
                        kind: 'B-ins',
                        logWeight: fp + tr + logEqm[seqB[curJ - 1]],
                    });
                }
            }
        }
        if (curK > 0 && phase === 0
            && (sa === M || sa === D) && (sb === M || sb === D)) {
            const di = sa === M ? 1 : 0;
            const dj = sb === M ? 1 : 0;
            const iPrev = curI - di;
            const jPrev = curJ - dj;
            if (iPrev >= 0 && jPrev >= 0) {
                let logEmit: Real;
                if (sa === M && sb === M) logEmit = logEmitMM[iPrev][jPrev];
                else if (sa === M) logEmit = logEqm[seqA[iPrev]];
                else if (sb === M) logEmit = logEqm[seqB[jPrev]];
                else logEmit = 0;
                if (Number.isFinite(logEmit)) {
                    for (const saPrev of SMIDE_NONEND) {
                        const trA = logTA[saPrev][sa];
                        if (trA === -Infinity) continue;
                        for (const sbPrev of SMIDE_NONEND) {
                            const trB = logTB[sbPrev][sb];
                            if (trB === -Infinity) continue;
                            for (const phasePrev of [0, 1]) {
                                const fp = F[curK - 1][iPrev][jPrev]
                                    [saPrev][sbPrev][phasePrev];
                                if (fp === -Infinity) continue;
                                preds.push({
                                    kPrev: curK - 1, iPrev, jPrev,
                                    saPrev, sbPrev, phasePrev,
                                    kind: 'sync',
                                    logWeight: fp + trA + trB + logEmit,
                                });
                            }
                        }
                    }
                }
            }
        }

        if (preds.length === 0) {
            throw new Error(
                `traceback stuck at (k=${curK}, i=${curI}, j=${curJ}, `
                + `sa=${sa}, sb=${sb}, phase=${phase})`,
            );
        }
        const choice = preds[sampleCategoricalLog(
            rng, preds.map(p => p.logWeight),
        )];

        if (choice.kind === 'A-ins') {
            tokensReversed.push(`${alphabet[seqA[choice.iPrev]]}:`);
        } else if (choice.kind === 'B-ins') {
            tokensReversed.push(`:${alphabet[seqB[choice.jPrev]]}`);
        } else {
            const di = sa === M ? 1 : 0;
            const dj = sb === M ? 1 : 0;
            const yA = di === 1 ? alphabet[seqA[choice.iPrev]] : '';
            const yB = dj === 1 ? alphabet[seqB[choice.jPrev]] : '';
            if (yA !== '' || yB !== '') {
                tokensReversed.push(`${yA}:${yB}`);
            }
        }

        curK = choice.kPrev;
        curI = choice.iPrev;
        curJ = choice.jPrev;
        curState = [choice.saPrev, choice.sbPrev, choice.phasePrev];
    }

    const alignment = tokensReversed.reverse();
    const logProb = perK[idx].logContrib
        - Util.logSumExp(perK.map(p => p.logContrib));
    return { alignment, logProb };
}
