/**
 * Rescaled probability-space SMIDE Forward — the fast counterpart of the log-space
 * {@link SmideForwardMatrix}.  The log-space DP spends ~36 transcendental (exp/ln) ops per cell
 * (a per-cell `logSumExp` over the alphabet for the match emission + 3× `logSumExp(&[4])` for the
 * M/I/D recurrence) — ~110 ns/cell, the dominant cost of an alignment move
 * (doc/findings/kernel-perf-profile-2026-07-13.md).  This runs the SAME recurrence in LINEAR
 * probability space: the profiles are exponentiated ONCE, so the per-cell match emission is a plain
 * dot product and the M/I/D recurrence is mul-add — ZERO per-cell transcendentals — with a per-row
 * rescale (a running `logScale`) for numerical range.  Result matches `getLogForward()` to ~1e-12.
 *
 * This is the TypeScript REFERENCE for the probspace kernels; the Rust/WASM + WGSL ports match it.
 */
import { Real, Util, logSumExp, RandomNumberGenerator } from './mathutil';
import { LogProfile } from './felsenstein';
import { AlignmentEnvelope } from './envelope';
import { SmidePairHMM, SmideStateIndex, smideTraceback } from './smide';
import { StatePath } from './hmm';

const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD;
const S = SmideStateIndex.SmideStateS, E = SmideStateIndex.SmideStateE;

/**
 * Assert the envelope is a FULL cover ([0,Lx]×[0,Ly]) — checked ONCE via `coordBounds`, so the DP hot
 * loop is just plain integer bounds (`i>0`, `j>0`) with NO per-cell `visits()` call and NO closure.
 * These two forwards are the FULL-envelope kernels; a genuinely banded / local envelope is the
 * `buildProbspaceForwardMatrixEnveloped` path (below), which gates each cell on `env.visits()`.
 */
function requireFullEnvelope(env: AlignmentEnvelope, Lx: number, Ly: number): void {
    const cb = env.coordBounds;
    let ok = cb !== undefined && cb.xbegin.length > Ly && cb.xend.length > Ly;
    if (ok) for (let j = 0; j <= Ly; j++) if (cb!.xbegin[j] !== 0 || cb!.xend[j] !== Lx + 1) { ok = false; break; }
    if (!ok) throw new Error('smideProbspaceLogForward{,Linear} is FULL-envelope only; use buildProbspaceForwardMatrixEnveloped for a banded/local envelope');
}

/** Preprocessing shared with the log-space Forward — identical math (log-space precompute, exp'd once
 *  for the DP).  Returns the exponentiated transition matrix + emission tables + the path-independent
 *  del/ins totals (added to the internal forward, exactly as {@link SmideForwardMatrix.getLogForward}). */
export function smideProbspacePrep(hmm: SmidePairHMM, x: LogProfile, y: LogProfile): {
    trans: number[][]; pxOdds: number[][]; py: number[][]; exd: number[]; eyi: number[];
    logDelTotal: Real; logInsTotal: Real;
} {
    const A = hmm.getAlphabet().length;
    const bs = hmm.getSubBlockSize();
    const logTrans = hmm.getLogTransitionMatrix();
    const subLogBlocks = hmm.getSubLogBlocks();
    const logEmit = hmm.getLogEmissionFunction();
    const logIns = new Array<Real>(A), logDel = new Array<Real>(A);
    for (let i = 0; i < A; i++) { logIns[i] = logEmit(I, null, i); logDel[i] = logEmit(D, i, null); }

    const logExD = x.map(xi => logSumExp(xi.map((xik, k) => xik + logDel[k])));
    const logEyI = y.map(yj => logSumExp(yj.map((yjk, k) => yjk + logIns[k])));
    const logDelTotal = logExD.reduce((s, v) => s + v, 0);
    const logInsTotal = logEyI.reduce((s, v) => s + v, 0);
    // xOdds[i][k] = log Σ_{κ in k's class} x[i][κ] + subLogBlocks[blk][κ_local][k_local]
    const logXOdds = x.map(xi => Array.from({ length: A }, (_, k) => {
        const blk = Math.floor(k / bs), off = blk * bs, kl = k - off, bm = subLogBlocks[blk];
        const terms: Real[] = [];
        for (let a = 0; a < bs; a++) terms.push(xi[off + a] + bm[a][kl]);
        return logSumExp(terms);
    }));

    // exponentiate for the linear-space DP
    const trans = logTrans.map(row => row.map(v => Util.exp(v)));
    const pxOdds = logXOdds.map(r => r.map(Util.exp));
    const py = y.map(r => r.map(Util.exp));
    const exd = logExD.map(Util.exp);
    const eyi = logEyI.map(Util.exp);
    return { trans, pxOdds, py, exd, eyi, logDelTotal, logInsTotal };
}

/** The retained rescaled-probspace full Forward matrix + its per-row cumulative log-scale, shared by the
 *  result-only {@link smideProbspaceLogForward} and the {@link smideProbspaceForwardMatrixTraceback} walk.
 *  `F[i][j]` = `[pM, pI, pD]` in linear probability space, scaled by `exp(cumScale[i])`; `logForwardInternal`
 *  is the odds-convention absorbing Forward (the `SmideForwardMatrix.logForward` / internal `getLogF(Lx,Ly,E)`
 *  — WITHOUT the del/ins totals).  FULL-envelope only. */
export interface ProbspaceForwardMatrix {
    F: number[][][]; cumScale: number[]; logForwardInternal: Real; logDelTotal: Real; logInsTotal: Real;
}

export function buildProbspaceForwardMatrix(hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope): ProbspaceForwardMatrix {
    const Lx = x.length, Ly = y.length;
    const { trans, pxOdds, py, exd, eyi, logDelTotal, logInsTotal } = smideProbspacePrep(hmm, x, y);
    const A = hmm.getAlphabet().length;
    requireFullEnvelope(envelope, Lx, Ly);

    // F[i][j] = [pM, pI, pD] in linear space, scaled by exp(cumScale[i]).
    const F: number[][][] = Array.from({ length: Lx + 1 }, () =>
        Array.from({ length: Ly + 1 }, () => [0, 0, 0]));
    const cumScale = new Array<number>(Lx + 1).fill(0);

    for (let i = 0; i <= Lx; i++) {
        const prevScale = i > 0 ? cumScale[i - 1] : 0;
        // The Start terms S→{M,I,D} are raw probs (scale 0); the rest of row i is built in the incoming
        // frame `exp(prevScale)` (M/D read row i-1 at that scale), so bring Start into that frame.
        const startF = Util.exp(-prevScale);
        let rowMax = 0;
        for (let j = 0; j <= Ly; j++) {
            const cell = F[i][j];
            // Match
            if (i > 0 && j > 0) {
                let emit = 0; const pxo = pxOdds[i - 1], pyj = py[j - 1];
                for (let k = 0; k < A; k++) emit += pxo[k] * pyj[k];
                const matchEmit = emit / (exd[i - 1] * eyi[j - 1]);
                const p = F[i - 1][j - 1];
                let prev = (i === 1 && j === 1) ? trans[S][M] * startF : 0;
                prev += p[0] * trans[M][M] + p[1] * trans[I][M] + p[2] * trans[D][M];
                cell[0] = prev * matchEmit;
            }
            // Insert
            if (j > 0) {
                const p = F[i][j - 1];
                let prev = (i === 0 && j === 1) ? trans[S][I] * startF : 0;
                prev += p[0] * trans[M][I] + p[1] * trans[I][I] + p[2] * trans[D][I];
                cell[1] = prev;
            }
            // Delete
            if (i > 0) {
                const p = F[i - 1][j];
                let prev = (i === 1 && j === 0) ? trans[S][D] * startF : 0;
                prev += p[0] * trans[M][D] + p[1] * trans[I][D] + p[2] * trans[D][D];
                cell[2] = prev;
            }
            if (cell[0] > rowMax) rowMax = cell[0];
            if (cell[1] > rowMax) rowMax = cell[1];
            if (cell[2] > rowMax) rowMax = cell[2];
        }
        // Rescale row i by its max (keeps values O(1)); accumulate the log-scale.
        if (rowMax > 0 && Number.isFinite(rowMax)) {
            const inv = 1 / rowMax;
            for (let j = 0; j <= Ly; j++) { const c = F[i][j]; c[0] *= inv; c[1] *= inv; c[2] *= inv; }
            cumScale[i] = prevScale + Util.log(rowMax);
        } else {
            cumScale[i] = prevScale;   // empty row
        }
    }

    // Final E: log Σ_s F[Lx][Ly][s]·trans[s][E] + cumScale[Lx]  (+ empty-empty S→E shortcut).
    const end = F[Lx][Ly];
    let eSum = end[0] * trans[M][E] + end[1] * trans[I][E] + end[2] * trans[D][E];
    let logForwardInternal: Real;
    if (Lx === 0 && Ly === 0) {
        // cumScale[0] = 0; the S→E shortcut is unscaled.
        eSum += trans[S][E];
        logForwardInternal = Util.log(eSum) + cumScale[Lx];
    } else {
        logForwardInternal = eSum > 0 ? Util.log(eSum) + cumScale[Lx] : -Infinity;
    }
    return { F, cumScale, logForwardInternal, logDelTotal, logInsTotal };
}

/**
 * ENVELOPE-AWARE rescaled-probspace full Forward matrix — the transcendental-free counterpart of the
 * log-space {@link SmideForwardMatrix} for a NON-FULL envelope (banded / local / minimal-realign).
 * Mirrors `SmideForwardMatrix`'s DP EXACTLY: outer `i`, inner `j`, each state gated on the CANONICAL
 * `envelope.visits(i,j,state)` predicate (so it reproduces ANY envelope — full, banded, local, or a
 * disconnected minimal-realign band — bit-for-bit vs the log matrix), with the SAME odds-ratio match
 * emission and a per-row rescale.  Unvisited cells stay 0 (= `−∞` log).  Retains `F` + `cumScale` so a
 * caller can read `getLogF(i,j,s) = log(F[i][j][s]) + cumScale[i]` for the {@link smideTraceback} walk.
 *
 * The full-envelope {@link buildProbspaceForwardMatrix} is the faster path (plain integer bounds, no
 * per-cell `visits()`); this one pays the `visits()` predicate exactly as `SmideForwardMatrix` does —
 * the win over the log kernel is dropping the ~36 transcendentals/cell, not the envelope test.
 */
export function buildProbspaceForwardMatrixEnveloped(hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope): ProbspaceForwardMatrix {
    const Lx = x.length, Ly = y.length;
    const { trans, pxOdds, py, exd, eyi, logDelTotal, logInsTotal } = smideProbspacePrep(hmm, x, y);
    const A = hmm.getAlphabet().length;
    const vis = envelope.visits;

    const F: number[][][] = Array.from({ length: Lx + 1 }, () =>
        Array.from({ length: Ly + 1 }, () => [0, 0, 0]));
    const cumScale = new Array<number>(Lx + 1).fill(0);

    for (let i = 0; i <= Lx; i++) {
        const prevScale = i > 0 ? cumScale[i - 1] : 0;
        const startF = Util.exp(-prevScale);
        let rowMax = 0;
        for (let j = 0; j <= Ly; j++) {
            const cell = F[i][j];
            // Match
            if (i > 0 && j > 0 && vis(i, j, M)) {
                let emit = 0; const pxo = pxOdds[i - 1], pyj = py[j - 1];
                for (let k = 0; k < A; k++) emit += pxo[k] * pyj[k];
                const matchEmit = emit / (exd[i - 1] * eyi[j - 1]);
                const p = F[i - 1][j - 1];
                let prev = (i === 1 && j === 1) ? trans[S][M] * startF : 0;
                prev += p[0] * trans[M][M] + p[1] * trans[I][M] + p[2] * trans[D][M];
                cell[0] = prev * matchEmit;
            }
            // Insert
            if (j > 0 && vis(i, j, I)) {
                const p = F[i][j - 1];
                let prev = (i === 0 && j === 1) ? trans[S][I] * startF : 0;
                prev += p[0] * trans[M][I] + p[1] * trans[I][I] + p[2] * trans[D][I];
                cell[1] = prev;
            }
            // Delete
            if (i > 0 && vis(i, j, D)) {
                const p = F[i - 1][j];
                let prev = (i === 1 && j === 0) ? trans[S][D] * startF : 0;
                prev += p[0] * trans[M][D] + p[1] * trans[I][D] + p[2] * trans[D][D];
                cell[2] = prev;
            }
            if (cell[0] > rowMax) rowMax = cell[0];
            if (cell[1] > rowMax) rowMax = cell[1];
            if (cell[2] > rowMax) rowMax = cell[2];
        }
        if (rowMax > 0 && Number.isFinite(rowMax)) {
            const inv = 1 / rowMax;
            for (let j = 0; j <= Ly; j++) { const c = F[i][j]; c[0] *= inv; c[1] *= inv; c[2] *= inv; }
            cumScale[i] = prevScale + Util.log(rowMax);
        } else {
            cumScale[i] = prevScale;
        }
    }

    const end = F[Lx][Ly];
    let eSum = end[0] * trans[M][E] + end[1] * trans[I][E] + end[2] * trans[D][E];
    let logForwardInternal: Real;
    if (Lx === 0 && Ly === 0) {
        eSum += trans[S][E];
        logForwardInternal = Util.log(eSum) + cumScale[Lx];
    } else {
        logForwardInternal = eSum > 0 ? Util.log(eSum) + cumScale[Lx] : -Infinity;
    }
    return { F, cumScale, logForwardInternal, logDelTotal, logInsTotal };
}

/**
 * Full log-Forward (= {@link SmideForwardMatrix.getLogForward}) via a rescaled probability-space DP.
 * Stores the whole (Lx+1)×(Ly+1)×3 matrix in linear space with a per-row scale (`cumScale[i]` = the
 * cumulative log of the row-max divisors applied through row i).  Matches the log-space value to ~1e-12.
 */
export function smideProbspaceLogForward(hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope): Real {
    const m = buildProbspaceForwardMatrix(hmm, x, y, envelope);
    return m.logForwardInternal + m.logDelTotal + m.logInsTotal;
}

/**
 * Full-matrix rescaled-probspace stochastic traceback — the fast, DB-grade counterpart of
 * {@link SmideForwardMatrix.traceback} (budget `Infinity`), NOT the D&C linear-space
 * {@link smideProbspaceForwardTraceback}.  It reuses the SAME log-space walk {@link smideTraceback} with a
 * `getLogF` closure that reads `log(F[i][j][s]) + cumScale[i]` off the retained probspace matrix, so the
 * control flow and RNG-draw order are IDENTICAL to the log full-matrix traceback: for the same seeded rng
 * it samples the identical path (the per-cell Forward masses agree to ~1e-13, so the categorical draws
 * coincide) and reports the same odds-convention conditional logProb to ~1e-13.  FULL-envelope only.
 *
 * This is the drop-in for the DEFAULT (`forwardMemoryBudget = Infinity`) production traceback — the
 * materialised-matrix walk — whereas {@link smideProbspaceForwardTraceback} is the finite-budget
 * linear-space (divide-and-conquer) sampler with a different cut/rng structure.
 */
export function smideProbspaceForwardMatrixTraceback(
    hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope, rng: RandomNumberGenerator,
): { path: StatePath; logProb: Real } {
    const { F, cumScale } = buildProbspaceForwardMatrix(hmm, x, y, envelope);
    const logTrans = hmm.getLogTransitionMatrix();
    // Odds-convention internal Forward at cell (i,j,state), read off the retained probspace matrix.
    // smideTraceback only queries M/I/D predecessors (S is special-cased at the origin; E is the walk
    // start), so the closure need only serve those three states.  F index: M→0, I→1, D→2 (state−1).
    const getLogF = (i: number, j: number, state: SmideStateIndex): Real => {
        const p = F[i][j][state - 1];
        return p > 0 ? Util.log(p) + cumScale[i] : -Infinity;
    };
    return smideTraceback(x.length, y.length, getLogF, logTrans, rng);
}

/**
 * Linear-space (O(Ly) memory) rescaled-probspace log-Forward — the fast counterpart of the log-space
 * {@link forwardLikelihoodLinearSpace}.  Two rolling rows in linear probability space, per-row rescale.
 * `opts.internal` returns the odds-convention internal Forward (without the del/ins totals), matching
 * `forwardLikelihoodLinearSpace(...,{internal:true})`.  Matches the log-space value to ~machine precision.
 */
export function smideProbspaceLogForwardLinear(hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope, opts?: { internal?: boolean }): Real {
    const Lx = x.length, Ly = y.length;
    const { trans, pxOdds, py, exd, eyi, logDelTotal, logInsTotal } = smideProbspacePrep(hmm, x, y);
    const A = hmm.getAlphabet().length;
    requireFullEnvelope(envelope, Lx, Ly);

    const newRow = (): number[][] => Array.from({ length: Ly + 1 }, () => [0, 0, 0]);
    let prev = newRow(), cur = newRow();
    let cumScale = 0;   // scale of `prev` (row i-1)

    for (let i = 0; i <= Lx; i++) {
        for (let j = 0; j <= Ly; j++) { cur[j][0] = 0; cur[j][1] = 0; cur[j][2] = 0; }
        const prevScale = i > 0 ? cumScale : 0;
        const startF = Util.exp(-prevScale);   // bring the scale-0 Start terms into the incoming frame
        let rowMax = 0;
        for (let j = 0; j <= Ly; j++) {
            const cell = cur[j];
            if (i > 0 && j > 0) {
                let emit = 0; const pxo = pxOdds[i - 1], pyj = py[j - 1];
                for (let k = 0; k < A; k++) emit += pxo[k] * pyj[k];
                const matchEmit = emit / (exd[i - 1] * eyi[j - 1]);
                const p = prev[j - 1];
                let s = (i === 1 && j === 1) ? trans[S][M] * startF : 0;
                s += p[0] * trans[M][M] + p[1] * trans[I][M] + p[2] * trans[D][M];
                cell[0] = s * matchEmit;
            }
            if (i > 0) {
                const p = prev[j];
                let s = (i === 1 && j === 0) ? trans[S][D] * startF : 0;
                s += p[0] * trans[M][D] + p[1] * trans[I][D] + p[2] * trans[D][D];
                cell[2] = s;
            }
            if (j > 0) {
                const p = cur[j - 1];
                let s = (i === 0 && j === 1) ? trans[S][I] * startF : 0;
                s += p[0] * trans[M][I] + p[1] * trans[I][I] + p[2] * trans[D][I];
                cell[1] = s;
            }
            if (cell[0] > rowMax) rowMax = cell[0];
            if (cell[1] > rowMax) rowMax = cell[1];
            if (cell[2] > rowMax) rowMax = cell[2];
        }
        if (rowMax > 0 && Number.isFinite(rowMax)) {
            const inv = 1 / rowMax;
            for (let j = 0; j <= Ly; j++) { const c = cur[j]; c[0] *= inv; c[1] *= inv; c[2] *= inv; }
            cumScale = prevScale + Util.log(rowMax);
        } else {
            cumScale = prevScale;
        }
        const t = prev; prev = cur; cur = t;   // `prev` now holds row i (scale cumScale)
    }

    const end = prev[Ly];
    let eSum = end[0] * trans[M][E] + end[1] * trans[I][E] + end[2] * trans[D][E];
    let logForwardInternal: Real;
    if (Lx === 0 && Ly === 0) { eSum += trans[S][E]; logForwardInternal = Util.log(eSum) + cumScale; }
    else logForwardInternal = eSum > 0 ? Util.log(eSum) + cumScale : -Infinity;
    return opts?.internal ? logForwardInternal : logForwardInternal + logDelTotal + logInsTotal;
}
