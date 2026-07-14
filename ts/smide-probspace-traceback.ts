/**
 * Rescaled probability-space SMIDE Forward TRACEBACK — the fast counterpart of the LOG-SPACE
 * linear-space divide-and-conquer traceback ({@link smideForwardTracebackLinearSpace} in
 * `smide.ts`).  This is the *alignment SAMPLING* path (draw a state path from the exact
 * conditional posterior), NOT just a marginal Forward, so it is DETAILED-BALANCE-CRITICAL.
 *
 * The log-space traceback spends a per-cell `logSumExp` over the alphabet for the match
 * emission plus 3× `logSumExp(&[≤4])` for the M/I/D recurrence in every strip/subrect DP —
 * ~36 transcendental ops per cell.  This runs the IDENTICAL Hirschberg M/D-cut divide-and-conquer
 * with the SAME control flow, the SAME cut schedule, and the SAME rng-draw ORDER, but swaps the
 * strip/subrect DP arithmetic to rescaled probability space: the transition matrix + emission
 * tables are exponentiated ONCE, so the per-cell match emission is a plain dot product and the
 * M/I/D recurrence is mul-add — ZERO per-cell transcendentals — with a per-ROW rescale (a running
 * `logScale`) for numerical range.
 *
 * WHY THIS IS DETAILED-BALANCE SAFE.  Every stochastic choice in the traceback draws
 * PROPORTIONAL to a mass RATIO:
 *   - the cut cell (row `cut`, column `j`, state s∈{M,D}) is drawn ∝ Fr[j][s]·Rr[j][s] over all
 *     candidate (j,s) — Fr and Rr are each a SINGLE strip row at one global scale, so the ratio
 *     is invariant under that scale;
 *   - each base-case backward step draws the predecessor state p ∝ F[cell][p]·t[p][k] over p at
 *     ONE fixed predecessor cell — the three states of a cell share a scale, so the ratio is
 *     invariant.
 * A per-strip rescaling therefore leaves every choice probability, and the accumulated logProb,
 * UNCHANGED (to float precision).  Consequently, for the SAME rng seed the probspace traceback
 * makes the identical sequence of choices, samples the IDENTICAL path, and reports the same
 * logProb (~1e-10) as the log-space version.  That seed-for-seed identity is the strict gate.
 *
 * HOT-LOOP DISCIPLINE (mirrors the probspace Forward kernels):
 *   - NO per-cell `envelope.visits()`.  PER-LANE contiguous `[lo,hi)` row bounds per column are
 *     derived ONCE (by scanning `visits` at ctx-build time — the same one-off cost as the `xOdds`
 *     precompute) and used in the hot loop as plain integer comparisons.  A full envelope reduces
 *     to `0..Lx` bounds.  (Per-LANE bounds — not one shared band — are load-bearing: under the
 *     longer-on-rows transpose the I and D lanes SWAP their band/staircase roles.)
 *   - NO per-cell heap allocation.  Rolling rows / scratch are allocated once per strip and reused.
 *   - NO per-cell `logSumExp`.  The match emission is a probspace dot product; the recurrence is
 *     mul-add.  The log is taken only at the (rare) cut/base choice steps, on ratios.
 */
import { Integer, Real, Util, RandomNumberGenerator, logSumExp } from './mathutil';
import { LogProfile } from './felsenstein';
import { AlignmentEnvelope } from './envelope';
import { StatePath } from './hmm';
import {
    SmidePairHMM, SmideStateIndex, SmideStatePath,
    TransposeSmideStatePath, NoTracebackPathError, transposeSmideHMM,
} from './smide';
import { smideProbspacePrep } from './smide-probspace';

const _S = SmideStateIndex.SmideStateS, _M = SmideStateIndex.SmideStateM,
      _I = SmideStateIndex.SmideStateI, _D = SmideStateIndex.SmideStateD,
      _E = SmideStateIndex.SmideStateE;

/**
 * Probspace analogue of `SmideLinSpaceCtx`: the transition matrix + emission tables are
 * exponentiated ONCE (via the shared {@link smideProbspacePrep}), and the band bounds are read
 * ONCE from the envelope.  `matchEmit(i,j)` is the probspace odds-ratio match emission at
 * (i+1,j+1): `(Σ_k pxOdds[i][k]·py[j][k]) / (exd[i]·eyi[j])` — a plain dot product, no logSumExp.
 */
interface ProbCtx {
    Lx: Integer; Ly: Integer;
    trans: number[][];      // exponentiated transition matrix
    logTrans: number[][];   // log transition matrix (for the rare cut/base selection steps)
    pxOdds: number[][];     // Lx × A (exp'd)
    py: number[][];         // Ly × A (exp'd)
    exd: number[];          // Lx (exp'd)
    eyi: number[];          // Ly (exp'd)
    A: Integer;
    // PER-LANE, per-column half-open row bounds: lane s ∈ {M,I,D} is visitable at (i,j) iff
    //   loS[j] <= i < hiS[j].
    // Derived ONCE from `env.visits` at ctx-build time (so it reproduces ANY envelope EXACTLY —
    // full, banded, or transposed — including the transposed case where the I and D lanes SWAP
    // their band/staircase roles, which a single (begin,end,reach) coordBounds triple cannot
    // express).  The DP hot loop then uses plain integer comparisons — NO per-cell `visits()`.
    loM: Integer[]; hiM: Integer[];
    loI: Integer[]; hiI: Integer[];
    loD: Integer[]; hiD: Integer[];
}

function makeProbCtx(hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope): ProbCtx {
    const { trans, pxOdds, py, exd, eyi } = smideProbspacePrep(hmm, x, y);
    const A = hmm.getAlphabet().length;
    const Lx = x.length, Ly = y.length;
    const logTrans = hmm.getLogTransitionMatrix();
    const vis = envelope.visits;
    // Compute per-lane contiguous [lo,hi) row bounds per column j by scanning `visits` once.  This
    // is O(Lx·Ly) at build time (the same one-off cost as the `xOdds` precompute), NOT in the DP
    // hot loop.  A contiguity assertion guards the in-scope (full/banded) envelopes; a genuinely
    // DISCONNECTED band (minimal-realign) would violate it and is out of this kernel's scope.
    const loM = new Array<number>(Ly + 1), hiM = new Array<number>(Ly + 1);
    const loI = new Array<number>(Ly + 1), hiI = new Array<number>(Ly + 1);
    const loD = new Array<number>(Ly + 1), hiD = new Array<number>(Ly + 1);
    const scanLane = (s: SmideStateIndex, lo: number[], hi: number[]) => {
        for (let j = 0; j <= Ly; j++) {
            let a = -1, b = -1, gap = false, hole = false;
            for (let i = 0; i <= Lx; i++) {
                if (vis(i, j, s)) { if (a < 0) a = i; else if (gap) hole = true; b = i; }
                else if (a >= 0) gap = true;   // a non-visitable cell AFTER the band started
            }
            if (hole) throw new Error(`smideProbspaceForwardTraceback: non-contiguous envelope column (lane ${s}, col ${j}) is unsupported (minimal-realign/disconnected band)`);
            if (a < 0) { lo[j] = 0; hi[j] = 0; } else { lo[j] = a; hi[j] = b + 1; }
        }
    };
    scanLane(_M, loM, hiM);
    scanLane(_I, loI, hiI);
    scanLane(_D, loD, hiD);
    return { Lx, Ly, trans, logTrans, pxOdds, py, exd, eyi, A, loM, hiM, loI, hiI, loD, hiD };
}

/** Probspace odds-ratio match emission at (i+1,j+1) — the dot product, no transcendentals. */
function matchEmitProb(c: ProbCtx, i: Integer, j: Integer): number {
    const pxo = c.pxOdds[i], pyj = c.py[j];
    let emit = 0;
    for (let k = 0; k < c.A; k++) emit += pxo[k] * pyj[k];
    return emit / (c.exd[i] * c.eyi[j]);
}

// Per-lane cell visitability via the precomputed contiguous [lo,hi) column bounds — plain integer
// comparisons, NO per-cell `visits()` closure.  Reproduces `env.visits(i,j,s)` exactly.
function visM(c: ProbCtx, i: Integer, j: Integer): boolean { return j >= 0 && j <= c.Ly && i >= c.loM[j] && i < c.hiM[j]; }
function visI(c: ProbCtx, i: Integer, j: Integer): boolean { return j >= 0 && j <= c.Ly && i >= c.loI[j] && i < c.hiI[j]; }
function visD(c: ProbCtx, i: Integer, j: Integer): boolean { return j >= 0 && j <= c.Ly && i >= c.loD[j] && i < c.hiD[j]; }

// ---------------------------------------------------------------------------
// Forward subrect (base case) — full (i1-i0+1)×(j1-j0+1) probspace matrix, per-row rescale.
// Returns { F, cellScale } where F[ri][rj] = [pM, pI, pD] in the frame exp(cellScale[ri]).
// The seed cell (i0,j0,s0) carries mass 1 (no re-emission).  Mirrors smideForwardSubrect but
// probspace; a per-ROW scale keeps the three states of any single cell in ONE frame (so the
// backward ratio over a cell's states is scale-invariant).
// ---------------------------------------------------------------------------
interface ProbSubrect { F: number[][][]; rowScale: number[]; }

function probForwardSubrect(c: ProbCtx, i0: Integer, j0: Integer, s0: SmideStateIndex, i1: Integer, j1: Integer): ProbSubrect {
    const nR = i1 - i0 + 1, nC = j1 - j0 + 1;
    const trans = c.trans;
    const F: number[][][] = Array.from({ length: nR }, () => Array.from({ length: nC }, () => [0, 0, 0]));
    const rowScale = new Array<number>(nR).fill(0);
    for (let i = i0; i <= i1; i++) {
        const ri = i - i0;
        const prevScale = ri > 0 ? rowScale[ri - 1] : 0;   // scale of row ri-1 (M/D read it)
        // Start-term seeds are raw probs at scale 0; bring them into the incoming frame.
        const startF = Util.exp(-prevScale);
        let rowMax = 0;
        for (let j = j0; j <= j1; j++) {
            const rj = j - j0;
            const cell = F[ri][rj];
            // Match: reads (i-1,j-1) [previous row, at prevScale]
            if (i > i0 && j > j0 && visM(c, i, j)) {
                const p = F[ri - 1][rj - 1];
                let s = (s0 === _S && i === i0 + 1 && j === j0 + 1) ? trans[_S][_M] * startF : 0;
                s += p[_M - 1] * trans[_M][_M] + p[_I - 1] * trans[_I][_M] + p[_D - 1] * trans[_D][_M];
                cell[_M - 1] = s * matchEmitProb(c, i - 1, j - 1);
            }
            // Delete: reads (i-1,j) [previous row, at prevScale]
            if (i > i0 && visD(c, i, j)) {
                const p = F[ri - 1][rj];
                let s = (s0 === _S && i === i0 + 1 && j === j0) ? trans[_S][_D] * startF : 0;
                s += p[_M - 1] * trans[_M][_D] + p[_I - 1] * trans[_I][_D] + p[_D - 1] * trans[_D][_D];
                cell[_D - 1] = s;
            }
            // Insert: reads (i,j-1) [SAME row, at THIS row's building frame = prevScale before rescale]
            if (j > j0 && visI(c, i, j)) {
                const p = F[ri][rj - 1];
                let s = (s0 === _S && i === i0 && j === j0 + 1) ? trans[_S][_I] * startF : 0;
                s += p[_M - 1] * trans[_M][_I] + p[_I - 1] * trans[_I][_I] + p[_D - 1] * trans[_D][_I];
                cell[_I - 1] = s;
            }
            // Seed mass at (i0,j0) if s0 ∈ {M,D} (added on top, like the log-space `logSumExp([...,0])`).
            if (i === i0 && j === j0 && s0 !== _S) cell[s0 - 1] += 1;
            if (cell[0] > rowMax) rowMax = cell[0];
            if (cell[1] > rowMax) rowMax = cell[1];
            if (cell[2] > rowMax) rowMax = cell[2];
        }
        // NOTE: the same-row Insert read above uses the SAME (unscaled-this-row) frame as it is
        // written, so I within a row is self-consistent before the row rescale.  The Start seed
        // for I at (i0,j0+1) is brought into `prevScale` via startF, matching M/D.  Rescale the
        // whole row (all three states) by its max so every cell of row ri shares one frame.
        if (rowMax > 0 && Number.isFinite(rowMax)) {
            const inv = 1 / rowMax;
            for (let rj = 0; rj < nC; rj++) { const cc = F[ri][rj]; cc[0] *= inv; cc[1] *= inv; cc[2] *= inv; }
            rowScale[ri] = prevScale + Util.log(rowMax);
        } else {
            rowScale[ri] = prevScale;
        }
    }
    return { F, rowScale };
}

// ---------------------------------------------------------------------------
// Forward strip — rolling two rows, returns row iCut as [rj] = [pM,pI,pD], all at ONE global
// scale `scale` (so the cut ratio F·R is scale-invariant).  Mirrors smideForwardStripLastRow.
// ---------------------------------------------------------------------------
interface ProbStrip { row: number[][]; scale: number; }

function probForwardStripLastRow(c: ProbCtx, i0: Integer, j0: Integer, s0: SmideStateIndex, iCut: Integer, j1: Integer): ProbStrip {
    const trans = c.trans, Cn = j1 - j0 + 1;
    const mk = (): number[][] => Array.from({ length: Cn }, () => [0, 0, 0]);
    let prev = mk(), cur = mk();
    let scale = 0;   // scale of `prev` (previous row)
    for (let i = i0; i <= iCut; i++) {
        for (let rj = 0; rj < Cn; rj++) { cur[rj][0] = 0; cur[rj][1] = 0; cur[rj][2] = 0; }
        const prevScale = i > i0 ? scale : 0;
        const startF = Util.exp(-prevScale);
        let rowMax = 0;
        for (let j = j0; j <= j1; j++) {
            const rj = j - j0;
            const cell = cur[rj];
            if (i > i0 && j > j0 && visM(c, i, j)) {
                const p = prev[rj - 1];
                let s = (s0 === _S && i === i0 + 1 && j === j0 + 1) ? trans[_S][_M] * startF : 0;
                s += p[_M - 1] * trans[_M][_M] + p[_I - 1] * trans[_I][_M] + p[_D - 1] * trans[_D][_M];
                cell[_M - 1] = s * matchEmitProb(c, i - 1, j - 1);
            }
            if (i > i0 && visD(c, i, j)) {
                const p = prev[rj];
                let s = (s0 === _S && i === i0 + 1 && j === j0) ? trans[_S][_D] * startF : 0;
                s += p[_M - 1] * trans[_M][_D] + p[_I - 1] * trans[_I][_D] + p[_D - 1] * trans[_D][_D];
                cell[_D - 1] = s;
            }
            if (j > j0 && visI(c, i, j)) {
                const p = cur[rj - 1];
                let s = (s0 === _S && i === i0 && j === j0 + 1) ? trans[_S][_I] * startF : 0;
                s += p[_M - 1] * trans[_M][_I] + p[_I - 1] * trans[_I][_I] + p[_D - 1] * trans[_D][_I];
                cell[_I - 1] = s;
            }
            if (i === i0 && j === j0 && s0 !== _S) cell[s0 - 1] += 1;
            if (cell[0] > rowMax) rowMax = cell[0];
            if (cell[1] > rowMax) rowMax = cell[1];
            if (cell[2] > rowMax) rowMax = cell[2];
        }
        if (rowMax > 0 && Number.isFinite(rowMax)) {
            const inv = 1 / rowMax;
            for (let rj = 0; rj < Cn; rj++) { const cc = cur[rj]; cc[0] *= inv; cc[1] *= inv; cc[2] *= inv; }
            scale = prevScale + Util.log(rowMax);
        } else {
            scale = prevScale;
        }
        const t = prev; prev = cur; cur = t;   // `prev` now holds row i at `scale`
    }
    return { row: prev, scale };
}

// ---------------------------------------------------------------------------
// Reverse strip — backward mass over [iCut,i1]×[j0,j1], seeded to end at s1@(i1,j1).  Rolling
// two rows; returns row iCut at ONE global scale.  Mirrors smideReverseStripLastRow.
// ---------------------------------------------------------------------------
function probReverseStripLastRow(c: ProbCtx, iCut: Integer, j0: Integer, i1: Integer, j1: Integer, s1: SmideStateIndex): ProbStrip {
    const trans = c.trans, Cn = j1 - j0 + 1;
    const mk = (): number[][] => Array.from({ length: Cn }, () => [0, 0, 0]);
    let next = mk(), cur = mk();
    let scale = 0;   // absolute scale of `next` (row i+1); the row values are true_mass·exp(-scale)
    // Build row i IN THE INCOMING FRAME of `next` (scale `nextScale`): the next-row M/D reads are
    // already in that frame (no factor); the raw seed/E terms (true scale 0) are brought into it
    // via `frameF = exp(-nextScale)` (a SMALL number → no overflow); the same-row I read comes from
    // `cur`, which is also being built in this incoming frame, so no factor.  After the row is
    // built we rescale by its max and fold log(max) into the absolute scale.
    const calc = (i: Integer, j: Integer, s: SmideStateIndex, curR: number[][], nextR: number[][], frameF: number): number => {
        const rj = j - j0;
        let acc = 0;
        if (s1 === _E && i === c.Lx && j === c.Ly) acc += trans[s][_E] * frameF;
        if (i === i1 && j === j1 && s === s1) acc += frameF;                             // seed mass (true scale 0)
        if (i < i1 && j < j1 && visM(c, i + 1, j + 1)) acc += trans[s][_M] * matchEmitProb(c, i, j) * nextR[rj + 1][_M - 1];
        if (j < j1 && visI(c, i, j + 1)) acc += trans[s][_I] * curR[rj + 1][_I - 1];     // same-row read (this frame)
        if (i < i1 && visD(c, i + 1, j)) acc += trans[s][_D] * nextR[rj][_D - 1];
        return acc;
    };
    for (let i = i1; i >= iCut; i--) {
        for (let rj = 0; rj < Cn; rj++) { cur[rj][0] = 0; cur[rj][1] = 0; cur[rj][2] = 0; }
        const nextScale = i < i1 ? scale : 0;
        const frameF = Util.exp(-nextScale);   // small; brings raw seed/E terms into `next`'s frame
        let rowMax = 0;
        // I depends on the SAME-row cell at (i,j+1) → iterate j high→low, like the log-space strip.
        for (let j = j1; j >= j0; j--) {
            const rj = j - j0;
            cur[rj][_M - 1] = calc(i, j, _M, cur, next, frameF);
            cur[rj][_I - 1] = calc(i, j, _I, cur, next, frameF);
            cur[rj][_D - 1] = calc(i, j, _D, cur, next, frameF);
            const cc = cur[rj];
            if (cc[0] > rowMax) rowMax = cc[0];
            if (cc[1] > rowMax) rowMax = cc[1];
            if (cc[2] > rowMax) rowMax = cc[2];
        }
        // Rescale row i by its max; its absolute scale is nextScale + log(max).
        if (rowMax > 0 && Number.isFinite(rowMax)) {
            const inv = 1 / rowMax;
            for (let rj = 0; rj < Cn; rj++) { const cc = cur[rj]; cc[0] *= inv; cc[1] *= inv; cc[2] *= inv; }
            scale = nextScale + Util.log(rowMax);
        } else {
            scale = nextScale;
        }
        const t = next; next = cur; cur = t;   // `next` now holds row i at `scale`
    }
    return { row: next, scale };
}

// ---------------------------------------------------------------------------
// Base-case backward SAMPLING (probspace).  Identical control flow + rng-draw order to
// smideBaseSubrectTraceback, but the predecessor masses are probspace F cells.  Every step draws
// p ∝ F[cell][p]·t[p][k] over p at ONE cell → the per-cell scale cancels → sampling law identical
// to log-space.  logProb accumulates log(prob_of_choice).
// ---------------------------------------------------------------------------
function probBaseSubrectTraceback(
    c: ProbCtx, i0: Integer, j0: Integer, s0: SmideStateIndex, i1: Integer, j1: Integer, s1: SmideStateIndex, rng: RandomNumberGenerator,
): { states: SmideStateIndex[], logProb: Real } {
    const { F, rowScale } = probForwardSubrect(c, i0, j0, s0, i1, j1);
    const logTrans = c.logTrans;
    const states: SmideStateIndex[] = [];
    let i = i1, j = j1, k: SmideStateIndex = s1; states.push(k);
    let logProb = 0;
    while (!(i === i0 && j === j0 && k === s0)) {
        const prevs: [SmideStateIndex, number, number][] =
            k === _M ? [[_M, -1, -1], [_I, -1, -1], [_D, -1, -1], [_S, -1, -1]] :
            k === _I ? [[_M, 0, -1], [_I, 0, -1], [_D, 0, -1], [_S, 0, -1]] :
            k === _D ? [[_M, -1, 0], [_I, -1, 0], [_D, -1, 0], [_S, -1, 0]] :
            k === _E ? [[_M, 0, 0], [_I, 0, 0], [_D, 0, 0], [_S, 0, 0]] : [];
        // Reconstruct each candidate's ABSOLUTE log-mass = log(F cell prob) + rowScale + log(t[p][k]),
        // exactly mirroring the log-space `lf + ltpk`.  A candidate is kept iff its log-mass is finite
        // (= log-space's `lf > -Infinity && ltpk > -Infinity`), so the candidate SET is bit-identical
        // to the log-space traceback — no underflow-drop divergence.  Selection + logProb are then a
        // logSumExp over ≤4 candidates (rare; not in the DP hot loop).
        const cands: { p: SmideStateIndex, ni: number, nj: number, lp: Real }[] = [];
        for (const [p, di, dj] of prevs) {
            const ni = i + di, nj = j + dj;
            if (ni < i0 || nj < j0) continue;
            let lf: Real;
            if (p === _S) { if (!(ni === i0 && nj === j0 && s0 === _S)) continue; lf = 0; }
            else {
                const fv = F[ni - i0][nj - j0][p - 1];
                lf = fv > 0 ? Util.log(fv) + rowScale[ni - i0] : -Infinity;
            }
            const ltpk = logTrans[p][k];
            if (lf > -Infinity && ltpk > -Infinity) cands.push({ p, ni, nj, lp: lf + ltpk });
        }
        if (cands.length === 0) throw new NoTracebackPathError();
        const lz = logSumExp(cands.map((cd) => cd.lp));
        const r = rng(); let acc = 0; let chosen = cands[0];
        for (const cd of cands) { acc += Util.exp(cd.lp - lz); if (r <= acc) { chosen = cd; break; } }
        logProb += chosen.lp - lz;
        i = chosen.ni; j = chosen.nj; k = chosen.p; states.push(k);
    }
    states.reverse();   // s0 … s1
    states.pop();       // drop s1 (inclusive of s0, exclusive of s1)
    return { states, logProb };
}

// ---------------------------------------------------------------------------
// Divide-and-conquer recursion — identical structure + rng order to smideLinSpaceTracebackRec.
// Cut selection draws (j,s) ∝ Fr[j][s]·Rr[j][s], a scale-invariant ratio.  logProb accumulates
// the log of the chosen cut probability plus the two sub-recursions.
// ---------------------------------------------------------------------------
function probTracebackRec(
    c: ProbCtx, i0: Integer, j0: Integer, s0: SmideStateIndex, i1: Integer, j1: Integer, s1: SmideStateIndex, budget: Real, rng: RandomNumberGenerator,
): { states: SmideStateIndex[], logProb: Real } {
    const cells = (i1 - i0 + 1) * (j1 - j0 + 1);
    if (cells <= budget || i1 - i0 <= 1) {
        return probBaseSubrectTraceback(c, i0, j0, s0, i1, j1, s1, rng);
    }
    const cut = Math.floor((i0 + i1) / 2);
    const Fr = probForwardStripLastRow(c, i0, j0, s0, cut, j1);
    const Rr = probReverseStripLastRow(c, cut, j0, i1, j1, s1);
    // Cut cell (cut, j, s∈{M,D}) ∝ Fr·Rr.  Reconstruct each candidate's ABSOLUTE log-mass
    // = log(Fr) + Fr.scale + log(Rr) + Rr.scale, mirroring the log-space `lf + lr`.  Keeping a
    // candidate iff BOTH factors are finite reproduces the log-space candidate SET exactly (no
    // rescale-underflow drop), so the cut choice is seed-for-seed identical.  Only ≤2·width
    // logs — negligible vs the strip DP that fed it.
    const opts: { j: number, s: SmideStateIndex, lp: Real }[] = [];
    for (let j = j0; j <= j1; j++) {
        const rj = j - j0;
        for (const s of [_M, _D] as SmideStateIndex[]) {
            const fv = Fr.row[rj][s - 1], rv = Rr.row[rj][s - 1];
            const vis = s === _M ? visM(c, cut, j) : visD(c, cut, j);
            if (fv > 0 && rv > 0 && vis) opts.push({ j, s, lp: Util.log(fv) + Fr.scale + Util.log(rv) + Rr.scale });
        }
    }
    if (opts.length === 0) throw new NoTracebackPathError();
    const lz = logSumExp(opts.map((o) => o.lp));
    const r = rng(); let acc = 0; let chosen = opts[0];
    for (const o of opts) { acc += Util.exp(o.lp - lz); if (r <= acc) { chosen = o; break; } }
    const cutLogProb = chosen.lp - lz;
    const upper = probTracebackRec(c, i0, j0, s0, cut, chosen.j, chosen.s, budget, rng);
    const lower = probTracebackRec(c, cut, chosen.j, chosen.s, i1, j1, s1, budget, rng);
    return { states: upper.states.concat(lower.states), logProb: cutLogProb + upper.logProb + lower.logProb };
}

/**
 * Transpose the envelope to match {@link transposeSmideHMM} (I↔D relabel + i↔j swap) — the SAME
 * pure `visits` wrapper the log-space `transposeSmideEnvelope` uses.  Because {@link makeProbCtx}
 * derives its per-lane column bounds by SCANNING `visits`, no coordBounds reconstruction is needed:
 * the wrapper's `visits` alone yields per-lane bounds that reproduce the transposed envelope
 * EXACTLY (crucially, the transposed I lane inherits the ORIGINAL D staircase and vice-versa — a
 * single (begin,end,reach) coordBounds triple could not, which was the earlier divergence bug).
 */
function transposeEnvelopeVisits(env: AlignmentEnvelope): AlignmentEnvelope {
    const swap = (s: SmideStateIndex): SmideStateIndex => (s === _I ? _D : (s === _D ? _I : s));
    return { visits: (i: number, j: number, s: number) => env.visits(j, i, swap(s as SmideStateIndex)) };
}

/**
 * Rescaled probability-space linear-space stochastic Forward traceback — the fast, DB-grade
 * counterpart of {@link smideForwardTracebackLinearSpace}.  Samples a state path (S … E) from the
 * exact conditional posterior with the IDENTICAL control flow, cut schedule and rng-draw order as
 * the log-space version, so for the same seeded rng it produces the identical path + logProb
 * (~1e-10).  Orients the longer sequence onto the row axis (transpose) exactly like the log-space
 * entry point.  Returns the path and its log sampling probability.
 *
 * `memoryBudget` (cell count) selects the base-case size, exactly as the log-space version.
 */
export function smideProbspaceForwardTraceback(
    hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope,
    rng: RandomNumberGenerator, memoryBudget: Real = Infinity,
): { path: StatePath, logProb: Real } {
    if (y.length > x.length) {
        const r = smideProbspaceForwardTraceback(
            transposeSmideHMM(hmm), y, x, transposeEnvelopeVisits(envelope), rng, memoryBudget,
        );
        return { path: TransposeSmideStatePath(r.path as SmideStatePath) as StatePath, logProb: r.logProb };
    }
    const c = makeProbCtx(hmm, x, y, envelope);
    const res = probTracebackRec(c, 0, 0, _S, c.Lx, c.Ly, _E, memoryBudget, rng);
    return { path: res.states.concat([_E]) as StatePath, logProb: res.logProb };
}
