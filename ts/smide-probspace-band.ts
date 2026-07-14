/**
 * Rescaled probability-space version of the band-compact (enveloped, analytic-delete) SMIDE
 * Forward — the fast counterpart of the LOG-SPACE {@link SmideForwardBandCompact} in `smide.ts`.
 *
 * The log-space band-compact Forward spends ~3 `logSumExp(&[≤4])` per cell for the M/I/D
 * recurrence plus a per-cell `logSumExp` over the alphabet for the match emission — the
 * dominant cost of an enveloped alignment move.  This runs the IDENTICAL recurrence (same
 * band, same trailing-delete staircase, same odds-ratio emission convention) in LINEAR
 * probability space: the transition matrix + emission tables are exponentiated ONCE (via the
 * shared {@link smideProbspacePrep}), so the per-cell work is pure mul-add — ZERO
 * transcendentals in the DP hot loop — with a per-ROW rescale (a running `logScale` keyed by
 * the outer descendant row `j`) for numerical range.  The log is taken only at the end.
 *
 * Orientation matches {@link SmideForwardBandCompact}: OUTER over descendant rows `j`, INNER
 * over the ancestor band `i ∈ [xbegin[j], xend[j])` (contiguous — read from
 * `envelope.coordBounds` ONCE and used as LOOP BOUNDS; no per-cell `envelope.visits()`
 * closure).  `D` recurs WITHIN a row (`D[i,j] <- (i-1,j)`), while `M`/`I` read the previous
 * row (`M <- (i-1,j-1)`, `I <- (i,j-1)`).  The trailing-delete staircase (`i >= xend[j]`,
 * up to `xreach[j]`) is a geometric D-continuation `F(i,j,D) = F(xend[j]-1 seed) · t_DD^k`,
 * computed in closed form as a linear-space geometric product — its scale is the same as its
 * row's scale.
 *
 * Returns the same value as `new SmideForwardBandCompact(hmm, x, y, envelope).getLogForward()`
 * (and, since they agree, `new SmideForwardMatrix(...).getLogForward()`) to ~machine precision.
 * `opts.internal` returns the odds-convention internal Forward (without the del/ins totals),
 * matching the internal `logForward` of the log-space class.
 *
 * ENVELOPE-CONVENTION CONTRACT (the resolution of the "transposed-banded convention gap" flagged in
 * doc/findings/probspace-conversion-2026-07-13.md).  The CANONICAL envelope convention is
 * `env.visits(i,j,s)`: the full-matrix reference (`SmideForwardMatrix`) and the D&C sampling
 * traceback (`smideProbspaceForwardTraceback` → `makeProbCtx`, which scans `visits` once into
 * per-LANE `[lo,hi)` bounds) both use it, so it reproduces ANY envelope EXACTLY — including a
 * TRANSPOSED band, where the I and D lanes SWAP their band/staircase roles.  This band-compact
 * Forward instead reads the single `(begin,end,reach)` coordBounds staircase, which CANNOT express
 * that lane swap, so on a manually-transposed band it disagrees with the visits() reference by
 * ~1e-3.  That is not a reachable production bug: (1) `makeSmideForward` only ever feeds this kernel
 * a non-transposed `MakeEnvelope` coordBounds envelope (on all of which it agrees with the full
 * matrix to ~1e-13 — its committed parity gates), and (2) the traceback's internal transpose uses a
 * pure visits() wrapper (`transposeEnvelopeVisits`) that carries NO coordBounds, so it can never
 * reach this kernel — the guard below THROWS on a coordBounds-less envelope rather than silently
 * returning a ~1e-3-wrong value.  So the contract is: this coordBounds band-compact is a valid fast
 * path for non-transposed (coordBounds) envelopes ONLY; transposed handling is the traceback's
 * visits()-scan.  (The probspace band-compact → retain-cell swap + deleting the surviving log CPU
 * kernels are a NAMED DEFERRED follow-up: the banded path is discouraged in production — full
 * envelopes are the default — so the swap buys only a rare-path perf win; see the findings doc.)
 */
import { Real, Util } from './mathutil';
import { LogProfile } from './felsenstein';
import { AlignmentEnvelope } from './envelope';
import { SmidePairHMM, SmideStateIndex } from './smide';
import { smideProbspacePrep } from './smide-probspace';

const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD;
const S = SmideStateIndex.SmideStateS, E = SmideStateIndex.SmideStateE;

export function smideProbspaceBandLogForward(
    hmm: SmidePairHMM,
    x: LogProfile,
    y: LogProfile,
    envelope: AlignmentEnvelope,
    opts?: { internal?: boolean },
): Real {
    if (!envelope.coordBounds) {
        throw new Error('smideProbspaceBandLogForward requires envelope.coordBounds (CoordEnvelope/FullEnvelope/banded); use smideProbspaceLogForward for path/local envelopes');
    }
    const Lx = x.length, Ly = y.length;
    const { trans, pxOdds, py, exd, eyi, logDelTotal, logInsTotal } = smideProbspacePrep(hmm, x, y);
    const A = hmm.getAlphabet().length;

    const xbegin = envelope.coordBounds.xbegin;
    const xend = envelope.coordBounds.xend;
    const xreach = envelope.coordBounds.xreach ?? new Array(Ly + 1).fill(Lx + 1);
    if (xbegin.length !== Ly + 1 || xend.length !== Ly + 1) {
        throw new Error(`coordBounds length ${xbegin.length}/${xend.length} != Ly+1=${Ly + 1}`);
    }

    const tMM = trans[M][M], tIM = trans[I][M], tDM = trans[D][M];
    const tMI = trans[M][I], tII = trans[I][I], tDI = trans[D][I];
    const tMD = trans[M][D], tID = trans[I][D], tDD = trans[D][D];
    const tSM = trans[S][M], tSI = trans[S][I], tSD = trans[S][D];
    const tME = trans[M][E], tIE = trans[I][E], tDE = trans[D][E], tSE = trans[S][E];

    // Per-row storage: band[j] holds probability-space [pM, pI, pD] for i ∈ [xbegin[j], xend[j]),
    // all scaled by exp(rowScale[j]).  We keep only the CURRENT row and the PREVIOUS row (the
    // recurrence reads j-1 for M/I and same row for D), but the band widths/positions differ
    // per row, so we index band cells by absolute i offset from that row's xbegin.
    //
    // prevBand: the previous descendant row's band (prob values @ prevScale).
    // prevDseed: the previous row's staircase seed = pD at i = xend[j-1] (@ prevScale); the
    //   staircase D at absolute index i (>= prevXend) is prevDseed * tDD^(i - prevXend).
    let prevBand: Float64Array | null = null;   // [pM,pI,pD]*width, flat
    let prevXbegin = 0, prevXend = 0, prevXreach = 0, prevWidth = 0;
    let prevDseed = 0;                            // prob @ prevScale (0 if no seed)
    let prevScale = 0;                            // log scale of the previous row

    // Result-cell (Lx,Ly) accumulator (in the final row's frame).
    let endCellM = 0, endCellI = 0, endCellD = 0;
    let finalRowScale = 0;

    for (let j = 0; j <= Ly; j++) {
        const xb = xbegin[j], xeRaw = xend[j];
        const xe = Math.min(xeRaw, Lx + 1);       // clamp to Lx+1
        const width = Math.max(0, xe - xb);
        const curBand = new Float64Array(width * 3);
        const pyj = j > 0 ? py[j - 1] : null;      // descendant residue profile for this row's match
        const eyiJ = j > 0 ? eyi[j - 1] : 1;

        // The Start terms S->{M,I,D} are raw probs at scale 0; bring them into the incoming
        // (previous-row) frame `exp(prevScale)` so they add coherently with the M/I reads (which
        // come from prevBand @ prevScale).  For j==0 there is no previous row and prevScale==0.
        const startF = Util.exp(-prevScale);

        // Helper: read previous-row cell (state) at absolute ancestor index i, in prevScale frame.
        // Band cell if xbegin[j-1] <= i < xend[j-1]; staircase D if xend[j-1] <= i < xreach[j-1].
        // Returns prob value (@ prevScale) or 0.

        let rowMax = 0;
        for (let i = xb; i < xe; i++) {
            const w = i - xb;
            const base = w * 3;

            // --- Match: M[i][j] <- (i-1, j-1) diagonal, then odds-ratio match emission ---
            let pM = 0;
            if (i > 0 && j > 0 && prevBand) {
                // read prev row at absolute i-1
                const ip = i - 1;
                let pmPrev = 0, piPrev = 0, pdPrev = 0;
                if (ip >= prevXbegin && ip < prevXend) {
                    const b = (ip - prevXbegin) * 3;
                    pmPrev = prevBand[b]; piPrev = prevBand[b + 1]; pdPrev = prevBand[b + 2];
                } else if (ip >= prevXend && ip < prevXreach) {
                    // staircase D only
                    pdPrev = prevDseed * Util.pow(tDD, ip - prevXend);
                }
                let s = (i === 1 && j === 1) ? tSM * startF : 0;
                s += pmPrev * tMM + piPrev * tIM + pdPrev * tDM;
                if (s !== 0) {
                    // odds-ratio match emission: (Σ_k pxOdds[i-1][k]·py[j-1][k]) / (exd[i-1]·eyi[j-1])
                    let emit = 0; const pxo = pxOdds[i - 1];
                    for (let k = 0; k < A; k++) emit += pxo[k] * pyj![k];
                    const matchEmit = emit / (exd[i - 1] * eyiJ);
                    pM = s * matchEmit;
                }
            }

            // --- Insert: I[i][j] <- (i, j-1) previous row same i; no emission ---
            let pI = 0;
            if (j > 0 && prevBand) {
                let pmPrev = 0, piPrev = 0, pdPrev = 0;
                if (i >= prevXbegin && i < prevXend) {
                    const b = (i - prevXbegin) * 3;
                    pmPrev = prevBand[b]; piPrev = prevBand[b + 1]; pdPrev = prevBand[b + 2];
                } else if (i >= prevXend && i < prevXreach) {
                    pdPrev = prevDseed * Util.pow(tDD, i - prevXend);
                }
                let s = (i === 0 && j === 1) ? tSI * startF : 0;
                s += pmPrev * tMI + piPrev * tII + pdPrev * tDI;
                pI = s;
            }

            // Write M/I before D so the same-row D-recurrence reads the just-set cell.
            curBand[base] = pM;
            curBand[base + 1] = pI;

            // --- Delete: D[i][j] <- (i-1, j) SAME row; no emission ---
            let pD = 0;
            if (i > 0) {
                // read the just-computed same-row cell at i-1 (in curBand), or S seed
                let pmSame = 0, piSame = 0, pdSame = 0;
                const ip = i - 1;
                if (ip >= xb && ip < xe) {
                    const b = (ip - xb) * 3;
                    pmSame = curBand[b]; piSame = curBand[b + 1]; pdSame = curBand[b + 2];
                }
                // (ip < xb can't happen since we iterate i from xb; ip = xb-1 only when i=xb, but
                //  then ip < xb ⇒ no in-band predecessor. The S seed handles the (1,0) origin.)
                let s = (i === 1 && j === 0) ? tSD * startF : 0;
                s += pmSame * tMD + piSame * tID + pdSame * tDD;
                pD = s;
            }
            curBand[base + 2] = pD;

            if (pM > rowMax) rowMax = pM;
            if (pI > rowMax) rowMax = pI;
            if (pD > rowMax) rowMax = pD;
        }

        // Compute this row's staircase seed = pD at i = xe (= xend[j], first staircase cell),
        // = Σ_s F(lastBandCell)·t[s][D], from the last band cell (i = xe-1).  @ this row's frame.
        let curDseed = 0;
        const lastI = xe - 1;
        if (lastI >= xb && width > 0) {
            const b = (lastI - xb) * 3;
            curDseed = curBand[b] * tMD + curBand[b + 1] * tID + curBand[b + 2] * tDD;
            if (curDseed > rowMax) rowMax = curDseed;
        }

        // Rescale row j by its max, accumulate the log-scale.
        let rowScale = prevScale;
        if (rowMax > 0 && Number.isFinite(rowMax)) {
            const inv = 1 / rowMax;
            for (let t = 0; t < curBand.length; t++) curBand[t] *= inv;
            curDseed *= inv;
            rowScale = prevScale + Util.log(rowMax);
        }

        // Advance the rolling window.
        prevBand = curBand;
        prevXbegin = xb; prevXend = xe; prevXreach = xreach[j]; prevWidth = width;
        prevDseed = curDseed;
        prevScale = rowScale;

        if (j === Ly) {
            // Read the result cell (Lx, Ly): band cell if in-band, staircase D otherwise.
            finalRowScale = rowScale;
            if (Lx >= xb && Lx < xe) {
                const b = (Lx - xb) * 3;
                endCellM = curBand[b]; endCellI = curBand[b + 1]; endCellD = curBand[b + 2];
            } else if (Lx >= xe && Lx < xreach[j]) {
                endCellM = 0; endCellI = 0;
                endCellD = curDseed * Util.pow(tDD, Lx - xe);
            } else {
                endCellM = 0; endCellI = 0; endCellD = 0;
            }
        }
    }
    void prevWidth;

    // Final E: log(Σ_s F[Lx][Ly][s]·t[s][E]) + finalRowScale  (+ empty-empty S->E shortcut).
    let eSum = endCellM * tME + endCellI * tIE + endCellD * tDE;
    let logForwardInternal: Real;
    if (Lx === 0 && Ly === 0) {
        // finalRowScale == 0; the S->E shortcut is unscaled.
        eSum += tSE;
        logForwardInternal = Util.log(eSum) + finalRowScale;
    } else {
        logForwardInternal = eSum > 0 ? Util.log(eSum) + finalRowScale : -Infinity;
    }
    return opts?.internal ? logForwardInternal : logForwardInternal + logDelTotal + logInsTotal;
}
