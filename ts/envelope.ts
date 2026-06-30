import { Integer, Real, RandomNumberGenerator } from './mathutil';
import { SeqPos, SeqLen } from './sequence';
import { PairHMM, StateIndex, StateTypeFunction, StatePath, PairHMMStateType } from './hmm';
import { PairwiseAlignment } from './pairalign';
import { MostProbableStatePath } from './smide';
import { MSA, MSAColumn } from './msa';
import { Node } from './tree';
import { EnvelopeCoordinates } from './history';

/**
 * Function type for testing whether a specific (x,y,state) coordinate is within an alignment envelope.
 */
export type AlignmentEnvelopeIndicator = (x: SeqPos, y: SeqPos, state: StateIndex) => boolean;

/**
 * Interface for alignment envelopes that constrain the search space in pairwise alignment.
 * 
 * An alignment envelope defines which cells in the dynamic programming matrix
 * should be computed during sequence alignment. This is used to reduce computational
 * complexity by focusing on promising regions of the alignment space.
 */
export interface AlignmentEnvelope {
    visits: AlignmentEnvelopeIndicator;
    /**
     * Optional per-descendant-row band bounds, when the envelope is
     * coordinate-based (full / banded).  `xbegin[y]..xend[y]` is the
     * materialized $i$-band for descendant row $y$ (right-open: $i \in
     * [\,\xbegin[y], \xend[y])$); $\del$-states extend to the right of
     * $\xend[y]$ (the trailing-delete staircase, LaTeX line 1292).  Both
     * arrays have length $\len_y+1$.  Present iff the envelope reduces to a
     * coordinate band (`CoordEnvelope`, `FullEnvelope`,
     * `AlignmentBandedEnvelope`); absent for `StatePathEnvelope` /
     * `LocalAlignmentEnvelope`'s path region.  Consumed by the band-compact
     * analytic-delete Forward, which materializes only the band and computes
     * the staircase D-continuation in closed form.
     */
    coordBounds?: { xbegin: SeqPos[]; xend: SeqPos[] };
}

/**
 * Creates an alignment envelope from a given state path.
 * 
 * This envelope includes only the cells that are actually visited by the
 * provided state path through the alignment matrix.
 * 
 * @param hmm The pair HMM used for alignment
 * @param statePath The state path defining the envelope
 * @returns An alignment envelope that includes only the path cells
 */
export function StatePathEnvelope(hmm: PairHMM, statePath: StatePath): AlignmentEnvelope {
    const stateType = hmm.getStateTypeFunction();
    let x = 0;
    let y = 0;
    const xyStates: Map<SeqPos, Map<SeqPos, Set<StateIndex>>> = new Map();
    const pathCells: [SeqPos, SeqPos, StateIndex][] = [];
    statePath.forEach((state) => {
        switch (stateType(state)) {
            case PairHMMStateType.StateTypeM:
                ++x;
                ++y;
                break
            case PairHMMStateType.StateTypeI:
                ++y;
                break;
            case PairHMMStateType.StateTypeD:
                ++x;
                break;
            default:
                break;
        }
        if (!xyStates.has(x)) {
            xyStates.set(x, new Map<SeqPos, Set<StateIndex>>());
        }
        const xMap = xyStates.get(x)!;
        if (!xMap.has(y)) {
            xMap.set(y, new Set<StateIndex>());
        }
        xMap.get(y)!.add(state);
        pathCells.push([x, y, state]);
    });
    return {
        visits: (x: SeqPos, y: SeqPos, state: StateIndex) => {
            return !!xyStates.get(x)?.get(y)?.has(state);
        }
    };
}

/**
 * Parameters for coordinate-based envelopes.
 * Each element specifies the begin and end x-coordinates for a given y-coordinate.
 */
export type CoordEnvelopeParams = { begin: SeqPos; end: SeqPos }[];

/**
 * Creates an alignment envelope based on coordinate ranges.
 * 
 * This envelope allows alignment within specified x-coordinate ranges
 * for each y-coordinate, providing a flexible way to constrain the
 * alignment search space.
 * 
 * @param params Array specifying x-coordinate ranges for each y-coordinate
 * @param nStates Number of states in the HMM
 * @param stateType Function to determine state types
 * @returns A coordinate-based alignment envelope
 */
export function CoordEnvelope(params: CoordEnvelopeParams, nStates: StateIndex, stateType: StateTypeFunction ): AlignmentEnvelope {
    const xMax = Math.max(...params.map(p => p.end));
    const visits: (x: SeqPos, y: SeqPos, state: StateIndex) => boolean = (x, y, state) => {
        return (y >= 0 && y < params.length && state >= 0 && state < nStates &&
                ((x < params[y].end
                 ? (x >= params[y].begin)
                 : (x <= xMax && stateType(state) === PairHMMStateType.StateTypeD))));
    };
    return {
        visits,
        // Expose the band bounds for the band-compact analytic-delete Forward.
        coordBounds: {
            xbegin: params.map(p => p.begin),
            xend: params.map(p => p.end),
        },
    };
}

/**
 * Creates a full alignment envelope that includes all possible cells.
 * 
 * This envelope imposes no constraints on the alignment search space,
 * allowing the algorithm to explore all possible alignments.
 * 
 * @param Lx Length of the first sequence
 * @param Ly Length of the second sequence
 * @param N Number of states in the HMM
 * @returns A full alignment envelope
 */
export function FullEnvelope(Lx: SeqLen, Ly: SeqLen, N: StateIndex): AlignmentEnvelope {
    return {
        visits: (x, y, state) => x >= 0 && x <= Lx && y >= 0 && y <= Ly && state >= 0 && state < N,
        // Full envelope = coordinate band with xbegin(y)=0, xend(y)=Lx+1
        // (LaTeX §"Full envelope").  No staircase savings, but lets the
        // band-compact Forward handle it uniformly (and validate against it).
        coordBounds: {
            xbegin: new Array(Ly + 1).fill(0),
            xend: new Array(Ly + 1).fill(Lx + 1),
        },
    };
}

/**
 * Creates a banded alignment envelope around a guide alignment.
 * 
 * This envelope constrains the search space to a band of specified width
 * around a provided guide alignment, reducing computational complexity
 * while maintaining alignment quality.
 * 
 * @param Lx Length of the first sequence
 * @param Ly Length of the second sequence
 * @param N Number of states in the HMM
 * @param stateType Function to determine state types
 * @param A Guide alignment to center the band around
 * @param bandWidth Width of the band around the guide alignment
 * @returns A banded alignment envelope
 */
export function AlignmentBandedEnvelope(Lx: SeqLen, Ly: SeqLen, N: StateIndex, stateType: StateTypeFunction, A: PairwiseAlignment, bandWidth: Integer): AlignmentEnvelope {
    const params: { begin: SeqPos; end: SeqPos }[] = [];
    const f: Integer[] = [0];
    let x = 0, y = 0;

    // Iterate through the alignment A and calculate the interpolation function f
    for (const [xNext, yNext] of [...A.getPairs(), [Lx, Ly]]) {
        const xPrev = x, yPrev = y;
        x = xNext;
        while (y < yNext) {
            y++;
            f.push(xPrev + ((y - yPrev) * (xNext - xPrev)) / (yNext - yPrev));
        }
    }

    // Calculate xbegin and xend based on f and bandWidth
    for (y = 0; y <= Ly; y++) {
        const i = Math.max(0, Math.ceil(f[y] - bandWidth / 2));
        const j = Math.min(Lx + 1, Math.floor(f[y] + bandWidth / 2) + 1);
        params.push({ begin: i, end: j });
    }
    // Enforce the connectivity requirement from §"Coordinate-based
    // envelope": xbegin(0)=0 and xend(Ly)=Lx+1, so the Forward DP
    // can reach both the start cell (0,0) and the end cell (Lx,Ly)
    // regardless of the guide alignment's shape (e.g., empty guide
    // with Ly=0, or guides with highly skewed trailing structure).
    params[0].begin = 0;
    params[Ly].end = Lx + 1;
    return CoordEnvelope(params, N, stateType);
}

/**
 * Creates a local alignment envelope for a specific region.
 * 
 * This envelope restricts the alignment search to a local region
 * defined by coordinate bounds, using a banded approach within
 * that region.
 * 
 * @param hmm The pair HMM used for alignment
 * @param Lx Length of the first sequence
 * @param Ly Length of the second sequence
 * @param N Number of states in the HMM
 * @param stateType Function to determine state types
 * @param A Guide alignment for the local region
 * @param bandWidth Width of the band around the guide alignment
 * @param x1 Start x-coordinate of the local region
 * @param y1 Start y-coordinate of the local region
 * @param x2 End x-coordinate of the local region
 * @param y2 End y-coordinate of the local region
 * @returns A local alignment envelope
 */
export function LocalAlignmentEnvelope(hmm: PairHMM, Lx: SeqLen, Ly: SeqLen, N: StateIndex, stateType: StateTypeFunction, A: PairwiseAlignment, bandWidth: Integer, x1: SeqPos, y1: SeqPos, x2: SeqPos, y2: SeqPos): AlignmentEnvelope {
    const bandedEnvelope = AlignmentBandedEnvelope(x2 - x1, y2 - y1, N, stateType, A, bandWidth);
    const statePathEnvelope = StatePathEnvelope(hmm,MostProbableStatePath(A, Lx, Ly));
    return {
        visits: (x, y, state) => {
            if (x1 <= x && x < x2 && y1 <= y && y < y2) {
                return bandedEnvelope.visits(x - x1, y - y1, state);
            }
            return statePathEnvelope.visits(x, y, state);
        },
    };
}

/**
 * F2.10 — MINIMAL realign envelope (item A).  A per-row `{begin,end}` band where the
 * supplied PINNED match cells collapse the band to width 1 (a forced-match bottleneck)
 * and the FREE windows between consecutive pins band `±K/2` around the *interpolation of
 * the pins themselves*.  This is the user-observed "the minimal envelope is just the
 * existing per-row [begin,end) band, with pinned rows at width 1" — a strict
 * generalisation of {@link AlignmentBandedEnvelope} (which is the 0-pin case), built
 * directly as a {@link CoordEnvelope} (so the band-compact Forward's `coordBounds`
 * staircase works unchanged).
 *
 * Coordinate convention (matches {@link AlignNodes} / the local-box `[m-axis, x-axis]`
 * order): `pins[k] = [xCellPos, yCellPos]` are 0-based residue positions on the x-axis
 * (length `Lx`) and y-axis (length `Ly`).  `CoordEnvelopeParams` is indexed by `y`, so a
 * pin `(xPos, yPos)` forces DP cell `(xPos+1, yPos+1)` ⇒ row `y = yPos+1`, x-cell range
 * `[xPos+1, xPos+2)` (the `+1` is the leading zero row/col; see `MakePairGuide` /
 * `local-envelope-pins.test.ts`).
 *
 * DB NOTE (the load-bearing property): this is a PURE deterministic function of
 * `(Lx, Ly, pins, K)` — `guide` is consumed ONLY for the empty-pin fallback geometry.
 * So *given the same pins*, the forward and reverse realign build the byte-identical
 * band.  Deriving a DIRECTION-INVARIANT pin set for the SPRA/NNIA realign is a separate
 * (DB-critical, spec-pending) problem and is NOT done here — this primitive only turns a
 * given pin list into the band.
 *
 * Robustness: pins that are not strictly increasing in both coords, or fall outside
 * `[0,Lx)×[0,Ly)`, are REJECTED (the whole call falls back to the plain banded/full
 * envelope) rather than producing an unreachable box (`−∞`/NaN HR).  Empty pins ⇒ the
 * today-identical {@link AlignmentBandedEnvelope}/{@link FullEnvelope}.
 *
 * IMPLEMENTATION NOTE (why this is a custom indicator, not a plain {@link CoordEnvelope}):
 * a width-1 `[a,a+1)` band row does NOT force a MATCH — `CoordEnvelope` admits any non-D
 * state at `x=a`, so the path can consume the `y`-residue at the pin row via an INSERTION
 * (I) at `x=a` and never match `(xPos,yPos)`.  (The existing `LocalAlignmentEnvelope`
 * forces its anchors via the surrounding `StatePathEnvelope`, not the band.)  To make the
 * pin a genuine match bottleneck, the indicator at a pin row admits ONLY the M state at
 * `x=xPos+1` (plus the trailing-delete D staircase at `x>xPos+1`) and forbids I entirely —
 * so the only way to consume that `y`-residue is to match it at the pinned `x`.  This
 * forfeits the `coordBounds` band-compact fast path (the staircase can't encode "no I at
 * this row"); the minimal envelope therefore runs on the generic-indicator Forward.
 */
export function minimalRealignBand(
    Lx: SeqLen, Ly: SeqLen, N: StateIndex, stateType: StateTypeFunction,
    guide: PairwiseAlignment, K: Integer, pins: Array<[SeqPos, SeqPos]>,
): AlignmentEnvelope {
    const fallback = (): AlignmentEnvelope =>
        (K !== Infinity) ? AlignmentBandedEnvelope(Lx, Ly, N, stateType, guide, K) : FullEnvelope(Lx, Ly, N);
    if (pins.length === 0) return fallback();
    // Validate: strictly increasing in BOTH coords (a monotone match set) and in range.
    let px = -1, py = -1, ok = true;
    for (const [xPos, yPos] of pins) {
        if (xPos <= px || yPos <= py || xPos < 0 || yPos < 0 || xPos >= Lx || yPos >= Ly) { ok = false; break; }
        px = xPos; py = yPos;
    }
    if (!ok) return fallback();
    // Centerline f[y], y=0..Ly, interpolated between consecutive pins (NOT the guide),
    // terminated at (Lx,Ly) — identical arithmetic to AlignmentBandedEnvelope but driven
    // by the pin list, so the free-window geometry is direction-invariant too.
    const f: number[] = [0];
    let cx = 0, cy = 0;
    for (const [xNext, yNext] of [...pins, [Lx, Ly] as [SeqPos, SeqPos]]) {
        const xPrev = cx, yPrev = cy; cx = xNext;
        while (cy < yNext) { cy++; f.push(xPrev + ((cy - yPrev) * (xNext - xPrev)) / (yNext - yPrev)); }
    }
    // Free-row band [begin,end); pin rows store the forced match x-cell separately.
    const pinRow = new Map<number, number>();            // row y (= yPos+1) → forced x-cell (= xPos+1)
    for (const [xPos, yPos] of pins) pinRow.set(yPos + 1, xPos + 1);
    const begin = new Array<number>(Ly + 1), end = new Array<number>(Ly + 1);
    for (let y = 0; y <= Ly; y++) {
        if (pinRow.has(y)) { begin[y] = 0; end[y] = Lx + 1; continue; }   // unused for pin rows
        if (K === Infinity) { begin[y] = 0; end[y] = Lx + 1; }
        else {
            const i = Math.max(0, Math.ceil(f[y] - K / 2));
            let j = Math.min(Lx + 1, Math.floor(f[y] + K / 2) + 1);
            if (j <= i) j = i + 1;
            begin[y] = i; end[y] = j;
        }
    }
    // Connectivity: (0,0) and (Lx,Ly) reachable.  Row 0 is never a pin row (yPos+1 ≥ 1).
    begin[0] = 0;
    if (!pinRow.has(Ly)) end[Ly] = Lx + 1;
    const visits: AlignmentEnvelopeIndicator = (x, y, state) => {
        if (y < 0 || y > Ly || state < 0 || state >= N) return false;
        const a = pinRow.get(y);
        if (a !== undefined) {
            // Pin row: ONLY a match at the pinned x-cell consumes this y-residue; trailing
            // deletes (D) past it are the staircase; everything else (I, M off-pin, x<a) is out.
            if (x === a) return stateType(state) === PairHMMStateType.StateTypeM;
            if (x > a) return x <= Lx && stateType(state) === PairHMMStateType.StateTypeD;
            return false;
        }
        return (x < end[y]) ? (x >= begin[y]) : (x <= Lx && stateType(state) === PairHMMStateType.StateTypeD);
    };
    return { visits };
}

/**
 * Helpers for the canonical default `proposeEnvCoords` / `logEnvCoordsProposalProb`
 * pair used by `AlignSubtree` when the caller does not supply a custom
 * proposer.  See LaTeX `\alignsubtree` paragraph "Default form of
 * $\proposal_\envcoords$" for the spec.
 *
 * Definition: $\admissible(\msa, \nodeset')$ is the set of ordered
 * column pairs $(a_1, a_2)$ from `msa` such that both $a_1$ and $a_2$
 * assign coordinates to every node in `nodeset'`, with $a_1$ strictly
 * earlier than $a_2$ in the MSA partial order.
 *
 * Both helpers run in O(|MSA|) per call: a single linear scan finds
 * the admissible columns, then sampling / counting is constant-time
 * once the admissible list is in hand.
 */

function admissibleColumns(msa: MSA, nodeset: Set<Node>): MSAColumn[] {
    const out: MSAColumn[] = [];
    for (const col of msa) {
        let ok = true;
        for (const n of nodeset) {
            if (!col.has(n)) { ok = false; break; }
        }
        if (ok) out.push(col);
    }
    return out;
}

/**
 * Sample envelope coordinates uniformly over admissible column pairs
 * of the MSA.  Returns null (= $\epsilon$ = use global envelope) when
 * fewer than 2 admissible columns exist; this is a degenerate case
 * where no valid local envelope can be defined.
 */
export function uniformAdmissibleProposeEnvCoords(
    rng: RandomNumberGenerator, msa: MSA, nodeset: Set<Node>,
): EnvelopeCoordinates {
    const adm = admissibleColumns(msa, nodeset);
    const N = adm.length;
    if (N < 2) return null;
    // Sample uniformly from {(i, j) : 0 ≤ i < j < N}.
    // Total pairs: N*(N-1)/2.  Convert linear index k to (i, j).
    const totalPairs = N * (N - 1) / 2;
    const k = Math.floor(rng() * totalPairs);
    let i = 0;
    let remaining = k;
    while (remaining >= N - 1 - i) {
        remaining -= N - 1 - i;
        i++;
    }
    const j = i + 1 + remaining;
    return [adm[i], adm[j]];
}

/**
 * Log proposal density for `uniformAdmissibleProposeEnvCoords`.  When
 * `envCoords` is null (= $\epsilon$), returns 0 (= log 1) iff the MSA
 * has < 2 admissible columns (i.e. the proposer is forced to fall
 * back to global); otherwise returns -Infinity (proposer would never
 * have chosen null in this state).  When `envCoords` is non-null,
 * returns -log(|admissible pairs|) regardless of which specific pair
 * it is (uniform).
 *
 * Note: this function does NOT verify that `envCoords` is actually an
 * admissible pair of THIS msa — the caller is responsible for not
 * asking the reverse proposal for impossible coords.  Under the
 * augmented-MH framework, the reverse proposal is evaluated at the
 * SAME coords produced by the forward proposal, so this is well-formed
 * as long as the proposed history admits those coords.
 */
export function uniformAdmissibleLogEnvCoordsProposalProb(
    msa: MSA, nodeset: Set<Node>, envCoords: EnvelopeCoordinates,
): Real {
    const adm = admissibleColumns(msa, nodeset);
    const N = adm.length;
    if (envCoords === null) {
        // Proposer returns null iff N < 2.
        return N < 2 ? 0 : -Infinity;
    }
    if (N < 2) return -Infinity;
    return -Math.log(N * (N - 1) / 2);
}
