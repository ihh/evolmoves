import { Integer, Real, RandomNumberGenerator, Util } from './mathutil';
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
    coordBounds?: { xbegin: SeqPos[]; xend: SeqPos[]; xreach?: SeqPos[] };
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
export type CoordEnvelopeParams = { begin: SeqPos; end: SeqPos; reach?: SeqPos }[];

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
    // F2.10: the trailing-D staircase reaches up to (one before) `reach[y]`; default `xMax+1`
    // reproduces the historical unbounded `x <= xMax` staircase exactly.  A finite `reach`
    // < xMax+1 makes a DISCONNECTED band (the minimal realign envelope, \secref{minimalrealignenvelope}):
    // it bounds the D->I route so a pinned match cannot be bypassed.  `visits` is then the
    // REACHABILITY indicator (the staircase clause IS reachability), not a per-state rule.
    const reach = params.map(p => p.reach ?? (xMax + 1));
    const visits: (x: SeqPos, y: SeqPos, state: StateIndex) => boolean = (x, y, state) => {
        return (y >= 0 && y < params.length && state >= 0 && state < nStates &&
                ((x < params[y].end
                 ? (x >= params[y].begin)
                 : (x < reach[y] && stateType(state) === PairHMMStateType.StateTypeD))));
    };
    return {
        visits,
        // Expose the band bounds for the band-compact analytic-delete Forward.
        coordBounds: {
            xbegin: params.map(p => p.begin),
            xend: params.map(p => p.end),
            xreach: reach,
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
            xreach: new Array(Ly + 1).fill(Lx + 1),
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
 * F2.10 — MINIMAL realign envelope (item A, `\secref{minimalrealignenvelope}`).  A
 * DISCONNECTED `(start, end, reach)` per-row band where each supplied pinned match cell is
 * FORCED to remain matched, with banded freedom between pins — used by the SPRA/NNIA realign
 * (`pruneGraftAlignForward`) to re-sample only the span a topology move disturbs while
 * holding the persistent matches fixed.  A strict generalisation of
 * {@link AlignmentBandedEnvelope} (the 0-pin case), built as a plain {@link CoordEnvelope}
 * so the `coordBounds` (start,end,reach) is exposed to the band-compact / accelerated Forward.
 *
 * Coordinate convention (matches {@link AlignNodes} / the local-box `[m-axis, x-axis]`
 * order): `pins[k] = [xCellPos, yCellPos]` are 0-based residue positions on the x-axis
 * (length `Lx`) and y-axis (length `Ly`).  A pin `(xPos, yPos)` forces DP cell
 * `(xPos+1, yPos+1)` (the `+1` is the leading zero row/col).
 *
 * Pin forcing is PURE REACHABILITY — no per-HMM-state rule (the earlier draft's "forbid I at
 * the pin" is gone).  For each pin at DP cell `(a,b)=(xPos+1, yPos+1)`: the pin row `b` is a
 * width-one band `start=a, end=a+1`; the FEEDING row `b-1` is capped `end=reach=a` (stores up
 * to `a-1`, staircase capped at `a`).  Then `(a,b-1)` is out of the envelope for every state,
 * so the pin's I-cell at `(a,b)` — whose only non-diagonal predecessor is `(a,b-1)` — is
 * unreachable, and the only entry to `(a,b)` is the diagonal M from the still-stored
 * `(a-1,b-1)`.  (A width-one band alone would NOT force the match, since the model admits
 * `D→I`: the y-residue could be inserted at `x=a` after a delete.  Bounding the feeding row's
 * `reach` removes that route.)  The membership guard in `logAlignNodesProb` rejects an
 * un-pinning reverse path because it steps through the out-of-envelope `(a,b-1)` ⇒ DB-safe.
 *
 * Robustness: pins not strictly increasing in both coords, or outside `[0,Lx)×[0,Ly)`, are
 * REJECTED (fall back to the plain banded/full envelope) rather than producing an
 * unreachable box.  Empty pins ⇒ the today-identical {@link AlignmentBandedEnvelope} /
 * {@link FullEnvelope} (`reach = Lx+1` everywhere ⇒ byte-identical to the unpinned path).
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
    // terminated at (Lx,Ly) — identical arithmetic to AlignmentBandedEnvelope but driven by
    // the pin list, so the free-window geometry is direction-invariant too.
    const f: number[] = [0];
    let cx = 0, cy = 0;
    for (const [xNext, yNext] of [...pins, [Lx, Ly] as [SeqPos, SeqPos]]) {
        const xPrev = cx, yPrev = cy; cx = xNext;
        while (cy < yNext) { cy++; f.push(xPrev + ((cy - yPrev) * (xNext - xPrev)) / (yNext - yPrev)); }
    }
    // Pass 1: free-row (start, end, reach) — banded around the pin centerline, reach to the end.
    const params: CoordEnvelopeParams = [];
    for (let y = 0; y <= Ly; y++) {
        if (K === Infinity) { params.push({ begin: 0, end: Lx + 1, reach: Lx + 1 }); }
        else {
            const i = Math.max(0, Math.ceil(f[y] - K / 2));
            let j = Math.min(Lx + 1, Math.floor(f[y] + K / 2) + 1);
            if (j <= i) j = i + 1;
            params.push({ begin: i, end: j, reach: Lx + 1 });
        }
    }
    // Pass 2: pin rows — width-one band at the pinned cell.
    for (const [xPos, yPos] of pins) {
        const a = xPos + 1, b = yPos + 1;
        params[b] = { begin: a, end: a + 1, reach: Lx + 1 };
    }
    // Pass 3: feeding rows — cap end=reach=a so the pin's I-source (a,b-1) is unreachable, and
    // keep (a-1,b-1) stored for the diagonal M.  MIN-compose (handles adjacent pins).
    for (const [xPos, yPos] of pins) {
        const a = xPos + 1, fr = params[yPos];   // feeding row b-1 = yPos
        fr.begin = Math.min(fr.begin, a - 1);
        fr.end = Math.min(fr.end, a);
        fr.reach = Math.min(fr.reach ?? (Lx + 1), a);
    }
    // Connectivity: (0,0) reachable; the last row's staircase reaches the corner (Lx,Ly).
    params[0].begin = 0;
    params[Ly].reach = Lx + 1;
    return CoordEnvelope(params, N, stateType);
}

/**
 * F2.10 minimal realign envelope (\secref{minimalrealignenvelope}) — the spec-named entry
 * point.  A thin adapter over {@link minimalRealignBand} matching the `MakeEnvelope`-style
 * argument order `(hmm, Lx, Ly, N, stateType, guide, bandWidth, pins)`; `hmm` is accepted for
 * signature uniformity with the other envelope constructors but the band is defined purely by
 * `(Lx, Ly, N, stateType, guide, bandWidth, pins)`.
 */
export function MinimalRealignEnvelope(
    _hmm: PairHMM, Lx: SeqLen, Ly: SeqLen, N: StateIndex, stateType: StateTypeFunction,
    guide: PairwiseAlignment, bandWidth: Integer, pins: Array<[SeqPos, SeqPos]>,
): AlignmentEnvelope {
    return minimalRealignBand(Lx, Ly, N, stateType, guide, bandWidth, pins);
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
    return -Util.log(N * (N - 1) / 2);
}
