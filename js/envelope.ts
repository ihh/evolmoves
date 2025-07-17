import { Integer, Real } from './mathutil';
import { SeqPos, SeqLen } from './sequence';
import { PairHMM, StateIndex, StateTypeFunction, StatePath, AncestorLength, DescendantLength, PairHMMStateType, getStartState } from './hmm';
import { PairwiseAlignment } from './pairalign';
import { MostProbableStatePath } from './smide';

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
    for (const [xNext, yNext] of [...A.getPairs(), [Lx + 1, Ly + 1]]) {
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
