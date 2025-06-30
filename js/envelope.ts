import { Integer, Real } from './mathutil';
import { SeqPos, SeqLen } from './sequence';
import { PairHMM, StateIndex, StateTypeFunction, StatePath, AncestorLength, DescendantLength, PairHMMStateType, getStartState } from './hmm';
import { PairwiseAlignment } from './pairalign';
import { MostProbableStatePath } from './smide';

// Implement the following typedefs functions with the given function signatures using the implementation strategies shown
// AlignmentEnvelope: (SeqPos, SeqPos, StateIndex) => boolean;
export type AlignmentEnvelopeIndicator = (x: SeqPos, y: SeqPos, state: StateIndex) => boolean;

export interface AlignmentEnvelope {
    visits: AlignmentEnvelopeIndicator;
}

// Implementing the various types of AlignmentEnvelope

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

export type CoordEnvelopeParams = { begin: SeqPos; end: SeqPos }[];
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

export function FullEnvelope(Lx: SeqLen, Ly: SeqLen, N: StateIndex): AlignmentEnvelope {
    return {
        visits: (x, y, state) => x >= 0 && x <= Lx && y >= 0 && y <= Ly && state >= 0 && state < N,
    };
}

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
