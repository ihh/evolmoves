import { SeqPos, SeqLen } from './sequence';
import { PairHMM, StateIndex, StatePath, AncestorLength, DescendantLength, MostProbableStatePath, PairHMMStateType, getStartState } from './hmm';
import { PairwiseAlignment } from './pairalign';

export interface Iterator<T> {
    done(): boolean;
    current(): T;
    next(): void;
}

// Implement the following typedefs functions with the given function signatures using the implementation strategies shown
// AlignmentEnvelope: (SeqPos, SeqPos, StateIndex) => boolean;
export type AlignmentEnvelopeVisits = (x: SeqPos, y: SeqPos, state: StateIndex) => boolean;

// AlignmentEnvelopeIterator: Iterator<[SeqPos, SeqPos, StateIndex]>
export interface AlignmentEnvelopeIterator extends Iterator<[SeqPos, SeqPos, StateIndex]> {
    // No additional methods needed; it inherits from Iterator
}

export interface AlignmentEnvelope {
    visits: AlignmentEnvelopeVisits;
    iterator(): AlignmentEnvelopeIterator;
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
        },
        iterator: () => {
            let index = 0;
            return {
                done: () => index >= pathCells.length,
                current: () => pathCells[index] || null,
                next: () => { index++; },
            };
        },
    };
}

export function CoordEnvelope(params: { begin: SeqPos; end: SeqPos }[], nStates: StateIndex): AlignmentEnvelope {
    return {
        visits: (x, y, state) => {
            return y >= 0 && y < params.length && params[y].begin <= x && x < params[y].end && state >= 0 && state < nStates;
        },
        iterator: () => {
            let y = 0, x = params[0]?.begin || 0, state = 0;
            return {
                done: () => y >= params.length,
                current: () => [x, y, state],
                next: () => {
                    state++;
                    if (state >= nStates) {
                        state = 0;
                        x++;
                        if (x >= params[y].end) {
                            y++;
                            if (y < params.length) {
                                x = params[y].begin;
                            }
                        }
                    }
                },
            };
        },
    };
}

export function FullEnvelope(Lx: SeqLen, Ly: SeqLen, N: StateIndex): AlignmentEnvelope {
    return {
        visits: (x, y, state) => x <= Lx && y <= Ly && state < N,
        iterator: () => {
            let x = 0, y = 0, state = 0;
            return {
                done: () => y > Ly,
                current: () => [x, y, state],
                next: () => {
                    state++;
                    if (state >= N) {
                        state = 0;
                        x++;
                        if (x > Lx) {
                            x = 0;
                            y++;
                        }
                    }
                },
            };
        },
    };
}

export function AlignmentBandedEnvelope(Lx: SeqLen, Ly: SeqLen, N: StateIndex, A: PairwiseAlignment, bandWidth: number): AlignmentEnvelope {
    const params: { begin: SeqPos; end: SeqPos }[] = [];
    const f: number[] = [0];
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

 //   console.warn({pairs:A.getPairs(),Lx,Ly,f,params});

    return CoordEnvelope(params, N);
}

export function LocalAlignmentEnvelope(hmm: PairHMM, Lx: SeqLen, Ly: SeqLen, N: StateIndex, A: PairwiseAlignment, bandWidth: number, x1: SeqPos, y1: SeqPos, x2: SeqPos, y2: SeqPos): AlignmentEnvelope {
    const bandedEnvelope = AlignmentBandedEnvelope(x2 - x1, y2 - y1, N, A, bandWidth);
    const statePathEnvelope = StatePathEnvelope(hmm,MostProbableStatePath(hmm,A, Lx, Ly));
    return {
        visits: (x, y, state) => {
            if (x1 <= x && x < x2 && y1 <= y && y < y2) {
                return bandedEnvelope.visits(x - x1, y - y1, state);
            }
            return statePathEnvelope.visits(x, y, state);
        },
        iterator: () => {
            const bandedIterator = bandedEnvelope.iterator();
            const statePathIterator = statePathEnvelope.iterator();
            while (!bandedIterator.done() && bandedIterator.current()[0] < x1)
                bandedIterator.next();
            return {
                done: () => statePathIterator.done(),
                current: () => {
                    if (!statePathIterator.done()) {
                        const currentState = statePathIterator.current();
                        const [x, y, state] = currentState;
                        if (x < x1 || x >= x2)
                            return currentState;
                    }
                    return bandedIterator.current();
                },
                next: () => {
                    if (!statePathIterator.done()) {
                            const currentState = statePathIterator.current();
                            const [x, y, state] = currentState;
                            if (x >= x1 && x < x2) {
                                if (!bandedIterator.done() && bandedIterator.current()[0] < x2)
                                    bandedIterator.next();
                                if (bandedIterator.done() || bandedIterator.current()[0] >= x2) {
                                    while (!statePathIterator.done() && statePathIterator.current()[0] < x2)
                                        statePathIterator.next();
                                    return;
                                }
                            }
                            statePathIterator.next();
                            if (!statePathIterator.done() && statePathIterator.current()[0] >= x1
                                && (bandedIterator.done() || bandedIterator.current()[0] >= x2)) {
                                while (!statePathIterator.done() && statePathIterator.current()[0] < x2)
                                    statePathIterator.next();
                            }
                    }
                },
            };
        },
    };
}
