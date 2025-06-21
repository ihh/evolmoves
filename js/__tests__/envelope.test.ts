import { StatePathEnvelope, CoordEnvelope, FullEnvelope, AlignmentBandedEnvelope, LocalAlignmentEnvelope } from '../envelope';
import { PairwiseAlignment } from '../pairalign';
import { PairHMM, PairHMMStateType, StateIndex, MostProbableStatePath } from '../hmm';
import { SymIndex, SeqLen, SeqPos } from '../sequence';


const mockMatchProb = 0.7;
const mockMatchPairProb = mockMatchProb / 4; // Assuming unfirom distribution over nucleotides
const mockMismatchPairProb = (1 - mockMatchProb) / 12;

function mockPairHMM(): PairHMM {
    return {
        getNumStates: () => 5,
        getAlphabet: () => ['A', 'C', 'G', 'T'],
        getStateTypeFunction: () => (state: StateIndex) => {
            switch (state) {
                case 0: return PairHMMStateType.StateTypeS;
                case 1: return PairHMMStateType.StateTypeM;
                case 2: return PairHMMStateType.StateTypeI;
                case 3: return PairHMMStateType.StateTypeD;
                case 4: return PairHMMStateType.StateTypeE;
                default: throw new Error(`Unknown state: ${state}`);
            }
        },
        getEmissionFunction: () => (state: StateIndex,
                                    ancestorSymbol: SymIndex | null,
                                    descendantSymbol: SymIndex | null) => {
            // Mock emission probabilities
            if (state === 0 || state === 4) return ancestorSymbol === null && descendantSymbol === null ? 1 : 0; // S, E
            if (state === 1) return (ancestorSymbol === null || descendantSymbol === null ? 0 : (ancestorSymbol === descendantSymbol ? mockMatchPairProb : mockMismatchPairProb)); // M
            if (state === 2) return (ancestorSymbol === null && descendantSymbol !== null) ? (1/4) : 0; // I
            if (state === 3) return (ancestorSymbol !== null && descendantSymbol === null) ? (1/4) : 0; // D
            return 0;
        },
        getTransitionMatrix: () => [
            [0, 0.3, 0.3, 0.2, 0.2],  // S -> [S, M, I, D, E]
            [0, 0.7, 0.1, 0.1, 0.1],  // M -> [S, M, I, D, E]
            [0, 0.2, 0.6, 0.1, 0.1],  // I -> [S, M, I, D, E]
            [0, 0.3, 0, 0.6, 0.1],    // D -> [S, M, I, D, E]. NB D->I is 0
            [0, 0, 0, 0, 1],          // E -> [S, M, I, D, E]
        ], 
    }
}
describe('AlignmentEnvelope Implementations', () => {
    test('StatePathEnvelope visits and iterator', () => {
        const hmm = mockPairHMM();

        const statePath = [0, 1, 2, 3, 4];
        const envelope = StatePathEnvelope(hmm, statePath);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(1, 1, 1)).toBe(true);
        expect(envelope.visits(1, 2, 2)).toBe(true);
        expect(envelope.visits(2, 2, 3)).toBe(true);
        expect(envelope.visits(2, 2, 4)).toBe(true);
        expect(envelope.visits(5, 5, 5)).toBe(false);

        const iterator = envelope.iterator();
        const results = [];
        while (!iterator.done()) {
            results.push(iterator.current());
            iterator.next();
        }
        expect(results).toEqual([
            [0, 0, 0],
            [1, 1, 1],
            [1, 2, 2],
            [2, 2, 3],
            [2, 2, 4],
        ]);
    });

    test('CoordEnvelope visits and iterator', () => {
        const params = [
            { begin: 0, end: 2 },
            { begin: 1, end: 4 },
        ];
        const nStates = 3;
        const envelope = CoordEnvelope(params, nStates);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(1, 0, 0)).toBe(true);
        expect(envelope.visits(2, 0, 0)).toBe(false);
        expect(envelope.visits(0, 1, 0)).toBe(false);
        expect(envelope.visits(1, 1, 0)).toBe(true);
        expect(envelope.visits(2, 1, 0)).toBe(true);
        expect(envelope.visits(3, 1, 0)).toBe(true);
        expect(envelope.visits(4, 1, 0)).toBe(false);
        expect(envelope.visits(0, 2, 0)).toBe(false);

        const iterator = envelope.iterator();
        const results = [];
        while (!iterator.done()) {
            results.push(iterator.current());
            iterator.next();
        }
        expect(results).toEqual([
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 2],
            [1, 0, 0],
            [1, 0, 1],
            [1, 0, 2],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 2],
            [2, 1, 0],
            [2, 1, 1],
            [2, 1, 2],
            [3, 1, 0],
            [3, 1, 1],
            [3, 1, 2],
        ]);
    });

    test('FullEnvelope visits and iterator', () => {
        const Lx = 2;
        const Ly = 2;
        const N = 2;
        const envelope = FullEnvelope(Lx, Ly, N);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(2, 2, 1)).toBe(true);
        expect(envelope.visits(2, 2, 2)).toBe(false);

        const iterator = envelope.iterator();
        const results = [];
        while (!iterator.done()) {
            results.push(iterator.current());
            iterator.next();
        }
        expect(results).toEqual([
            [0, 0, 0],
            [0, 0, 1],
            [1, 0, 0],
            [1, 0, 1],
            [2, 0, 0],
            [2, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 1, 0],
            [1, 1, 1],
            [2, 1, 0],
            [2, 1, 1],
            [0, 2, 0],
            [0, 2, 1],
            [1, 2, 0],
            [1, 2, 1],
            [2, 2, 0],
            [2, 2, 1],
        ]);
    });

    test('AlignmentBandedEnvelope visits and iterator', () => {
        const Lx = 5;
        const Ly = 5;
        const N = 3;
        const bandWidth = 2;
        const A = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], Lx, Ly);
        const envelope = AlignmentBandedEnvelope(Lx, Ly, N, A, bandWidth);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(1, 1, 1)).toBe(true);
        expect(envelope.visits(4, 4, 2)).toBe(true);
        expect(envelope.visits(6, 6, 3)).toBe(false);

        expect(envelope.visits(3, 3, 0)).toBe(true);
        expect(envelope.visits(3, 4, 0)).toBe(true);
        expect(envelope.visits(3, 5, 0)).toBe(false);
        expect(envelope.visits(3, 6, 0)).toBe(false);

        expect(envelope.visits(4, 3, 0)).toBe(true);
        expect(envelope.visits(4, 4, 0)).toBe(true);
        expect(envelope.visits(4, 5, 0)).toBe(true);
        expect(envelope.visits(4, 6, 0)).toBe(false);

        expect(envelope.visits(5, 3, 0)).toBe(false);
        expect(envelope.visits(5, 4, 0)).toBe(true);
        expect(envelope.visits(5, 5, 0)).toBe(true);
        expect(envelope.visits(5, 6, 0)).toBe(false);

        const iterator = envelope.iterator();
        const results = [];
        while (!iterator.done()) {
            results.push(iterator.current());
            iterator.next();
        }
        expect(results.length).toBeGreaterThan(0);
//        console.warn({results});
    });

    test('LocalAlignmentEnvelope visits and iterator', () => {
        const hmm = mockPairHMM();
        const Lx = 5;
        const Ly = 5;
        const N = 3;
        const bandWidth = 2;
        const x1 = 1, y1 = 1, x2 = 4, y2 = 4;
        const A = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], Lx, Ly);
        const envelope = LocalAlignmentEnvelope(hmm, Lx, Ly, N, A, bandWidth, x1, y1, x2, y2);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(1, 1, 1)).toBe(true);
        expect(envelope.visits(3, 3, 2)).toBe(true);
        expect(envelope.visits(4, 4, 2)).toBe(false);

        const iterator = envelope.iterator();
        const results = [];
        while (!iterator.done()) {
            results.push(iterator.current());
            iterator.next();
        }
        expect(results.length).toBeGreaterThan(0);
    });
});