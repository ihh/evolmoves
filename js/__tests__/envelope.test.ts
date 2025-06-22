import { StatePathEnvelope, CoordEnvelope, FullEnvelope, AlignmentBandedEnvelope, LocalAlignmentEnvelope } from '../envelope';
import { PairwiseAlignment } from '../pairalign';
import { PairHMM, PairHMMStateType, StateTypeFunction, StateIndex, MostProbableStatePath } from '../hmm';
import { SymIndex, SeqLen, SeqPos } from '../sequence';


const mockMatchProb = 0.7;
const mockMatchPairProb = mockMatchProb / 4; // Assuming unfirom distribution over nucleotides
const mockMismatchPairProb = (1 - mockMatchProb) / 12;

const mockStateTypeFunction: StateTypeFunction = (state: StateIndex) => {
    switch (state) {
        case 0: return PairHMMStateType.StateTypeS; // Start state
        case 1: return PairHMMStateType.StateTypeM; // Match state
        case 2: return PairHMMStateType.StateTypeI; // Insertion state
        case 3: return PairHMMStateType.StateTypeD; // Deletion state
        case 4: return PairHMMStateType.StateTypeE; // End state
        default: throw new Error(`Unknown state: ${state}`);
    }
};

function mockPairHMM(): PairHMM {
    return {
        getNumStates: () => 5,
        getAlphabet: () => ['A', 'C', 'G', 'T'],
        getStateTypeFunction: () => mockStateTypeFunction,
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
    test('StatePathEnvelope visits() indicator', () => {
        const hmm = mockPairHMM();

        const statePath = [0, 1, 2, 3, 4];
        const envelope = StatePathEnvelope(hmm, statePath);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(1, 1, 1)).toBe(true);
        expect(envelope.visits(1, 2, 2)).toBe(true);
        expect(envelope.visits(2, 2, 3)).toBe(true);
        expect(envelope.visits(2, 2, 4)).toBe(true);
        expect(envelope.visits(5, 5, 5)).toBe(false);

    });

    test('CoordEnvelope visits() indicator', () => {
        const params = [
            { begin: 0, end: 2 },
            { begin: 1, end: 4 },
        ];
        const nStates = 3;
        const stateType: StateTypeFunction = (state: StateIndex) => {
            switch (state) {
                case 0: return PairHMMStateType.StateTypeS; // Start state
                case 1: return PairHMMStateType.StateTypeD; // Delete state
                default: throw new Error(`Unknown state: ${state}`);
            };
        };
        
        const envelope = CoordEnvelope(params, nStates, stateType);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(0, 0, 1)).toBe(true);
        expect(envelope.visits(1, 0, 0)).toBe(true);
        expect(envelope.visits(1, 0, 1)).toBe(true);
        expect(envelope.visits(2, 0, 0)).toBe(false);
        expect(envelope.visits(2, 0, 1)).toBe(true);
        expect(envelope.visits(0, 1, 0)).toBe(false);
        expect(envelope.visits(0, 1, 1)).toBe(false);
        expect(envelope.visits(1, 1, 0)).toBe(true);
        expect(envelope.visits(2, 1, 0)).toBe(true);
        expect(envelope.visits(3, 1, 0)).toBe(true);
        expect(envelope.visits(4, 1, 0)).toBe(false);
        expect(envelope.visits(0, 2, 0)).toBe(false);
    });

    test('FullEnvelope visits() indicator', () => {
        const Lx = 2;
        const Ly = 2;
        const N = 2;
        const envelope = FullEnvelope(Lx, Ly, N);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(2, 2, 1)).toBe(true);
        expect(envelope.visits(2, 2, 2)).toBe(false);
    });

    test('AlignmentBandedEnvelope visits() indicator', () => {
        const Lx = 5;
        const Ly = 5;
        const N = 3;
        const bandWidth = 2;
        const A = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], Lx, Ly);
        const envelope = AlignmentBandedEnvelope(Lx, Ly, N, mockStateTypeFunction, A, bandWidth);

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

    });

    test('LocalAlignmentEnvelope visits and iterator', () => {
        const hmm = mockPairHMM();
        const Lx = 5;
        const Ly = 5;
        const N = 3;
        const bandWidth = 2;
        const x1 = 1, y1 = 1, x2 = 4, y2 = 4;
        const A = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], Lx, Ly);
        const envelope = LocalAlignmentEnvelope(hmm, Lx, Ly, N, mockStateTypeFunction, A, bandWidth, x1, y1, x2, y2);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(1, 1, 1)).toBe(true);
        expect(envelope.visits(3, 3, 2)).toBe(true);
        expect(envelope.visits(4, 4, 2)).toBe(false);
    });
});