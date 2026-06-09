import { StatePathEnvelope, CoordEnvelope, FullEnvelope, AlignmentBandedEnvelope, LocalAlignmentEnvelope } from '../envelope';
import { PairwiseAlignment } from '../pairalign';
import { PairHMM, PairHMMStateType, StateTypeFunction, StateIndex } from '../hmm';
import { SymIndex } from '../sequence';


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
        getLogEmissionFunction: () => (state: StateIndex,
                                    ancestorSymbol: SymIndex | null,
                                    descendantSymbol: SymIndex | null) => {
            const real =
                state === 0 || state === 4 ? (ancestorSymbol === null && descendantSymbol === null ? 1 : 0)
                : state === 1 ? (ancestorSymbol === null || descendantSymbol === null ? 0 : (ancestorSymbol === descendantSymbol ? mockMatchPairProb : mockMismatchPairProb))
                : state === 2 ? ((ancestorSymbol === null && descendantSymbol !== null) ? (1/4) : 0)
                : state === 3 ? ((ancestorSymbol !== null && descendantSymbol === null) ? (1/4) : 0)
                : 0;
            return real > 0 ? Math.log(real) : -Infinity;
        },
        getLogTransitionMatrix: () => {
            const realT = [
                [0, 0.3, 0.3, 0.2, 0.2],  // S -> [S, M, I, D, E]
                [0, 0.7, 0.1, 0.1, 0.1],  // M -> [S, M, I, D, E]
                [0, 0.2, 0.6, 0.1, 0.1],  // I -> [S, M, I, D, E]
                [0, 0.3, 0, 0.6, 0.1],    // D -> [S, M, I, D, E]. NB D->I is 0
                [0, 0, 0, 0, 1],          // E -> [S, M, I, D, E]
            ];
            return realT.map(row => row.map(x => x > 0 ? Math.log(x) : -Infinity));
        },
    }
}
describe('AlignmentEnvelope Implementations', () => {
    test('StatePathEnvelope visits() indicator', async () => {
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

    test('CoordEnvelope visits() indicator', async () => {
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

    test('FullEnvelope visits() indicator', async () => {
        const Lx = 2;
        const Ly = 2;
        const N = 2;
        const envelope = FullEnvelope(Lx, Ly, N);

        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(2, 2, 1)).toBe(true);
        expect(envelope.visits(2, 2, 2)).toBe(false);
    });

    test('AlignmentBandedEnvelope visits() indicator', async () => {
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

    test('AlignmentBandedEnvelope satisfies xend(Ly)=Lx+1 with skewed trailing region', async () => {
        // Regression test for the long-SBC AlignSubtree traceback bug:
        // when the last matched pair in the guide is far from (Lx, Ly)
        // and the trailing region is highly skewed (many residues in
        // one sequence but not the other), the old sentinel
        // (Lx+1, Ly+1) caused the linear-interpolation curve f(y) to
        // miss the endpoint, leaving xend(Ly) < Lx+1 — which violates
        // the connectivity requirement stated in §"Coordinate-based
        // envelope" of the LaTeX spec and produced empty Forward DP
        // cells at (Lx, Ly), breaking traceback.
        //
        // Reproducer: guide = [[3,0],[4,1],[5,7]], Lx=29, Ly=8, K=20.
        // Trailing region is 1 I + 23 D from (5,7) to (29,8).
        const Lx = 29;
        const Ly = 8;
        const N = 5;
        const bandWidth = 20;
        const A = new PairwiseAlignment([[3, 0], [4, 1], [5, 7]], Lx, Ly);
        const envelope = AlignmentBandedEnvelope(Lx, Ly, N, mockStateTypeFunction, A, bandWidth);

        // The alignment-endpoint cell (Lx, Ly) must be reachable for
        // some state, otherwise Forward DP cannot reach E at the end.
        // After the fix, the D-state escape covers it.
        const reachable = [0, 1, 2, 3, 4].some(s => envelope.visits(Lx, Ly, s));
        expect(reachable).toBe(true);

        // The D-state escape specifically should let us walk x from
        // its last in-band value to Lx along y=Ly via deletions.
        expect(envelope.visits(Lx, Ly, 3)).toBe(true);  // 3 = D state in mock HMM
    });

    test('AlignmentBandedEnvelope handles empty guidepair with Ly=0', async () => {
        // Regression test for the second long-SBC failure class
        // (2026-05-30 fix #2): when the guidepair is empty and Ly=0
        // (descendant has zero residues), the `while (y < yNext)`
        // loop never iterates and `f` has only the initial [0]
        // entry.  Without explicit enforcement of the connectivity
        // requirement xend(Ly)=Lx+1, the band stays centered at x=0
        // and cells near (Lx, 0) fall outside the envelope.
        const Lx = 13;
        const Ly = 0;
        const N = 5;
        const bandWidth = 20;
        const A = new PairwiseAlignment([], Lx, Ly);
        const envelope = AlignmentBandedEnvelope(Lx, Ly, N, mockStateTypeFunction, A, bandWidth);

        // (Lx, Ly) corner must be reachable for some state.
        const reachable = [0, 1, 2, 3, 4].some(s => envelope.visits(Lx, Ly, s));
        expect(reachable).toBe(true);

        // D-state walk x=1..Lx along y=0 (delete all m residues).
        for (let x = 1; x <= Lx; x++) {
            expect(envelope.visits(x, 0, 3)).toBe(true);  // 3 = D state in mock HMM
        }
    });

    test('LocalAlignmentEnvelope visits and iterator', async () => {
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