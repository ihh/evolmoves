import { PairHMM, StateIndex, PairHMMStateType,
    GapProb, logGapProb,
    StatePathToPairAlign,
    logPathTransProb, logPairAlignEmitProb,
    logPathEmitProb, logPathProb, logPairAlignGapProb,
    logPairAlignProb, AlignTraceback, AncestorLength,
    DescendantLength, MostProbableStatePath,
    initGapTracebackState } from '../hmm';
import { SymIndex } from '../sequence';
import { PairwiseAlignment } from '../pairalign';

type GapDPMatrix = {
    finalProb: number;
    mx: number[][][];
    t: number[][];
    I: StateIndex,
    D: StateIndex,
};
function calcGapDPMatrix(
  hmm: PairHMM,
  X: StateIndex,
  Y: StateIndex,
  I: StateIndex,
  D: StateIndex,
  i: number,
  j: number
): GapDPMatrix {
    const t = hmm.getTransitionMatrix();
    const mx = Array.from({length:i+1}, () => Array.from({length:j+1}, () => Array(hmm.getNumStates()).fill(0)));
    mx[0][0][X] = 1;
    for (let m : number = 0; m <= i; ++m)
        for (let n : number = 0; n <= j; ++n) {
            if (m > 0) {
                mx[m][n][D] = mx[m-1][n][X] * t[X][D];
                if (X != D)
                    mx[m][n][D] += mx[m-1][n][D] * t[D][D];
                if (X != I)
                    mx[m][n][D] += mx[m-1][n][I] * t[I][D];
            }
            if (n > 0) {
                mx[m][n][I] = mx[m][n-1][X] * t[X][I];
                if (X != I)
                    mx[m][n][I] += mx[m][n-1][I] * t[I][I];
                if (X != D)
                    mx[m][n][I] += mx[m][n-1][D] * t[D][I];
            }
        }
    let finalProb : number = mx[i][j][I] * t[I][Y] + mx[i][j][D] * t[D][Y];
    if (X != D && X != I)
        finalProb += mx[i][j][X] * t[X][Y];
            
    return { finalProb, mx, t, I, D };
}

function calcDeleteTraceProbFromGapMatrix(
    g: GapDPMatrix,
    currentState: StateIndex,
    i: number,
    j: number
) : number {
    const { finalProb, t, mx, I, D } = g;
    const qDelete = mx[i][j][D] * t[D][currentState];
    const qInsert = mx[i][j][I] * t[I][currentState];
    return qDelete / (qDelete + qInsert);
}

// Tests:
// For given (hmm,X,Y,I,D,i,j), compare GapProb to calcGapDPMatrix->finalProb
// For given (hmm,X,Y,I,D,i,j), compare pDelete from initGapTracebackState to calcGapDPMatrix->calcDeleteTraceProbFromGapMatrix
// Try calling update(D) and update(I) a few times and check that pDelete changes as expected.

describe('GapProb and GapTraceback Tests', () => {
    let hmm: PairHMM;
    let X: StateIndex, Y: StateIndex, I: StateIndex, D: StateIndex;

    beforeEach(() => {
        // Mock PairHMM instance
        hmm = {
            getNumStates: () => 4,
            getAlphabet: () => [],
            getTransitionMatrix: () => [
                [0.1, 0.2, 0.3, 0.4],  // X -> [X, Y, I, D]
                [0, 1, 0, 0],          // Y -> [X, Y, I, D]
                [0, 0.1, 0.7, 0.2],    // I -> [X, Y, I, D]
                [0, 0.2, 0.2, 0.6],    // D -> [X, Y, I, D]
            ],
            getEmissionFunction: () => () => 0.5,
            getStateTypeFunction: () => (state: StateIndex) => state,
        };
        X = 0;
        Y = 1;
        I = 2;
        D = 3;
    });

    it('reference for GapProb matches explicit calculation', () => {
        const i = 2, j = 2;
        const gapMatrix = calcGapDPMatrix(hmm, X, Y, I, D, i, j);

        // check reference value against explicit summation
        const t_XI = hmm.getTransitionMatrix()[X][I];
        const t_XD = hmm.getTransitionMatrix()[X][D];
        const t_II = hmm.getTransitionMatrix()[I][I];
        const t_ID = hmm.getTransitionMatrix()[I][D];
        const t_DI = hmm.getTransitionMatrix()[D][I];
        const t_DD = hmm.getTransitionMatrix()[D][D];
        const t_IY = hmm.getTransitionMatrix()[I][Y];
        const t_DY = hmm.getTransitionMatrix()[D][Y];
        expect(gapMatrix.finalProb).toBeCloseTo(  t_XI*t_II*t_ID*t_DD*t_DY  // IIDD
                                                + t_XD*t_DD*t_DI*t_II*t_IY  // DDII
                                                + t_XI*t_ID*t_DI*t_ID*t_DY  // IDID
                                                + t_XD*t_DI*t_ID*t_DI*t_IY  // DIDI
                                                + t_XI*t_ID*t_DD*t_DI*t_IY  // IDDI
                                                + t_XD*t_DI*t_II*t_ID*t_DY  // DIID
                                                , 5);
        });

    it('should calculate GapProb and logGapProb correctly', () => {
        const i = 2, j = 2;
        const gapMatrix = calcGapDPMatrix(hmm, X, Y, I, D, i, j);

        const gp = GapProb(hmm, X, Y, I, D, i, j);
        expect(gp).toBeCloseTo(gapMatrix.finalProb, 5);

        const lgp = logGapProb(hmm, X, Y, I, D, i, j);
        expect(lgp).toBeCloseTo(Math.log(gapMatrix.finalProb), 5);
    });

    it('reference for GapTraceback->pDelete matches explicit calculation', () => {
        const i = 2, j = 2;
        const gapMatrix = calcGapDPMatrix(hmm, X, Y, I, D, i, j);
        const pDelete_expected = calcDeleteTraceProbFromGapMatrix(gapMatrix, Y, i, j);

        // check reference value against explicit summation
        const t_XI = hmm.getTransitionMatrix()[X][I];
        const t_XD = hmm.getTransitionMatrix()[X][D];
        const t_II = hmm.getTransitionMatrix()[I][I];
        const t_ID = hmm.getTransitionMatrix()[I][D];
        const t_IY = hmm.getTransitionMatrix()[I][Y];
        const t_DI = hmm.getTransitionMatrix()[D][I];
        const t_DD = hmm.getTransitionMatrix()[D][D];
        const t_DY = hmm.getTransitionMatrix()[D][Y];
        
        const qDelete = t_XI*t_II*t_ID*t_DD + t_XI*t_ID*t_DI*t_ID + t_XD*t_DI*t_II*t_ID;
        const qInsert = t_XD*t_DD*t_DI*t_II + t_XD*t_DI*t_ID*t_DI + t_XI*t_ID*t_DD*t_DI;
        expect(pDelete_expected).toBeCloseTo(qDelete*t_DY / (qDelete*t_DY + qInsert*t_IY), 5);
    });

    it('should calculate pDelete correctly at start of GapTraceback', () => {
        const i = 2, j = 2;
        const gapMatrix = calcGapDPMatrix(hmm, X, Y, I, D, i, j);
        const pDelete_expected = calcDeleteTraceProbFromGapMatrix(gapMatrix, Y, i, j);

        const tracebackState = initGapTracebackState(hmm, X, Y, I, D, i, j);
        expect(tracebackState.pDelete()).toBeCloseTo(pDelete_expected, 5);
    });

    it('should update pDelete correctly after first D in GapTraceback', () => {
        let i = 2, j = 2;
        const gapMatrix = calcGapDPMatrix(hmm, X, Y, I, D, i, j);
        const tracebackState = initGapTracebackState(hmm, X, Y, I, D, i, j);
        
        const pDelete_init = calcDeleteTraceProbFromGapMatrix(gapMatrix, Y, i, j);
        expect(tracebackState.pDelete()).toBeCloseTo(pDelete_init, 5);

        tracebackState.update(D);
        const pDelete_after_D = calcDeleteTraceProbFromGapMatrix(gapMatrix, D, i-1, j);
        expect(tracebackState.pDelete()).toBeCloseTo(pDelete_after_D, 5);
    });
});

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
            if (state === 0 || state === 4) return ancestorSymbol === null && descendantSymbol === null ? 1 : 0; // S
            if (state === 1) return (ancestorSymbol === null || descendantSymbol === null ? 0 : (ancestorSymbol === descendantSymbol ? 0.7 : (0.3/3))); // M
            if (state === 2) return (ancestorSymbol === null && descendantSymbol !== null) ? (1/4) : 0; // I
            if (state === 3) return (ancestorSymbol !== null && descendantSymbol === null) ? (1/4) : 0; // D
            return 0;
        },
        getTransitionMatrix: () => [
            [0, 0.3, 0.3, 0.2, 0.2],  // S -> [S, M, I, D, E]
            [0, 0.7, 0.1, 0.1, 0.1],  // M -> [S, M, I, D, E]
            [0, 0.2, 0.6, 0.1, 0.1],  // I -> [S, M, I, D, E]
            [0, 0.2, 0.1, 0.6, 0.1],  // D -> [S, M, I, D, E]
            [0, 0, 0, 0, 1],          // E -> [S, M, I, D, E]
        ], 
    }
}

describe('logPathTransProb Tests', () => {
    let hmm: PairHMM;
    let path: StateIndex[];

    beforeEach(() => {
        // Mock PairHMM instance
        hmm = mockPairHMM();
    });

    it('should calculate logPathTransProb correctly for a valid path', () => {
        path = [0, 2, 1, 3]; // S -> M -> I -> E
        const logProb = logPathTransProb(hmm, path);

        const transitionMatrix = hmm.getTransitionMatrix();
        const expectedLogProb = Math.log(transitionMatrix[0][2]) +
                                Math.log(transitionMatrix[2][1]) +
                                Math.log(transitionMatrix[1][3]);

        expect(logProb).toBeCloseTo(expectedLogProb, 5);
    });

    it('should return 0 for a path with no transitions', () => {
        path = [0]; // Single state path
        const logProb = logPathTransProb(hmm, path);

        expect(logProb).toBe(0);
    });
});

// Fixing tests for the newly implemented functions in hmm.ts

describe('logPairAlignEmitProb Tests', () => {
  it('should calculate logPairAlignEmitProb correctly', () => {
    const hmm = mockPairHMM();
    const pairwise = new PairwiseAlignment([[0, 0], [1, 1]], 2, 2);
    const profileX = [[0.5, 0.5], [0.5, 0.5]];
    const profileY = [[0.5, 0.5], [0.5, 0.5]];

    const result = logPairAlignEmitProb(hmm, pairwise, profileX, profileY);
    expect(result).toBeCloseTo(Math.log(0.5) * 2, 5);
  });
});

describe('StatePathToPairAlign Tests', () => {
  it('should convert StatePath to PairwiseAlignment correctly', () => {
    const hmm = mockPairHMM();
    const path = [1, 2, 1, 3];

    const result = StatePathToPairAlign(hmm, path);
    expect(result.getPairs()).toEqual([[0, 0], [2, 2]]);
  });
});

describe('logPathEmitProb Tests', () => {
  it('should calculate logPathEmitProb correctly', () => {
    const hmm = mockPairHMM();
    const path = [1, 2, 1, 3];
    const profileX = [[0.5, 0.5], [0.5, 0.5]];
    const profileY = [[0.5, 0.5], [0.5, 0.5]];

    const result = logPathEmitProb(hmm, path, profileX, profileY);
    expect(result).toBeCloseTo(Math.log(0.5) * 2, 5);
  });
});

describe('logPathProb Tests', () => {
  it('should calculate logPathProb correctly', () => {
    const hmm = mockPairHMM();
    const path = [1, 2, 1, 3];
    const profileX = [[0.5, 0.5], [0.5, 0.5]];
    const profileY = [[0.5, 0.5], [0.5, 0.5]];

    const result = logPathProb(hmm, path, profileX, profileY);
    expect(result).toBeCloseTo(Math.log(0.5) * 2 + Math.log(0.1) * 3, 5);
  });
});

describe('logPairAlignGapProb Tests', () => {
  it('should calculate logPairAlignGapProb correctly', () => {
    const hmm = mockPairHMM();
    const pairwise = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);

    const result = logPairAlignGapProb(hmm, pairwise, 3, 3);
    expect(result).toBeCloseTo(Math.log(0.1) * 2, 5);
  });
});

describe('logPairAlignProb Tests', () => {
  it('should calculate logPairAlignProb correctly', () => {
    const hmm = mockPairHMM();
    const pairwise = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);
    const profileX = [[0.5, 0.5], [0.5, 0.5]];
    const profileY = [[0.5, 0.5], [0.5, 0.5]];

    const result = logPairAlignProb(hmm, pairwise, profileX, profileY);
    expect(result).toBeCloseTo(Math.log(0.5) * 2 + Math.log(0.1) * 2, 5);
  });
});

describe('AlignTraceback Tests', () => {
  it('should perform AlignTraceback correctly', () => {
    const hmm = mockPairHMM();
    const pairwise = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);

    const result = AlignTraceback(hmm, 3, 3, pairwise);
    expect(result).toEqual([1, 2, 1, 3]);
  });
});

describe('AncestorLength Tests', () => {
  it('should calculate AncestorLength correctly', () => {
    const hmm = mockPairHMM();
    const path = [0, 1, 2, 1, 2, 3];

    const result = AncestorLength(hmm, path);
    expect(result).toBe(4);
  });
});

describe('DescendantLength Tests', () => {
  it('should calculate DescendantLength correctly', () => {
    const hmm = mockPairHMM();
    const path = [1, 2, 1, 2];

    const result = DescendantLength(hmm, path);
    expect(result).toBe(4);
  });
});

describe('MostProbableStatePath Tests', () => {
  it('should calculate MostProbableStatePath correctly', () => {
    const pairwise = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);

    const result = MostProbableStatePath(pairwise, 3, 3);
    expect(result).toEqual([1, 2, 1, 3]);
  });
});
