import { PairHMM, StateIndex, PairHMMStateType,
    GapProb, logGapProb,
    StatePathToPairAlign,
    logPathTransProb, logPairAlignEmitProb,
    logPathEmitProb, logPairAlignGapProb,
    logPairAlignProb, AlignTraceback, AncestorLength,
    DescendantLength,
    initGapTracebackState } from '../hmm';
import { SymIndex } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { MostProbableStatePath } from '../smide';
import { Util } from '../mathutil';

type GapDPMatrix = {
    finalProb: number;
    mx: number[][][];
    t: number[][];
    I: StateIndex,
    D: StateIndex,
};
function realTransitionMatrix(hmm: PairHMM): number[][] {
    return hmm.getLogTransitionMatrix().map(row => row.map(Math.exp));
}

function calcGapDPMatrix(
  hmm: PairHMM,
  X: StateIndex,
  Y: StateIndex,
  I: StateIndex,
  D: StateIndex,
  i: number,
  j: number
): GapDPMatrix {
    const t = realTransitionMatrix(hmm);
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
        const realT = [
            [0.1, 0.2, 0.3, 0.4],  // X -> [X, Y, I, D]
            [0, 1, 0, 0],          // Y -> [X, Y, I, D]
            [0, 0.1, 0.7, 0.2],    // I -> [X, Y, I, D]
            [0, 0.2, 0.2, 0.6],    // D -> [X, Y, I, D]
        ];
        hmm = {
            getNumStates: () => 4,
            getAlphabet: () => [],
            getLogTransitionMatrix: () => realT.map(row => row.map(x => x > 0 ? Math.log(x) : -Infinity)),
            getLogEmissionFunction: () => () => Math.log(0.5),
            getStateTypeFunction: () => (state: StateIndex) => state,
        };
        X = 0;
        Y = 1;
        I = 2;
        D = 3;
    });

    it('reference for GapProb matches explicit calculation', async () => {
        const i = 2, j = 2;
        const gapMatrix = calcGapDPMatrix(hmm, X, Y, I, D, i, j);

        // check reference value against explicit summation
        const t_XI = realTransitionMatrix(hmm)[X][I];
        const t_XD = realTransitionMatrix(hmm)[X][D];
        const t_II = realTransitionMatrix(hmm)[I][I];
        const t_ID = realTransitionMatrix(hmm)[I][D];
        const t_DI = realTransitionMatrix(hmm)[D][I];
        const t_DD = realTransitionMatrix(hmm)[D][D];
        const t_IY = realTransitionMatrix(hmm)[I][Y];
        const t_DY = realTransitionMatrix(hmm)[D][Y];
        expect(gapMatrix.finalProb).toBeCloseTo(  t_XI*t_II*t_ID*t_DD*t_DY  // IIDD
                                                + t_XD*t_DD*t_DI*t_II*t_IY  // DDII
                                                + t_XI*t_ID*t_DI*t_ID*t_DY  // IDID
                                                + t_XD*t_DI*t_ID*t_DI*t_IY  // DIDI
                                                + t_XI*t_ID*t_DD*t_DI*t_IY  // IDDI
                                                + t_XD*t_DI*t_II*t_ID*t_DY  // DIID
                                                , 5);
        });

    it('should calculate GapProb and logGapProb correctly', async () => {
        const i = 2, j = 2;
        const gapMatrix = calcGapDPMatrix(hmm, X, Y, I, D, i, j);

        const gp = GapProb(hmm, X, Y, I, D, i, j);
        expect(gp).toBeCloseTo(gapMatrix.finalProb, 5);

        const lgp = logGapProb(hmm, X, Y, I, D, i, j);
        expect(lgp).toBeCloseTo(Util.log(gapMatrix.finalProb), 5);
    });

    it('reference for GapTraceback->pDelete matches explicit calculation', async () => {
        const i = 2, j = 2;
        const gapMatrix = calcGapDPMatrix(hmm, X, Y, I, D, i, j);
        const pDelete_expected = calcDeleteTraceProbFromGapMatrix(gapMatrix, Y, i, j);

        // check reference value against explicit summation
        const t_XI = realTransitionMatrix(hmm)[X][I];
        const t_XD = realTransitionMatrix(hmm)[X][D];
        const t_II = realTransitionMatrix(hmm)[I][I];
        const t_ID = realTransitionMatrix(hmm)[I][D];
        const t_IY = realTransitionMatrix(hmm)[I][Y];
        const t_DI = realTransitionMatrix(hmm)[D][I];
        const t_DD = realTransitionMatrix(hmm)[D][D];
        const t_DY = realTransitionMatrix(hmm)[D][Y];
        
        const qDelete = t_XI*t_II*t_ID*t_DD + t_XI*t_ID*t_DI*t_ID + t_XD*t_DI*t_II*t_ID;
        const qInsert = t_XD*t_DD*t_DI*t_II + t_XD*t_DI*t_ID*t_DI + t_XI*t_ID*t_DD*t_DI;
        expect(pDelete_expected).toBeCloseTo(qDelete*t_DY / (qDelete*t_DY + qInsert*t_IY), 5);
    });

    it('should calculate pDelete correctly at start of GapTraceback', async () => {
        const i = 2, j = 2;
        const gapMatrix = calcGapDPMatrix(hmm, X, Y, I, D, i, j);
        const pDelete_expected = calcDeleteTraceProbFromGapMatrix(gapMatrix, Y, i, j);

        const tracebackState = initGapTracebackState(hmm, X, Y, I, D, i, j);
        expect(tracebackState.pDelete()).toBeCloseTo(pDelete_expected, 5);
    });

    it('should update pDelete correctly after first D in GapTraceback', async () => {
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

const mockMatchProb = 0.7;
const mockMatchPairProb = mockMatchProb / 4; // Assuming unfirom distribution over nucleotides
const mockMismatchPairProb = (1 - mockMatchProb) / 12;

function mockPairHMM(t_DI: number = 0): PairHMM {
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
        getLogEmissionFunction: () => (state: StateIndex,
                                    ancestorSymbol: SymIndex | null,
                                    descendantSymbol: SymIndex | null) => {
            // Mock emission log-probabilities (-Infinity = log 0, 0 = log 1)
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
                [0, 0.3, t_DI, 0.6 - t_DI, 0.1],    // D -> [S, M, I, D, E]
                [0, 0, 0, 0, 1],          // E -> [S, M, I, D, E]
            ];
            return realT.map(row => row.map(x => x > 0 ? Math.log(x) : -Infinity));
        },
    }
}

describe('logPathTransProb Tests', () => {
    let hmm: PairHMM;
    let path: StateIndex[];

    beforeEach(() => {
        // Mock PairHMM instance
        hmm = mockPairHMM();
    });

    it('should calculate logPathTransProb correctly for a valid path', async () => {
        path = [0, 2, 1, 4]; // S -> I -> M -> E
        const logProb = logPathTransProb(hmm, path);

        const transitionMatrix = realTransitionMatrix(hmm);
        const expectedLogProb = Util.log(transitionMatrix[0][2]) +
                                Util.log(transitionMatrix[2][1]) +
                                Util.log(transitionMatrix[1][4]);

        expect(logProb).toBeCloseTo(expectedLogProb, 5);
    });

    it('should return 0 for a path with no transitions', async () => {
        path = [0]; // Single state path
        const logProb = logPathTransProb(hmm, path);

        expect(logProb).toBe(0);
    });
});

// Fixing tests for the newly implemented functions in hmm.ts

describe('logPairAlignEmitProb Tests', () => {
  it('should calculate logPairAlignEmitProb correctly', async () => {
    const hmm = mockPairHMM();
    const pairwise = new PairwiseAlignment([[0, 0], [1, 1]], 2, 2);
    const profileX = [[0, -Infinity, -Infinity, -Infinity], [0, -Infinity, -Infinity, -Infinity]];  // AA
    const profileY = [[0, -Infinity, -Infinity, -Infinity], [-Infinity, -Infinity, -Infinity, 0]];  // AT

    const result = logPairAlignEmitProb(hmm, pairwise, profileX, profileY);
    expect(result).toBeCloseTo(Util.log (mockMatchPairProb * mockMismatchPairProb), 5);
  });
});

describe('StatePathToPairAlign Tests', () => {
  it('should convert StatePath to PairwiseAlignment correctly', async () => {
    const hmm = mockPairHMM();
    const path = [0, 1, 2, 1, 3, 1, 4]; // S -> M -> I -> M -> D -> M -> E

    const result = StatePathToPairAlign(hmm, path);
    expect(result.getPairs()).toEqual([[0, 0], [1, 2], [3, 3]]);
  });
});

describe('logPathEmitProb Tests', () => {
  it('should calculate logPathEmitProb correctly', async () => {
    const hmm = mockPairHMM();
    const path = [0, 1, 2, 3, 1, 4]; // S -> M -> I -> D -> M -> E
    const profileX = [[0, -Infinity, -Infinity, -Infinity],   // A
                      [-Infinity, 0, -Infinity, -Infinity],   // C
                      [0, -Infinity, -Infinity, -Infinity]];  // A
    const profileY = [[0, -Infinity, -Infinity, -Infinity],   // A
                      [-Infinity, -Infinity, 0, -Infinity],   // G
                      [-Infinity, -Infinity, -Infinity, 0]];  // T

    const result = logPathEmitProb(hmm, path, profileX, profileY);
    expect(result).toBeCloseTo(-2*Util.log(4) + Util.log(mockMatchPairProb) + Util.log(mockMismatchPairProb), 5);
  });
});

describe('logPairAlignGapProb Tests', () => {
  it('should calculate logPairAlignGapProb correctly', async () => {
    const hmm = mockPairHMM();
    const pairwise = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);

    const result = logPairAlignGapProb(hmm, pairwise, 3, 3);
    expect(result).toBeCloseTo(logGapProb(hmm, 0, 1, 2, 3, 0, 0)
                                + logGapProb(hmm, 1, 1, 2, 3, 1, 1)
                                + logGapProb(hmm, 1, 4, 2, 3, 0, 0),
                               5);
  });
});

describe('logPairAlignProb Tests', () => {
  it('should calculate logPairAlignProb correctly', async () => {
    const hmm = mockPairHMM();
    const t = realTransitionMatrix(hmm);
    const pairwise = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);
    const profileX = [[0, -Infinity, -Infinity, -Infinity],   // A
                      [-Infinity, 0, -Infinity, -Infinity],   // C
                      [0, -Infinity, -Infinity, -Infinity]];  // A
    const profileY = [[0, -Infinity, -Infinity, -Infinity],   // A
                      [-Infinity, -Infinity, 0, -Infinity],   // G
                      [-Infinity, -Infinity, -Infinity, 0]];  // T

    const result = logPairAlignProb(hmm, pairwise, profileX, profileY);
    expect(result).toBeCloseTo(-2*Util.log(4) + Util.log(mockMatchPairProb) + Util.log(mockMismatchPairProb)
                               +Util.log(t[0][1]*t[1][2]*t[2][3]*t[3][1]*t[1][4]), 5);
  });
});

describe('AlignTraceback Tests', () => {
  it('should perform AlignTraceback correctly when there is only one path', async () => {
    const hmm = mockPairHMM();
    const pairwise = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);
    // The point of this test is that the model has no D -> I transition,
    // so the alignment - which has an unaligned ancestral and descendant residue,
    // each at position 1 - must use the I -> D path, regardless of what
    // random numbers we supply.
    const [result, logProb] = AlignTraceback(Math.random, hmm, 3, 3, pairwise);
    expect(result).toEqual([0, 1, 2, 3, 1, 4]); // S -> M -> I -> D -> M -> E
    expect(logProb).toBeCloseTo(0);
  });

  // Now try with t_DI > 0
  it('should perform AlignTraceback correctly when there is more than one path', async () => {
    const hmm = mockPairHMM(0.15); // Set t_DI to a non-zero value
    const trans = realTransitionMatrix(hmm);
    const pairwise = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);
    const mIDm_prob = trans[1][2] * trans[2][3] * trans[3][1];
    const mDIm_prob = trans[1][3] * trans[3][2] * trans[2][1];
    // Use two different deterministic rngs to test both paths.
    // We don't know (or care to specify) which RNG values will yield which path
    // (just that different extrema for the RNG values will yield different paths),
    // so we can just sort the results.
    const sortedResults = [0.0001, 0.9999].map(seed => AlignTraceback(() => seed, hmm, 3, 3, pairwise)).sort();
    const [[result1, logProb1],
           [result2, logProb2]] = sortedResults;
    expect(result1).toEqual([0, 1, 2, 3, 1, 4]); // S -> M -> I -> D -> M -> E
    expect(result2).toEqual([0, 1, 3, 2, 1, 4]); // S -> M -> D -> I -> M -> E
    expect(logProb1).toBeCloseTo(Math.log(mIDm_prob / (mIDm_prob + mDIm_prob)));
    expect(logProb2).toBeCloseTo(Math.log(mDIm_prob / (mIDm_prob + mDIm_prob)));
  });
});

describe('AncestorLength Tests', () => {
  it('should calculate AncestorLength correctly', async () => {
    const hmm = mockPairHMM();
    const path = [0, 1, 2, 1, 2, 3, 4]; // S -> M -> I -> M -> I -> D -> E

    const result = AncestorLength(hmm, path);
    expect(result).toBe(3);
  });
});

describe('DescendantLength Tests', () => {
  it('should calculate DescendantLength correctly', async () => {
    const hmm = mockPairHMM();
    const path = [0, 1, 2, 1, 2, 1, 4]; // S -> M -> I -> M -> I -> M -> E

    const result = DescendantLength(hmm, path);
    expect(result).toBe(5);
  });
});

describe('MostProbableStatePath Tests', () => {
  it('should calculate MostProbableStatePath correctly', async () => {
    const hmm = mockPairHMM();
    const pairwise = new PairwiseAlignment([[0, 0], [2, 2]], 3, 3);

    const result = MostProbableStatePath(pairwise, 3, 3);
    expect(result).toEqual([0, 1, 2, 3, 1, 4]);
  });
});
