import { PairHMM, StateIndex, GapProb, logGapProb, logPathTransProb, initGapTracebackState } from '../hmm';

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

describe('logPathTransProb Tests', () => {
    let hmm: PairHMM;
    let path: StateIndex[];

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
    });

    it('should calculate logPathTransProb correctly for a valid path', () => {
        path = [0, 2, 3, 1]; // X -> I -> D -> Y
        const logProb = logPathTransProb(hmm, path);

        const transitionMatrix = hmm.getTransitionMatrix();
        const expectedLogProb = Math.log(transitionMatrix[0][2]) +
                                Math.log(transitionMatrix[2][3]) +
                                Math.log(transitionMatrix[3][1]);

        expect(logProb).toBeCloseTo(expectedLogProb, 5);
    });

    it('should throw an error for a path with invalid transition probabilities', () => {
        path = [0, 1, 2]; // X -> Y -> I (invalid transition from Y to I)
        const transitionMatrix = hmm.getTransitionMatrix();
        transitionMatrix[1][2] = 0; // Set invalid transition probability

        expect(() => logPathTransProb(hmm, path)).toThrowError(
            `Invalid transition probability from state 1 to state 2`
        );
    });

    it('should return 0 for a path with no transitions', () => {
        path = [0]; // Single state path
        const logProb = logPathTransProb(hmm, path);

        expect(logProb).toBe(0);
    });
});
