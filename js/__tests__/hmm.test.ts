import { PairHMM, StateIndex, initGapTracebackState } from '../hmm';

function calcGapDPMatrix(
  hmm: PairHMM,
  X: StateIndex,
  Y: StateIndex,
  I: StateIndex,
  D: StateIndex,
  i: number,
  j: number
): { finalProb: number, mx: number[][][] } {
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
            
    return { finalProb, mx };
}