import { Integer, Real, Util, logSumExp, RandomNumberGenerator } from './mathutil'
import { PairHMM, StateIndex, PairHMMStateType, StatePath } from './hmm'
import { SeqPos, SeqLen } from './sequence'
import { AlignmentEnvelope } from './envelope'
import { PairwiseAlignment } from './pairalign'
import { LogProfile } from './felsenstein'

/**
 * Enumeration for SMIDE HMM state indices.
 * 
 * SMIDE stands for Start-Match-Insert-Delete-End, the canonical
 * five-state structure for pairwise sequence alignment HMMs.
 */
export const enum SmideStateIndex {
  SmideStateS = 0, // Start state
  SmideStateM = 1, // Match state
  SmideStateI = 2, // Insert state
  SmideStateD = 3, // Delete state
  SmideStateE = 4, // End state
}

/**
 * Implementation of a pairwise HMM with the SMIDE structure.
 * 
 * This class provides a concrete implementation of the PairHMM interface
 * using the standard five-state structure: Start, Match, Insert, Delete, End.
 * It supports parameterized transition and emission probabilities.
 */
export class SmidePairHMM implements PairHMM {
  private alphabet: string[];
  private nStates: Integer;

  private trans: Real[][];  // Transition matrix, size nStates x nStates
  private sub: Real[][];  // Emission weights for entering match state, size alphabet.length x alphabet.length
  private ins: Real[];  // Emission weights for entering insert state, size alphabet.length
  private del: Real[];  // Emission weights for entering delete state, size alphabet.length

  /**
   * Creates a new SMIDE pairwise HMM.
   * 
   * @param alphabet The sequence alphabet
   */
  constructor(alphabet: string[]) {
    this.alphabet = alphabet;
    this.nStates = 5; // S, M, I, D, E
    this.trans = Array.from({ length: this.nStates }, () => Array(this.nStates).fill(0));
    this.sub = Array.from({ length: this.alphabet.length }, () => Array(this.alphabet.length).fill(0));
    this.ins = Array(this.alphabet.length).fill(0);
    this.del = Array(this.alphabet.length).fill(0);
  }

  /**
   * Returns the number of states in the HMM.
   * 
   * @returns The number of states (always 5 for SMIDE)
   */
  getNumStates(): Integer {
    return this.nStates;
  }

  /**
   * Returns the sequence alphabet.
   * 
   * @returns The alphabet array
   */
  getAlphabet(): string[] {
    return this.alphabet;
  }

  /**
   * Returns the state type function for classifying states.
   * 
   * @returns Function that maps state indices to their types
   */
  getStateTypeFunction(): (state: StateIndex) => PairHMMStateType {
    return (state: StateIndex) => ((state >= SmideStateIndex.SmideStateS && state <= SmideStateIndex.SmideStateD)
                                    ? (state as PairHMMStateType)
                                    : (state === SmideStateIndex.SmideStateE
                                       ? PairHMMStateType.StateTypeE
                                       : PairHMMStateType.StateTypeN));
  }

  /**
   * Returns the emission function for computing emission probabilities.
   * 
   * @returns Function that computes emission probabilities for state/symbol combinations
   */
  getEmissionFunction(): (state: StateIndex, ancestorSymbol: SeqPos | null, descendantSymbol: SeqPos | null) => Real {
    return (state: StateIndex, ancestorSymbol: SeqPos | null, descendantSymbol: SeqPos | null): Real => {
      if (state === SmideStateIndex.SmideStateS || state === SmideStateIndex.SmideStateE) {
        return (ancestorSymbol === null && descendantSymbol === null) ? 1 : 0;
      }
      if (state === SmideStateIndex.SmideStateM) {
        if (ancestorSymbol !== null && descendantSymbol !== null) {
          return this.sub[ancestorSymbol][descendantSymbol];
        }
        return 0;
      }
      if (state === SmideStateIndex.SmideStateI) {
        return ancestorSymbol === null && descendantSymbol !== null ? this.ins[descendantSymbol] : 0;
      }
      if (state === SmideStateIndex.SmideStateD) {
        return ancestorSymbol !== null && descendantSymbol === null ? this.del[ancestorSymbol] : 0;
      }
      return 0; // Invalid state
    };
  }

  /**
   * Returns a copy of the transition matrix.
   * 
   * @returns Deep copy of the transition probability matrix
   */
  getTransitionMatrix(): Real[][] {
      // return deep copy of this.trans
      return this.trans.map(row => [...row]);
  }

  /**
   * Sets a specific entry in the transition matrix.
   * 
   * @param fromState Source state index
   * @param toState Target state index
   * @param value Transition probability
   * @throws Error if state indices are invalid
   */
  setTransitionMatrixEntry(fromState: StateIndex, toState: StateIndex, value: Real): void {
      if (fromState < 0 || fromState >= this.nStates || toState < 0 || toState >= this.nStates) {
          throw new Error('Invalid state index');
      }
      this.trans[fromState][toState] = value;
  }

  /**
   * Returns a copy of the substitution matrix.
   * 
   * @returns Deep copy of the substitution probability matrix
   */
  getSubstitutionMatrix(): Real[][] {
      // return deep copy of this.sub
      return this.sub.map(row => [...row]);
  }

  /**
   * Returns a copy of the insertion probabilities.
   * 
   * @returns Deep copy of the insertion probability array
   */
  getInsertionProbabilities(): Real[] {
      // return deep copy of this.ins
      return [...this.ins];
  }

  /**
   * Returns a copy of the deletion probabilities.
   * 
   * @returns Deep copy of the deletion probability array
   */
  getDeletionProbabilities(): Real[] {
        // return deep copy of this.del
        return [...this.del];
    }
    
    setSubstitutionMatrixEntry(ancestorSymbol: SeqPos, descendantSymbol: SeqPos, value: Real): void {
        if (ancestorSymbol < 0 || ancestorSymbol >= this.alphabet.length ||
            descendantSymbol < 0 || descendantSymbol >= this.alphabet.length) {
            throw new Error('Invalid symbol index');
        }
        this.sub[ancestorSymbol][descendantSymbol] = value;
    }

    setInsertionProbability(symbol: SeqPos, value: Real): void {
        if (symbol < 0 || symbol >= this.alphabet.length) {
            throw new Error('Invalid symbol index');
        }
        this.ins[symbol] = value;
    }

    setDeletionProbability(symbol: SeqPos, value: Real): void {
        if (symbol < 0 || symbol >= this.alphabet.length) {
            throw new Error('Invalid symbol index');
        }
        this.del[symbol] = value;
    }

    // Method to set entire substitution matrix, after validating dimensions
    setSubstitutionMatrix(matrix: Real[][]): void {
        if (matrix.length !== this.alphabet.length || matrix.some(row => row.length !== this.alphabet.length)) {
            throw new Error('Invalid substitution matrix dimensions');
        }
        this.sub = matrix.map(row => [...row]);
    }

    // Method to set entire insertion probabilities array, after validating length
    setInsertionProbabilities(probabilities: Real[]): void {
        if (probabilities.length !== this.alphabet.length) {
            throw new Error('Invalid insertion probabilities length');
        }
        this.ins = [...probabilities];
    }

    // Method to set entire deletion probabilities array, after validating length
    setDeletionProbabilities(probabilities: Real[]): void {
        if (probabilities.length !== this.alphabet.length) {
            throw new Error('Invalid deletion probabilities length');
        }
        this.del = [...probabilities];
    }

    // Method to set all emission probabilities (sub, ins, del) at once
    setEmissionProbabilities(sub: Real[][], ins: Real[], del: Real[]): void {
        this.setSubstitutionMatrix(sub);
        this.setInsertionProbabilities(ins);
        this.setDeletionProbabilities(del);
    }

}

// ComposeSmideStatePaths : (SmideStateIndex[], SmideStateIndex[]) => SmideStateIndex[]
// ComposeSmideStatePaths takes two state paths and composes them into a single path,
// the second state machine's X tape is the same as the first's Y tape.
/*
\begin{algorithm}
\caption{$\composepaths(\statepath,\statepath')$}
\alglabel{composepaths}
\index{\composepaths}
\algrequire{Two state paths $\statepath,\statepath'$ with $\desclen(\statepath)=\anclen(\statepath')$}
\algensure{State path $\statepath \compose \statepath'$ aligning ancestor of $\statepath$ with descendant of $\statepath'$}
\begin{algorithmic}
\State $i \gets 1$
\State $j \gets 1$
\State $\statepath'' \gets [\sta]$
\State \While{$\statepath_i \neq \fin$}
\State \If{$\statepath_i \neq \del$}
\State \While{$\statepath'_{j+1} = \ins$}
\State $j \gets j+1$
\State $\statepath'' \gets \statepath'' + [\ins]$
\EndWhile
\EndIf
\State $i \gets i+1$
\State \If{$\statepath_i = \del$}
\State $\statepath'' \gets \statepath'' + [\del]$
\State \ElsIf{$\statepath_i \in \{\mat,\ins\}$}
\State $j \gets j+1$
\State \If{$\statepath_j = \mat$}
\State $\statepath'' \gets \statepath'' + [\statepath_i]$
\State \ElsIf{$\statepath_i = \mat$}
\State $\statepath'' \gets \statepath'' + [\del]$
\EndIf
\EndIf
\EndWhile
\State $\statepath'' \gets \statepath'' + [\fin]$
\\
\Return $\statepath''$
\end{algorithmic}
\end{algorithm}
*/
export function ComposeSmideStatePaths(
  xPath: SmideStateIndex[],
  yPath: SmideStateIndex[]
): SmideStateIndex[] {
  const composedPath: SmideStateIndex[] = [SmideStateIndex.SmideStateS];
  let i = 1;
  let j = 1;

  while (xPath[i] !== SmideStateIndex.SmideStateE) {
    if (xPath[i] !== SmideStateIndex.SmideStateD) {
      while (yPath[j] === SmideStateIndex.SmideStateI) {
        composedPath.push(SmideStateIndex.SmideStateI);
        j++;
      }
    }

    if (xPath[i] === SmideStateIndex.SmideStateD) {
      composedPath.push(SmideStateIndex.SmideStateD);
    } else if (xPath[i] === SmideStateIndex.SmideStateM) {
      if (yPath[j] === SmideStateIndex.SmideStateM) {
        composedPath.push(SmideStateIndex.SmideStateM);
      } else {
        composedPath.push(SmideStateIndex.SmideStateD);
      }
      j++;
    }
    i++;
  }

  composedPath.push(SmideStateIndex.SmideStateE);
  return composedPath;
}


// SmideForwardMatrix implements the forward DP matrix for the Smide HMM, for two LogProfiles (x, y)
// with a given AlignmentEnvelope.
// Constructor takes a SmidePairHMM instance, two sequences (x, y), and an AlignmentEnvelope.
// First, the sub, ins, and del are logged, sum of log of ins & del precalculated for x & y,
//  and log_odds (sub/(ins*del)) is calculated for each pair of symbols in the alphabet.
// A log_x_odds matrix is then created where x is premultiplied by the log_odds matrix.
// This enables each x-y comparison to be an O(A) dot product where A is the alphabet size.
// A 3D matrix is used to store log cumulative path totals for M,I,D cells,
// with iteration constrained by an AlignmentEnvelope.
export class SmideForwardMatrix {
  private hmm: SmidePairHMM;
  private x: LogProfile;
  private y: LogProfile;
  private envelope: AlignmentEnvelope;

  // Precomputed log probabilities for transitions, substitutions, insertions, deletions, and log odds
  private logTrans: Real[][];  // logTrans[i][j] = log hmm.getTransitionMatrix()[i][j]
  private logSub: Real[][];  // logSub[i][j] = log(sub[i][j])
  private logIns: Real[];  // logIns[i] = log(ins[i])
  private logDel: Real[];  // logDel[i] = log(del[i])
  private logOdds: Real[][]; // logOdds[i][j] = log(sub[i][j]) - log(del[i]) - log(ins[j])

  // Precomputed log_x_odds matrix for x, and log_y for y
  // The log odds emit score for position (i,j) is log(sum_{k in alphabet} exp(logXSub[i][k] + logY[k][j]))
  private logXOdds: LogProfile;  // logXOdds[i][j] = log(sum_{k in alphabet} exp(log(x[i][k]) + logSub[k][j]))
  private logY: LogProfile;  // logY[i][j] = log(y[i][j])
  private logInsTotal: Real;  // logInsTotal = log(sum_{position i in y} sum_{j in alphabet} exp(log(y[i][j]) + logIns[j]))
  private logDelTotal: Real;  // logDelTotal = log(sum_{position i in x} sum_{j in alphabet} exp(log(x[i][j]) + logDel[j]))

  private logF: Real[][][];  // (Lx,Ly,3) 3D matrix for log cumulative path totals for M, I, D cells
  private logForward: Real;  // log of final Forward probability, minus logInsTotal and logDelTotal

  // getLogF and setLogF are accessors for the logF matrix
  getLogF (i: Integer, j: Integer, state: SmideStateIndex): Real {
    if (i < 0 || i > this.x.length || j < 0 || j > this.y.length || state < 0 || state >= this.hmm.getNumStates()) {
        return -Infinity; // Out of bounds
      }
    return this.logF[i][j][state - 1];
  }

  setLogF (i: Integer, j: Integer, state: SmideStateIndex, value: Real): void {
    if (i < 0 || i > this.x.length || j < 0 || j > this.y.length || state < 0 || state >= this.hmm.getNumStates()) {
        throw new Error('Out of bounds');
      }
    this.logF[i][j][state - 1] = value;
  }

  getLogForward(): Real {
    return this.logForward + this.logDelTotal + this.logInsTotal;
  }

  // Stochastic Forward traceback: sample a state path from the forward matrix
  traceback(uniformRng: RandomNumberGenerator): { path: StatePath, logProb: Real } {
    const path: StatePath = [];
    let i = this.x.length;
    let j = this.y.length;
    let k = SmideStateIndex.SmideStateE;
    path.unshift(k);

    // Compute log probability of the sampled path
    let logPathProb = 0;

    // Helper to get possible previous states and their (i',j') offsets
    const prevStates = (state: SmideStateIndex): { prev: SmideStateIndex, di: number, dj: number }[] => {
      switch (state) {
        case SmideStateIndex.SmideStateM:
          return [
            { prev: SmideStateIndex.SmideStateM, di: -1, dj: -1 },
            { prev: SmideStateIndex.SmideStateI, di: -1, dj: -1 },
            { prev: SmideStateIndex.SmideStateD, di: -1, dj: -1 },
            { prev: SmideStateIndex.SmideStateS, di: -1, dj: -1 }
          ];
        case SmideStateIndex.SmideStateI:
          return [
            { prev: SmideStateIndex.SmideStateM, di: 0, dj: -1 },
            { prev: SmideStateIndex.SmideStateI, di: 0, dj: -1 },
            { prev: SmideStateIndex.SmideStateD, di: 0, dj: -1 },
            { prev: SmideStateIndex.SmideStateS, di: 0, dj: -1 }
          ];
        case SmideStateIndex.SmideStateD:
          return [
            { prev: SmideStateIndex.SmideStateM, di: -1, dj: 0 },
            { prev: SmideStateIndex.SmideStateI, di: -1, dj: 0 },
            { prev: SmideStateIndex.SmideStateD, di: -1, dj: 0 },
            { prev: SmideStateIndex.SmideStateS, di: -1, dj: 0 }
          ];
        case SmideStateIndex.SmideStateE:
          return [
            { prev: SmideStateIndex.SmideStateM, di: 0, dj: 0 },
            { prev: SmideStateIndex.SmideStateI, di: 0, dj: 0 },
            { prev: SmideStateIndex.SmideStateD, di: 0, dj: 0 },
            { prev: SmideStateIndex.SmideStateS, di: 0, dj: 0 }
          ];
        default:
          return [];
      }
    };

    // Start from E, walk back to S
    while (k !== SmideStateIndex.SmideStateS) {
      let candidates: { prev: SmideStateIndex, di: number, dj: number, logF: Real, logTrans: Real }[] = [];
      for (const { prev, di, dj } of prevStates(k)) {
        const ni = i + di;
        const nj = j + dj;
        if (ni < 0 || nj < 0) continue;
        // Only consider valid transitions
        let logF: Real;
        if (prev === SmideStateIndex.SmideStateS) {
          // Only allow S at (0,0)
          if (ni !== 0 || nj !== 0) continue;
          logF = 0;
        } else {
          logF = this.getLogF(ni, nj, prev);
        }
        const logTrans = this.logTrans[prev][k];
        if (logF > -Infinity && logTrans > -Infinity) {
          candidates.push({ prev, di, dj, logF, logTrans });
        }
      }
      if (candidates.length === 0) {
        throw new Error('No valid traceback path found');
      }
      // Compute normalized probabilities in log-space
      const logProbs = candidates.map(c => c.logF + c.logTrans);
      const logSum = logSumExp(logProbs);
      // Sample previous state
      let r = uniformRng();
      let acc = 0;
      let chosenIdx = 0;
      for (let idx = 0; idx < candidates.length; ++idx) {
        const prob = Util.exp(logProbs[idx] - logSum);
        acc += prob;
        if (r <= acc) {
          chosenIdx = idx;
          break;
        }
      }
      const chosen = candidates[chosenIdx];
      // Update logPathProb
      logPathProb += logProbs[chosenIdx] - logSum;
      // Step back
      i += chosen.di;
      j += chosen.dj;
      k = chosen.prev;
      path.unshift(k);
    }

    // Compute logProb of the path (normalized by forward probability)
    const logForward = this.getLogForward();
    return { path, logProb: logPathProb - logForward };
  }
  // traceback(uniformRng: RandomNumberGenerator): { path: StatePath, logProb: Real };
  /*
\begin{algorithm}
\caption{$\fwdtrace(M,F)$}
\index{\fwdtrace}
\alglabel{Traceback}
\algrequire{$M=(\states,\alphabet,{\bf t},{\bf e},\statetype)$,
$F \equiv \fwdmatrix(\seqx,\seqy,V,M)$}
\algensure{$\statepath \sim \prob{\mbox{state path}=\statepath|\seqx,\seqy,V,\states,{\bf t},{\bf e},\statetype}$}
\begin{algorithmic}
\State $(i,j) \gets (\len_x,\len_y)$
\State $k \gets \statepath_E$
\State $\statepath \gets [\statepath_E]$
\While{$k \neq \statepath_S$}
  \State $(i,j) \gets (i-\Delta_{\mat\del}(k),j-\Delta_{\mat\ins}(k))$
  \State Sample $k'$ from $\prob{k'} \propto F(i,j,k')$
  \State $\statepath \gets [k'] + \statepath$
  \State $k \gets k'$
\EndWhile
\State $p \gets \pathprob(\statepath,\seqx,\seqy,M) / \fwdprob(F)$
\\
\Return $\statepath$, $p$
\end{algorithmic}
\end{algorithm}
  */

  // Forward matrix init and fill
  constructor(hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope) {
    this.hmm = hmm;
    this.x = x;
    this.y = y;
    this.envelope = envelope;

    this.logTrans = hmm.getTransitionMatrix().map(row => row.map(Util.log));

    const alphabetSize = hmm.getAlphabet().length;
    const alphabetSymbolIndices = Array.from({ length: alphabetSize }, (_, i) => i);
    this.logSub = Array.from({ length: alphabetSize }, () => Array(alphabetSize).fill(0));
    this.logIns = Array(alphabetSize).fill(0);
    this.logDel = Array(alphabetSize).fill(0);
    this.logOdds = Array.from({ length: alphabetSize }, () => Array(alphabetSize).fill(0));

    // Precompute logs of substitution, insertion, and deletion probabilities
    for (let i = 0; i < alphabetSize; i++) {
      for (let j = 0; j < alphabetSize; j++) {
        const subProb = hmm.getEmissionFunction()(SmideStateIndex.SmideStateM, i, j);
        this.logSub[i][j] = Util.log(subProb);
      }
      const insProb = hmm.getEmissionFunction()(SmideStateIndex.SmideStateI, null, i);
      const delProb = hmm.getEmissionFunction()(SmideStateIndex.SmideStateD, i, null);
      this.logIns[i] = Util.log(insProb);
      this.logDel[i] = Util.log(delProb);
      for (let j = 0; j < alphabetSize; j++) {
        if (insProb > 0 && delProb > 0) {
          this.logOdds[i][j] = this.logSub[i][j] - (this.logDel[i] + this.logIns[j]);
        } else {
          this.logOdds[i][j] = -Infinity; // Log of zero probability
        }
      }
    }

    // Precompute baseline total log probabilities for insertions and deletions
    this.logDelTotal = x.reduce((sum, xi) => sum + logSumExp(xi.map((xij, j) => Util.log(xij) + this.logDel[j])), 0);
    this.logInsTotal = y.reduce((sum, yi) => sum + logSumExp(yi.map((yij, j) => Util.log(yij) + this.logIns[j])), 0);
    // Precompute log_x_odds matrix
    this.logXOdds = x.map((_xi, i) => alphabetSymbolIndices.map((j) => 
        logSumExp (alphabetSymbolIndices.map((k) => Util.log(x[k][j]) + this.logSub[k][j]))));
    this.logY = y.map(yi => yi.map((yij) => Util.log(yij)));

    // Initialize the Forward matrix with -Infinity
    this.logF = Array.from({ length: this.x.length }, () =>
        Array.from({ length: this.y.length }, () => Array(3).fill(-Infinity))
    );

    // Fill Forward matrix, looping over all cells and states, testing the envelope, and then switching on the state
    for (let i = 0; i < this.x.length; i++) {
      for (let j = 0; j < this.y.length; j++) {
        if (!this.envelope.visits(i, j, SmideStateIndex.SmideStateS)) continue;

        // Match state
        if (i > 0 && j > 0 && this.envelope.visits(i, j, SmideStateIndex.SmideStateM)) {
          const logMatch = logSumExp (alphabetSymbolIndices.map((k) => this.logXOdds[i-1][k] + this.logY[k-1][j]));
          const logPrevStart = (i == 1 && j == 1   // Start state only at (0,0)
                                 ? this.logTrans[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateM]
                                 : -Infinity);
          const logPrevMatch = this.getLogF(i - 1, j - 1, SmideStateIndex.SmideStateM) + this.logTrans[SmideStateIndex.SmideStateM][SmideStateIndex.SmideStateM];
          const logPrevInsert = this.getLogF(i - 1, j - 1, SmideStateIndex.SmideStateI) + this.logTrans[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateM];
          const logPrevDelete = this.getLogF(i - 1, j - 1, SmideStateIndex.SmideStateD) + this.logTrans[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateM];

          this.setLogF(i, j, SmideStateIndex.SmideStateM, logSumExp([logPrevStart, logPrevMatch, logPrevInsert, logPrevDelete]) + logMatch);
        }

        // Insert state
        if (j > 0 && this.envelope.visits(i, j, SmideStateIndex.SmideStateI)) {
            const logPrevStart = (i == 0 && j == 1) // Start state only at (0,0)
                ? this.logTrans[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateI]
                : -Infinity;
          const logPrevMatch = this.getLogF(i, j - 1, SmideStateIndex.SmideStateM) + this.logTrans[SmideStateIndex.SmideStateM][SmideStateIndex.SmideStateI];
          const logPrevInsert = this.getLogF(i, j - 1, SmideStateIndex.SmideStateI) + this.logTrans[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateI];
          const logPrevDelete = this.getLogF(i, j - 1, SmideStateIndex.SmideStateD) + this.logTrans[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateI];

          this.setLogF(i, j, SmideStateIndex.SmideStateI, logSumExp([logPrevStart, logPrevMatch, logPrevInsert, logPrevDelete]));
        }

        // Delete state
        if (i > 0 && this.envelope.visits(i, j, SmideStateIndex.SmideStateD)) {
          const logPrevStart = (i == 1 && j == 0) // Start state only at (0,0)
              ? this.logTrans[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateD]
              : -Infinity;
          const logPrevMatch = this.getLogF(i - 1, j, SmideStateIndex.SmideStateM) + this.logTrans[SmideStateIndex.SmideStateM][SmideStateIndex.SmideStateD];
          const logPrevInsert = this.getLogF(i - 1, j, SmideStateIndex.SmideStateI) + this.logTrans[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateD];
          const logPrevDelete = this.getLogF(i - 1, j, SmideStateIndex.SmideStateD) + this.logTrans[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateD];

          this.setLogF(i, j, SmideStateIndex.SmideStateD, logSumExp([logPrevStart, logPrevMatch, logPrevInsert, logPrevDelete]));
        }
      }
    }
    // Final state E
    this.logForward = logSumExp ([SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD]
                .map ((i) => this.getLogF(this.x.length, this.y.length, i) + this.logTrans[i][SmideStateIndex.SmideStateE])
                .concat (x.length == 0 && y.length == 0 ? [this.logTrans[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateE]] : [])); 
  }
}


/**
 * MostProbableStatePath
 * Finds the most probable state path for a given pairwise alignment.
 * @param pairwise PairwiseAlignment.
 * @param lenX Length of sequence X.
 * @param lenY Length of sequence Y.
 * @returns Most probable state path.
 */
export function MostProbableStatePath(
  pairwise: PairwiseAlignment,
  lenX: SeqLen,
  lenY: SeqLen
): StatePath {
  const path: StatePath = [SmideStateIndex.SmideStateS];
  const I = SmideStateIndex.SmideStateI;
  const D = SmideStateIndex.SmideStateD;
  const M = SmideStateIndex.SmideStateM;
  let x = 0;
  let y = 0;

  for (const [i, j] of pairwise.getPairs()) {
    while (y < j) {
      path.push(I);
      y++;
    }
    while (x < i) {
      path.push(D);
      x++;
    }
    path.push(M);
    x++;
    y++;
  }

  while (y < lenY) {
    path.push(I);
    y++;
  }
  while (x < lenX) {
    path.push(D);
    x++;
  }

  path.push(SmideStateIndex.SmideStateE);

  return path;
}