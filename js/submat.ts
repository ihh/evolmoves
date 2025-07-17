import { Integer, Real } from './mathutil';
import * as math from 'mathjs';
import { Alphabet, SymIndex, AlphabetMapping } from './sequence';

/**
 * Interface for rate matrices used in evolutionary models.
 * 
 * A rate matrix Q describes the instantaneous rates of change between
 * different states (e.g., DNA bases, amino acids) in continuous-time
 * Markov chains. The matrix exponentiation P(t) = exp(Qt) gives the
 * transition probabilities over time t.
 */
export interface RateMatrix {
  getSize(): SymIndex;
  getConnectedComponents(): SymIndex[][];
  getAlphabetMapping(): AlphabetMapping;
  getMatrix(): math.Matrix;
  exp(time: Real): math.Matrix;
  getEqmProbs(): Real[];
}

/**
 * Dense implementation of a rate matrix.
 * 
 * This class provides a straightforward implementation of a rate matrix
 * using a dense 2D array. It supports common operations like matrix
 * exponentiation for computing transition probabilities.
 */
export class DenseRateMatrix implements RateMatrix {
  private matrix: Real[][];
  private alphabetMapping: AlphabetMapping;
  private eqmProbs: Real[];

  /**
   * Creates a new dense rate matrix.
   * 
   * @param alphabetMapping Mapping between observed and augmented alphabets
   * @param eqmProbs Optional equilibrium probabilities (defaults to uniform)
   */
  constructor(alphabetMapping: AlphabetMapping, eqmProbs?: Real[]) {
    this.alphabetMapping = alphabetMapping;
    const size = alphabetMapping.observedAlph.length;
    this.matrix = Array.from({ length: size }, () => Array(size).fill(0));
    this.eqmProbs = eqmProbs ? [...eqmProbs] : Array(size).fill(1 / size);
  }

  /**
   * Sets the rate from state i to state j.
   * 
   * @param i Source state index
   * @param j Target state index
   * @param value Rate value
   */
  setRate(i: SymIndex, j: SymIndex, value: Real): void {
    this.matrix[i][j] = value;
  }

  /**
   * Sets the equilibrium probability for a specific state.
   * 
   * @param i State index
   * @param value Equilibrium probability
   */
  setProb(i: SymIndex, value: Real): void {
    this.eqmProbs[i] = value;
  }

  /**
   * Sets all equilibrium probabilities at once.
   * 
   * @param probs Array of equilibrium probabilities
   * @throws Error if array length doesn't match matrix size
   */
  setProbs(probs: Real[]): void {
    if (probs.length !== this.eqmProbs.length) {
      throw new Error('setProbs: length mismatch');
    }
    for (let i = 0; i < probs.length; i++) {
      this.eqmProbs[i] = probs[i];
    }
  }

  /**
   * Returns a copy of the equilibrium probabilities.
   * 
   * @returns Array of equilibrium probabilities
   */
  getEqmProbs(): Real[] {
    return [...this.eqmProbs];
  }

  /**
   * Adjusts diagonal elements so that each row sums to zero.
   * 
   * This is required for a valid rate matrix where the diagonal elements
   * represent the negative sum of all off-diagonal elements in each row.
   */
  setNegativeDiagonal(): void {
    for (let i = 0; i < this.matrix.length; i++) {
      const rowSum = this.matrix[i].reduce((sum, val) => sum + val, 0);
      this.matrix[i][i] = -rowSum;
    }
  }

  /**
   * Computes the matrix exponential exp(Qt) for transition probabilities.
   * 
   * @param time The time parameter t
   * @returns The matrix exponential exp(Qt)
   */
  exp(time: Real): math.Matrix {
    const mathMatrix = math.matrix(this.matrix);
    const scaledMatrix = math.multiply(mathMatrix, time) as math.Matrix;
    return math.expm(scaledMatrix) ;
  }

  /**
   * Computes the joint distribution matrix P(i,j|t) = π[i] * exp(Qt)[i,j].
   * 
   * This gives the probability of observing state j at time t given that
   * the process started in state i, weighted by the equilibrium probability π[i].
   * 
   * @param t The time parameter
   * @returns The joint distribution matrix
   */
  joint(t: Real): math.Matrix {
    const eqmProbs = this.getEqmProbs();
    const expMatrix = this.exp(t);
    const jointMatrix = math.zeros(this.matrix.length, this.matrix.length) as math.Matrix;

    for (let i = 0; i < this.matrix.length; i++) {
      for (let j = 0; j < this.matrix.length; j++) {
        jointMatrix.set([i, j], eqmProbs[i] * expMatrix.get([i, j]));
      }
    }
    return jointMatrix;
  }

  /**
   * Returns the rate matrix as a math.Matrix object.
   * 
   * @returns The rate matrix
   */
  getMatrix(): math.Matrix {
    return math.matrix(this.matrix);
  }

  /**
   * Returns the size (number of states) of the rate matrix.
   * 
   * @returns The matrix size
   */
  getSize(): SymIndex {
    return this.matrix.length;
  }

  /**
   * Returns the connected components of the rate matrix.
   * 
   * For a dense rate matrix, this typically returns a single component
   * containing all states, assuming the matrix is irreducible.
   * 
   * @returns Array of connected components, each containing state indices
   */
  getConnectedComponents(): SymIndex[][] {
    return [Array.from({ length: this.matrix.length }, (_, i) => i)];
  }

  /**
   * Returns the alphabet mapping associated with this rate matrix.
   * 
   * @returns The alphabet mapping
   */
  getAlphabetMapping(): AlphabetMapping {
    return this.alphabetMapping;
  }
}

export class BlockyRateMatrix implements RateMatrix {
  private denseMatrices: DenseRateMatrix[];
  private alphabetMapping: AlphabetMapping;
  private eqmProbs: Real[];

  constructor(denseMatrices: DenseRateMatrix[], weights: Real[]) {
    if (denseMatrices.length === 0) {
      throw new Error('BlockyRateMatrix requires at least one DenseRateMatrix.');
    }
    if (denseMatrices.length !== weights.length) {
      throw new Error('BlockyRateMatrix: weights must match number of blocks.');
    }
    const observedAlphabet = denseMatrices[0].getAlphabetMapping().observedAlph;
    const blockSize = denseMatrices[0].getSize();
    const areAlphabetsEqual = (a1: Alphabet, a2: Alphabet) =>
      a1.length === a2.length && a1.every((sym, index) => sym === a2[index]);
    for (const matrix of denseMatrices) {
      if (!areAlphabetsEqual(matrix.getAlphabetMapping().observedAlph, observedAlphabet)) {
        throw new Error('All DenseRateMatrix instances must have the same observed alphabet.');
      }
      if (matrix.getSize() !== blockSize) {
        throw new Error('All DenseRateMatrix instances must have the same size.');
      }
    }
    this.denseMatrices = denseMatrices;
    // Create augmented alphabet
    const augmentedAlph = denseMatrices.flatMap((matrix, index) =>
      matrix.getAlphabetMapping().augmentedAlph.map(symbol => `${symbol}${index + 1}`)
    );
    this.alphabetMapping = {
      observedAlph: observedAlphabet,
      augmentedAlph: augmentedAlph,
      observedSym: (sym: SymIndex) => {
        const blockIndex = Math.floor(sym / blockSize);
        const localIndex = sym % blockSize;
        return denseMatrices[blockIndex].getAlphabetMapping().observedSym(localIndex);
      }
    };
    // Compute weighted eqmProbs
    this.eqmProbs = [];
    for (let b = 0; b < denseMatrices.length; b++) {
      const blockEqm = denseMatrices[b].getEqmProbs();
      for (let i = 0; i < blockEqm.length; i++) {
        this.eqmProbs.push(weights[b] * blockEqm[i]);
      }
    }
  }

  getEqmProbs(): Real[] {
    return [...this.eqmProbs];
  }

  // Return the blocky matrix as a sparse matrix
  getMatrix() : math.Matrix {
    const blockSize = this.denseMatrices[0].getSize();
    const numBlocks = this.denseMatrices.length;

    const blocks = this.denseMatrices.map((matrix) => matrix.getMatrix());
    const sparseMatrix = math.sparse(math.zeros(numBlocks * blockSize, numBlocks * blockSize));

    for (let b = 0; b < numBlocks; b++) {
        for (let i = 0; i < blockSize; i++) {
            for (let j = 0; j < blockSize; j++) {
                sparseMatrix.set([b * blockSize + i, b * blockSize + j], blocks[b].get([i,j]));
            }
        }
    }
    return sparseMatrix;
  }
    
  // Exponentiate the blocky matrix for a given time parameter
  exp(time: Real): math.Matrix {
    const blockSize = this.denseMatrices[0].getSize();
    const numBlocks = this.denseMatrices.length;

    const blocks = this.denseMatrices.map((matrix) => matrix.exp(time));
    const sparseMatrix = math.sparse(math.zeros(numBlocks * blockSize, numBlocks * blockSize));

    for (let b = 0; b < numBlocks; b++) {
      for (let i = 0; i < blockSize; i++) {
        for (let j = 0; j < blockSize; j++) {
          sparseMatrix.set([b * blockSize + i, b * blockSize + j], blocks[b].get([i,j]));
        }
      }
    }

    return sparseMatrix;
  }

  // Return the size of the matrix
  getSize(): SymIndex {
    return this.denseMatrices.length * this.denseMatrices[0].getSize();
  }

  // Return a partition of the state space into blocks
  getConnectedComponents(): SymIndex[][] {
    const blockSize = this.denseMatrices[0].getSize();
    const numBlocks = this.denseMatrices.length;
    return Array.from({ length: numBlocks }, (_, b) =>
      Array.from({ length: blockSize }, (_, i) => b * blockSize + i)
    );
  }

  // Return the AlphabetMapping
  getAlphabetMapping(): AlphabetMapping {
    return this.alphabetMapping;
  }
}

// Construct a DenseRateMatrix from a JSON object as in lg.json or prot1-4.json
export function denseRateMatrixFromJSON(json: any): DenseRateMatrix {
  // Alphabet is from the top-level 'alphabet' field (string of single characters)
  const alphabet: Alphabet = json.alphabet.split('');
  // Substitution rates are in the 'submat' field
  const submat = json.subrate || json.submat;
  const rootprob = json.rootprob;
  const size = alphabet.length;
  // Build eqmProbs array in alphabet order
  let eqmProbs: Real[] = Array(size).fill(1 / size);
  if (rootprob) {
    eqmProbs = alphabet.map(sym => rootprob[sym] ?? 0);
  }
  // Map symbol to index
  const symToIdx = new Map<string, SymIndex>();
  alphabet.forEach((sym, i) => symToIdx.set(sym, i));
  // Build matrix
  const matrix = Array.from({ length: size }, () => Array(size).fill(0));
  for (let i = 0; i < size; i++) {
    const rowSym = alphabet[i];
    const rowObj = submat[rowSym];
    for (let j = 0; j < size; j++) {
      const colSym = alphabet[j];
      matrix[i][j] = rowObj[colSym] ?? 0;
    }
  }
  // Build AlphabetMapping
  const alphabetMapping: AlphabetMapping = {
    observedAlph: alphabet,
    augmentedAlph: alphabet,
    observedSym: (i: SymIndex) => i,
  };
  const dense = new DenseRateMatrix(alphabetMapping, eqmProbs);
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      dense.setRate(i, j, matrix[i][j]);
    }
  }
  dense.setNegativeDiagonal();
  return dense;
}

// Construct a BlockyRateMatrix from a JSON object as in prot1-4.json
export function blockyRateMatrixFromJSON(json: any): BlockyRateMatrix {
  // Alphabet is from the top-level 'alphabet' field
  const alphabet: Alphabet = json.alphabet.split('');
  // Each mixture component is a block, using its 'subrate' field
  const blocks = json.mixture.map((mix: any) => {
    // Each block is a JSON object with 'subrate' as the substitution matrix, and top-level alphabet
    return denseRateMatrixFromJSON({ alphabet: json.alphabet, subrate: mix.subrate, rootprob: mix.rootprob });
  });
  const weights: Real[] = json.mixture.map((mix: any) => mix.weight);
  // The BlockyRateMatrix constructor will check alphabet consistency
  return new BlockyRateMatrix(blocks, weights);
}