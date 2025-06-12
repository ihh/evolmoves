import * as math from 'mathjs';
import { SymIndex, AlphabetMapping } from './sequence';

// Interface for rate matrices
export interface RateMatrix {
  getSize(): SymIndex;
  getConnectedComponents(): SymIndex[][];
  getAlphabetMapping(): AlphabetMapping;
  getMatrix(): math.Matrix;
  exp(time: number): math.Matrix;
}

export class DenseRateMatrix implements RateMatrix {
  private matrix: number[][];
  private alphabetMapping: AlphabetMapping;

  constructor(alphabetMapping: AlphabetMapping) {
    this.alphabetMapping = alphabetMapping;
    const size = alphabetMapping.observedAlph.length;
    this.matrix = Array.from({ length: size }, () => Array(size).fill(0));
  }

  // Set the matrix element at (i, j)
  setElement(i: SymIndex, j: SymIndex, value: number): void {
    this.matrix[i][j] = value;
  }

  // Adjust diagonal elements so that row sums are zero
  setNegativeDiagonal(): void {
    for (let i = 0; i < this.matrix.length; i++) {
      const rowSum = this.matrix[i].reduce((sum, val) => sum + val, 0);
      this.matrix[i][i] = -rowSum;
    }
  }

  // Exponentiate the matrix for a given time parameter
  exp(time: number): math.Matrix {
    const mathMatrix = math.matrix(this.matrix);
    const scaledMatrix = math.multiply(mathMatrix, time) as math.Matrix;
    return math.expm(scaledMatrix) ;
  }

  // Return the matrix as a SparseMatrix
  getMatrix(): math.Matrix {
    return math.matrix(this.matrix);
  }

  // Return the size of the matrix
  getSize(): SymIndex {
    return this.matrix.length;
  }

  // Return a partition of the state space (single clique containing all states)
  getConnectedComponents(): SymIndex[][] {
    return [Array.from({ length: this.matrix.length }, (_, i) => i)];
  }

  // Return the AlphabetMapping
  getAlphabetMapping(): AlphabetMapping {
    return this.alphabetMapping;
  }
}

export class BlockyRateMatrix implements RateMatrix {
  private denseMatrices: DenseRateMatrix[];
  private alphabetMapping: AlphabetMapping;

  constructor(denseMatrices: DenseRateMatrix[]) {
    if (denseMatrices.length === 0) {
      throw new Error('BlockyRateMatrix requires at least one DenseRateMatrix.');
    }

    const observedAlphabet = denseMatrices[0].getAlphabetMapping().observedAlph;
    const blockSize = denseMatrices[0].getSize();
    for (const matrix of denseMatrices) {
      if (matrix.getAlphabetMapping().observedAlph !== observedAlphabet) {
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
  exp(time: number): math.Matrix {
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