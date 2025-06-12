import * as math from 'mathjs';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { AlphabetMapping, createDummyAlphabetMapping } from '../sequence';

describe('DenseRateMatrix', () => {
  let alphabetMapping: AlphabetMapping;

  beforeEach(() => {
    alphabetMapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
  });

  it('should create a matrix of the correct size', () => {
    const rateMatrix = new DenseRateMatrix(alphabetMapping);
    expect(rateMatrix.getSize()).toBe(4);
  });

  it('should set and get matrix elements correctly', () => {
    const rateMatrix = new DenseRateMatrix(alphabetMapping);
    rateMatrix.setElement(0, 1, 0.1);
    rateMatrix.setElement(1, 2, 0.2);
    rateMatrix.setElement(2, 3, 0.3);
    rateMatrix.setElement(3, 0, 0.4);
    const matrix = rateMatrix.getMatrix();
    expect(matrix.get([0, 1])).toBeCloseTo(0.1);
    expect(matrix.get([1, 2])).toBeCloseTo(0.2);
    expect(matrix.get([2, 3])).toBeCloseTo(0.3);
    expect(matrix.get([3, 0])).toBeCloseTo(0.4);
  });

  it('should adjust diagonal elements correctly', () => {
    const rateMatrix = new DenseRateMatrix(alphabetMapping);
    rateMatrix.setElement(0, 1, 0.1);
    rateMatrix.setElement(1, 2, 0.2);
    rateMatrix.setElement(2, 3, 0.3);
    rateMatrix.setElement(3, 0, 0.4);
    rateMatrix.setNegativeDiagonal();
    const matrix = rateMatrix.getMatrix();
    expect(matrix.get([0, 0])).toBeCloseTo(-0.1);
    expect(matrix.get([1, 1])).toBeCloseTo(-0.2);
    expect(matrix.get([2, 2])).toBeCloseTo(-0.3);
    expect(matrix.get([3, 3])).toBeCloseTo(-0.4);
  });

  it('should exponentiate the matrix correctly', () => {
    const rateMatrix = new DenseRateMatrix(alphabetMapping);
    rateMatrix.setElement(0, 1, 0.1);
    rateMatrix.setElement(1, 2, 0.2);
    rateMatrix.setElement(2, 3, 0.3);
    rateMatrix.setElement(3, 0, 0.4);
    rateMatrix.setNegativeDiagonal();
    const resultMatrix = rateMatrix.exp(1.0);
    expect(resultMatrix.get([0, 1])).toBeCloseTo(0.0861082766607653);
    expect(resultMatrix.get([1, 2])).toBeCloseTo(0.15582818203850696);
    expect(resultMatrix.get([2, 3])).toBeCloseTo(0.21149904724788446);
    expect(resultMatrix.get([3, 0])).toBeCloseTo(0.31269606679464046);
  });
});

describe('BlockyRateMatrix', () => {
  let alphabetMapping: AlphabetMapping;
  let denseMatrices: DenseRateMatrix[];

  beforeEach(() => {
    alphabetMapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
    denseMatrices = [
      new DenseRateMatrix(alphabetMapping),
      new DenseRateMatrix(alphabetMapping)
    ];
    denseMatrices[0].setElement(0, 1, 0.1);
    denseMatrices[0].setElement(1, 2, 0.2);
    denseMatrices[0].setElement(2, 3, 0.3);
    denseMatrices[0].setElement(3, 0, 0.4);
    denseMatrices[0].setNegativeDiagonal();
    denseMatrices[1].setElement(0, 1, 0.5);
    denseMatrices[1].setElement(1, 2, 0.6);
    denseMatrices[1].setElement(2, 3, 0.7);
    denseMatrices[1].setElement(3, 0, 0.8);
    denseMatrices[1].setNegativeDiagonal();
  });

  it('should create a blocky matrix of the correct size', () => {
    const rateMatrix = new BlockyRateMatrix(denseMatrices);
    expect(rateMatrix.getSize()).toBe(8);
  });

  it('should return the correct partition', () => {
    const rateMatrix = new BlockyRateMatrix(denseMatrices);
    const partition = rateMatrix.getConnectedComponents();
    expect(partition.length).toBe(2);
    expect(partition[0]).toEqual([0, 1, 2, 3]);
    expect(partition[1]).toEqual([4, 5, 6, 7]);
  });

  it('should create the correct observation map from augmented to latent alphabet', () => {
    const rateMatrix = new BlockyRateMatrix(denseMatrices);
    const alphabetMapping = rateMatrix.getAlphabetMapping();
    expect(alphabetMapping.observedAlph).toEqual(['A', 'C', 'G', 'T']);
    expect(alphabetMapping.augmentedAlph).toEqual(['A1', 'C1', 'G1', 'T1', 'A2', 'C2', 'G2', 'T2']);
    expect(alphabetMapping.observedSym(0)).toBe(0); // A1
    expect(alphabetMapping.observedSym(1)).toBe(1); // C1
    expect(alphabetMapping.observedSym(2)).toBe(2); // G1
    expect(alphabetMapping.observedSym(3)).toBe(3); // T1
    expect(alphabetMapping.observedSym(4)).toBe(0); // A2
    expect(alphabetMapping.observedSym(5)).toBe(1); // C2
    expect(alphabetMapping.observedSym(6)).toBe(2); // G2
    expect(alphabetMapping.observedSym(7)).toBe(3); // T2
  });

  it('should exponentiate the blocky matrix correctly', () => {
    const rateMatrix = new BlockyRateMatrix(denseMatrices);
    const resultMatrix = rateMatrix.exp(1.0);
    expect(resultMatrix.get([0, 1])).toBeCloseTo(0.0861082766607653);
    expect(resultMatrix.get([1, 2])).toBeCloseTo(0.15582818203850696);
    expect(resultMatrix.get([2, 3])).toBeCloseTo(0.21149904724788446);
    expect(resultMatrix.get([3, 0])).toBeCloseTo(0.31269606679464046);
    expect(resultMatrix.get([4, 5])).toBeCloseTo(0.28897326336083295);
    expect(resultMatrix.get([5, 6])).toBeCloseTo(0.3137968238598274);
    expect(resultMatrix.get([6, 7])).toBeCloseTo(0.3312896425013312);
    expect(resultMatrix.get([7, 4])).toBeCloseTo(0.419789906937002);
    expect(resultMatrix.get([0, 4])).toBeCloseTo(0);
    expect(resultMatrix.get([1, 6])).toBeCloseTo(0);
    expect(resultMatrix.get([5, 2])).toBeCloseTo(0);
    expect(resultMatrix.get([7, 3])).toBeCloseTo(0);
  });
});
