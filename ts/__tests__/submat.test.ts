import { DenseRateMatrix, BlockyRateMatrix, denseRateMatrixFromJSON, blockyRateMatrixFromJSON } from '../submat';
import { AlphabetMapping, createDummyAlphabetMapping } from '../sequence';
import * as fs from 'fs';
import * as path from 'path';
import * as math from 'mathjs';

describe('DenseRateMatrix', () => {
  let alphabetMapping: AlphabetMapping;

  beforeEach(() => {
    alphabetMapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
  });

  it('should create a matrix of the correct size', async () => {
    const rateMatrix = new DenseRateMatrix(alphabetMapping);
    expect(rateMatrix.getSize()).toBe(4);
  });

  it('should set and get matrix elements correctly', async () => {
    const rateMatrix = new DenseRateMatrix(alphabetMapping);
    rateMatrix.setRate(0, 1, 0.1);
    rateMatrix.setRate(1, 2, 0.2);
    rateMatrix.setRate(2, 3, 0.3);
    rateMatrix.setRate(3, 0, 0.4);
    const matrix = rateMatrix.getMatrix();
    expect(matrix.get([0, 1])).toBeCloseTo(0.1);
    expect(matrix.get([1, 2])).toBeCloseTo(0.2);
    expect(matrix.get([2, 3])).toBeCloseTo(0.3);
    expect(matrix.get([3, 0])).toBeCloseTo(0.4);
  });

  it('should adjust diagonal elements correctly', async () => {
    const rateMatrix = new DenseRateMatrix(alphabetMapping);
    rateMatrix.setRate(0, 1, 0.1);
    rateMatrix.setRate(1, 2, 0.2);
    rateMatrix.setRate(2, 3, 0.3);
    rateMatrix.setRate(3, 0, 0.4);
    rateMatrix.setNegativeDiagonal();
    const matrix = rateMatrix.getMatrix();
    expect(matrix.get([0, 0])).toBeCloseTo(-0.1);
    expect(matrix.get([1, 1])).toBeCloseTo(-0.2);
    expect(matrix.get([2, 2])).toBeCloseTo(-0.3);
    expect(matrix.get([3, 3])).toBeCloseTo(-0.4);
  });

  it('should exponentiate the matrix correctly', async () => {
    const rateMatrix = new DenseRateMatrix(alphabetMapping);
    rateMatrix.setRate(0, 1, 0.1);
    rateMatrix.setRate(1, 2, 0.2);
    rateMatrix.setRate(2, 3, 0.3);
    rateMatrix.setRate(3, 0, 0.4);
    rateMatrix.setNegativeDiagonal();
    const resultMatrix = rateMatrix.exp(1.0);
    expect(resultMatrix.get([0, 1])).toBeCloseTo(0.0861082766607653);
    expect(resultMatrix.get([1, 2])).toBeCloseTo(0.15582818203850696);
    expect(resultMatrix.get([2, 3])).toBeCloseTo(0.21149904724788446);
    expect(resultMatrix.get([3, 0])).toBeCloseTo(0.31269606679464046);
  });

  it('should match Jukes-Cantor model exponential closed form', async () => {
    // Jukes-Cantor model: all off-diagonal rates equal
    // This is one of the few models with a known closed-form matrix exponential,
    // making it ideal for testing numerical matrix exponentiation accuracy
    const alpha = 0.5; // substitution rate
    const t = 1.2; // time
    
    const jcMatrix = new DenseRateMatrix(alphabetMapping);
    // Set all off-diagonal rates to alpha
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        if (i !== j) {
          jcMatrix.setRate(i, j, alpha);
        }
      }
    }
    jcMatrix.setNegativeDiagonal();
    
    // Compute matrix exponential using DenseRateMatrix
    const computedExp = jcMatrix.exp(t);
    
    // Closed form solution for Jukes-Cantor:
    // P_ii(t) = 1/4 + 3/4 * exp(-4*alpha*t)
    // P_ij(t) = 1/4 - 1/4 * exp(-4*alpha*t) for i != j
    const expTerm = Math.exp(-4 * alpha * t);
    const expectedDiagonal = 0.25 + 0.75 * expTerm;
    const expectedOffDiagonal = 0.25 - 0.25 * expTerm;
    
    // Test diagonal elements
    for (let i = 0; i < 4; i++) {
      expect(computedExp.get([i, i])).toBeCloseTo(expectedDiagonal, 10);
    }
    
    // Test off-diagonal elements
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        if (i !== j) {
          expect(computedExp.get([i, j])).toBeCloseTo(expectedOffDiagonal, 10);
        }
      }
    }
    
    // Verify that rows sum to 1 (stochastic matrix property)
    for (let i = 0; i < 4; i++) {
      let rowSum = 0;
      for (let j = 0; j < 4; j++) {
        rowSum += computedExp.get([i, j]);
      }
      expect(rowSum).toBeCloseTo(1.0, 10);
    }
  });

  it('setProb and getEqmProbs work', async () => {
    const alphabet = ['A', 'C', 'G', 'T'];
    const mapping = { observedAlph: alphabet, augmentedAlph: alphabet, observedSym: (i: number) => i };
    const dense = new (require('../submat').DenseRateMatrix)(mapping);
    dense.setProb(0, 0.7);
    dense.setProb(1, 0.1);
    dense.setProb(2, 0.1);
    dense.setProb(3, 0.1);
    expect(dense.getEqmProbs()).toEqual([0.7, 0.1, 0.1, 0.1]);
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
    denseMatrices[0].setRate(0, 1, 0.1);
    denseMatrices[0].setRate(1, 2, 0.2);
    denseMatrices[0].setRate(2, 3, 0.3);
    denseMatrices[0].setRate(3, 0, 0.4);
    denseMatrices[0].setNegativeDiagonal();
    denseMatrices[1].setRate(0, 1, 0.5);
    denseMatrices[1].setRate(1, 2, 0.6);
    denseMatrices[1].setRate(2, 3, 0.7);
    denseMatrices[1].setRate(3, 0, 0.8);
    denseMatrices[1].setNegativeDiagonal();
  });

  it('should create a blocky matrix of the correct size', async () => {
    const rateMatrix = new BlockyRateMatrix(denseMatrices, [0.5, 0.5]);
    expect(rateMatrix.getSize()).toBe(8);
  });

  it('should return the correct partition', async () => {
    const rateMatrix = new BlockyRateMatrix(denseMatrices, [0.5, 0.5]);
    const partition = rateMatrix.getConnectedComponents();
    expect(partition.length).toBe(2);
    expect(partition[0]).toEqual([0, 1, 2, 3]);
    expect(partition[1]).toEqual([4, 5, 6, 7]);
  });

  it('should create the correct observation map from augmented to latent alphabet', async () => {
    const rateMatrix = new BlockyRateMatrix(denseMatrices, [0.5, 0.5]);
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

  it('should exponentiate the blocky matrix correctly', async () => {
    const rateMatrix = new BlockyRateMatrix(denseMatrices, [0.5, 0.5]);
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

  it('getEqmProbs is weighted sum', async () => {
    const alphabet = ['A', 'C'];
    const mapping = { observedAlph: alphabet, augmentedAlph: alphabet, observedSym: (i: number) => i };
    const d1 = new (require('../submat').DenseRateMatrix)(mapping, [0.8, 0.2]);
    const d2 = new (require('../submat').DenseRateMatrix)(mapping, [0.3, 0.7]);
    const blocky = new (require('../submat').BlockyRateMatrix)([d1, d2], [0.25, 0.75]);
    expect(blocky.getEqmProbs()[0]).toBeCloseTo(0.25*0.8);
    expect(blocky.getEqmProbs()[3]).toBeCloseTo(0.75*0.7);
  });

  // #148: getRepresentativeDense — the single A×A generator a warm-start aligner
  // consumes for a mixture, = the class-weighted average Σ_c w_c Q_c.
  it('getRepresentativeDense: site-class mixture → exact class-weighted average generator', () => {
    const repr = new BlockyRateMatrix(denseMatrices, [0.25, 0.75]).getRepresentativeDense();
    expect(repr.getSize()).toBe(4);                  // observed alphabet (A), not C·A
    const Q = repr.getMatrix();
    expect(Q.get([0, 1])).toBeCloseTo(0.25 * 0.1 + 0.75 * 0.5, 12);   // 0.4
    expect(Q.get([1, 2])).toBeCloseTo(0.25 * 0.2 + 0.75 * 0.6, 12);   // 0.5
    expect(Q.get([2, 3])).toBeCloseTo(0.25 * 0.3 + 0.75 * 0.7, 12);   // 0.6
    expect(Q.get([3, 0])).toBeCloseTo(0.25 * 0.4 + 0.75 * 0.8, 12);   // 0.7
    for (let i = 0; i < 4; i++) {                     // valid generator: zero row sums
      let s = 0;
      for (let j = 0; j < 4; j++) s += Q.get([i, j]) as number;
      expect(s).toBeCloseTo(0, 12);
    }
    expect(repr.getEqmProbs().reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });

  it('getRepresentativeDense: equilibrium is the class-marginal Σ_c w_c π_c (non-uniform π)', () => {
    const mapping = createDummyAlphabetMapping(['A', 'C']);
    const d1 = new DenseRateMatrix(mapping, [0.8, 0.2]);
    d1.setRate(0, 1, 1); d1.setRate(1, 0, 4); d1.setNegativeDiagonal();
    const d2 = new DenseRateMatrix(mapping, [0.3, 0.7]);
    d2.setRate(0, 1, 7); d2.setRate(1, 0, 3); d2.setNegativeDiagonal();
    const repr = new BlockyRateMatrix([d1, d2], [0.25, 0.75]).getRepresentativeDense();
    const pi = repr.getEqmProbs();
    expect(pi[0]).toBeCloseTo(0.25 * 0.8 + 0.75 * 0.3, 12);   // 0.425
    expect(pi[1]).toBeCloseTo(0.25 * 0.2 + 0.75 * 0.7, 12);   // 0.575
    expect(repr.getMatrix().get([0, 1])).toBeCloseTo(0.25 * 1 + 0.75 * 7, 12);  // 5.5
    expect(repr.getMatrix().get([1, 0])).toBeCloseTo(0.25 * 4 + 0.75 * 3, 12);  // 3.25
  });

  it('getRepresentativeDense: a single-class DenseRateMatrix is its own representative', () => {
    const d = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']), [0.1, 0.2, 0.3, 0.4]);
    d.setRate(0, 1, 0.5); d.setNegativeDiagonal();
    expect(d.getRepresentativeDense()).toBe(d);
  });

  it('getRepresentativeDense: lg-c10 mixture → 20-state valid generator (the warm-start Q source)', () => {
    const model = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__', 'lg-c10.json'), 'utf8'));
    const repr = blockyRateMatrixFromJSON(model).getRepresentativeDense();
    expect(repr.getSize()).toBe(20);                 // observed AA, NOT the 200-state mixture
    const pi = repr.getEqmProbs();
    expect(pi).toHaveLength(20);
    expect(pi.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 8);   // class-marginal π normalized
    const Q = repr.getMatrix();
    for (let i = 0; i < 20; i++) {
      let s = 0;
      for (let j = 0; j < 20; j++) {
        const q = Q.get([i, j]) as number;
        if (i !== j) expect(q).toBeGreaterThanOrEqual(0);     // non-negative off-diagonal
        s += q;
      }
      expect(s).toBeCloseTo(0, 8);                            // zero row sums → valid generator
    }
  });
});

describe('RateMatrix JSON import', () => {
  test('denseRateMatrixFromJSON reads LG matrix and eqmProbs correctly', async () => {
    const lgPath = path.join(__dirname, '__data__', 'lg.json');
    const lgJson = JSON.parse(fs.readFileSync(lgPath, 'utf8'));
    const dense = denseRateMatrixFromJSON(lgJson);
    // Check alphabet size
    expect(dense.getSize()).toBe(lgJson.alphabet.length);
    // Check a few elements
    const aIdx = lgJson.alphabet.indexOf('a');
    const rIdx = lgJson.alphabet.indexOf('r');
    expect(dense.getMatrix().get([aIdx, rIdx])).toBeCloseTo(lgJson.subrate['a']['r']);
    expect(dense.getMatrix().get([rIdx, aIdx])).toBeCloseTo(lgJson.subrate['r']['a']);
    // Check eqmProbs
    expect(dense.getEqmProbs()[aIdx]).toBeCloseTo(lgJson.rootprob['a']);
    expect(dense.getEqmProbs()[rIdx]).toBeCloseTo(lgJson.rootprob['r']);
  });

  test('blockyRateMatrixFromJSON reads prot1-4 matrix and eqmProbs correctly', async () => {
    const protPath = path.join(__dirname, '__data__', 'prot1-4.json');
    const protJson = JSON.parse(fs.readFileSync(protPath, 'utf8'));
    const blocky = blockyRateMatrixFromJSON(protJson);
    // Check block count and block size
    const numBlocks = protJson.mixture.length;
    const blockSize = protJson.alphabet.length;
    expect(blocky.getSize()).toBe(numBlocks * blockSize);
    // Check a few elements in the first block
    const aIdx = protJson.alphabet.indexOf('a');
    const rIdx = protJson.alphabet.indexOf('r');
    expect(blocky.getMatrix().get([aIdx, rIdx])).toBeCloseTo(protJson.mixture[0].subrate['a']['r']);
    expect(blocky.getMatrix().get([rIdx, aIdx])).toBeCloseTo(protJson.mixture[0].subrate['r']['a']);
    expect(blocky.getMatrix().get([aIdx+20, rIdx+20])).toBeCloseTo(protJson.mixture[1].subrate['a']['r']);
    expect(blocky.getMatrix().get([rIdx+20, aIdx+20])).toBeCloseTo(protJson.mixture[1].subrate['r']['a']);
    expect(blocky.getMatrix().get([aIdx, rIdx+20])).toBeCloseTo(0);
    expect(blocky.getEqmProbs()[aIdx]).toBeCloseTo(protJson.mixture[0].weight * protJson.mixture[0].rootprob['a']);
    expect(blocky.getEqmProbs()[rIdx+20]).toBeCloseTo(protJson.mixture[1].weight * protJson.mixture[0].rootprob['r']);
  });

  // #149: the loader does NOT fabricate equilibrium frequencies (a model
  // parameter) — it throws on a missing/incomplete rootprob instead of silently
  // assuming uniform / zero, keeping the decision with the caller.
  test('denseRateMatrixFromJSON throws when rootprob is absent (no silent uniform default)', () => {
    const subrate: Record<string, Record<string, number>> = {
      A: { C: 1 }, C: { A: 1 },
    };
    expect(() => denseRateMatrixFromJSON({ alphabet: 'AC', subrate }))
      .toThrow(/rootprob/i);
  });

  test('denseRateMatrixFromJSON throws when rootprob omits an alphabet symbol (no silent π=0)', () => {
    const subrate: Record<string, Record<string, number>> = {
      A: { C: 1 }, C: { A: 1 },
    };
    expect(() => denseRateMatrixFromJSON({ alphabet: 'AC', subrate, rootprob: { A: 1.0 } }))
      .toThrow(/symbol 'C'/);
  });

  test('denseRateMatrixFromJSON accepts an explicit (e.g. uniform) rootprob — the caller-supplied escape hatch', () => {
    const subrate: Record<string, Record<string, number>> = {
      A: { C: 1 }, C: { A: 1 },
    };
    const dense = denseRateMatrixFromJSON({ alphabet: 'AC', subrate, rootprob: { A: 0.5, C: 0.5 } });
    expect(dense.getEqmProbs()).toEqual([0.5, 0.5]);
  });
});

// Independent reference: exp(Q·t) via mathjs scaling-squaring + Padé, computed
// straight from the raw matrix (NOT through DenseRateMatrix.exp, so it never
// touches the eigendecomposition path under test).
function expmReference(Q: number[][], t: number): number[][] {
  return math.expm(math.multiply(math.matrix(Q), t) as math.Matrix).toArray() as number[][];
}
function maxAbsDiff(A: number[][], B: number[][]): number {
  let m = 0;
  for (let i = 0; i < A.length; i++) for (let j = 0; j < A[i].length; j++) m = Math.max(m, Math.abs(A[i][j] - B[i][j]));
  return m;
}

describe('DenseRateMatrix exp(Q·t) — symmetric-eigendecomposition path', () => {
  test('LG08 (reversible, non-uniform π): takes the eigendecomp path and agrees with math.expm to ≤1e-12', () => {
    const lgJson = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__', 'lg.json'), 'utf8'));
    const dense = denseRateMatrixFromJSON(lgJson);
    // LG08 satisfies detailed balance → the fast path must be selected.
    expect(dense.usesEigendecomp()).toBe(true);

    const Q = dense.getMatrix().toArray() as number[][];
    const n = Q.length;
    for (const t of [0.02, 0.1, 0.5, 1.0, 2.0, 5.0]) {
      const viaEig = dense.exp(t).toArray() as number[][];
      const viaExpm = expmReference(Q, t);
      expect(maxAbsDiff(viaEig, viaExpm)).toBeLessThan(1e-12);
      // Stochastic-matrix property: every row sums to 1.
      for (let i = 0; i < n; i++) {
        let rs = 0; for (let j = 0; j < n; j++) rs += viaEig[i][j];
        expect(rs).toBeCloseTo(1.0, 12);
      }
    }
    // exp(Q·0) = I (V·diag(1)·Vinv = V·V⁻¹).
    const E0 = dense.exp(0).toArray() as number[][];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      expect(E0[i][j]).toBeCloseTo(i === j ? 1 : 0, 12);
    }
  });

  test('2-state reversible, non-uniform π: matches the analytic closed form', () => {
    // Q = [[-0.3, 0.3],[0.7,-0.7]], π = [0.7,0.3] (detailed balance: 0.7·0.3 = 0.3·0.7).
    // Eigenvalues {0, -1}; P(t) = π_j + (δ_ij - π_j)·e^{-t} in this 2-state case.
    const mapping = createDummyAlphabetMapping(['A', 'C']);
    const rev2 = new DenseRateMatrix(mapping, [0.7, 0.3]);
    rev2.setRate(0, 1, 0.3);
    rev2.setRate(1, 0, 0.7);
    rev2.setNegativeDiagonal();
    expect(rev2.usesEigendecomp()).toBe(true);

    const t = 0.5;
    const e = Math.exp(-t);
    const P = rev2.exp(t);
    expect(P.get([0, 0])).toBeCloseTo(0.7 + 0.3 * e, 12);
    expect(P.get([0, 1])).toBeCloseTo(0.3 * (1 - e), 12);
    expect(P.get([1, 0])).toBeCloseTo(0.7 * (1 - e), 12);
    expect(P.get([1, 1])).toBeCloseTo(0.3 + 0.7 * e, 12);
  });

  test('non-reversible Q: detects asymmetry, falls back to math.expm, stays stochastic & correct', () => {
    // Uniform π but an asymmetric (cyclic) flow → NOT reversible (S = D^½ Q D^{-½}
    // equals Q here, which is asymmetric) → must take the math.expm fallback.
    const mapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
    const nonRev = new DenseRateMatrix(mapping);
    nonRev.setRate(0, 1, 0.30); nonRev.setRate(1, 0, 0.10);
    nonRev.setRate(1, 2, 0.40); nonRev.setRate(2, 1, 0.10);
    nonRev.setRate(2, 3, 0.20); nonRev.setRate(3, 2, 0.05);
    nonRev.setRate(3, 0, 0.25); nonRev.setRate(0, 3, 0.05);
    nonRev.setNegativeDiagonal();
    expect(nonRev.usesEigendecomp()).toBe(false);

    const Q = nonRev.getMatrix().toArray() as number[][];
    for (const t of [0.1, 1.0, 3.0]) {
      const P = nonRev.exp(t).toArray() as number[][];
      // Fallback path returns exactly math.expm — identical to the reference.
      expect(maxAbsDiff(P, expmReference(Q, t))).toBe(0);
      for (let i = 0; i < 4; i++) {
        let rs = 0; for (let j = 0; j < 4; j++) rs += P[i][j];
        expect(rs).toBeCloseTo(1.0, 12);
      }
    }
  });

  test('eig & exp caches are invalidated when rates / equilibrium change before first use', () => {
    // Build reversible, force eig, then (illustratively) re-build via setRate:
    // usesEigendecomp must re-evaluate against the NEW content, not a stale cache.
    const mapping = createDummyAlphabetMapping(['A', 'C']);
    const m = new DenseRateMatrix(mapping, [0.5, 0.5]);
    m.setRate(0, 1, 0.2); m.setRate(1, 0, 0.2); m.setNegativeDiagonal();
    expect(m.usesEigendecomp()).toBe(true);           // symmetric w.r.t. uniform π
    // Make it asymmetric → reversibility detection must flip after invalidation.
    m.setRate(1, 0, 0.9); m.setNegativeDiagonal();
    expect(m.usesEigendecomp()).toBe(false);
  });

  // P0.3 (rust-port §5): logExpBlocks computes ln(max(exp(Q·t),0)) — the Felsenstein
  // log-transition matrix — in ONE boundary crossing (the reversible-Q WASM kernel's
  // log_exp_at), replacing the per-cell Util.log(Math.max(v,0)) over expBlocks().  It
  // MUST be equal to that inline expression (bit-identical on the WASM path: same exp
  // bytes, same wasm libm ln, same max(·,0) clamp).
  test('logExpBlocks(t) equals log(max(exp(t),0)) elementwise — LG08 (reversible/WASM path)', () => {
    const lgJson = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__', 'lg.json'), 'utf8'));
    const dense = denseRateMatrixFromJSON(lgJson);
    expect(dense.usesEigendecomp()).toBe(true);  // reversible ⇒ the WASM/eig fast path is eligible
    for (const t of [0.02, 0.1, 0.5, 1.0, 2.0, 5.0]) {
      const exp0 = (dense.expBlocks(t)[0].toArray() as number[][]);
      const logBlk = (dense.logExpBlocks!(t)[0].toArray() as number[][]);
      const n = exp0.length;
      let maxD = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const want = Math.log(Math.max(exp0[i][j], 0));  // the inline fallback expression
        const got = logBlk[i][j];
        if (want === -Infinity) { expect(got).toBe(-Infinity); continue; }
        maxD = Math.max(maxD, Math.abs(want - got));
      }
      expect(maxD).toBeLessThan(1e-12);
    }
  });

  test('logExpBlocks: structural-zero entry → −∞ (clamp), no NaN (2-state near-degenerate)', () => {
    // A reversible 2-state matrix; at t=0 the off-diagonal exp entry is exactly 0 ⇒
    // its log-transition must be −∞ (the max(·,0) clamp), never NaN.
    const mapping = createDummyAlphabetMapping(['A', 'C']);
    const rev2 = new DenseRateMatrix(mapping, [0.7, 0.3]);
    rev2.setRate(0, 1, 0.3); rev2.setRate(1, 0, 0.7); rev2.setNegativeDiagonal();
    const logBlk = (rev2.logExpBlocks!(0)[0].toArray() as number[][]);
    // exp(Q·0)=I ⇒ log I = 0 on the diagonal, −∞ off-diagonal.
    expect(logBlk[0][0]).toBeCloseTo(0, 12);
    expect(logBlk[1][1]).toBeCloseTo(0, 12);
    expect(logBlk[0][1]).toBe(-Infinity);
    expect(logBlk[1][0]).toBe(-Infinity);
    expect(Number.isNaN(logBlk[0][1])).toBe(false);
  });

  test('logExpBlocks: non-reversible Q falls back, still equals log(max(exp,0))', () => {
    const mapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
    const nonRev = new DenseRateMatrix(mapping);
    nonRev.setRate(0, 1, 0.30); nonRev.setRate(1, 0, 0.10);
    nonRev.setRate(1, 2, 0.40); nonRev.setRate(2, 1, 0.10);
    nonRev.setRate(2, 3, 0.20); nonRev.setRate(3, 2, 0.05);
    nonRev.setRate(3, 0, 0.25); nonRev.setRate(0, 3, 0.05);
    nonRev.setNegativeDiagonal();
    expect(nonRev.usesEigendecomp()).toBe(false);   // fallback path
    for (const t of [0.1, 1.0]) {
      const exp0 = (nonRev.expBlocks(t)[0].toArray() as number[][]);
      const logBlk = (nonRev.logExpBlocks!(t)[0].toArray() as number[][]);
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        // fallback IS log(max(exp,0)) of the same exp ⇒ bit-identical.
        expect(logBlk[i][j]).toBe(Math.log(Math.max(exp0[i][j], 0)));
      }
    }
  });
});
