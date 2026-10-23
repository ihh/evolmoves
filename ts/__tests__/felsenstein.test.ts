import { precomputeFelsensteinParams, computeFelsensteinMatrix, logRootProfile, ColumnLogProfile, ColumnLogProb, logHistoryRootPSWM } from '../felsenstein';
import { BuildMSA, parseStockholm, History } from '../history';
import { DenseRateMatrix, BlockyRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { BranchKey, BranchLengthMap, makeBranchKey, Node, Tree } from '../tree';
import { createDummyAlphabetMapping, NodeSymMap, invertObservedSym } from '../sequence';
import { tkf92ParamsFromState, TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import { MSAColumn } from '../msa';
import { Util, logSumExp } from '../mathutil';
import { historyToCigarTree } from '../cigartree';
import { setForceTsFallback, wasmAvailable } from '../wasm/felsenstein-wasm';

import { readFileSync } from 'fs';
import * as path from 'path';

test('precomputeFelsensteinParams computes log matrix exponentials and inverted observation map', async () => {
  const alphabet = ['A', 'B'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  rateMatrix.setRate(0, 1, 0.2);
  rateMatrix.setRate(1, 0, 0.3);
  rateMatrix.setNegativeDiagonal();

  const branchLengths: BranchLengthMap = new Map([
    [makeBranchKey(1, 2), 0.5],
    [makeBranchKey(2, 3), 1.0],
  ]);

  const tree = new Set([makeBranchKey(1, 2), makeBranchKey(2, 3)]);

  const { branchMatrixLogExponentials, invertedObservationMap, postorderNodes } = precomputeFelsensteinParams(
    rateMatrix,
    branchLengths,
    tree,
    1
  );

  expect(branchMatrixLogExponentials.get(makeBranchKey(1, 2))?.[0].toArray()).toEqual([
    [Util.log(0.9115203132285624), Util.log(0.08847968677143812)],
    [Util.log(0.13271953015715715), Util.log(0.8672804698428437)],
  ]);
  expect(branchMatrixLogExponentials.get(makeBranchKey(2, 3))?.[0].toArray()).toEqual([
    [Util.log(0.8426122638850542), Util.log(0.15738773611494686)],
    [Util.log(0.23608160417242025), Util.log(0.7639183958275815)],
  ]);

  expect(invertedObservationMap.get(0)).toEqual([0]);
  expect(invertedObservationMap.get(1)).toEqual([1]);

  expect(postorderNodes.map(node => node.toString())).toEqual(['3', '2', '1']);
});

test('precomputeFelsensteinParams computes maxNode and maxSymIndex', async () => {
  const alphabet = ['A', 'B'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  rateMatrix.setRate(0, 1, 0.2);
  rateMatrix.setRate(1, 0, 0.3);
  rateMatrix.setNegativeDiagonal();

  const branchLengths: BranchLengthMap = new Map([
    [makeBranchKey(1, 2), 0.5],
    [makeBranchKey(2, 3), 1.0],
  ]);

  const tree = new Set([makeBranchKey(1, 2), makeBranchKey(2, 3)]);

  const { maxNode, maxSymIndex } = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 1);

  expect(maxNode).toBe(3);
  expect(maxSymIndex).toBe(1);
});

test('precomputeFelsensteinParams computes parent-to-children map', async () => {
  const alphabet = ['A', 'B'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  rateMatrix.setRate(0, 1, 0.2);
  rateMatrix.setRate(1, 0, 0.3);
  rateMatrix.setNegativeDiagonal();

  const branchLengths: BranchLengthMap = new Map([
    [makeBranchKey(1, 2), 0.5],
    [makeBranchKey(2, 3), 1.0],
    [makeBranchKey(2, 4), 1.0],
  ]);

  const tree: Tree = new Set([makeBranchKey(1, 2), makeBranchKey(2, 3), makeBranchKey(2, 4)]);

  const { parentToChildrenMap } = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 1);

  expect(parentToChildrenMap.get(1)).toEqual([2]);
  expect(parentToChildrenMap.get(2)).toEqual([3,4]);
  expect(parentToChildrenMap.get(3)).toEqual([]);
});

test('computeFelsensteinMatrix for a simple rooted tree with Jukes-Cantor rate matrix', async () => {
  const alphabet = ['A', 'C', 'G', 'T'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  const mutationRate = 1 / 3;
  for (let i = 0; i < alphabet.length; i++) {
    for (let j = 0; j < alphabet.length; j++) {
      rateMatrix.setRate(i, j, i === j ? 0 : mutationRate);
    }
  }
  rateMatrix.setNegativeDiagonal();

  const tree: Tree = new Set([
    makeBranchKey(5, 1),
    makeBranchKey(5, 2),
    makeBranchKey(6, 3),
    makeBranchKey(6, 4),
    makeBranchKey(7, 5),
    makeBranchKey(7, 6),
  ]);

  const t_15 = 0.1, t_25 = 0.2, t_36 = 0.05, t_46 = 0.15, t_57 = 0.3, t_67 = 0.25;
  const branchLengths: BranchLengthMap = new Map([
    [makeBranchKey(5, 1), t_15],
    [makeBranchKey(5, 2), t_25],
    [makeBranchKey(6, 3), t_36],
    [makeBranchKey(6, 4), t_46],
    [makeBranchKey(7, 5), t_57],
    [makeBranchKey(7, 6), t_67],
  ]);

  function jukesCantorProbs (alphabetSize: number, branchLength: number): { pMatch: number, pMismatch: number } {
    const mutRate = alphabetSize / (alphabetSize - 1);  // mutation rate including unobservable mutations-to-self
    const pNoMut = Util.exp(-mutRate * branchLength);
    return { pMatch: pNoMut + (1 - pNoMut) / alphabetSize,
             pMismatch: (1 - pNoMut) / alphabetSize };
  }

  const { pMatch: pMatch_15, pMismatch: pMismatch_15 } = jukesCantorProbs(alphabet.length, t_15);
  const { pMatch: pMatch_25, pMismatch: pMismatch_25 } = jukesCantorProbs(alphabet.length, t_25);
  const { pMatch: pMatch_36, pMismatch: pMismatch_36 } = jukesCantorProbs(alphabet.length, t_36);
  const { pMatch: pMatch_46, pMismatch: pMismatch_46 } = jukesCantorProbs(alphabet.length, t_46);
  const { pMatch: pMatch_57, pMismatch: pMismatch_57 } = jukesCantorProbs(alphabet.length, t_57);
  const { pMatch: pMatch_67, pMismatch: pMismatch_67 } = jukesCantorProbs(alphabet.length, t_67);

  const nodeSymMap: NodeSymMap = new Map([
    [1, 0], // A
    [2, 1], // C
    [3, 2], // G
    [4, 3], // T
  ]);

  const msaColumn: MSAColumn = new Map([[1,0],[2,0],[3,0],[4,0],[5,0],[6,0],[7,0]]); // All nodes have nominal sequence position 0

  const params = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 7);

  expect(params.branchMatrixLogExponentials.size).toBe(6);
  expect(params.branchMatrixLogExponentials.get(makeBranchKey(5, 1))?.[0].get([0, 0])).toBeCloseTo(Util.log(pMatch_15), 5);
  expect(params.branchMatrixLogExponentials.get(makeBranchKey(5, 1))?.[0].get([0, 1])).toBeCloseTo(Util.log(pMismatch_15), 5);
  expect(params.branchMatrixLogExponentials.get(makeBranchKey(5, 7))?.[0].get([1, 1])).toBeCloseTo(Util.log(pMatch_57), 5);
  expect(params.branchMatrixLogExponentials.get(makeBranchKey(5, 7))?.[0].get([1, 2])).toBeCloseTo(Util.log(pMismatch_57), 5);
  expect(params.branchMatrixLogExponentials.get(makeBranchKey(6, 7))?.[0].get([2, 2])).toBeCloseTo(Util.log(pMatch_67), 5);
  expect(params.branchMatrixLogExponentials.get(makeBranchKey(6, 7))?.[0].get([2, 3])).toBeCloseTo(Util.log(pMismatch_67), 5);

  const felsensteinMatrix = computeFelsensteinMatrix(params, msaColumn, nodeSymMap);

  const F5_A = pMatch_15 * pMismatch_25;
  const F5_C = pMismatch_15 * pMatch_25;
  const F5_G = pMismatch_15 * pMismatch_25;
  const F5_T = pMismatch_15 * pMismatch_25;

  const F6_A = pMismatch_36 * pMismatch_46;
  const F6_C = pMismatch_36 * pMismatch_46;
  const F6_G = pMatch_36 * pMismatch_46;
  const F6_T = pMismatch_36 * pMatch_46;

  // child 5 contributes F5 (NOT F6 — fixing a long-standing typo in this
  // expected-value formula that the old 2-dp tolerance masked); child 6 → F6.
  const F7_A = (pMatch_57 * F5_A + pMismatch_57 * (F5_C + F5_G + F5_T)) * (pMatch_67 * F6_A + pMismatch_67 * (F6_C + F6_G + F6_T));
  const F7_C = (pMatch_57 * F5_C + pMismatch_57 * (F5_A + F5_G + F5_T)) * (pMatch_67 * F6_C + pMismatch_67 * (F6_A + F6_G + F6_T));
  const F7_G = (pMatch_57 * F5_G + pMismatch_57 * (F5_A + F5_C + F5_T)) * (pMatch_67 * F6_G + pMismatch_67 * (F6_A + F6_C + F6_T));
  const F7_T = (pMatch_57 * F5_T + pMismatch_57 * (F5_A + F5_C + F5_G)) * (pMatch_67 * F6_T + pMismatch_67 * (F6_A + F6_C + F6_G));

  const expFelsensteinMatrix = felsensteinMatrix.map(row => row.map(value => Util.exp(value)));

  expect(expFelsensteinMatrix[7][0]).toBeCloseTo(F7_A, 9); // Example log-likelihood for root node and symbol 'A'
  expect(expFelsensteinMatrix[7][1]).toBeCloseTo(F7_C, 9); // Example log-likelihood for root node and symbol 'C'
  expect(expFelsensteinMatrix[7][2]).toBeCloseTo(F7_G, 9); // Example log-likelihood for root node and symbol 'G'
  expect(expFelsensteinMatrix[7][3]).toBeCloseTo(F7_T, 9); // Example log-likelihood for root node and symbol 'T'
});

test('precomputeFelsensteinParams logPi matches log equilibrium probabilities', async () => {
  const alphabet = ['A', 'B', 'C'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  // Set up a non-uniform equilibrium distribution
  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  rateMatrix.setRate(0, 1, 0.2);
  rateMatrix.setRate(0, 2, 0.1);
  rateMatrix.setRate(1, 0, 0.3);
  rateMatrix.setRate(1, 2, 0.4);
  rateMatrix.setRate(2, 0, 0.5);
  rateMatrix.setRate(2, 1, 0.2);
  rateMatrix.setNegativeDiagonal();
  // Set explicit equilibrium probabilities
  rateMatrix.setProbs([0.5, 0.3, 0.2]);

  const branchLengths: BranchLengthMap = new Map([
    [makeBranchKey(1, 2), 0.5],
    [makeBranchKey(2, 3), 1.0],
  ]);
  const tree = new Set([makeBranchKey(1, 2), makeBranchKey(2, 3)]);

  const params = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 1);
  const eqmProbs = rateMatrix.getEqmProbs();
  const expectedLogPi = eqmProbs.map(Util.log);
  expect(params.logPi).toEqual(expectedLogPi);
});

test('DenseRateMatrix setProb sets equilibrium probabilities correctly', async () => {
  const alphabet = ['A', 'B', 'C'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);
  const rateMatrix = new DenseRateMatrix(alphabetMapping);

  // Set equilibrium probabilities individually
  rateMatrix.setProb(0, 0.2);
  rateMatrix.setProb(1, 0.3);
  rateMatrix.setProb(2, 0.5);

  // getEqmProbs should return the set values
  expect(rateMatrix.getEqmProbs()).toEqual([0.2, 0.3, 0.5]);
});

test('Amino acid reconstruction using LG08 rate matrix matches Historian', async () => {
  const lgPath = path.join(__dirname, '__data__', 'lg.json');
  const lgJson = JSON.parse(readFileSync(lgPath, 'utf8'));
  const dense = denseRateMatrixFromJSON(lgJson);
  const alphabet = dense.getAlphabetMapping().observedAlph;

  const fileContents = readFileSync(__dirname + '/__data__/test.stk', 'utf8');
  const { history } = parseStockholm(fileContents, alphabet);
  const { pairwise, tree, branchLength: branchLengths, nodeName: nodeNameMap, seqs } = history;
  const msa = BuildMSA(history);
  const cigarTree = JSON.stringify(historyToCigarTree(history, undefined, alphabet));
  
  const reconFileContents = readFileSync(__dirname + '/__data__/test.stk.recon', 'utf8');

  // build a map from node name -> profile, where profile is an array of maps from symbol to probability
  let nodeProfMap: Map<string, Map<string, number>[]> = new Map();
  let lastAlignCol : number | null = null;
  let lastRowName : string | null = null;
  reconFileContents.split(/\r?\n/).forEach(line => {
    // look for lines matching #=GS <rowName> PP <alignCol> <symbol> <probability>
    const match = line.match(/^#=GS\s+(\S+)\s+PP\s+(\d+)\s+(\S+)\s+([\d.]+)/);
    if (match) {
      const rowName = match[1];
      const alignCol = parseInt(match[2], 10);
      const symbol = match[3];
      const probability = parseFloat(match[4]);
      let profile = nodeProfMap.get(rowName) || [];
      if (rowName !== lastRowName || alignCol !== lastAlignCol) {
        profile.push(new Map());
        lastRowName = rowName;
        lastAlignCol = alignCol;
      }
      profile[profile.length - 1].set(symbol, probability);
      nodeProfMap.set(rowName, profile);
    }
  });

  // iterate through all (nodeName,profile) pairs, reconstructing the profile for each node and comparing to expected
  const logEqmProb = dense.getEqmProbs().map(p => Util.log(p));
  for (const [nodeName, profile] of nodeProfMap.entries()) {
    let root = nodeNameMap.nameToNode.get(nodeName);
    expect(root).toBeDefined();
    root = root || 0;
    const rootLogProfile = logRootProfile(seqs, msa, tree, branchLengths, root, dense);
    expect(rootLogProfile.length).toBe(profile.length);
    for (let i = 0; i < profile.length; i++) {
      const expectedProfile = profile[i];
      const logProfile = rootLogProfile[i].map ((logProb, symIndex) => logProb + logEqmProb[symIndex]);
      expect(logProfile.length).toBe(alphabet.length);
      const logNorm = logSumExp(Array.from(logProfile.values()));
      const expLogProfile = new Map<string, number>();
      for (let j = 0; j < alphabet.length; j++) {
        expLogProfile.set(alphabet[j], Util.exp(logProfile[j] - logNorm));
      }
      for (const [symbol, prob] of expectedProfile.entries())
        expect(expLogProfile.get(symbol)).toBeCloseTo(prob, 5);
    }
  }
});

// Site-class substitution mixtures (immutable classes): the block-aware O(C·A²)
// Felsenstein over a BlockyRateMatrix must equal the weighted mixture
// Σ_c w_c · P_c, where P_c is the single-class (C=1) pruning under block c alone.
// This pins both the efficiency refactor (blockMembers restriction) and the
// mixture semantics (LaTeX §"Blockwise matrix exponential for immutable site
// classes": the column likelihood is Σ_c w_c L^{(c)}).
test('BlockyRateMatrix: ColumnLogProb equals the weighted per-class mixture', async () => {
  const alphabet = ['A', 'C', 'G', 'T'];
  const am = createDummyAlphabetMapping(alphabet);

  // Two classes with distinct rates AND distinct equilibria (Q_ij = r·π_j gives
  // π as the stationary distribution).
  const mkBlock = (r: number, eqm: number[]): DenseRateMatrix => {
    const Q = new DenseRateMatrix(am, eqm);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, r * eqm[j]);
    Q.setNegativeDiagonal();
    return Q;
  };
  const Q1 = mkBlock(1.0, [0.4, 0.3, 0.2, 0.1]);
  const Q2 = mkBlock(0.4, [0.1, 0.2, 0.3, 0.4]);
  const w = [0.3, 0.7];
  const blocky = new BlockyRateMatrix([Q1, Q2], w);

  const tree: Tree = new Set([makeBranchKey(3, 1), makeBranchKey(3, 2)]); // root 3, leaves 1,2
  const branchLengths: BranchLengthMap = new Map([
    [makeBranchKey(3, 1), 0.2],
    [makeBranchKey(3, 2), 0.5],
  ]);
  const msaColumn: MSAColumn = new Map([[1, 0], [2, 0], [3, 0]]);

  const blockyParams = precomputeFelsensteinParams(blocky, branchLengths, tree, 3);
  const perClassParams = [Q1, Q2].map((Qc) => precomputeFelsensteinParams(Qc, branchLengths, tree, 3));

  for (const [ra, rb] of [[0, 0], [0, 3], [2, 1], [3, 3]] as number[][]) {
    const colResidues: NodeSymMap = new Map([[1, ra], [2, rb]]);
    const got = ColumnLogProb(colResidues, msaColumn, tree, blockyParams, 3);
    // Σ_c w_c · P_c (each P_c via the single-class pruning under block c alone).
    const reference = logSumExp(
      perClassParams.map((p, c) => Math.log(w[c]) + ColumnLogProb(colResidues, msaColumn, tree, p, 3))
    );
    expect(got).toBeCloseTo(reference, 10);
  }
});

// ── O3A regression: the +I invariant class must survive the LOG-space Felsenstein peel ────────────
// `ts/felsenstein.ts` reads a log-transition as `flatMat[...] ?? -Infinity` — NOT `|| -Infinity`.
// The rate-0 invariant class has an IDENTITY branch matrix, so its log-diagonal is EXACTLY 0 (= log 1,
// a certain transition).  A falsy `|| -Infinity` coerces that legitimate 0 to −∞, which KILLS the
// invariant class as soon as it propagates through a PRESENT INTERNAL node (a shared-residue column):
// the log peel (computeFelsensteinMatrix → ColumnLogProfile → logRootProfile/logHistoryRootPSWM, the
// PSWM + align/attach PROPOSAL path) then diverges from the PROB-space production kernel
// (columnLogProbRescaled = ColumnLogProb), which multiplies the identity (prob 1) straight through.
// Observed: 0.64 nats on 2 leaves, ~0.86 through 2 internal nodes, up to ~31 nats on deeper evolved
// histories (the O3A carried-CLV scoreEdge gap).  `?? -Infinity` keeps the real 0 and still maps
// genuine out-of-bounds reads (undefined) to −∞.  DB-safe (proposals only — the production likelihood
// already uses the prob-space kernel), but a genuine core correctness bug in the log peel.  This gate
// FAILS (≫1e-9) if `??` ever regresses to `||`; single-class and distinct-residue columns are immune
// (no finite identity-diagonal contributes), so the shared-residue cases below are the teeth.
test('+I invariant class survives the log-space Felsenstein peel (ColumnLogProfile == ColumnLogProb)', () => {
  const am = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
  const base = new DenseRateMatrix(am);
  for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) { const v = 0.2 + 0.1 * ((i + j) % 3); base.setRate(i, j, v); base.setRate(j, i, v); }
  base.setNegativeDiagonal();
  // tkf92ParamsFromState with a nonzero invariant fraction yields a BlockyRateMatrix:
  // block 0 = rate-0 invariant class (identity branch matrix), block 1 = the variable class.
  const extra = new Map<string, StateSlot>([['rates.invariantFraction', { kind: 'RealArray', value: [0.3] }]]);
  const params = tkf92ParamsFromState(extra, { sub: base, indel: { lambda: 0.08, mu: 0.1, r: 0.4 } } as TKF92Params);
  const sub = params.sub;

  type Fx = { tree: Tree; bl: BranchLengthMap; col: MSAColumn; root: Node; leaves: Node[] };
  const fixtures: Fx[] = [
    { // 2 leaves (1,2) under internal root 3 — invariant propagates 1→3 and 2→3 (1 internal node).
      tree: new Set([makeBranchKey(3, 1), makeBranchKey(3, 2)]),
      bl: new Map([[makeBranchKey(3, 1), 0.2], [makeBranchKey(3, 2), 0.5]]),
      col: new Map([[1, 0], [2, 0], [3, 0]]), root: 3, leaves: [1, 2],
    },
    { // 3 leaves: ((1,2)4,3)5 — invariant propagates through TWO present internals (4 and 5) ⇒ compounds.
      tree: new Set([makeBranchKey(4, 1), makeBranchKey(4, 2), makeBranchKey(5, 4), makeBranchKey(5, 3)]),
      bl: new Map([[makeBranchKey(4, 1), 0.3], [makeBranchKey(4, 2), 0.4], [makeBranchKey(5, 4), 0.2], [makeBranchKey(5, 3), 0.6]]),
      col: new Map([[1, 0], [2, 0], [3, 0], [4, 0], [5, 0]]), root: 5, leaves: [1, 2, 3],
    },
  ];
  for (const fx of fixtures) {
    const prefels = precomputeFelsensteinParams(sub, fx.bl, fx.tree, fx.root);
    const { logPi } = prefels;
    // Residue assignments: all-equal (invariant class CONSISTENT ⇒ contributes a finite term — the teeth),
    // plus mixed (invariant class inconsistent ⇒ 0, a control that is immune to the bug).
    const assignments: number[][] = [
      fx.leaves.map(() => 0),            // all 'A'  — invariant contributes
      fx.leaves.map(() => 3),            // all 'T'  — invariant contributes
      fx.leaves.map((_, k) => k % 4),    // distinct — invariant class = −∞ (control)
    ];
    for (const res of assignments) {
      const colResidues: NodeSymMap = new Map(fx.leaves.map((lf, k) => [lf, res[k]]));
      const probPeel = ColumnLogProb(colResidues, fx.col, fx.tree, prefels, fx.root);
      const profile = ColumnLogProfile(colResidues, fx.col, fx.tree, prefels, fx.root);
      const logPeel = logSumExp(profile.map((v, s) => logPi[s] + v));
      expect(Number.isFinite(probPeel)).toBe(true);
      // The two kernels compute the SAME column likelihood by different arithmetic; they must agree to
      // ~1e-12.  Pre-fix (`|| -Infinity`) an all-equal-residue +I column is off by 0.64–0.86 nats.
      expect(logPeel).toBeCloseTo(probPeel, 9);
    }
  }
});

// Site-class mixture, WASM tier: the batched Rust/WASM Felsenstein (block-aware
// inner loop + observed→all-classes leaf expansion, Phase 3) must equal the TS
// fallback for a C=2 BlockyRateMatrix.  Native cargo tests cover only C=1, so
// this is the only check of the wasm C>1 leaf-expansion + block_size threading.
// Skips when rust/pkg isn't built (wasm inactive).
test('BlockyRateMatrix C=2: WASM batched Felsenstein matches the TS fallback (logRootProfile)', async () => {
  if (!wasmAvailable()) { console.warn('WASM not available; skipping C=2 wasm parity'); return; }
  const am = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
  const mkBlock = (r: number, eqm: number[]): DenseRateMatrix => {
    const Q = new DenseRateMatrix(am, eqm);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, r * eqm[j]);
    Q.setNegativeDiagonal();
    return Q;
  };
  const blocky = new BlockyRateMatrix(
    [mkBlock(1.0, [0.4, 0.3, 0.2, 0.1]), mkBlock(0.5, [0.1, 0.2, 0.3, 0.4])],
    [0.35, 0.65],
  );
  const tree: Tree = new Set([makeBranchKey(3, 1), makeBranchKey(3, 2)]); // root 3 (=max), leaves 1,2
  const branchLengths: BranchLengthMap = new Map([[makeBranchKey(3, 1), 0.2], [makeBranchKey(3, 2), 0.5]]);
  const seqs = new Map<number, number[]>([[1, [0, 2]], [2, [1, 3]], [3, [0, 0]]]); // 2 columns
  const msa: MSAColumn[] = [new Map([[1, 0], [2, 0], [3, 0]]), new Map([[1, 1], [2, 1], [3, 1]])];

  setForceTsFallback(true);
  const tsProf = logRootProfile(seqs, msa, tree, branchLengths, 3, blocky);
  setForceTsFallback(false);
  const wasmProf = logRootProfile(seqs, msa, tree, branchLengths, 3, blocky);

  expect(wasmProf.length).toBe(tsProf.length);
  expect(wasmProf.length).toBeGreaterThan(0);
  for (let c = 0; c < tsProf.length; c++) {
    expect(wasmProf[c].length).toBe(tsProf[c].length);
    for (let s = 0; s < tsProf[c].length; s++) {
      const a = tsProf[c][s], b = wasmProf[c][s];
      if (a === -Infinity && b === -Infinity) continue;
      expect(Number.isFinite(a)).toBe(Number.isFinite(b));
      if (Number.isFinite(a)) expect(b).toBeCloseTo(a, 9);
    }
  }
});
// Regression for the single-node fast path in logHistoryRootPSWM (bug #1,
// 2026-06-12).  For an augmented (+Γ, K>1) alphabet, the observed residue must
// be encoded MULTI-one-hot over every augmented state that observes it (the K
// rate-category copies), mirroring the leaf encoding in
// computeFelsensteinMatrix.  The previous `row[symIdx]=0` set only the rate-0
// copy, silently diverging from the real Felsenstein on +Γ and breaking the
// alignBranch/AlignNodes proposal-vs-target identity.
test('logHistoryRootPSWM single-node fast path is multi-one-hot under +Γ', () => {
  // 4-symbol base with a non-uniform Q, then a K=2 discrete-gamma mixture →
  // augmented alphabet of size 8 (two contiguous rate-category blocks).
  const alphabet = ['A', 'C', 'G', 'T'];
  const base = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) base.setRate(i, j, 0.1 + 0.01 * (i + j));
  base.setNegativeDiagonal();
  const params = tkf92ParamsFromState(
    new Map<string, StateSlot>([
      ['rates.gammaAlpha', { kind: 'RealArray', value: [0.7] }],
      ['rates.gammaK', { kind: 'RealArray', value: [2] }],
    ]),
    { sub: base, indel: { lambda: 0.5, mu: 0.6, r: 0.5 } });
  const Q = params.sub;
  const A = Q.getSize();
  expect(A).toBe(8); // 4 observed × K=2 rate classes

  const inverted = invertObservedSym(Q.getAlphabetMapping().observedSym, A);
  // Sanity: gamma genuinely makes each observed residue multi-one-hot (K copies).
  expect(inverted.get(0)!.length).toBe(2);

  const root: Node = 0;
  const seq = [0, 2, 3]; // observed residues A, G, T
  const history = {
    tree: new Set<BranchKey>(),
    seqs: new Map<Node, number[]>([[root, seq]]),
    pairwise: new Map(),
    branchLength: new Map(),
    nodeName: { nodeToName: new Map(), nameToNode: new Map() },
    seqLen: new Map<Node, number>([[root, seq.length]]),
  } as unknown as History;

  const profile = logHistoryRootPSWM(history, root, Q);
  expect(profile.length).toBe(seq.length);
  for (let i = 0; i < seq.length; i++) {
    const augStates = new Set(inverted.get(seq[i]) ?? [seq[i]]);
    // Each augmented copy of the observed residue is log(1)=0; everything else −∞.
    let finiteCount = 0;
    for (let a = 0; a < A; a++) {
      if (augStates.has(a)) { expect(profile[i][a]).toBe(0); finiteCount++; }
      else expect(profile[i][a]).toBe(-Infinity);
    }
    expect(finiteCount).toBe(2); // multi-one-hot, not one-hot
  }
});
