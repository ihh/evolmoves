import { precomputeFelsensteinParams, ColumnLogProfile, PrecomputedFelsensteinParams } from '../felsenstein';
import { columnLogProbProbspace, felsensteinMSALogLikelihoodProbspace } from '../felsenstein-probspace';
import { logSumExp } from '../mathutil';
import { Tree as _Tree } from '../tree';

// The genuine LOG-SPACE column log-likelihood (the old `ColumnLogProb` body): `logSumExp(logPi + rootLogProfile)`.
// `ColumnLogProb` itself now DELEGATES to the probspace kernel (log→prob consolidation), so it can no longer
// serve as the parity oracle — we anchor against `ColumnLogProfile`, which is still the log-space pruning.
function logSpaceColumnLogProb(
  colResidues: NodeSymMap, col: MSAColumn, tree: _Tree, params: PrecomputedFelsensteinParams, root: Node,
): number {
  const prof = ColumnLogProfile(colResidues, col, tree, params, root);
  return logSumExp(params.logPi.map((lp, i) => lp + prof[i]));
}
import { DenseRateMatrix, denseRateMatrixFromJSON, RateMatrix } from '../submat';
import { BranchLengthMap, makeBranchKey, Node, Tree } from '../tree';
import { createDummyAlphabetMapping, NodeSymMap, NodeSeqMap } from '../sequence';
import { MSAColumn, ColumnResidues } from '../msa';
import { readFileSync } from 'fs';
import * as path from 'path';

// A Jukes-Cantor-like DNA rate matrix (uniform equilibrium).
function dnaJC(): DenseRateMatrix {
  const am = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
  const Q = new DenseRateMatrix(am);
  const r = 1 / 3;
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, r);
  Q.setNegativeDiagonal();
  return Q;
}

// A non-uniform DNA GTR-ish matrix Q_ij = r · π_j (reversible with stationary π).
function dnaNonUniform(): DenseRateMatrix {
  const am = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
  const eqm = [0.4, 0.3, 0.2, 0.1];
  const Q = new DenseRateMatrix(am, eqm);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, (0.5 + 0.1 * i) * eqm[j]);
  Q.setNegativeDiagonal();
  return Q;
}

function proteinLG(): RateMatrix {
  const lgPath = path.join(__dirname, '__data__', 'lg.json');
  const lgJson = JSON.parse(readFileSync(lgPath, 'utf8'));
  return denseRateMatrixFromJSON(lgJson);
}

// ── Tree fixtures ────────────────────────────────────────────────────────────
// Cherry: root 3, leaves 1,2.
function cherry(): { tree: Tree; bl: BranchLengthMap; root: Node; leaves: Node[] } {
  const tree: Tree = new Set([makeBranchKey(3, 1), makeBranchKey(3, 2)]);
  const bl: BranchLengthMap = new Map([[makeBranchKey(3, 1), 0.2], [makeBranchKey(3, 2), 0.5]]);
  return { tree, bl, root: 3, leaves: [1, 2] };
}

// 4-taxon balanced tree: ((1,2)5,(3,4)6)7.
function balanced4(): { tree: Tree; bl: BranchLengthMap; root: Node; leaves: Node[] } {
  const tree: Tree = new Set([
    makeBranchKey(5, 1), makeBranchKey(5, 2),
    makeBranchKey(6, 3), makeBranchKey(6, 4),
    makeBranchKey(7, 5), makeBranchKey(7, 6),
  ]);
  const bl: BranchLengthMap = new Map([
    [makeBranchKey(5, 1), 0.1], [makeBranchKey(5, 2), 0.2],
    [makeBranchKey(6, 3), 0.05], [makeBranchKey(6, 4), 0.15],
    [makeBranchKey(7, 5), 0.3], [makeBranchKey(7, 6), 0.25],
  ]);
  return { tree, bl, root: 7, leaves: [1, 2, 3, 4] };
}

// 8-taxon balanced tree: (((1,2)9,(3,4)10)13,((5,6)11,(7,8)12)14)15.
function balanced8(): { tree: Tree; bl: BranchLengthMap; root: Node; leaves: Node[] } {
  const edges: Array<[Node, Node, number]> = [
    [9, 1, 0.1], [9, 2, 0.12],
    [10, 3, 0.08], [10, 4, 0.14],
    [11, 5, 0.2], [11, 6, 0.05],
    [12, 7, 0.11], [12, 8, 0.17],
    [13, 9, 0.3], [13, 10, 0.22],
    [14, 11, 0.25], [14, 12, 0.19],
    [15, 13, 0.4], [15, 14, 0.35],
  ];
  const tree: Tree = new Set();
  const bl: BranchLengthMap = new Map();
  for (const [p, c, l] of edges) { const k = makeBranchKey(p, c); tree.add(k); bl.set(k, l); }
  return { tree, bl, root: 15, leaves: [1, 2, 3, 4, 5, 6, 7, 8] };
}

// A column that includes every internal node (all leaves present) — full column.
function fullColumn(tree: Tree, root: Node): MSAColumn {
  const nodes = new Set<Node>();
  for (const k of tree) { const lo = k % (1 << 26); const hi = Math.floor(k / (1 << 26)); nodes.add(lo); nodes.add(hi); }
  nodes.add(root);
  const col: MSAColumn = new Map();
  for (const n of nodes) col.set(n, 0);
  return col;
}

// Column with a subset of leaves present (a partially-gapped column): the absent leaves and any
// internal node that no longer sits on the path to the root are simply omitted (gap = ambiguous).
function partialColumn(presentNodes: Node[]): MSAColumn {
  const col: MSAColumn = new Map();
  for (const n of presentNodes) col.set(n, 0);
  return col;
}

// Assert probspace == log-space ColumnLogProb across a battery of residue assignments.
function assertColumnParity(
  Q: RateMatrix,
  fix: { tree: Tree; bl: BranchLengthMap; root: Node },
  col: MSAColumn,
  leafResidueSets: Array<Map<Node, number>>,
  tol: number,
): number {
  const params: PrecomputedFelsensteinParams = precomputeFelsensteinParams(Q, fix.bl, fix.tree, fix.root);
  let maxDelta = 0;
  for (const residues of leafResidueSets) {
    const colResidues: NodeSymMap = new Map();
    for (const [n] of col) if (residues.has(n)) colResidues.set(n, residues.get(n)!);
    const logRef = logSpaceColumnLogProb(colResidues, col, fix.tree, params, fix.root);
    const logPs = columnLogProbProbspace(colResidues, col, fix.tree, params, fix.root);
    if (logRef === -Infinity && logPs === -Infinity) continue;
    expect(Number.isFinite(logRef)).toBe(Number.isFinite(logPs));
    const d = Math.abs(logRef - logPs);
    if (d > maxDelta) maxDelta = d;
    expect(d).toBeLessThan(tol);
  }
  return maxDelta;
}

describe('felsenstein-probspace: parity with log-space ColumnLogProb', () => {
  const TOL = 1e-9;

  test('DNA cherry (uniform + non-uniform Q), several columns incl. partial gaps', () => {
    const fixCh = cherry();
    let maxDelta = 0;
    for (const Q of [dnaJC(), dnaNonUniform()]) {
      const full = fullColumn(fixCh.tree, fixCh.root);
      const assigns = [
        new Map([[1, 0], [2, 0]]),   // match
        new Map([[1, 0], [2, 3]]),   // mismatch A/T
        new Map([[1, 2], [2, 1]]),   // G/C
        new Map([[1, 3], [2, 3]]),   // T/T
      ];
      maxDelta = Math.max(maxDelta, assertColumnParity(Q, fixCh, full, assigns, TOL));
      // Partially-gapped column: only leaf 1 present (leaf 2 is a gap ⇒ ambiguous).
      const partial = partialColumn([1, 3]);   // leaf 1 + root 3
      const partialAssigns = [new Map([[1, 0]]), new Map([[1, 2]])];
      maxDelta = Math.max(maxDelta, assertColumnParity(Q, fixCh, partial, partialAssigns, TOL));
    }
    // eslint-disable-next-line no-console
    console.log(`[probspace] DNA cherry max|Δ| = ${maxDelta.toExponential(3)}`);
    expect(maxDelta).toBeLessThan(TOL);
  });

  test('DNA balanced 4-taxon tree, full + partially-gapped columns', () => {
    const Q = dnaNonUniform();
    const fix = balanced4();
    let maxDelta = 0;
    const full = fullColumn(fix.tree, fix.root);
    const assigns = [
      new Map([[1, 0], [2, 0], [3, 0], [4, 0]]),
      new Map([[1, 0], [2, 1], [3, 2], [4, 3]]),
      new Map([[1, 3], [2, 3], [3, 0], [4, 1]]),
    ];
    maxDelta = Math.max(maxDelta, assertColumnParity(Q, fix, full, assigns, TOL));
    // Partially gapped: leaves 3,4 gapped ⇒ their clade (node 6) is a gap; only 1,2,5,7 present.
    const partial = partialColumn([1, 2, 5, 7]);
    const partialAssigns = [new Map([[1, 0], [2, 1]]), new Map([[1, 2], [2, 2]])];
    maxDelta = Math.max(maxDelta, assertColumnParity(Q, fix, partial, partialAssigns, TOL));
    // eslint-disable-next-line no-console
    console.log(`[probspace] DNA balanced4 max|Δ| = ${maxDelta.toExponential(3)}`);
    expect(maxDelta).toBeLessThan(TOL);
  });

  test('all-gap column (only root present) → both agree (root-only, ambiguous everywhere)', () => {
    const Q = dnaNonUniform();
    const fix = cherry();
    // Column with only the root node present, no leaf residues: fully ambiguous.
    const col = partialColumn([fix.root]);
    const params = precomputeFelsensteinParams(Q, fix.bl, fix.tree, fix.root);
    const logRef = logSpaceColumnLogProb(new Map(), col, fix.tree, params, fix.root);
    const logPs = columnLogProbProbspace(new Map(), col, fix.tree, params, fix.root);
    expect(Math.abs(logRef - logPs)).toBeLessThan(TOL);
  });

  test('protein LG08 (20-state), balanced 4- and 8-taxon trees, several columns', () => {
    const Q = proteinLG();
    let maxDelta = 0;
    for (const fix of [balanced4(), balanced8()]) {
      const full = fullColumn(fix.tree, fix.root);
      // A handful of residue assignments over the 20 amino acids.
      const A = Q.getSize();
      const assigns: Array<Map<Node, number>> = [];
      const nLeaves = fix.leaves.length;
      for (let t = 0; t < 5; t++) {
        const m = new Map<Node, number>();
        for (let li = 0; li < nLeaves; li++) m.set(fix.leaves[li], (t * 7 + li * 3) % A);
        assigns.push(m);
      }
      // all-same column (conserved) + all-different column already covered by the pattern above.
      assigns.push(new Map(fix.leaves.map((l) => [l, 5] as [Node, number])));
      maxDelta = Math.max(maxDelta, assertColumnParity(Q, fix, full, assigns, TOL));
      // Partially-gapped: drop the last two leaves.
      const kept = fix.leaves.slice(0, nLeaves - 2);
      const partial = partialColumn([...kept, fix.root]);
      const partialAssigns = [new Map(kept.map((l, i) => [l, (i * 4) % A] as [Node, number]))];
      maxDelta = Math.max(maxDelta, assertColumnParity(Q, fix, partial, partialAssigns, TOL));
    }
    // eslint-disable-next-line no-console
    console.log(`[probspace] protein LG max|Δ| = ${maxDelta.toExponential(3)}`);
    expect(maxDelta).toBeLessThan(TOL);
  });

  test('whole-MSA log-likelihood matches summed log-space ColumnLogProb (protein, 8 taxa)', () => {
    const Q = proteinLG();
    const fix = balanced8();
    const A = Q.getSize();
    const params = precomputeFelsensteinParams(Q, fix.bl, fix.tree, fix.root);
    const nCols = 12;
    const msa: MSAColumn[] = [];
    const seqs: NodeSeqMap = new Map();
    // Build per-leaf sequences of length nCols; every leaf present in every column (full columns).
    for (const l of fix.leaves) seqs.set(l, []);
    for (let c = 0; c < nCols; c++) {
      const col: MSAColumn = new Map();
      for (let li = 0; li < fix.leaves.length; li++) {
        const l = fix.leaves[li];
        (seqs.get(l) as number[]).push((c * 5 + li * 3) % A);
        col.set(l, c);
      }
      // internal nodes + root present with a nominal position.
      for (const k of fix.tree) { const lo = k % (1 << 26); const hi = Math.floor(k / (1 << 26)); col.set(lo, c); col.set(hi, c); }
      col.set(fix.root, c);
      msa.push(col);
    }
    // Log-space reference: sum ColumnLogProb per column.
    let ref = 0;
    for (const col of msa) ref += logSpaceColumnLogProb(ColumnResidues(col, seqs), col, fix.tree, params, fix.root);
    const ps = felsensteinMSALogLikelihoodProbspace(seqs, msa, fix.tree, params, fix.root);
    // eslint-disable-next-line no-console
    console.log(`[probspace] whole-MSA log-L: ref=${ref.toFixed(6)} ps=${ps.toFixed(6)} Δ=${Math.abs(ref - ps).toExponential(3)}`);
    expect(Math.abs(ref - ps)).toBeLessThan(1e-8);
  });
});
