/**
 * MixDom GENERATIVE cross-check (#242): the simulator-produced oracle.
 *
 * `ts/__tests__/__data__/mixdom-sim-oracle.json` (from `scripts/mixdom-sim-oracle-dump.py`) contains
 * histories SIMULATED under the d3f1 model with the fixed hierarchical Gillespie simulator — whose
 * `assemble_mixdom_columns` emits columns in GENERATIVE CHAIN ORDER — together with the JAX
 * reconstruction Forward's `log_Z` on each.  This test recovers the generative ψ (per-branch state
 * path) by walking each aligned MSA in chain order, then asserts that
 * `mixdomForwardLogZForOrdering(history, params, ψ)` — i.e. the TS forward run on the column order
 * `mixdomColumnOrder` derives from ψ — reproduces the recon `log_Z` to f64.
 *
 * Passing this validates END TO END that (a) `mixdomColumnOrder` reproduces the model's generative
 * chain order from ψ (the cross-branch leaf-label tie-break matches the simulator's newick-preorder on
 * these leaf-label-ordered trees, and the within-gap order follows ψ), and (b) the TS partition Forward
 * agrees with the JAX recon on that order.  A wrong column order would be order-sensitively mis-scored
 * (≫ f64) and fail.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { GetTreeNodes, parseBranch, Anc, Desc } from '../tree';
import { BranchPaths, isBranchPathsConsistentWithSeqLen } from '../mcmc';
import { mixdomForwardLogZForOrdering, MixDomParams, MixDomDomain } from '../substmodels/mixdom';

const ORACLE = JSON.parse(fs.readFileSync(
  path.join(__dirname, '__data__', 'mixdom-sim-oracle.json'), 'utf8'));

// 20-char alphabet; residue int k indexes π[k]/S_exch[k] (the d3f1 checkpoint order — index-preserving,
// so the char identity is irrelevant, only k matters).
const ALPHA: Alphabet = 'ARNDCQEGHILKMFPSTWYV'.split('');
const GAP = -1;
// SMIDE: S=0 M=1 I=2 D=3 E=4.
const S = 0, M = 1, I = 2, D = 3, E = 4;

function domainQ(Sx: number[][], pi: number[]): DenseRateMatrix {
  const A = pi.length;
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPHA), pi);
  for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) if (a !== b) Q.setRate(a, b, Sx[a][b] * pi[b]);
  Q.setNegativeDiagonal();
  return Q;
}
function mixDomParamsFromModel(model: typeof ORACLE.model): MixDomParams {
  const domains: MixDomDomain[] = [];
  for (let d = 0; d < model.n_dom; d++) {
    domains.push({
      insRate: model.dom_ins[d], delRate: model.dom_del[d],
      rateMatrix: domainQ(model.S_exch[d], model.pi[d]),
      extMatrix: model.ext_matrix[d], fragDist: model.frag_weights[d],
    });
  }
  return { kappaMain: model.kappa_main, domDist: model.dom_weights, domains };
}

/** Build a History from a sim fixture (leaf residues + internal presence, both in chain order). */
function historyFromFixture(fx: typeof ORACLE.fixtures[number]): History {
  const rowMap = new Map<string, string>();
  for (const [name, seq] of Object.entries(fx.leaf_seqs)) {
    rowMap.set(name, (seq as number[]).map((r) => (r === GAP ? '-' : ALPHA[r])).join(''));
  }
  for (const [name, pres] of Object.entries(fx.presence)) {
    if (name in fx.leaf_seqs) continue;
    rowMap.set(name, (pres as number[]).map((x) => (x === 1 ? '*' : '-')).join(''));
  }
  return parseTreeAndMSA(fx.newick, rowMap as never, ALPHA).history;
}

/** Recover the generative ψ: walk the aligned MSA (chain order) per branch, emitting M/I/D in column
 *  order (both-absent columns are skipped — the last-touched carry).  This is the within-gap order the
 *  model generated, distinct from MostProbableStatePath's all-I-then-all-D. */
function orderingFromFixture(history: History, fx: typeof ORACLE.fixtures[number]): BranchPaths {
  const root = Math.max(...GetTreeNodes(history.tree));
  const name = (n: number) => history.nodeName.nodeToName.get(n)!;
  const present = (nm: string, j: number) =>
    (nm in fx.leaf_seqs) ? (fx.leaf_seqs[nm] as number[])[j] !== GAP : (fx.presence[nm] as number[])[j] === 1;
  const bp = new BranchPaths();
  for (const key of history.tree) {
    const br = parseBranch(key);
    const u = Anc(br, root, history.tree), w = Desc(br, root, history.tree);
    const un = name(u), wn = name(w);
    const pathArr: number[] = [S];
    for (let j = 0; j < fx.L; j++) {
      const pu = present(un, j), pw = present(wn, j);
      if (pu && pw) pathArr.push(M);
      else if (pu && !pw) pathArr.push(D);
      else if (!pu && pw) pathArr.push(I);    // both-absent: skip (carry)
    }
    pathArr.push(E);
    bp.set(u, w, pathArr);
  }
  return bp;
}

describe('MixDom generative cross-check — composer reproduces the simulator chain order; forward == recon', () => {
  const params = mixDomParamsFromModel(ORACLE.model);

  test('converter was consistent (sim class_Q == recon.Q to ~1e-15)', () => {
    expect(ORACLE.model.converter_consistency_maxabs).toBeLessThan(1e-12);
    expect(ORACLE.fixtures.length).toBeGreaterThanOrEqual(3);
  });

  for (const fx of ORACLE.fixtures) {
    test(`${fx.name} (L=${fx.L}): mixdomForwardLogZForOrdering(ψ) == recon gold ${fx.gold_log_Z_forward}`, () => {
      const history = historyFromFixture(fx);
      const psi = orderingFromFixture(history, fx);
      expect(isBranchPathsConsistentWithSeqLen(psi, history.tree, history.seqLen)).toBe(true);
      const z = mixdomForwardLogZForOrdering(history, params, psi);
      const diff = Math.abs(z - fx.gold_log_Z_forward);
      if (diff > 1e-8) {
        // eslint-disable-next-line no-console
        console.log(`${fx.name}: TS=${z} recon=${fx.gold_log_Z_forward} |diff|=${diff.toExponential(3)}`);
      }
      expect(diff).toBeLessThan(1e-8);
    });
  }
});
