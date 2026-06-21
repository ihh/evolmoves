/**
 * Warm-start A/B: compare the FSA / Viterbi-single-linkage / profile-NJ aligners as
 * the initial-alignment step, by the INITIAL TKF92 log-likelihood of the History they
 * produce (and warm-start wall time).  All aligners run on the same (TS) DP backend.
 *
 * Smoke mode (default): leaf sequences drawn from a simulated TKF92 history so there
 * is real homology structure.  Usage:
 *   EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/warmstart-ab.ts [nLeaves] [seed]
 */
import { initialAlignmentPipeline } from '../fsa/pipeline';
import { isValidHistory, History } from '../history';
import { makeTKFLogLikelihood, makeTKFLogLikelihoodComponents } from '../mcmc';
import { makeBranchKey } from '../tree';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { parseNewick, GetTreeNodes, Node } from '../tree';
import { SimulateHistory } from '../simulator';
import { mersenneTwisterRNG, seededRNG } from '../rng';
import { Real } from '../mathutil';

const N = Number(process.argv[2] ?? 6);
const SEED = Number(process.argv[3] ?? 7);

// DNA F81 (A=4), PFAM-ish indel rates.
const alphabet = ['A', 'C', 'G', 'T'];
const PI = [0.25, 0.25, 0.25, 0.25];
function buildF81Q(pi: Real[]): Real[][] {
  const A = pi.length; const Q = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  let tot = 0;
  for (let a = 0; a < A; a++) { let rs = 0; for (let b = 0; b < A; b++) if (a !== b) { Q[a][b] = pi[b]; rs += pi[b]; } Q[a][a] = -rs; tot += pi[a] * rs; }
  if (tot > 0) for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) Q[a][b] /= tot;
  return Q;
}
const Qsub = buildF81Q(PI);
const lambda = 0.098, mu = 0.1, r = 0.5;   // equilibrium mean length ≈ λ/(μ−λ) ≈ 49

function rateMatrix(): DenseRateMatrix {
  const m = createDummyAlphabetMapping(alphabet);
  const M = new DenseRateMatrix(m, PI);
  for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) if (a !== b) M.setRate(a, b, Qsub[a][b]);
  M.setNegativeDiagonal();
  return M;
}
const params: TKF92Params = { sub: rateMatrix(), indel: { lambda, mu, r } };
const logTarget = makeTKFLogLikelihood(params);

// --- simulate a tree + history, extract leaf sequences ---
function balancedNewick(n: number): string {
  let cl = Array.from({ length: n }, (_, i) => `L${i}:0.45`); let nx = n; const rng = seededRNG(91);
  while (cl.length > 2) { const i = Math.floor(rng() * cl.length); const a = cl.splice(i, 1)[0]; const k = Math.floor(rng() * cl.length); const b = cl.splice(k, 1)[0]; cl.push(`(${a},${b})I${nx++}:0.45`); }
  return `(${cl[0]},${cl[1]})R;`;
}

(async () => {
  const { tree, branchLengths, nodeNames } = parseNewick(balancedNewick(N));
  const nodeToName = new Map<Node, string>(); const nameToNode = new Map<string, Node>();
  nodeNames.forEach((nm, idx) => { nodeToName.set(idx, nm); nameToNode.set(nm, idx); });
  const root = Math.max(...GetTreeNodes(tree));
  const truth = SimulateHistory(mersenneTwisterRNG(SEED), tree, branchLengths, root, { nodeToName, nameToNode }, params, 250);
  const leaves = Array.from({ length: N }, (_, i) => nameToNode.get(`L${i}`)!);
  const sequences = leaves.map(l => truth.seqs.get(l)!);
  const names = leaves.map(l => nodeToName.get(l)!);
  const truthLL = await logTarget(truth);
  console.log(`# warm-start A/B: ${N} leaves, seed ${SEED}; mean seqLen ${(sequences.reduce((s, x) => s + x.length, 0) / N).toFixed(1)}; truth logL ${truthLL.toFixed(1)}`);

  for (const aligner of ['fsa', 'viterbi-sl', 'profile-nj'] as const) {
    const t0 = process.hrtime.bigint();
    let h: History; let ll = NaN; let valid = false; let err = '';
    try {
      const res = initialAlignmentPipeline({ sequences, names, params: { lambda, mu, r, Qsub, pi: PI }, rng: mersenneTwisterRNG(20260608), gapFactor: 0.5, pairStrategy: 'full', aligner });
      h = res.history; valid = isValidHistory(h, { logger: () => {} }); ll = await logTarget(h);
      const comp = makeTKFLogLikelihoodComponents(params)(h);
      let minBL = Infinity, nCols = res.msa.length; for (const v of h.branchLength.values()) minBL = Math.min(minBL, v);
      const ms = Number(process.hrtime.bigint() - t0) / 1e6;
      console.log(`#   ${aligner.padEnd(11)}: logL ${ll.toFixed(1)} (indel ${comp.logIndel.toFixed(1)} + sub ${comp.logSub.toFixed(1)})  valid=${valid}  cols=${nCols} minBL=${minBL.toFixed(4)}  ${ms.toFixed(0)} ms`);
      continue;
    } catch (e) { err = (e as Error).message; }
    const ms = Number(process.hrtime.bigint() - t0) / 1e6;
    console.log(`#   ${aligner.padEnd(11)}: ${err ? 'ERROR ' + err : `initial logL ${ll.toFixed(1)}  valid=${valid}`}  ${ms.toFixed(0)} ms`);
  }
})().catch(e => { console.error(e); process.exit(1); });
