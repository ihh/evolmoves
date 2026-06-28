/**
 * Driver for the Tier-1.5 stat gate (#237): end-to-end joint-(H,ψ) detailed balance of the
 * indel-ordering plugin through `runMCMC` (jest wrapper: `_stat_indel_ordering_joint_db.test.ts`).
 * The isolated pieces are validated (resampleOrdering = independence-sampler DB; reconcile = exact
 * rjMCMC dimension-matching), but the COMPOSITION — alignment move (alignBranch, scored DECOUPLED +
 * onHistoryProposed correction) interleaved with the resampleOrdering operator — is checked here
 * against the exact joint posterior over (H,ψ).
 *
 * Toy ORDER-SENSITIVE target via `withIndelOrdering` with `orderedFactorKey='indel-pairhmm'` (the
 * override OWNS / replaces the base TKF indel factor; substitution stays the base Felsenstein):
 *   orderedLogLik(H,ψ) = base TKF92 indel(H) + θ·(#D-before-I adjacencies over all branch paths).
 * Including the base indel term makes ℓ a PROPER (indel-penalised) order-sensitive likelihood — the
 * faithful analogue of MixDom's `mixdomForwardLogZ`, not a bare reward — so π_full is concentrated
 * and the chain mixes well.
 *
 * Two candidate steady-state targets, computed exactly per visited (H,ψ) state:
 *   π_full  ∝ exp( Felsenstein_sub(H) + orderedLogLik(H,ψ) ) = exp( base TKF92(H) + θ·count )
 *            — INTENDED: the order-sensitive ℓ REPLACES the owned base indel factor (the
 *            `withIndelOrdering` owned-factor base subtraction; what MixDom's joint target should be).
 *   π_buggy ∝ exp( base TKF92(H) + orderedLogLik(H,ψ) )  = double-counts the indel factor
 *            — what the pre-fix correction (Δ orderedLogLik, NO base subtraction) would sample.
 *
 * The chain bins by the joint (H,ψ) key (BuildMSA presence + serialized per-branch ordering paths,
 * via onSampleState).  Post-fix the empirical distribution matches π_full (TV ~0.035) and is far
 * from π_buggy (TV ~0.22); the pre-fix bug sampled the spurious base-weighted target instead.
 *
 * Knobs: STAT_NUM_ITER (default 400000), STAT_SEED (default 20260628), STAT_THETA (default 0.7).
 */
import { watchParent } from './parent-watchdog';
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import { parseBranch } from '../tree';
import { BranchPaths, computeLogIndel } from '../mcmc';
import { runMCMC, MoveType, buildTargetConfig } from '../mcmc-runner';
import { makeTargetLogLikelihood } from '../mcmc';
import { withIndelOrdering, orderingFromExtra } from '../indel-ordering';

watchParent();

// SMIDE: S=0 M=1 I=2 D=3 E=4 (const enum erased under swc → numeric literals).
const D = 3, I = 2;

const bin: Alphabet = ['0', '1'];
function binParams(lambda: number, mu: number, r: number): TKF92Params {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), [0.5, 0.5]);
  Q.setRate(0, 1, 1.0); Q.setRate(1, 0, 1.0); Q.setNegativeDiagonal();
  return { sub: Q, indel: { lambda, mu, r } };
}

const THETA = parseFloat(process.env.STAT_THETA ?? '0.7');
/** θ · (#D-before-I adjacencies) summed over all branch paths — the order-SENSITIVE part. */
function orderReward(ordering: BranchPaths): number {
  let s = 0;
  for (const [, path] of ordering.entries())
    for (let i = 0; i + 1 < path.length; i++) if (path[i] === D && path[i + 1] === I) s += THETA;
  return s;
}
/** A PROPER order-sensitive indel likelihood (the term OWNS 'indel-pairhmm'): the standard
 *  order-marginal TKF92 indel likelihood PLUS a small order-specific reward.  Including the base
 *  indel term (so this is indel-PENALISED, not a bare reward) keeps π_full ≈ base TKF92 + reward —
 *  concentrated and well-mixing, and faithful to MixDom whose orderedLogLik is a full indel+sub
 *  likelihood that REPLACES the base, not a bare reward. */
function makeOrderedLogLik(params: TKF92Params) {
  return (h: History, ordering: BranchPaths): number => computeLogIndel(h, params) + orderReward(ordering);
}

/** Canonical joint (H,ψ) key: BuildMSA column presence (node→residue) + serialized ordering paths. */
function jointKey(h: History, bp: BranchPaths): string {
  const nodeName = new Map<number, string>();
  for (const [name, node] of h.nodeName.nameToNode.entries()) nodeName.set(node, name);
  const cols = BuildMSA(h).map((col) => {
    const cells: string[] = [];
    // Leaf residue identity matters to the target; internal-node residues are summed over by
    // Felsenstein, so for them only PRESENCE matters (use 'P').  Guard a missing seqs entry too.
    for (const [node, pos] of col.entries()) cells.push(`${nodeName.get(node)}:${h.seqs.get(node)?.[pos] ?? 'P'}`);
    cells.sort();
    return cells.join(',');
  });
  const psi: string[] = [];
  for (const [key, path] of bp.entries()) { const [lo, hi] = parseBranch(key); psi.push(`${lo}-${hi}:${path.join('')}`); }
  psi.sort();
  return 'H[' + cols.join('|') + ']PSI[' + psi.join(';') + ']';
}

function tv(emp: Map<string, number>, ref: Map<string, number>): number {
  const keys = new Set([...emp.keys(), ...ref.keys()]);
  let t = 0;
  for (const k of keys) t += Math.abs((emp.get(k) ?? 0) - (ref.get(k) ?? 0));
  return t / 2;
}
function normalizeLogp(logp: Map<string, number>): Map<string, number> {
  const m = Math.max(...logp.values());
  let z = 0; for (const v of logp.values()) z += Math.exp(v - m);
  const out = new Map<string, number>();
  for (const [k, v] of logp.entries()) out.set(k, Math.exp(v - m) / z);
  return out;
}

async function main() {
  const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '400000', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260628', 10);
  const BURN = Math.floor(NUM_ITER * 0.05);

  const params = binParams(0.2, 0.25, 0.4);
  // 2-leaf tree (A,B)R; internal R degree-2.  Leaf seqs chosen so realign produces mixed (1I,1D)
  // gaps ⇒ the ordering ψ is non-trivial AND H varies (the alignment move has something to do).
  const { history: h0 } = parseTreeAndMSA('(A:0.4,B:0.4)R;',
    new Map([['A', '010'], ['B', '101'], ['R', '***']]) as never, bin);

  const orderedLogLik = makeOrderedLogLik(params);
  const term = withIndelOrdering(params, { name: 'toyOS', orderedFactorKey: 'indel-pairhmm', orderedLogLik });
  const { targetConfig } = buildTargetConfig([term], undefined);

  // Per visited (H,ψ): empirical count + one representative (history, ordering) for exact target eval.
  const counts = new Map<string, number>();
  const repr = new Map<string, { h: History; bp: BranchPaths }>();
  let samples = 0;

  const BIN_THIN = parseInt(process.env.STAT_BIN_THIN ?? '4', 10);   // keep jointKey/BuildMSA off the hot path
  const onSampleState = (h: History, extra: Map<string, StateSlot>, iter: number, _mt: MoveType, _acc: boolean) => {
    if (iter < BURN) return;
    if ((iter - BURN) % BIN_THIN !== 0) return;
    const bp = orderingFromExtra(extra);
    if (bp === undefined) return;
    const k = jointKey(h, bp);
    counts.set(k, (counts.get(k) ?? 0) + 1);
    if (!repr.has(k)) repr.set(k, { h, bp });
    samples++;
  };

  process.stderr.write(`indel-ordering joint-(H,ψ) DB: ${NUM_ITER} iter, seed ${SEED}, θ=${THETA}\n`);
  await runMCMC(h0, {
    seed: SEED,
    numIterations: NUM_ITER,
    params,
    priorTerms: [term],
    // alignBranch changes H (full-envelope Gibbs realign, scored decoupled + onHistoryProposed
    // correction); the resampleOrdering term-operator changes ψ for fixed H.
    moveWeights: { alignSubtree: 0, alignBranch: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
    subtreeExpansionProb: 0.6,
    bandWidth: Infinity,
    thinning: 1,
    burnIn: 0,
    onSampleState,
    skipSampledHistoriesStorage: true,
  });

  // Exact per-state targets over the visited support.
  const empNorm = new Map<string, number>();
  for (const [k, n] of counts) empNorm.set(k, n / samples);

  const fullLogp = new Map<string, number>();
  const baseLogp = new Map<string, number>();
  const baseLLfn = makeTargetLogLikelihood(params, undefined);                        // base TKF92 (sub+indel)
  for (const [k, { h, bp }] of repr) {
    const extra = new Map<string, StateSlot>([['indel.ordering', { kind: 'BranchPaths', value: bp }]]);
    const fullLL = await makeTargetLogLikelihood(params, { ...targetConfig!, boundExtra: extra })(h);  // Fel_sub + ordered
    const baseTKF92 = await baseLLfn(h);
    const ordered = orderedLogLik(h, bp);
    fullLogp.set(k, fullLL);                  // = Felsenstein_sub + (base TKF indel + θ·count) = base TKF92 + θ·count (INTENDED)
    baseLogp.set(k, baseTKF92 + ordered);     // = base TKF92 + (base TKF indel + θ·count) = DOUBLE-indel (what the buggy no-base-subtract formula gives)
  }
  const piFull = normalizeLogp(fullLogp);     // intended target (override replaces the owned base indel factor)
  const piBuggy = normalizeLogp(baseLogp);    // double-indel target the pre-fix correction (Δ orderedLogLik, no base subtraction) would sample

  const tvFull = tv(empNorm, piFull);
  const tvBase = tv(empNorm, piBuggy);

  process.stderr.write(`\nsamples=${samples}, distinct (H,ψ) states=${counts.size}\n`);
  process.stderr.write(`TV(empirical, π_full)   = ${tvFull.toFixed(4)}   [INTENDED: base TKF92 + θ·count, ℓ replaces owned base indel]\n`);
  process.stderr.write(`TV(empirical, π_buggy)  = ${tvBase.toFixed(4)}   [no base subtraction ⇒ double-counts the indel factor]\n`);
  // Top states by empirical mass with both refs.
  const top = [...empNorm.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12);
  process.stderr.write(`\n${'(H,ψ) state'.padEnd(52)}  emp     π_full  π_buggy\n`);
  for (const [k, ev] of top) {
    process.stderr.write(`${k.slice(0, 52).padEnd(52)}  ${ev.toFixed(4)}  ${(piFull.get(k) ?? 0).toFixed(4)}  ${(piBuggy.get(k) ?? 0).toFixed(4)}\n`);
  }

  const result = { numIter: NUM_ITER, seed: SEED, theta: THETA, samples, states: counts.size, tvFull, tvBase };
  process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(result) + '\n');
}

main().catch((e) => { console.error(e); process.exit(1); });
