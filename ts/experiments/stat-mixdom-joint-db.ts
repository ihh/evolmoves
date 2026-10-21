/**
 * Driver for the Tier-1.5 stat gate (#243): end-to-end joint-(H,ψ) detailed balance of the MixDom
 * generalised Phylo-HMM target through `runMCMC` (jest wrapper: `_stat_mixdom_joint_db.test.ts`).
 *
 * This is the MixDom-specific analogue of `stat-indel-ordering-joint-db.ts` (#237).  That toy gate
 * validated `withIndelOrdering` when the order-sensitive ℓ owns ONLY the indel factor
 * (`ownsIndel=true, ownsSub=false`).  MixDom owns BOTH factors — `mixdomOrderedTarget` sets
 * `orderedFactorKey='substitution-felsenstein'` and `ownedZeroFactors=['indel-pairhmm']` — so the
 * intended joint steady state is `exp(mixdom)` ALONE (the MixDom forward IS the full sub+indel
 * likelihood; there is no separate base Felsenstein term left).  This gate therefore exercises the
 * `ownsSub=true` branch of the `withIndelOrdering` owned-factor base subtraction (`baseOwnedLL`
 * subtracts BOTH logSub and logIndel) that the toy never reaches, with ℓ = the real, f64-JAX-validated
 * `mixdomForwardLogZForOrdering` (the ψ-ordered partition Forward).
 *
 * Two candidate steady-state targets, computed EXACTLY per visited (H,ψ) state:
 *   π_full  ∝ exp( mixdomForwardLogZForOrdering(H,ψ) )                  — INTENDED (ℓ replaces BOTH
 *            owned base factors; the #237 owned-base subtraction with ownsSub=true).
 *   π_buggy ∝ exp( base TKF92(H) + mixdomForwardLogZForOrdering(H,ψ) )  — what a missing base
 *            subtraction would sample (the whole base sub+indel double-counted on top of mixdom).
 *
 * The chain interleaves an alignment move (`alignBranch`, full-envelope Gibbs realign scored DECOUPLED
 * + the `onHistoryProposed` correction) with the `mixdom.resampleOrdering` operator (ψ for fixed H).
 * It bins the visited (H,ψ) states and reports TV to both targets: post-fix the empirical matches
 * π_full and is far from π_buggy; reverting the ownsSub base subtraction would flip the two.
 *
 * Knobs: STAT_NUM_ITER (default 300000), STAT_SEED (default 20260628), STAT_BIN_THIN (default 4).
 */
import { releaseHost } from '../webgpu/host';
import { watchParent } from './parent-watchdog';
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import { parseBranch } from '../tree';
import { BranchPaths } from '../mcmc';
import { runMCMC, MoveType, buildTargetConfig } from '../mcmc-runner';
import { makeTargetLogLikelihood } from '../mcmc';
import { orderingFromExtra } from '../indel-ordering';
import { Alphabet } from '../sequence';
import { loadMixDomD3f1 } from '../io/mixdom-d3f1';
import { mixdomOrderedTarget, mixdomForwardLogZForOrdering } from '../substmodels/mixdom';

watchParent();

// 20-AA PAML order (the d3f1 checkpoint index order); residue int k indexes π[k]/S[k].
const ALPHA: Alphabet = 'ARNDCQEGHILKMFPSTWYV'.split('');

/** Canonical joint (H,ψ) key: BuildMSA column presence (node→residue) + serialized ordering paths. */
function jointKey(h: History, bp: BranchPaths): string {
  const nodeName = new Map<number, string>();
  for (const [name, node] of h.nodeName.nameToNode.entries()) nodeName.set(node, name);
  const cols = BuildMSA(h).map((col) => {
    const cells: string[] = [];
    // Leaf residue identity matters to the target; internal-node residues are summed over by the
    // partition Forward's per-column Felsenstein, so for them only PRESENCE matters (use 'P').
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
  const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '300000', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260628', 10);
  const BURN = Math.floor(NUM_ITER * 0.05);

  const mixdomParams = loadMixDomD3f1();
  // Base TKF92 (shapes only the ψ proposal + the decoupled realign + the owned-base subtraction; the
  // joint TARGET is exp(mixdom) regardless of the base — see mixdomOrderedTarget).  Use the dominant
  // domain's substitution matrix (a valid protein Q over the PAML index order) and a proper TKF92
  // indel (λ<μ).
  // The joint target is exp(mixdom) regardless of the base (the owned-base subtraction cancels it);
  // the base only shapes the ψ proposal + the decoupled realign.  d3f1's low domain indel rates make
  // the 2-leaf posterior peaked (the gapless diagonal dominates), so π_full and π_buggy mostly differ
  // on the minor gapped states — the gate discriminates by the RELATIVE distance (tvFull < tvBuggy),
  // which is what flips if the ownsSub base subtraction is reverted (the chain would then sample
  // π_buggy and the inequality inverts).  A moderate base indel near d3f1's keeps proposal acceptance
  // healthy while still tilting π_buggy off π_full across the gapped states.
  const baseParams: TKF92Params = { sub: mixdomParams.domains[0].rateMatrix, indel: { lambda: 0.03, mu: 0.04, r: 0.4 } };

  // 2-leaf tree (A,B)R; R degree-2.  Leaf seqs map the binary toy 0→A,1→R pattern (mixed 1I/1D gaps
  // ⇒ ψ is non-trivial AND H varies under the realign), but over the protein alphabet so the d3f1
  // per-domain substitution profiles drive the column likelihoods.
  const { history: h0 } = parseTreeAndMSA('(A:0.4,B:0.4)R;',
    new Map([['A', 'ARA'], ['B', 'RAR'], ['R', '***']]) as never, ALPHA);

  const term = mixdomOrderedTarget(mixdomParams, baseParams);
  const { targetConfig } = buildTargetConfig([term], undefined);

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

  process.stderr.write(`MixDom joint-(H,ψ) DB: ${NUM_ITER} iter, seed ${SEED}\n`);
  await runMCMC(h0, {
    seed: SEED,
    numIterations: NUM_ITER,
    params: baseParams,
    priorTerms: [term],
    // alignBranch changes H (full-envelope Gibbs realign, scored decoupled + onHistoryProposed
    // correction); the mixdom.resampleOrdering term-operator changes ψ for fixed H.  All topology /
    // other alignment moves off (matches the v1 fixed-topology scope).
    moveWeights: { alignSubtree: 0, alignBranch: 1, alignNode: 0, pruneGraftAlign: 0, pruneGraft: 0, nniAlign: 0, nni: 0, treeScale: 0, branchSlide: 0 },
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
  const buggyLogp = new Map<string, number>();
  const baseLLfn = makeTargetLogLikelihood(baseParams, undefined);   // base TKF92 (sub+indel) — the double-counted term
  for (const [k, { h, bp }] of repr) {
    // π_full: the full target through makeTargetLogLikelihood with the mixdom override bound to ψ
    // (= mixdomForwardLogZForOrdering; both base factors replaced).  Cross-check directly too.
    const extra = new Map<string, StateSlot>([['indel.ordering', { kind: 'BranchPaths', value: bp }]]);
    const fullLL = await makeTargetLogLikelihood(baseParams, { ...targetConfig!, boundExtra: extra })(h);
    const mixdomLL = mixdomForwardLogZForOrdering(h, mixdomParams, bp);
    if (Math.abs(fullLL - mixdomLL) > 1e-6) {
      throw new Error(`target/forward mismatch on ${k}: makeTargetLogLikelihood=${fullLL} vs mixdomForward=${mixdomLL}`);
    }
    const baseTKF92 = await baseLLfn(h);
    fullLogp.set(k, mixdomLL);                  // INTENDED: exp(mixdom) alone (ℓ replaces both owned base factors)
    buggyLogp.set(k, baseTKF92 + mixdomLL);     // base sub+indel double-counted on top of mixdom (no base subtraction)
  }
  const piFull = normalizeLogp(fullLogp);
  const piBuggy = normalizeLogp(buggyLogp);

  const tvFull = tv(empNorm, piFull);
  const tvBuggy = tv(empNorm, piBuggy);

  process.stderr.write(`\nsamples=${samples}, distinct (H,ψ) states=${counts.size}\n`);
  process.stderr.write(`TV(empirical, π_full)   = ${tvFull.toFixed(4)}   [INTENDED: exp(mixdom), ℓ replaces both owned base factors]\n`);
  process.stderr.write(`TV(empirical, π_buggy)  = ${tvBuggy.toFixed(4)}   [no base subtraction ⇒ base sub+indel double-counted]\n`);
  const top = [...empNorm.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12);
  process.stderr.write(`\n${'(H,ψ) state'.padEnd(52)}  emp     π_full  π_buggy\n`);
  for (const [k, ev] of top) {
    process.stderr.write(`${k.slice(0, 52).padEnd(52)}  ${ev.toFixed(4)}  ${(piFull.get(k) ?? 0).toFixed(4)}  ${(piBuggy.get(k) ?? 0).toFixed(4)}\n`);
  }

  const result = { numIter: NUM_ITER, seed: SEED, samples, states: counts.size, tvFull, tvBuggy };
  process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(result) + '\n');
}

main().catch((e) => { console.error(e); process.exitCode = 1; }).finally(releaseHost);
