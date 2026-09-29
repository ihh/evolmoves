/**
 * Task #69 correctness gate: Mode-2 (dated time-tree) tree priors on the PARALLEL replica rung path
 * (--rung-concurrency > 1) must reproduce the SERIAL path bit-for-bit on the cold (T=1) chain.  The
 * serial Mode-2 replica path is already validated bit-identical to single-chain runMCMC
 * (ts/__tests__/replica-mode2.test.ts), so serial==parallel here transitively proves the parallel path
 * samples the correct target.  The parallel path carries the Mode-2 tree state (nodeTimes/clockRates/
 * root) into each worker via the new `initialExtra` channel, and rebuilds the tree-prior/clock/move
 * terms worker-side via the term-codec specs.
 *
 * Run with the tsx loader (the worker pool needs it):
 *   npx tsx ts/experiments/diag-mode2-parallel-equiv.ts
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes, Children, BranchKey, Node } from '../tree';
import { runReplicaMCMC, ReplicaMCMCAsyncConfig } from '../replica-mcmc';
import { buildTerm, LogTargetTermSpec } from '../term-codec';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { History } from '../history';

/** Attach a per-leaf annotation (kind → leaf-name → value) to a history, Node-keyed via nodeName —
 *  the structured priors (MASCO/BDMM) + trait-CTMC read these; the parallel path transports them
 *  name-keyed across the worker boundary and re-attaches worker-side. */
function withAnnotations(h: History, kind: string, byLeafName: Record<string, string>): History {
  const inner = new Map<Node, unknown>();
  for (const [name, value] of Object.entries(byLeafName)) {
    const node = h.nodeName!.nameToNode.get(name);
    if (node !== undefined) inner.set(node, value);
  }
  const la = new Map(h.leafAnnotations ?? []);
  la.set(kind, inner);
  return { ...h, leafAnnotations: la };
}

const alphabet: Alphabet = ['0', '1'];

function binParams(): TKF92Params {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
  Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
  return { sub: Q, indel: { lambda: 0.08, mu: 0.11, r: 0.37 } };
}

// A 6-leaf ROOTED-BINARY fixture (root R has exactly 2 children Q,T) — binary is required by the
// structured priors (MASCO/BDMM) and valid for all the others; deeper than the unit test's 3-leaf so
// swaps + carry are non-trivial.
const h0 = parseTreeAndMSA(
  '(((A:0.2,B:0.2)P:0.15,C:0.3)Q:0.15,((D:0.25,E:0.2)S:0.2,F:0.35)T:0.1)R;',
  new Map([
    ['A', '0110'], ['B', '0100'], ['C', '0010'], ['D', '1100'], ['E', '1010'], ['F', '0011'],
    ['P', '****'], ['Q', '****'], ['S', '****'], ['T', '****'], ['R', '****'],
  ] as any),
  alphabet,
).history;

function mode2InitialExtra(serial = false): Map<string, StateSlot> {
  const nodes = [...GetTreeNodes(h0.tree)].sort((a, b) => a - b);
  const r = Math.max(...nodes);
  // Serial-dated leaves (odd-index leaves at nonzero ages) so the dated tree priors + tip-date term have
  // real through-time-sampling structure; else contemporaneous (all leaves age 0).
  const leaves = nodes.filter(n => Children(n, h0.tree, r).length === 0);
  const leafAge = new Map<Node, number>();
  let k = 0;
  leaves.forEach((n, i) => leafAge.set(n, serial && i % 2 === 1 ? 0.05 + (k++) * 0.03 : 0));
  // Depth-from-(dated)-leaves ages so t_parent > t_child everywhere (a valid dated tree).
  const nt = new Map<Node, number>();
  const visit = (n: number): number => {
    const kids = Children(n, h0.tree, r);
    if (kids.length === 0) { const a = leafAge.get(n)!; nt.set(n, a); return a; }
    let t = 0; for (const c of kids) t = Math.max(t, visit(c) + 0.3);
    nt.set(n, t); return t;
  };
  visit(r);
  const cr = new Map<BranchKey, number>();
  for (const bk of h0.tree) cr.set(bk, 1.0);
  return new Map<string, StateSlot>([
    ['tree.nodeTimes', nodeTimesStateSlot(nt)],
    ['tree.clockRates', clockRatesStateSlot(cr)],
    ['tree.root', rootStateSlot(r)],
  ]);
}

const leafNode = (name: string): Node => h0.nodeName!.nameToNode.get(name)!;

/** Specs = single source for the live terms (buildTerm) + the worker-boundary transport. */
function coalescentSpecs(): LogTargetTermSpec[] {
  return [
    { type: 'constantCoalescentFixedNe', ne: 1.0 },
    { type: 'uclnClock', opts: { logMean: 0, logSd: 0.5 } },
    { type: 'timeTreeMoves', opts: { logScaleBound: 0.5 } },
    { type: 'timeTreeRateMoves', opts: { logScaleBound: 0.5 } },
  ];
}
function yuleSpecs(): LogTargetTermSpec[] {
  return [
    { type: 'yule', opts: {} },
    { type: 'uclnClock', opts: { logMean: 0, logSd: 0.5 } },
    { type: 'timeTreeMoves', opts: { logScaleBound: 0.5 } },
    { type: 'timeTreeRateMoves', opts: { logScaleBound: 0.5 } },
  ];
}

interface Case { name: string; specs: LogTargetTermSpec[]; moveWeights: Record<string, number>; serial?: boolean; history?: History; }

const DEMES: Record<string, string> = { A: 'x', B: 'y', C: 'x', D: 'y', E: 'x', F: 'y' };
const h0Demes = withAnnotations(h0, 'phylogeography.deme', DEMES);

const MW = { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 };

const CASES: Case[] = [
  { name: 'coalescent×UCLN, Mode-2 moves only', specs: coalescentSpecs(), moveWeights: MW },
  { name: 'coalescent×UCLN + alignSubtree (stale-BL carry)', specs: coalescentSpecs(), moveWeights: { ...MW, alignSubtree: 1 } },
  { name: 'yule×UCLN (registry buildSpec), Mode-2 moves only', specs: yuleSpecs(), moveWeights: MW },
  // STRICT clock: exercises the timeTreeRateMoves `strict` flag transport across the worker boundary (drops
  // the per-branch clockRateSlide/swap, keeps the shared-rate upDown).  All init clock rates are equal (=1).
  {
    name: 'coalescent×STRICT-clock, Mode-2 moves only', moveWeights: MW,
    specs: [
      { type: 'constantCoalescentFixedNe', ne: 1.0 },
      { type: 'strictClock', opts: { logMean: 0, logSd: 0.5 } },
      { type: 'timeTreeMoves', opts: { logScaleBound: 0.5 } },
      { type: 'timeTreeRateMoves', opts: { logScaleBound: 0.5, strict: true } },
    ],
  },
  // Name/id-resolving terms: monophyly + (naive) calibration + tip-date — they resolve taxon names→nodes
  // (via nodeName) and a leaf node-id worker-side; pins that the cigar stored-id round-trip keeps them valid.
  {
    name: 'coalescent×UCLN + monophyly + calibration + tipDate (name/id resolution)', serial: true, moveWeights: MW,
    specs: [
      { type: 'constantCoalescentFixedNe', ne: 1.0 },
      { type: 'monophylyConstraint', opts: { clades: [{ name: 'AB', taxa: ['A', 'B'] }] } },
      { type: 'nodeAgeCalibration', opts: { taxa: ['A', 'B'], offset: 0, family: { kind: 'lognormal', logMean: -0.5, logSd: 0.5 } } },
      { type: 'tipDatePrior', specs: [{ node: leafNode('B'), name: 'B', family: { kind: 'normal', mean: 0.05, sd: 0.05 } }], windowScale: 1, weight: 1 },
      { type: 'uclnClock', opts: { logMean: 0, logSd: 0.5 } },
      { type: 'timeTreeMoves', opts: { logScaleBound: 0.5 } },
      { type: 'timeTreeRateMoves', opts: { logScaleBound: 0.5 } },
    ],
  },
  // A SECOND registry prior (growth-coalescent-exp) beyond yule — exercises a different operator set
  // (Ne0 conjugate-Gibbs + growthRate slide) crossing the worker boundary.  (The dated birth-death priors
  // fbd/bdsky/bdsir share the IDENTICAL buildSpec+transport mechanism, pinned for all 9 by the jest drift
  // guard; their finicky serial-tip density setup is validated in their own bdsky/fbd/bdsir tests.)
  {
    name: 'growth-coalescent-exp×UCLN (registry Gibbs+slide)', moveWeights: MW,
    specs: [
      { type: 'growthCoalescentExp', opts: {} },
      { type: 'uclnClock', opts: { logMean: 0, logSd: 0.5 } },
      { type: 'timeTreeMoves', opts: { logScaleBound: 0.5 } },
      { type: 'timeTreeRateMoves', opts: { logScaleBound: 0.5 } },
    ],
  },
  // STRUCTURED prior (Increment 2): MASCO reads per-leaf demes from leafAnnotations, transported name-keyed
  // across the worker boundary + re-attached worker-side.  Proves the annotation channel end-to-end.
  {
    name: 'MASCO×UCLN (structured coalescent, leafAnnotation transport)', history: h0Demes, moveWeights: MW,
    specs: [
      { type: 'mascot', opts: { demes: ['x', 'y'], annotationKind: 'phylogeography.deme', neWeight: 1, migWeight: 1 } },
      { type: 'uclnClock', opts: { logMean: 0, logSd: 0.5 } },
      { type: 'timeTreeMoves', opts: { logScaleBound: 0.5 } },
      { type: 'timeTreeRateMoves', opts: { logScaleBound: 0.5 } },
    ],
  },
  // The Lemey trait-CTMC — a LIKELIHOOD-factor term (different code path) that also reads leafAnnotations;
  // composes with the default coalescent.  Confirms the annotation channel serves non-tree-prior terms too.
  {
    name: 'coalescent×UCLN + trait-CTMC (leafAnnotation likelihood factor)', history: h0Demes, moveWeights: MW,
    specs: [
      { type: 'constantCoalescentFixedNe', ne: 1.0 },
      { type: 'traitCTMC', opts: { states: ['x', 'y'], annotationKind: 'phylogeography.deme', bssvs: false } },
      { type: 'uclnClock', opts: { logMean: 0, logSd: 0.5 } },
      { type: 'timeTreeMoves', opts: { logScaleBound: 0.5 } },
      { type: 'timeTreeRateMoves', opts: { logScaleBound: 0.5 } },
    ],
  },
];

async function runCase(c: Case): Promise<boolean> {
  const params = binParams();
  const priorTerms = c.specs.map(s => buildTerm(s, { base: params }));
  const common: ReplicaMCMCAsyncConfig = {
    seed: 314159, numIterations: 400, params,
    moveWeights: c.moveWeights,
    subtreeExpansionProb: 0.6, bandWidth: 16, thinning: 5, burnIn: 0, logScaleBound: 0.5,
    temperatures: [1, 1.4, 2.0, 3.0], swapInterval: 10, indelTemperFraction: 0,
    priorTerms, priorTermSpecs: c.specs, alphabet,
    initialExtra: mode2InitialExtra(c.serial),
  };
  const hist = c.history ?? h0; // deme-annotated history for the structured / trait-CTMC cases
  const serial = await runReplicaMCMC(hist, { ...common, rungConcurrency: 1 });
  const parallel = await runReplicaMCMC(hist, { ...common, rungConcurrency: 4 });

  const sLL = serial.coldResult.logLikelihoodThinned, pLL = parallel.coldResult.logLikelihoodThinned;
  const sLP = serial.coldResult.logPriorThinned, pLP = parallel.coldResult.logPriorThinned;
  const lenOk = sLL.length === pLL.length && sLL.length > 0;
  let maxLL = 0, maxLP = 0;
  const n = Math.min(sLL.length, pLL.length);
  for (let i = 0; i < n; i++) { maxLL = Math.max(maxLL, Math.abs(sLL[i] - pLL[i])); maxLP = Math.max(maxLP, Math.abs(sLP[i] - pLP[i])); }
  const swapOk = JSON.stringify(serial.swapStats) === JSON.stringify(parallel.swapStats);
  const finiteOk = sLL.every(Number.isFinite) && pLL.every(Number.isFinite);
  const pass = lenOk && maxLL < 1e-9 && maxLP < 1e-9 && swapOk && finiteOk;
  process.stderr.write(
    `[${c.name}] records=${sLL.length}/${pLL.length} maxΔlogL=${maxLL.toExponential(2)} `
    + `maxΔlogPrior=${maxLP.toExponential(2)} swapStatsMatch=${swapOk} finite=${finiteOk} => ${pass ? 'PASS' : 'FAIL'}\n`);
  return pass;
}

async function main() {
  let allPass = true;
  for (const c of CASES) allPass = (await runCase(c)) && allPass;
  process.stderr.write(allPass
    ? '\nPASS — Mode-2 parallel replica reproduces serial bit-for-bit (cold logL + logPrior + swaps), stays finite.\n'
    : '\nFAIL — a Mode-2 parallel case diverged from serial (see above).\n');
  process.exit(allPass ? 0 : 1);
}

main().catch((e) => { process.stderr.write(`ERROR: ${e?.stack || e}\n`); process.exit(2); });
