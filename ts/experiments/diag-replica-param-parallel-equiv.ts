/**
 * Phase 1 correctness gate (doc/archive/worker-term-serialization.md): the
 * CONCURRENT replica path with parameter-sampling prior terms must reproduce the
 * SERIAL path bit-for-bit on the cold (T=1) chain.  Same seed ⇒ same trace; the
 * per-rung RNG is positionally seeded identically and `adapt` does not fire for
 * swapInterval < 100, so per-worker terms == serial's shared term.
 *
 * Run with the tsx loader (the worker pool needs it):
 *   npx tsx ts/experiments/diag-replica-param-parallel-equiv.ts
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick } from '../tree';
import { SimulateHistory } from '../simulator';
import { runReplicaMCMC, ReplicaMCMCAsyncConfig } from '../replica-mcmc';
import { buildTerm, LogTargetTermSpec } from '../term-codec';
import { seededRNG } from '../rng';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(): TKF92Params {
  const pi = [0.2, 0.3, 0.3, 0.2];
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return { sub: Q, indel: { lambda: 0.02, mu: 0.03, r: 0.4 } } as TKF92Params;
}

function fixture() {
  const { tree, branchLengths, nodeNames } = parseNewick('((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;');
  const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
  nodeNames.forEach((n, i) => { nameToNode.set(n, i); nodeToName.set(i, n); });
  return { tree, branchLengths, nodeName: { nameToNode, nodeToName }, rootNode: nameToNode.get('g')! };
}

async function main() {
  const params = dnaParams();
  const { tree, branchLengths, nodeName, rootNode } = fixture();
  const truth = SimulateHistory(seededRNG(7), tree, branchLengths, rootNode, nodeName, params);

  // SAME source for live terms + specs (the no-drift contract).
  const specs: LogTargetTermSpec[] = [
    { type: 'gtrBlockGibbs', opts: { freqWeight: 1, exchWeight: 0, freqBlockSize: 3, freqConc: 60, init: { exchangeabilities: [1, 1, 1, 1, 1, 1], frequencies: [0.2, 0.3, 0.3, 0.2] } } },
    { type: 'indelRates', opts: { init: { lambda: 0.02, mu: 0.03, r: 0.4 }, kappaWeight: 1, rateWeight: 1, rWeight: 1 } },
  ];
  const priorTerms = specs.map(s => buildTerm(s, { base: params }));

  const common: ReplicaMCMCAsyncConfig = {
    seed: 123, numIterations: 600, params,
    moveWeights: { alignSubtree: 2, treeScale: 1, branchSlide: 1, pruneGraftAlign: 0, pruneGraft: 0 },
    subtreeExpansionProb: 0.6, bandWidth: 12, thinning: 5, logScaleBound: 0.1,
    temperatures: [1, 1.35, 1.82, 2.46], swapInterval: 10, indelTemperFraction: 0,
    priorTerms, priorTermSpecs: specs, alphabet: dna,
  };

  process.stderr.write('Running SERIAL (rungConcurrency=1)...\n');
  const serial = await runReplicaMCMC(truth, { ...common, rungConcurrency: 1 });
  process.stderr.write('Running PARALLEL (rungConcurrency=4)...\n');
  const parallel = await runReplicaMCMC(truth, { ...common, rungConcurrency: 4 });

  const sLL = serial.coldResult.logLikelihoodThinned, pLL = parallel.coldResult.logLikelihoodThinned;
  let maxDev = 0, n = Math.min(sLL.length, pLL.length);
  for (let i = 0; i < n; i++) maxDev = Math.max(maxDev, Math.abs(sLL[i] - pLL[i]));
  const lenOk = sLL.length === pLL.length;
  const swapOk = JSON.stringify(serial.swapStats) === JSON.stringify(parallel.swapStats);

  // Term-operator acceptance should also match (param moves fired on both paths).
  const to = (r: typeof serial) => [...r.coldResult.termOpAcceptanceCounts.entries()].sort().map(([k, v]) => `${k}:${v.accepted}/${v.proposed}`).join(' ');
  const sTO = to(serial), pTO = to(parallel);

  process.stderr.write(`cold thinned records: serial=${sLL.length} parallel=${pLL.length} (${lenOk ? 'OK' : 'MISMATCH'})\n`);
  process.stderr.write(`max |Δ logL_cold| = ${maxDev.toExponential(3)}\n`);
  process.stderr.write(`swapStats match: ${swapOk}\n`);
  process.stderr.write(`term-op accept  serial: ${sTO}\n`);
  process.stderr.write(`term-op accept  parallel: ${pTO}\n`);

  const pass = lenOk && maxDev < 1e-9 && swapOk && sTO === pTO && sTO.length > 0;
  process.stderr.write(pass
    ? '\nPASS — parallel param-sampling reproduces serial bit-for-bit, and param moves fired.\n'
    : '\nFAIL — parallel diverged from serial (see deltas above).\n');
  process.exit(pass ? 0 : 1);
}

main().catch((e) => { process.stderr.write(`ERROR: ${e?.stack || e}\n`); process.exit(2); });
