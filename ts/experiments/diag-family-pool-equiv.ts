/**
 * F2.8 parallel `FamilyWorkerPool` byte-identical determinism gate.
 *
 * Two claims, both asserted here:
 *
 *  (A) SCHEDULING INDEPENDENCE (the load-bearing reproducibility-firewall claim):
 *      running the SAME multi-family collection across the pool at DIFFERENT
 *      concurrencies (2 vs 4 workers ⇒ different dispatch waves) yields
 *      FULLY BYTE-IDENTICAL per-family results (every trace float, acceptance
 *      count, final-state cigar, and extra).  A family's seed is derived from the
 *      base seed + its INDEX, and a chain is a pure function of (history, config,
 *      seed) with no cross-family shared state, so the result cannot depend on
 *      which worker runs which family or when.
 *
 *  (B) SERIAL EQUIVALENCE: the pool reproduces the SERIAL uncoupled loop — the
 *      trajectory is structurally byte-identical (acceptance counts, iteration
 *      count, stop reason, final-state cigar + extra) and the recorded floats
 *      agree to < 1e-9.  (Under `npx tsx` the SERIAL run executes on the main
 *      thread via tsx's native esbuild transform while the WORKERS boot via
 *      `tsx/esm/api` register — the two transforms differ by ~1 ULP on some
 *      float ops; the same loader artifact the replica ladder's gate accepts with
 *      its `maxDev < 1e-9` bound.  Under a UNIFORM transform — `node` with the tsx
 *      loader for both, or a compiled build — serial==pool is FULLY byte-identical,
 *      floats included.)
 *
 * The worker pool needs the tsx loader (it registers `tsx/esm/api` inside each
 * worker), so this is a standalone tsx script — like the replica ladder's
 * `diag-replica-param-parallel-equiv.ts`.  Run:
 *   npx tsx ts/experiments/diag-family-pool-equiv.ts
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { emptyExtraState, serializeExtra } from '../priors';
import { runMultiFamilyMCMC } from '../multifamily-mcmc';
import { MCMCConfig, MCMCResult } from '../mcmc-runner';
import { historyToCigarTree } from '../cigartree';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(): TKF92Params {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
  Q.setNegativeDiagonal();
  return { sub: Q, indel: { lambda: 0.02, mu: 0.025, r: 0.4 } };
}

const NFAM = 4;
/** Four genuinely distinct 4-leaf families (different alignments ⇒ different
 *  trajectories under the same config, so a schedule bug or a wrong per-family
 *  seed would surface as a per-family divergence). */
function families(): History[] {
  const tree = '((a:1,b:1)e:1,(c:1,d:1)f:1)g;';
  const msas: Record<string, string>[] = [
    { a: 'ACGT-', b: 'ACGT-', c: '-CGTA', d: '-CGTA', e: 'ACGT-', f: '-CGTA', g: 'ACGTA' },
    { a: 'AC--', b: 'ACG-', c: '-CGT', d: '--GT', e: 'ACG-', f: '-CGT', g: 'ACGT' },
    { a: 'TTAC', b: 'TTAC', c: 'TTAG', d: 'TTAG', e: 'TTAC', f: 'TTAG', g: 'TTAC' },
    { a: 'GGGCA', b: 'GG-CA', c: 'GGACA', d: 'GGAC-', e: 'GGGCA', f: 'GGACA', g: 'GGGCA' },
  ];
  return msas.map((m) => parseTreeAndMSA(tree, new Map(Object.entries(m)), dna).history);
}

function f64hex(x: number): string {
  const b = new Uint8Array(new Float64Array([x]).buffer);
  let h = ''; for (let i = 0; i < 8; i++) h += b[i].toString(16).padStart(2, '0');
  return h;
}
const hexArr = (xs: number[]) => xs.map(f64hex).join(',');

/** The structural (float-free) part of a result: node-id-invariant, so identical
 *  whenever the chain took the same accept/reject path. */
function structuralDigest(r: MCMCResult): string {
  const to = [...r.termOpAcceptanceCounts.entries()].sort().map(([k, v]) => `${k}:${v.accepted}/${v.proposed}`).join(' ');
  return [
    `acc=${JSON.stringify(r.acceptanceCounts)}`, `to=${to}`,
    `iters=${r.iterations}`, `stop=${r.stoppedReason}`,
    `finalHistory=${JSON.stringify(historyToCigarTree(r.finalHistory, undefined, dna))}`,
    `finalExtra=${JSON.stringify(serializeExtra(r.finalExtra))}`,
  ].join('|');
}
/** The full byte-exact digest (structural + every trace float in hex-f64). */
function fullDigest(r: MCMCResult): string {
  return `${structuralDigest(r)}|LL=${hexArr(r.logLikelihoods)}|HR=${hexArr(r.logHRs)}|PR=${hexArr(r.logPriors)}`;
}
function maxFloatDev(a: MCMCResult, b: MCMCResult): number {
  let m = 0;
  const pair = (x: number[], y: number[]) => { const n = Math.min(x.length, y.length); for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(x[i] - y[i])); };
  pair(a.logLikelihoods, b.logLikelihoods); pair(a.logHRs, b.logHRs); pair(a.logPriors, b.logPriors);
  return m;
}

async function main() {
  const params = dnaParams();
  const config: MCMCConfig = {
    seed: 20260710, numIterations: 60, params,
    moveWeights: {
      alignSubtree: 2, pruneGraftAlign: 1, pruneGraft: 1, nniAlign: 1,
      nni: 1, treeScale: 1, branchSlide: 1,
    },
    subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 3, burnIn: 0,
    logScaleBound: 0.1, skipSampledHistoriesStorage: true,
    // The pool runs each family on CPU (the worker forces gpuPolicy:'neither', as
    // the replica ladder does); compare against the CPU serial path.
    gpuPolicy: 'neither',
  };
  // FRESH History objects per run — `runMCMC` attaches per-run state to its input
  // history, so reusing objects across runs would pollute a later run (a test
  // artifact; production calls the runner once per collection).
  const collection = () => ({
    families: families().map((h) => ({ history: h, extra: emptyExtraState() })),
    globalExtra: emptyExtraState(),
  });

  process.stderr.write('Running SERIAL (familyWorkers=1)...\n');
  const serial = await runMultiFamilyMCMC(collection(), config, { familyWorkers: 1 });
  process.stderr.write('Running POOL @2 workers...\n');
  const pool2 = await runMultiFamilyMCMC(collection(), config, { familyWorkers: 2 });
  process.stderr.write('Running POOL @4 workers...\n');
  const pool4 = await runMultiFamilyMCMC(collection(), config, { familyWorkers: 4 });

  let pass = serial.families.length === NFAM && pool2.families.length === NFAM && pool4.families.length === NFAM;
  process.stderr.write(`families: serial=${serial.families.length} pool2=${pool2.families.length} pool4=${pool4.families.length}\n`);

  // (A) Scheduling independence: pool@2 vs pool@4 — FULLY byte-identical.
  process.stderr.write('\n(A) Scheduling independence — pool@2 vs pool@4 (FULL byte-exact):\n');
  for (let f = 0; f < NFAM && pass; f++) {
    const ok = fullDigest(pool2.families[f]) === fullDigest(pool4.families[f]);
    process.stderr.write(`  family ${f}: ${ok ? 'BYTE-IDENTICAL' : 'MISMATCH'}\n`);
    if (!ok) pass = false;
  }

  // (B) Serial equivalence: serial vs pool@4 — structural byte-identical + floats < 1e-9.
  process.stderr.write('\n(B) Serial equivalence — serial vs pool@4:\n');
  let worstDev = 0;
  for (let f = 0; f < NFAM && pass; f++) {
    const structOk = structuralDigest(serial.families[f]) === structuralDigest(pool4.families[f]);
    const dev = maxFloatDev(serial.families[f], pool4.families[f]);
    worstDev = Math.max(worstDev, dev);
    const floatFull = fullDigest(serial.families[f]) === fullDigest(pool4.families[f]);
    const ok = structOk && dev < 1e-9;
    process.stderr.write(`  family ${f}: structural=${structOk ? 'IDENTICAL' : 'MISMATCH'} maxΔfloat=${dev.toExponential(2)}${floatFull ? ' (floats BYTE-IDENTICAL)' : ''}\n`);
    if (!ok) pass = false;
  }
  process.stderr.write(`  worst |Δ float| across families = ${worstDev.toExponential(3)}\n`);

  process.stderr.write(pass
    ? '\nPASS — the FamilyWorkerPool is scheduling-independent (byte-identical across concurrencies) and reproduces the serial run (structural byte-identity + floats < 1e-9).\n'
    : '\nFAIL — see the per-family diff above.\n');
  process.exit(pass ? 0 : 1);
}

main().catch((e) => { process.stderr.write(`ERROR: ${e?.stack || e}\n`); process.exit(2); });
