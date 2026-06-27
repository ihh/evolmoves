/**
 * ACROSS-CHAIN EXACT-ORACLE analyzer for the TKF-DP joint detailed-balance check.
 *
 * Move-AGNOSTIC and REUSABLE: it consumes a directory of per-chain JSON tables emitted by
 * `stat-tkfdp-column-changing-exact.ts` (or any future driver that emits the same
 * `{seed, samples, visits:{key:n}, logPi:{key:logπ}}` shape — e.g. the DP-6b tempered-ladder
 * repair) and answers: does the sampler reproduce the EXACT target π over the visited support?
 *
 * Why this is the gold-standard the 3-probe workflow said was missing:
 *   - Reference is EXACT.  π̂(key) = softmax(logπ) over the visited union S, where logπ is the
 *     runner's OWN target composition (logIndel+ℓ + CRP+Potts) — deterministic per key, so all
 *     chains agree on it (we assert this).  No noisy empirical reference state (the visit-RATIO
 *     gate's weakness), so no doubled variance.
 *   - MC error is TAU-FREE.  Each chain is one i.i.d. realisation of the whole empirical
 *     distribution; the across-chain spread SD_k[emp_k(key)]/√K IS the standard error, with NO
 *     per-state Geyer-tau (whose 1.4-7x under-estimation manufactured the visit-ratio gate's
 *     borderline "violations").
 *   - A real fixed bias of δ nats in a state's logπ shifts emp_k by ~p(1-p)·δ in the SAME
 *     direction in EVERY chain; noise sign-flips.  We report, per top state, the across-chain
 *     above/below split (the workflow's decisive discriminator) AND a z-score.
 *
 * Usage:  npx tsx ts/experiments/analyze-tkfdp-exact.ts <dir-of-chain-jsons> [glob-prefix]
 */
import * as fs from 'fs';
import * as path from 'path';

interface ChainResult {
  seed: number; numIter: number; burnIn: number; potts: string;
  samples: number; accepted: number; totalMs: number;
  visits: Record<string, number>; logPi: Record<string, number>;
}

function logSumExp(xs: number[]): number {
  const m = Math.max(...xs);
  if (!Number.isFinite(m)) return -Infinity;
  return m + Math.log(xs.reduce((s, x) => s + Math.exp(x - m), 0));
}
function mean(xs: number[]): number { return xs.reduce((a, b) => a + b, 0) / xs.length; }
function sd(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs); return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1));
}

function main() {
  const dir = process.argv[2] ?? '/tmp/tkfdp-exact';
  const prefix = process.argv[3] ?? '';
  const files = fs.readdirSync(dir).filter(f => f.endsWith('.json') && f.startsWith(prefix));
  if (files.length === 0) { console.error(`no JSON chain files in ${dir} with prefix '${prefix}'`); process.exit(1); }

  const chains: ChainResult[] = files.map(f => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')));
  const K = chains.length;

  // Merge logπ across chains; assert determinism (same key ⇒ same logπ, since tree/branches fixed).
  const logPi = new Map<string, number>();
  let maxLogPiDisagree = 0;
  for (const c of chains) for (const [key, lp] of Object.entries(c.logPi)) {
    const prev = logPi.get(key);
    if (prev === undefined) logPi.set(key, lp);
    else maxLogPiDisagree = Math.max(maxLogPiDisagree, Math.abs(prev - lp));
  }

  // Support S = union of visited keys; exact normalised π̂ over S.
  const S = [...logPi.keys()];
  const logZ = logSumExp(S.map(k => logPi.get(k)!));
  const piHat = new Map<string, number>();
  for (const k of S) piHat.set(k, Math.exp(logPi.get(k)! - logZ));

  // Per-chain empirical frequency vectors (emp_k(key) = visits_k(key)/samples_k).
  const empByKey = new Map<string, number[]>();   // length K, 0 where unvisited by that chain
  for (const k of S) empByKey.set(k, new Array(K).fill(0));
  chains.forEach((c, ci) => {
    for (const [key, n] of Object.entries(c.visits)) empByKey.get(key)![ci] = n / c.samples;
  });

  // Closure: per-chain MISSED π̂-mass (states the chain never visited) and the rare-tail mass
  // (states not visited by ALL chains).  Small ⇒ the visited support is closed/saturated.
  const visitedByCount = new Map<string, number>();   // key -> #chains that visited it
  for (const k of S) visitedByCount.set(k, empByKey.get(k)!.filter(v => v > 0).length);
  const tailMass = S.filter(k => visitedByCount.get(k)! < K).reduce((s, k) => s + piHat.get(k)!, 0);
  const perChainMissed = chains.map((c, ci) =>
    S.filter(k => empByKey.get(k)![ci] === 0).reduce((s, k) => s + piHat.get(k)!, 0));

  // Per-state across-chain stats.
  interface Row { key: string; pi: number; empMean: number; empSE: number; z: number; above: number; below: number; vchains: number; }
  const rows: Row[] = S.map(key => {
    const emps = empByKey.get(key)!;
    const empMean = mean(emps), empSE = sd(emps) / Math.sqrt(K);
    const pi = piHat.get(key)!;
    const z = empSE > 0 ? (empMean - pi) / empSE : 0;
    const above = emps.filter(v => v > pi).length, below = emps.filter(v => v < pi).length;
    return { key, pi, empMean, empSE, z, above, below, vchains: visitedByCount.get(key)! };
  });
  rows.sort((a, b) => b.pi - a.pi);

  // Aggregate TV between the across-chain mean empirical and exact π̂.
  const tv = 0.5 * rows.reduce((s, r) => s + Math.abs(r.empMean - r.pi), 0);

  // "Reliable" states: enough mass that the across-chain SE resolves a <0.05-nat bias.
  // A δ-nat bias shifts p by ~p(1-p)·δ; detectable at 95% when 1.96·SE < p(1-p)·δ, i.e.
  // δ_detect = 1.96·SE / (p(1-p)).  Report it per top state.
  const reliable = rows.filter(r => r.pi >= 0.01 && r.vchains === K);
  const maxAbsZReliable = Math.max(0, ...reliable.map(r => Math.abs(r.z)));
  const nSigReliable = reliable.filter(r => Math.abs(r.z) > 3).length;   // |z|>3, Bonferroni-ish

  const totSamples = chains.reduce((s, c) => s + c.samples, 0);
  const acc = chains.reduce((s, c) => s + c.accepted, 0) / chains.reduce((s, c) => s + c.numIter, 0);

  process.stderr.write(`\n=== EXACT-ORACLE across-chain DB analysis ===\n`);
  process.stderr.write(`chains=${K}  potts=${chains[0].potts}  totalSamples=${totSamples}  accept(align)=${(acc * 100).toFixed(1)}%\n`);
  process.stderr.write(`|support S|=${S.length}  logZ=${logZ.toFixed(3)}  maxLogπ-disagreement=${maxLogPiDisagree.toExponential(2)} (want ~0)\n`);
  process.stderr.write(`closure: rare-tail π̂-mass (states not visited by all ${K})=${tailMass.toExponential(3)}; max per-chain missed mass=${Math.max(...perChainMissed).toExponential(3)}\n`);
  process.stderr.write(`AGGREGATE TV(meanEmp, exact π̂)=${tv.toFixed(5)}\n`);
  process.stderr.write(`reliable states (π̂≥0.01, visited by all): ${reliable.length}; maxAbsZ=${maxAbsZReliable.toFixed(2)}; #|z|>3=${nSigReliable}\n`);
  process.stderr.write(`\n top states by exact π̂:\n`);
  process.stderr.write(`   π̂      meanEmp    Δ=emp-π̂    SE       z      above/below  δ_detect(nat)  pairs\n`);
  for (const r of rows.slice(0, 18)) {
    const dDetect = (r.pi > 0 && r.pi < 1 && r.empSE > 0) ? 1.96 * r.empSE / (r.pi * (1 - r.pi)) : NaN;
    const cPart = r.key.split('||C=')[1] ?? '';
    const isPair = cPart.length > 0;
    process.stderr.write(
      `  ${r.pi.toFixed(4)}  ${r.empMean.toFixed(4)}  ${(r.empMean - r.pi >= 0 ? '+' : '') + (r.empMean - r.pi).toFixed(4)}  ` +
      `${r.empSE.toFixed(4)}  ${(r.z >= 0 ? '+' : '') + r.z.toFixed(2).padStart(5)}  ${String(r.above).padStart(3)}/${String(r.below).padEnd(3)}(${r.vchains})  ` +
      `${Number.isFinite(dDetect) ? dDetect.toFixed(4) : '  n/a'}        ${isPair ? 'PAIR' : 'sing'}\n`);
  }

  // The decisive discriminator: among reliable states, is any one consistently one-signed
  // (a real bias) — i.e. above/below split far from 50/50 AND |z| large?
  const suspect = reliable.filter(r => Math.abs(r.z) > 2.5).sort((a, b) => Math.abs(b.z) - Math.abs(a.z));
  if (suspect.length) {
    process.stderr.write(`\n suspect reliable states (|z|>2.5):\n`);
    for (const r of suspect) process.stderr.write(`   π̂=${r.pi.toFixed(4)} z=${r.z.toFixed(2)} above/below=${r.above}/${r.below} key=${r.key.slice(0, 50)}…\n`);
  } else {
    process.stderr.write(`\n no reliable state has |z|>2.5 — no candidate for a real one-signed bias.\n`);
  }

  const result = {
    chains: K, potts: chains[0].potts, support: S.length, totalSamples: totSamples,
    acceptAlign: acc, maxLogPiDisagree, tailMass, maxPerChainMissed: Math.max(...perChainMissed),
    tv, reliableStates: reliable.length, maxAbsZReliable, nSigReliable,
    topDetectNat: rows[0] && rows[0].empSE > 0 ? 1.96 * rows[0].empSE / (rows[0].pi * (1 - rows[0].pi)) : null,
    suspect: suspect.map(r => ({ pi: r.pi, z: r.z, above: r.above, below: r.below })),
  };
  process.stdout.write('---EXACT-RESULT--- ' + JSON.stringify(result) + '\n');
}
main();
