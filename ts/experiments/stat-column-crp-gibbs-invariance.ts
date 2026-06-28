/**
 * DP-3 statistical driver — the `cluster.reassignColumns` Gibbs sweep
 * (`\algoref{tkfdp-reassign}`) vs the EXACT enumerable cap-2 partition posterior.
 *
 * Standalone tsx driver (run by `_stat_column_crp_gibbs_invariance.test.ts`): the
 * 140k-sweep MC runs in a child process so jest's ~4× per-iter overhead stays out
 * of the hot loop (the STAT_TESTS.md shell-out pattern).  Emits human-readable
 * progress to stderr and one machine-readable `---STAT-RESULT--- {json}` line to
 * stdout.
 *
 * Two gates on a fixed gap-free 5-column MSA (26 cap-2 partitions):
 *   - GOLD (H≠0): empirical sweep frequencies match `π(B) ∝ P(B|α_z)·L(B)`.
 *   - coupling-off (H≡0): the likelihood is partition-invariant, so the sweep
 *     samples the bare renormalised CRP-cap2 prior.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';
import { ChainState } from '../priors';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { buildClusterContext, clusterAwareSubstitutionLogL, pairClusterId, partnerOf } from '../cluster/cluster-likelihood';
import { makePottsCap2Model } from '../cluster/covariation-model';
import { crpCap2LogDensity, enumerateCap2Partitions, partitionSummary, cap2Key } from '../cluster/cap2-crp';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}

const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.4, 0.6]);
const model = makePottsCap2Model({ sub: blocky });
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };

const seqs = new Map<string, string>([
  ['A', 'ACGTA'], ['B', 'ACGAA'], ['C', 'ACGTT'], ['D', 'AGGTA'],
  ['X', '*****'], ['Y', '*****'], ['Z', '*****'],
]);
const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;
const ctx = buildClusterContext(history);
const hashes = ctx.msa.map((col) => ctx.colHash.get(col)!);
const M = hashes.length;
const idxOf = new Map(hashes.map((h, i) => [h, i] as const));

function partnerToMap(partner: number[]): Map<string, string> {
  const m = new Map<string, string>();
  for (let i = 0; i < M; i++) { const j = partner[i]; if (j > i) { const cid = pairClusterId(hashes[i], hashes[j]); m.set(hashes[i], cid); m.set(hashes[j], cid); } }
  return m;
}
function mapToKey(pm: Map<string, string>): string {
  const partner = hashes.map((_h, i) => i);
  for (let i = 0; i < M; i++) { const cid = pm.get(hashes[i]) ?? hashes[i]; if (cid !== hashes[i]) partner[i] = idxOf.get(partnerOf(cid, hashes[i]))!; }
  return cap2Key(partner);
}
function renorm(logW: number[]): number[] {
  const mx = Math.max(...logW); const w = logW.map((l) => Math.exp(l - mx)); const Z = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / Z);
}
function exactPosterior(H: number[][], alphaZ: number): Map<string, number> {
  const parts = enumerateCap2Partitions(M);
  const probs = renorm(parts.map((p) => crpCap2LogDensity(partitionSummary(p), alphaZ) + clusterAwareSubstitutionLogL(history, partnerToMap(p), model, blocky, H)));
  const exact = new Map<string, number>();
  parts.forEach((p, i) => exact.set(cap2Key(p), probs[i]));
  return exact;
}
function runSweeps(H: number[][], alphaZ: number, N: number, seed: number): Map<string, number> {
  const term = columnCRPCap2Prior(base, { initH: H, alphaZ, reassignSubsample: 1.0 });
  const op = term.operators[0];
  const rng = seededRNG(seed);
  let state: ChainState = { history, extra: term.sampleInitial(rng, { history, extra: new Map() }) };
  const count = new Map<string, number>();
  for (let s = 0; s < N; s++) {
    state = op.propose(state, rng).proposed;
    const key = mapToKey(state.extra.get('column.partition')!.value as Map<string, string>);
    count.set(key, (count.get(key) ?? 0) + 1);
    if ((s + 1) % 20000 === 0) process.stderr.write(`  ...${s + 1}/${N} sweeps\n`);
  }
  return count;
}
function maxDev(exact: Map<string, number>, count: Map<string, number>, N: number): { maxDev: number; invalidKeys: number } {
  let md = 0, invalid = 0;
  for (const k of count.keys()) if (!exact.has(k)) invalid++;
  for (const [k, p] of exact) md = Math.max(md, Math.abs((count.get(k) ?? 0) / N - p));
  return { maxDev: md, invalidKeys: invalid };
}

function main(): void {
  const t0 = Date.now();
  const alphaZ = 1.4;

  process.stderr.write('GOLD (H≠0): exact posterior + 80k sweeps...\n');
  const Hgold = [[0.0, -1.5, 0.4, 0.0], [-1.5, 0.0, 0.0, 0.9], [0.4, 0.0, 0.0, -0.7], [0.0, 0.9, -0.7, 0.0]];
  const exactGold = exactPosterior(Hgold, alphaZ);
  const Ngold = 80000;
  const goldRes = maxDev(exactGold, runSweeps(Hgold, alphaZ, Ngold, 20260625), Ngold);

  process.stderr.write('coupling-off (H≡0): partition-invariance + 60k sweeps...\n');
  const zeros = Array.from({ length: 4 }, () => new Array(4).fill(0));
  // deterministic: L(B) is the same for every cap-2 partition at H≡0.
  const allS = clusterAwareSubstitutionLogL(history, new Map(), model, blocky, zeros);
  const invDev = Math.max(
    Math.abs(clusterAwareSubstitutionLogL(history, partnerToMap([1, 0, 2, 3, 4]), model, blocky, zeros) - allS),
    Math.abs(clusterAwareSubstitutionLogL(history, partnerToMap([1, 0, 3, 2, 4]), model, blocky, zeros) - allS),
  );
  const parts = enumerateCap2Partitions(M);
  const prior = renorm(parts.map((p) => crpCap2LogDensity(partitionSummary(p), alphaZ)));
  const priorMap = new Map<string, number>(); parts.forEach((p, i) => priorMap.set(cap2Key(p), prior[i]));
  const Noff = 60000;
  const offRes = maxDev(priorMap, runSweeps(zeros, alphaZ, Noff, 4242), Noff);

  const out = {
    M, alphaZ, Ngold, Noff,
    goldMaxDev: goldRes.maxDev, goldInvalidKeys: goldRes.invalidKeys,
    couplingInvariantDev: invDev,
    couplingOffMaxDev: offRes.maxDev, couplingOffInvalidKeys: offRes.invalidKeys,
    totalMs: Date.now() - t0,
  };
  process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(out) + '\n');
}
main();
