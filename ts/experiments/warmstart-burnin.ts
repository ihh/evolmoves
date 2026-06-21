/**
 * Total time to burn-in (warm start INCLUDED) per warm-start aligner.  For one protein
 * family: build each warm start (timed), run the same MCMC (alignment + tree moves, full
 * envelope) from it capturing the logL/wall-time trajectory, then for a COMMON target
 * (global best logL − EPS across the three arms) report samples-to-target and total wall
 * time = warm-start + MCMC-to-target.  Hypothesis: single-linkage < profile-NJ < FSA.
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/warmstart-burnin.ts [famPath] [sto?0/1] [secs] [eps]
 */
import * as fs from 'fs';
import { initialAlignmentPipeline } from '../fsa/pipeline';
import { History } from '../history';
import { runMCMC } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { mersenneTwisterRNG } from '../rng';
import { Real } from '../mathutil';

const FAM = process.argv[2] ?? '/home/yam/bio-datasets/data/balibase/bali3/in/BB11001';
const STO = (process.argv[3] ?? '0') === '1';
const SECS = Number(process.argv[4] ?? 30);
const EPS = Number(process.argv[5] ?? 5);

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const code = new Map<string, number>(); (lg.alphabet as string).split('').forEach((c, i) => code.set(c, i));
const sub = denseRateMatrixFromJSON(lg);
const Qsub: Real[][] = sub.getMatrix().toArray() as Real[][];
const pi: Real[] = sub.getEqmProbs();
const lambda = 0.02, mu = 0.022, r = 0.6;
const params: TKF92Params = { sub, indel: { lambda, mu, r } };

function encode(s: string): number[] | null { const o: number[] = []; for (const ch of s.toLowerCase()) { if (ch === '-' || ch === '.') continue; const c = code.get(ch); if (c !== undefined) o.push(c); } return o.length ? o : null; }
function load(): { sequences: number[][]; names: string[] } {
  const txt = fs.readFileSync(FAM, 'utf8'); const raw = new Map<string, string>();
  if (STO) { for (const l of txt.split('\n')) { if (!l || l.startsWith('#') || l.startsWith('//')) continue; const sp = l.indexOf(' '); if (sp < 0) continue; raw.set(l.slice(0, sp), (raw.get(l.slice(0, sp)) ?? '') + l.slice(sp).trim()); } }
  else { let nm = '', buf: string[] = []; const flush = () => { if (nm) raw.set(nm, buf.join('')); }; for (const l of txt.split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim().split(/\s+/)[0]; buf = []; } else buf.push(l.trim()); } flush(); }
  const sequences: number[][] = [], names: string[] = [];
  for (const [nm, s] of raw) { const e = encode(s); if (e) { sequences.push(e); names.push(nm); } }
  return { sequences, names };
}

interface Traj { warmMs: number; t: number[]; ll: number[]; }
async function arm(aligner: 'fsa' | 'viterbi-sl' | 'profile-nj', sequences: number[][], names: string[]): Promise<Traj | null> {
  const t0 = process.hrtime.bigint();
  let h0: History;
  try { h0 = initialAlignmentPipeline({ sequences, names, params: { lambda, mu, r, Qsub, pi }, rng: mersenneTwisterRNG(7), gapFactor: 0.5, pairStrategy: 'full', aligner }).history; }
  catch { return null; }
  const warmMs = Number(process.hrtime.bigint() - t0) / 1e6;
  const t: number[] = [], ll: number[] = []; const mc0 = process.hrtime.bigint();
  const res = await runMCMC(h0, {
    seed: 11, numIterations: 100_000_000, thinning: 5, burnIn: 0, bandWidth: Infinity, params,
    subtreeExpansionProb: 0.6, logScaleBound: 0.5, maxWallClockSeconds: SECS, pendantTries: 4,
    reattachAttach: 'likelihood', reattachAttachBeta: 0.1, skipSampledHistoriesStorage: true,
    moveWeights: { alignBranch: 3, alignNode: 2, branchSlide: 1, treeScaling: 1, reattachMtm: 2, pruneGraftAlign: 0, nni: 0, nniAlign: 0, pruneGraft: 0 } as any,
    onSampleState: () => { t.push(Number(process.hrtime.bigint() - mc0) / 1e6); },
  } as any);
  for (const x of res.logLikelihoods) ll.push(x);
  while (t.length > ll.length) t.pop(); while (ll.length > t.length) ll.pop();
  return { warmMs, t, ll };
}

(async () => {
  const { sequences, names } = load();
  console.log(`# burn-in: ${FAM.split('/').pop()}  ${sequences.length} seqs, mean len ${(sequences.reduce((s, x) => s + x.length, 0) / sequences.length).toFixed(0)}; ${SECS}s MCMC/arm, target = globalBest−${EPS}`);
  const trajs: Record<string, Traj | null> = {};
  for (const a of ['fsa', 'viterbi-sl', 'profile-nj'] as const) trajs[a] = await arm(a, sequences, names);
  let globalBest = -Infinity;
  for (const a of ['fsa', 'viterbi-sl', 'profile-nj'] as const) { const tr = trajs[a]; if (tr) for (const x of tr.ll) if (Number.isFinite(x) && x > globalBest) globalBest = x; }
  const target = globalBest - EPS;
  console.log(`# globalBest logL ${globalBest.toFixed(1)}, target ${target.toFixed(1)}`);
  for (const a of ['fsa', 'viterbi-sl', 'profile-nj'] as const) {
    const tr = trajs[a]; if (!tr) { console.log(`#   ${a.padEnd(11)}: n/a`); continue; }
    let k = tr.ll.findIndex(x => Number.isFinite(x) && x >= target);
    const init = tr.ll.find(x => Number.isFinite(x));
    if (k < 0) console.log(`#   ${a.padEnd(11)}: warm ${tr.warmMs.toFixed(0)}ms  init logL ${init?.toFixed(0)}  NEVER reached target in ${SECS}s (best ${Math.max(...tr.ll.filter(Number.isFinite)).toFixed(0)})`);
    else { const total = tr.warmMs + tr.t[k]; console.log(`#   ${a.padEnd(11)}: warm ${tr.warmMs.toFixed(0)}ms  init logL ${init?.toFixed(0)}  burn-in @ sample ${k * 5} (${tr.t[k].toFixed(0)}ms MCMC)  TOTAL ${total.toFixed(0)}ms`); }
  }
})().catch(e => { console.error(e); process.exit(1); });
