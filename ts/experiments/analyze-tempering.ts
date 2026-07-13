/**
 * TEMPERING analysis over the frozen attachment-locus fixtures (pure post-processing — no MCMC).
 *
 * Each fixture gives, per candidate edge: `surrogate` (carried-logSub, what reattachMTM selects by) and
 * `truthEdge` (the EXACT log marginal likelihood of attaching to that edge, = logSumExp of deferredWeight
 * over the split×pendant×midpoint grid).  The IDEAL edge proposal is `p_true(edge) ∝ exp(truthEdge)` (a Gibbs
 * attachment); reattachMTM proposes `q_β(edge) ∝ exp(β·surrogate)`.  We sweep β and measure how well the
 * tempered surrogate matches the true edge posterior:
 *   TV(q_β, p_true), top-1 agreement, KL(p_true‖q_β) (proposal must COVER truth), and the true-best-edge's
 *   proposal prob.  Reports the TV-minimising β* per fixture + aggregate — the "best proposal temperature",
 *   and how the DEFAULT β=0.1 compares.  (BAli-Phy's cold proposal ≈ p_full at β=1 over the FULL likelihood;
 *   here β multiplies the SURROGATE, so β*≈1 would mean carried-logSub already has ~the right scale/shape.)
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/analyze-tempering.ts [fixtureDir]
 */
import * as fs from 'fs';
import * as path from 'path';

const DIR = process.argv[2] ?? 'ts/__tests__/__data__/attach-locus';
const BETAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0];

const softmax = (xs: number[], b: number) => { const f = xs.filter(v => v > -1e8); const m = Math.max(...f); const e = xs.map(v => v > -1e8 ? Math.exp(b * (v - m)) : 0); const Z = e.reduce((s, v) => s + v, 0); return e.map(v => v / Z); };
const tv = (p: number[], q: number[]) => 0.5 * p.reduce((s, pi, i) => s + Math.abs(pi - q[i]), 0);
const kl = (p: number[], q: number[]) => p.reduce((s, pi, i) => s + (pi > 0 ? pi * Math.log(pi / Math.max(q[i], 1e-300)) : 0), 0);
const argmax = (xs: number[]) => xs.indexOf(Math.max(...xs));

const files = fs.readdirSync(DIR).filter(f => f.endsWith('.fixture.json'));
if (!files.length) { console.error(`no fixtures in ${DIR}`); process.exit(1); }

console.log(`# tempering analysis: q_β(edge) ∝ exp(β·surrogate)  vs  p_true(edge) ∝ exp(truthEdge)`);
console.log(`# per fixture: β*=TV-min β, its TV/KL/top1, and the DEFAULT β=0.1 row`);

const aggBestTV: number[] = [], aggBestBeta: number[] = [], aggDefTV: number[] = [];
for (const f of files) {
  const fx = JSON.parse(fs.readFileSync(path.join(DIR, f), 'utf8'));
  const edges = fx.edges.filter((e: any) => e.surrogate > -1e8 && e.truthEdge > -1e8);
  const surr = edges.map((e: any) => e.surrogate), truth = edges.map((e: any) => e.truthEdge);
  const correctIdx = edges.findIndex((e: any) => e.isCorrect);
  const pTrue = softmax(truth, 1.0);
  const trueTop = argmax(pTrue);
  const rows = BETAS.map(b => { const q = softmax(surr, b); return { b, tv: tv(pTrue, q), kl: kl(pTrue, q), top1: argmax(q) === trueTop, correctQ: correctIdx >= 0 ? q[correctIdx] : NaN }; });
  const best = rows.reduce((a, c) => c.tv < a.tv ? c : a, rows[0]);
  const def = rows.find(r => Math.abs(r.b - 0.1) < 1e-9)!;
  const spreadSurr = Math.max(...surr) - Math.min(...surr), spreadTruth = Math.max(...truth) - Math.min(...truth);
  console.log(`\n## ${fx.name}  (${edges.length} edges; spread surr=${spreadSurr.toFixed(0)} truth=${spreadTruth.toFixed(0)}; true-best edge idx ${trueTop}${correctIdx === trueTop ? '=accepted' : `, accepted idx ${correctIdx}`})`);
  console.log(`   β*     TV     KL    top1  P_q(accepted)`);
  console.log(`   ${best.b.toFixed(2)}\t${best.tv.toFixed(3)}\t${best.kl.toFixed(3)}\t${best.top1 ? 'HIT' : 'miss'}\t${best.correctQ.toFixed(3)}   ← TV-min`);
  console.log(`   0.10\t${def.tv.toFixed(3)}\t${def.kl.toFixed(3)}\t${def.top1 ? 'HIT' : 'miss'}\t${def.correctQ.toFixed(3)}   ← default`);
  aggBestTV.push(best.tv); aggBestBeta.push(best.b); aggDefTV.push(def.tv);
}
const med = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s[s.length >> 1]; };
console.log(`\n## AGGREGATE over ${files.length} fixtures:`);
console.log(`## median β* (TV-min) = ${med(aggBestBeta)}   median TV@β* = ${med(aggBestTV).toFixed(3)}   median TV@β=0.1 = ${med(aggDefTV).toFixed(3)}`);
console.log(`## (β*≫0.1 ⇒ the default proposal is too FLAT vs the true edge posterior — sharpen toward BAli-Phy's near-deterministic selection)`);
