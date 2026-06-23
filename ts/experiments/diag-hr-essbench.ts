/**
 * #161 ESS-per-wall benchmark — the GATE before any HR caching / WASM port.
 *
 * Question: does the Holmes-Rubin block-Gibbs exchangeability move
 * (`\secref{subparamgibbs}`, ts/substmodels/gtr-blockgibbs.ts) deliver more
 * effective substitution-parameter samples per unit WALL-CLOCK than the
 * single-component log-Gaussian baseline, on a REAL partial-order protein family?
 *
 * Fair by construction: BOTH arms target the SAME posterior (Gamma(1,1) prior on
 * the raw exchangeabilities × the substitution likelihood; frequencies held fixed at
 * LG).  The _stat_hr_blockgibbs_db test already proves the block operator and a
 * single-component log-RW sample the IDENTICAL exch posterior, so any difference here
 * is purely PROPOSAL efficiency, not a different target.
 *
 * Fixture: a BAliBASE family (default BB11002, 8 AA seqs) → initialAlignmentPipeline
 * (BioNJ + viterbi-sl warm start) → one fixed History with real gaps / internal nodes.
 *
 * Cost accounting (the crux — the block move is not free):
 *   - baseline log-Gaussian:  1 E-step / move (the proposed-state substitution LL).
 *   - block-Gibbs (un-cached, AS THE CODE RUNS TODAY):  3 E-steps / move — the
 *     operator's propose() computes the E-step at BOTH current and proposed states for
 *     the data-informed Hastings ratio (gtr-blockgibbs.ts:73,85), plus 1 for the LL.
 *   - block-Gibbs (cached, the ceiling a future current-state E-step cache reaches):
 *     1 fresh E-step / move — the proposed-state E-step serves the reverse Hastings
 *     density AND the LL, and the current-state E-step is carried from the last accept.
 * We measure wall directly for baseline + un-cached block, measure the mean E-step
 * wall t_E, and PROJECT the cached-block wall = un-cached − 2·moves·t_E.
 *
 * Metric: ESS of the substitution logL (scale-invariant under the unit-rate Q-fold →
 * it tracks DIRECTION mixing, the meaningful part) is the headline; median per-component
 * (simplex-projected) exch ESS is the secondary.  Reported per second AND per 1000
 * E-step evaluations (the hardware-independent proposal-efficiency number).
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/diag-hr-essbench.ts \
 *          [wallSecsPerArm=60] [family=BB11002] [normalize=1] [blockSize=8]
 */
import * as fs from 'fs';
import { initialAlignmentPipeline } from '../fsa/pipeline';
import { isValidHistory, History } from '../history';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { gtrBlockGibbsPrior } from '../substmodels/gtr-blockgibbs';
import { holmesRubinEStepAuto } from '../wasm/holmes-rubin-wasm';
import { makeTargetLogLikelihoodComponents } from '../mcmc';
import { effectiveSampleSize } from '../diagnostics';
import { StateSlot, ChainState } from '../priors';
import { mersenneTwisterRNG, seededRNG } from '../rng';
import { Real } from '../mathutil';

const WALL = Number(process.argv[2] ?? 60);          // wall-clock seconds per arm
const FAMILY = process.argv[3] ?? 'BB11002';
const NORMALIZE = (process.argv[4] ?? '1') === '1';  // unit-rate Q-fold (production default)
const K0 = Number(process.argv[5] ?? 8);             // initial block size
const BALIDIR = '/home/yam/bio-datasets/data/balibase/bali3/in';

// ---- LG model + FASTA loader (mirrors warmstart-bench.ts) -------------------
const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const alph: string = lg.alphabet;
const code = new Map<string, number>(); alph.split('').forEach((c, i) => code.set(c, i));
const sub = denseRateMatrixFromJSON(lg);
const Qsub: Real[][] = sub.getMatrix().toArray() as Real[][];
const piArr: Real[] = sub.getEqmProbs();
const A = alph.length;
const lambda = 0.02, mu = 0.022, r = 0.6;

function encode(seq: string): number[] | null {
  const out: number[] = [];
  for (const ch of seq.toLowerCase()) { if (ch === '-' || ch === '.') continue; const c = code.get(ch); if (c === undefined) continue; out.push(c); }
  return out.length ? out : null;
}
function parseFasta(txt: string): Map<string, string> {
  const m = new Map<string, string>(); let nm = '', buf: string[] = [];
  const flush = () => { if (nm) m.set(nm, buf.join('')); };
  for (const l of txt.split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim().split(/\s+/)[0]; buf = []; } else buf.push(l.trim()); }
  flush(); return m;
}

// ---- ESS helpers ------------------------------------------------------------
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };

interface ArmResult { moves: number; wall: number; acc: number; tot: number; logLtrace: number[]; exchTrace: number[][]; tune: string; }

(async () => {
  // ---- build the fixed History from the real family -------------------------
  const raw = parseFasta(fs.readFileSync(`${BALIDIR}/${FAMILY}`, 'utf8'));
  const sequences: number[][] = [], names: string[] = [];
  for (const [nm, s] of raw) { const e = encode(s); if (e) { sequences.push(e); names.push(nm); } }
  const meanL = (sequences.reduce((a, x) => a + x.length, 0) / sequences.length).toFixed(0);
  const res = initialAlignmentPipeline({ sequences, names, params: { lambda, mu, r, Qsub, pi: piArr }, rng: mersenneTwisterRNG(7), gapFactor: 0.5, pairStrategy: 'full', aligner: 'viterbi-sl' });
  const history: History = res.history;
  if (!isValidHistory(history, { logger: () => {} })) throw new Error(`${FAMILY}: warm-start produced an invalid history`);
  let nCols = -1; try { nCols = (res as any).msa?.length ?? (res as any).nCols ?? -1; } catch { /* cosmetic */ }
  const freshState = (): ChainState => ({ history, extra: new Map<string, StateSlot>() });

  // ---- LG exchangeabilities (i<j) as the init / posterior-mode-ish seed ------
  const M = sub.getMatrix();
  const exchInit: number[] = [];
  for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) exchInit.push((M.get([i, j]) as number) / piArr[j]);
  const numExch = exchInit.length;                 // 190 for protein

  const base: TKF92Params = { sub, indel: { lambda, mu, r } };
  const term = gtrBlockGibbsPrior(base, { normalize: NORMALIZE, init: { exchangeabilities: exchInit, frequencies: piArr }, blockSize: K0 });
  const exchOp = term.operators![0];

  const subLL = (extra: Map<string, StateSlot>): number => holmesRubinEStepAuto(history, tkf92ParamsFromState(extra, base).sub as any).logL;
  const prior = (extra: Map<string, StateSlot>): number => term.logProb!({ history, extra } as ChainState);

  // ---- measure the two production-relevant per-eval wall costs --------------
  //   t_E      = full inside-OUTSIDE Holmes-Rubin E-step (what the block move's
  //              propose() runs, twice, for the data-informed Hastings).
  //   t_target = the runner's per-move target eval (substitution Felsenstein
  //              inside-only + indel Forward) that BOTH arms pay each move.
  const warm = term.sampleInitial!(seededRNG(1), freshState());
  for (let k = 0; k < 3; k++) subLL(warm);          // JIT warm-up
  const tEt0 = performance.now(); const NE = 20; for (let k = 0; k < NE; k++) subLL(warm); const tE = (performance.now() - tEt0) / NE / 1000;
  const targetComp = makeTargetLogLikelihoodComponents(base);
  for (let k = 0; k < 3; k++) await targetComp(history);   // warm-up
  const tTt0 = performance.now(); const NT = 12; for (let k = 0; k < NT; k++) await targetComp(history); const tTarget = (performance.now() - tTt0) / NT / 1000;

  console.log(`# HR block-Gibbs ESS/wall benchmark — ${FAMILY}: ${sequences.length} AA seqs, meanL ${meanL}, ${nCols} cols, A=${A}, ${numExch} exch`);
  console.log(`# target: Gamma(1,1) prior on raw exch × substitution LL, normalize=${NORMALIZE}, freqs fixed at LG; ${WALL}s/arm`);
  console.log(`# wall costs: t_E(inside-outside E-step) = ${(tE * 1000).toFixed(1)} ms   t_target(runner LL eval) = ${(tTarget * 1000).toFixed(1)} ms`);
  console.log(`# per-move production wall: baseline ${(tTarget * 1000).toFixed(1)}ms | block un-cached ${((2 * tE + tTarget) * 1000).toFixed(1)}ms (2·t_E + t_target) | block cached ${((tE + tTarget) * 1000).toFixed(1)}ms (t_E + t_target)`);
  console.log(`# (same target both arms — _stat_hr_blockgibbs_db proves identical posterior ⇒ this is pure proposal efficiency)\n`);

  // ---- baseline: single-component log-Gaussian on exch, adapt σ→0.44 ---------
  function runBaseline(): ArmResult {
    const rng = seededRNG(12345);
    let extra = term.sampleInitial!(rng, freshState());
    let curLL = subLL(extra), curPr = prior(extra);
    let sigma = 0.4, acc = 0, tot = 0, accW = 0, totW = 0;
    const logLtrace: number[] = [], exchTrace: number[][] = [];
    const t0 = performance.now();
    while ((performance.now() - t0) / 1000 < WALL) {
      const x = (extra.get('gtr.exchangeabilities')!.value as number[]).slice();
      const e = Math.floor(rng() * x.length);
      const z = Math.sqrt(-2 * Math.log(rng())) * Math.cos(2 * Math.PI * rng());
      const xo = x[e]; const xn = xo * Math.exp(sigma * z); x[e] = xn;
      const proposed = new Map(extra); proposed.set('gtr.exchangeabilities', { kind: 'RealArray', value: x });
      const opLogHR = Math.log(xn) - Math.log(xo);
      const newLL = subLL(proposed), newPr = prior(proposed);
      tot++; totW++;
      if (Math.log(rng()) < opLogHR + (newLL - curLL) + (newPr - curPr)) { extra = proposed; curLL = newLL; curPr = newPr; acc++; accW++; }
      if (totW >= 200) { sigma *= Math.exp(0.5 * (accW / totW - 0.44)); accW = 0; totW = 0; }
      logLtrace.push(curLL); exchTrace.push((extra.get('gtr.exchangeabilities')!.value as number[]).slice());
    }
    return { moves: tot, wall: (performance.now() - t0) / 1000, acc, tot, logLtrace, exchTrace, tune: `σ→${sigma.toFixed(3)}` };
  }

  // ---- block-Gibbs: production operator (adaptive K) ------------------------
  function runBlock(): ArmResult {
    const rng = seededRNG(12345);
    let extra = term.sampleInitial!(rng, freshState());
    let curLL = subLL(extra), curPr = prior(extra);
    let acc = 0, tot = 0, accW = 0, totW = 0, lastK = K0;
    const logLtrace: number[] = [], exchTrace: number[][] = [];
    const t0 = performance.now();
    while ((performance.now() - t0) / 1000 < WALL) {
      const xo = extra.get('gtr.exchangeabilities')!.value as number[];
      const pr = exchOp.propose({ history, extra } as ChainState, rng);   // 2 internal E-steps
      const proposed = pr.proposed.extra; const opLogHR = pr.logHR;
      const xn = proposed.get('gtr.exchangeabilities')!.value as number[];
      lastK = 0; for (let i = 0; i < xn.length; i++) if (xn[i] !== xo[i]) lastK++;   // the operator's current K (changed components)
      const newLL = subLL(proposed), newPr = prior(proposed);            // 1 E-step
      tot++; totW++;
      if (Math.log(rng()) < opLogHR + (newLL - curLL) + (newPr - curPr)) { extra = proposed; curLL = newLL; curPr = newPr; acc++; accW++; }
      if (totW >= 200) { exchOp.adapt!({ acceptanceRate: accW / totW } as any); accW = 0; totW = 0; }
      logLtrace.push(curLL); exchTrace.push((extra.get('gtr.exchangeabilities')!.value as number[]).slice());
    }
    return { moves: tot, wall: (performance.now() - t0) / 1000, acc, tot, logLtrace, exchTrace, tune: `K=${lastK}` };
  }

  // ---- summarize: ESS of logL (direction) + median per-component exch ESS ----
  //   perMoveWalls: production seconds/move for each cost model (analytic, from the
  //   measured primitives) — ESS/sec = (essLL/moves) / perMoveWall, robust to the
  //   fact that the runs were paced by subLL not the production target eval.
  function summarize(label: string, R: ArmResult, perMoveWalls: { name: string; s: number }[]) {
    const burn = Math.floor(R.logLtrace.length * 0.15);
    const ll = R.logLtrace.slice(burn);
    const essLL = effectiveSampleSize(ll);
    const ex = R.exchTrace.slice(burn);
    const comps: number[] = [];
    for (let c = 0; c < numExch; c++) {
      const col = ex.map(v => { let s = 0; for (const t of v) s += t; return v[c] / s; });   // simplex-projected (drop scale nuisance)
      comps.push(effectiveSampleSize(col));
    }
    const medComp = median(comps);
    const accPct = (100 * R.acc / R.tot).toFixed(1);
    const essPerMove = essLL / R.moves;
    console.log(`${label}`);
    console.log(`  moves ${R.moves}  accept ${accPct}%  ${R.tune}`);
    console.log(`  ESS(logL) ${essLL.toFixed(0)}   ESS(logL)/move ${essPerMove.toFixed(4)} (proposal efficiency)   median per-component exch-ESS ${medComp.toFixed(0)}`);
    const perSec: Record<string, number> = {};
    for (const pm of perMoveWalls) { const v = essPerMove / pm.s; perSec[pm.name] = v; console.log(`  → ESS(logL)/sec [${pm.name}]  ${v.toFixed(2)}   (${(pm.s * 1000).toFixed(1)} ms/move)`); }
    console.log('');
    return { essLL, essPerMove, medComp, accPct, perSec };
  }

  console.log('running baseline (single-component log-Gaussian) ...');
  const B = runBaseline();
  console.log('running block-Gibbs (production operator, adaptive K) ...');
  const G = runBlock();

  console.log('\n========================= RESULTS =========================\n');
  const sB = summarize('BASELINE — single-component log-Gaussian', B, [{ name: 'prod', s: tTarget }]);
  const sG = summarize('BLOCK-GIBBS — Holmes-Rubin data-informed', G, [
    { name: 'un-cached', s: 2 * tE + tTarget },
    { name: 'cached', s: tE + tTarget },
  ]);

  const baseSec = sB.perSec['prod'];
  const winUncached = sG.perSec['un-cached'] / baseSec;
  const winCached = sG.perSec['cached'] / baseSec;
  const winPerMove = sG.essPerMove / sB.essPerMove;
  console.log('========================= VERDICT =========================');
  console.log(`proposal efficiency (ESS/move, hardware-free):  block ${winPerMove.toFixed(2)}× baseline`);
  console.log(`production ESS(logL)/sec vs baseline:           un-cached ${winUncached.toFixed(2)}×   cached ${winCached.toFixed(2)}×`);
  if (winUncached >= 1) console.log('⇒ block ALREADY wins on wall as-is — ship; the E-step cache is upside, not required.');
  else if (winCached >= 1) console.log('⇒ block loses un-cached but WINS once cached ⇒ the current-state E-step cache (TS, ~free: 2→1 E-steps/move) is the unlock; THEN consider WASM.');
  else console.log('⇒ block loses even cached on this family ⇒ HR not worth optimizing here; re-examine block-size / target before any WASM.');
})();
