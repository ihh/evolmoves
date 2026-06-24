// #173 freq-move probe: can a data-informed frequency proposal mix pi?
//
// pi enters the HR complete-data likelihood as the root freq (pi_i^{rootOcc_i})
// AND the substitution target (Q_ki=rho_ki pi_i => pi_i^{N_.i}, N_.i=sum_k N_ki),
// so the conjugate (rate-penalty-dropped) mean direction is
//    m_i ∝ a_pi + rootOcc_i [+ sum_k N_ki].
// The raw conjugate Dirichlet has total count ~1800 => over-concentrated (logHR
// ~-90, cannot reverse) AND its mean is biased (dropping the exit-rate penalty),
// so it accepts 0%.  This probe RESCALES the Dirichlet to a specified total count
// S (data-informed DIRECTION, controlled VARIANCE: aFwd = S * m), sweeping S to
// find a width that reverses+accepts, vs a diffuse logit log-Gaussian RW baseline.
//
// Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/diag-hr-freq-fix.ts [family=BB11002] [iters=300]
import * as fs from 'fs';
import { initialAlignmentPipeline } from '../fsa/pipeline';
import { isValidHistory, History } from '../history';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { StateSlot } from '../priors';
import { mersenneTwisterRNG, seededRNG } from '../rng';
import { Real } from '../mathutil';
import { holmesRubinEStepAuto } from '../wasm/holmes-rubin-wasm';
import { sampleDirichlet, logDirichletDensity, gtrParamsFromRateMatrix } from '../substmodels/gtr';

const FAMILY = process.argv[2] ?? 'BB11002';
const ITERS = Number(process.argv[3] ?? 300);
const BALIDIR = '/home/yam/bio-datasets/data/balibase/bali3/in';
const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const alph: string = lg.alphabet;
const code = new Map<string, number>(); alph.split('').forEach((c, i) => code.set(c, i));
const sub = denseRateMatrixFromJSON(lg);
const Qsub: Real[][] = sub.getMatrix().toArray() as Real[][];
const piArr: Real[] = sub.getEqmProbs();
const A = alph.length;
const aPi = 1;

const encode = (seq: string): number[] | null => { const out: number[] = []; for (const ch of seq.toLowerCase()) { if (ch === '-' || ch === '.') continue; const c = code.get(ch); if (c === undefined) continue; out.push(c); } return out.length ? out : null; };
function parseFasta(txt: string): Map<string, string> { const m = new Map<string, string>(); let nm = '', buf: string[] = []; const flush = () => { if (nm) m.set(nm, buf.join('')); }; for (const l of txt.split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim().split(/\s+/)[0]; buf = []; } else buf.push(l.trim()); } flush(); return m; }
const normal = (rng: () => number) => Math.sqrt(-2 * Math.log(Math.max(1e-300, rng()))) * Math.cos(2 * Math.PI * rng());

(async () => {
  const raw = parseFasta(fs.readFileSync(`${BALIDIR}/${FAMILY}`, 'utf8'));
  const sequences: number[][] = [], names: string[] = [];
  for (const [nm, s] of raw) { const e = encode(s); if (e) { sequences.push(e); names.push(nm); } }
  const res = initialAlignmentPipeline({ sequences, names, params: { lambda: 0.02, mu: 0.022, r: 0.6, Qsub, pi: piArr }, rng: mersenneTwisterRNG(7), gapFactor: 0.5, pairStrategy: 'full', aligner: 'viterbi-sl' });
  const history: History = res.history;
  if (!isValidHistory(history, { logger: () => {} })) throw new Error(`${FAMILY}: invalid history`);
  const seed = gtrParamsFromRateMatrix(sub);
  const base: TKF92Params = { sub, indel: { lambda: 0.02, mu: 0.022, r: 0.6 } };
  const eStep = (e: Map<string, StateSlot>) => holmesRubinEStepAuto(history, tkf92ParamsFromState(e, base).sub as any);
  const startExtra = () => new Map<string, StateSlot>([
    ['gtr.exchangeabilities', { kind: 'RealArray', value: [...seed.exchangeabilities] }],
    ['gtr.frequencies', { kind: 'RealArray', value: [...seed.frequencies] }],
    ['gtr.normalize', { kind: 'RealArray', value: [1] }],
  ]);

  // CORRECTED uniformization conditional (N_ij = endpoint-conditioned HR counts, NOT
  // Q_ij·T_i, so the targets do NOT cancel):
  //   α_x = a_pi + rootOcc_x + N_·x + π_x(M − G_x),  G_x=Σ_i T_i ρ_ix, M=Σ_i T_i Λ_i, ρ=Q/π.
  const corrAlpha = (st: { rootOcc: Real[]; Nij: Real[][]; Ti: Real[] }, Q: any, pi: Real[]): Real[] => {
    const G = new Array(A).fill(0); let M = 0;
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (j !== i) { const rho = (Q.get([i, j]) as number) / pi[j]; G[j] += st.Ti[i] * rho; M += st.Ti[i] * rho; }
    const al = new Array(A);
    for (let x = 0; x < A; x++) { let Nd = 0; for (let i = 0; i < A; i++) Nd += st.Nij[i][x]; al[x] = aPi + st.rootOcc[x] + Nd + pi[x] * (M - G[x]); }
    return al;
  };
  // dataFull=false: rescale the whole α to total concentration S (your "rescale as before").
  // dataFull=true:  keep data terms (a_pi+rootOcc+N) at full weight, anchor = S·π.
  const runUnifCorrect = (S: number, dataFull: boolean) => {
    const rng = seededRNG(20260623); let extra = startExtra();
    let subCur = tkf92ParamsFromState(extra, base).sub as any; let stCur = holmesRubinEStepAuto(history, subCur); let acc = 0;
    const aFwdOf = (st: any, Q: any, pi: Real[]): Real[] => {
      if (dataFull) { const al = new Array(A); for (let x = 0; x < A; x++) { let Nd = 0; for (let i = 0; i < A; i++) Nd += st.Nij[i][x]; al[x] = aPi + st.rootOcc[x] + Nd + S * pi[x]; } return al; }
      const al = corrAlpha(st, Q, pi); let z = 0; for (const a of al) z += a; return al.map(a => S * a / z);
    };
    for (let it = 0; it < ITERS; it++) {
      const piCur = extra.get('gtr.frequencies')!.value as Real[];
      const aF = aFwdOf(stCur, subCur.getMatrix(), piCur);
      const piNew = sampleDirichlet(aF, rng);
      const eNew = new Map(extra); eNew.set('gtr.frequencies', { kind: 'RealArray', value: piNew });
      const subNew = tkf92ParamsFromState(eNew, base).sub as any; const stNew = holmesRubinEStepAuto(history, subNew);
      const aR = aFwdOf(stNew, subNew.getMatrix(), piNew);
      const logHR = logDirichletDensity(piCur, aR) - logDirichletDensity(piNew, aF);
      if (Math.log(rng()) < logHR + (stNew.logL - stCur.logL)) { extra = eNew; subCur = subNew; stCur = stNew; acc++; }
    }
    return summary(extra, acc);
  };

  // BLOCK frequency move on the simplex: pick K components B, hold the rest fixed,
  // resample the within-block proportions q=(π_x/s)_{x∈B} ~ Dir(α_B) (α_B = corrected
  // pseudocounts for B, rescaled to total S), set π_x = s·q_x (block total s preserved).
  // s^{K-1} Jacobians cancel ⇒ logHR = logDir(q_cur|α_B') − logDir(q_new|α_B).  K<A
  // avoids the all-component LL sensitivity; sweep K for the throughput peak.
  const runFreqBlock = (K: number, S: number) => {
    const rng = seededRNG(20260623); let extra = startExtra();
    let subCur = tkf92ParamsFromState(extra, base).sub as any; let stCur = holmesRubinEStepAuto(history, subCur); let acc = 0;
    const blockAlpha = (st: any, Q: any, pi: Real[], B: number[]): Real[] => { const full = corrAlpha(st, Q, pi); let z = 0; for (const x of B) z += full[x]; return B.map(x => S * full[x] / z); };
    for (let it = 0; it < ITERS; it++) {
      const piCur = (extra.get('gtr.frequencies')!.value as Real[]).slice();
      const idx = [...Array(A).keys()]; for (let s = 0; s < K; s++) { const r = s + Math.floor(rng() * (A - s)); [idx[s], idx[r]] = [idx[r], idx[s]]; }
      const B = idx.slice(0, K);
      const sMass = B.reduce((a, x) => a + piCur[x], 0);
      const qCur = B.map(x => piCur[x] / sMass);
      const aF = blockAlpha(stCur, subCur.getMatrix(), piCur, B);
      const qNew = sampleDirichlet(aF, rng);
      const piNew = piCur.slice(); B.forEach((x, k) => piNew[x] = sMass * qNew[k]);
      const eNew = new Map(extra); eNew.set('gtr.frequencies', { kind: 'RealArray', value: piNew });
      const subNew = tkf92ParamsFromState(eNew, base).sub as any; const stNew = holmesRubinEStepAuto(history, subNew);
      const aR = blockAlpha(stNew, subNew.getMatrix(), piNew, B);
      const logHR = logDirichletDensity(qCur, aR) - logDirichletDensity(qNew, aF);
      if (Math.log(rng()) < logHR + (stNew.logL - stCur.logL)) { extra = eNew; subCur = subNew; stCur = stNew; acc++; }
    }
    return summary(extra, acc);
  };

  // data-informed pseudocounts; mode 'root' = a_pi+rootOcc, 'rootinc' = +incoming counts.
  const counts = (st: { rootOcc: Real[]; Nij: Real[][] }, mode: 'root' | 'rootinc'): Real[] => {
    const a = st.rootOcc.map(o => aPi + o);
    if (mode === 'rootinc') for (let i = 0; i < A; i++) { let inc = 0; for (let k = 0; k < A; k++) inc += st.Nij[k][i]; a[i] += inc; }
    return a;
  };
  const rescale = (a: Real[], S: number): Real[] => { if (!isFinite(S)) return a; let z = 0; for (const x of a) z += x; return a.map(x => S * x / z); };

  // data-informed independence sampler, Dirichlet(S * direction).
  const runDir = (mode: 'root' | 'rootinc', S: number) => {
    const rng = seededRNG(20260623); let extra = startExtra(); let cur = eStep(extra); let acc = 0;
    for (let it = 0; it < ITERS; it++) {
      const piCur = extra.get('gtr.frequencies')!.value as Real[];
      const aF = rescale(counts(cur, mode), S);
      const piNew = sampleDirichlet(aF, rng);
      const eNew = new Map(extra); eNew.set('gtr.frequencies', { kind: 'RealArray', value: piNew });
      const stNew = eStep(eNew);
      const aR = rescale(counts(stNew, mode), S);
      const logHR = logDirichletDensity(piCur, aR) - logDirichletDensity(piNew, aF);
      if (Math.log(rng()) < logHR + (stNew.logL - cur.logL)) { extra = eNew; cur = stNew; acc++; }
    }
    return summary(extra, acc);
  };

  // diffuse logit log-Gaussian RW baseline (the deleted simplex move) on pi.
  const runRW = (sigma: number) => {
    const rng = seededRNG(20260623); let extra = startExtra(); let cur = eStep(extra); let acc = 0;
    for (let it = 0; it < ITERS; it++) {
      const piCur = (extra.get('gtr.frequencies')!.value as Real[]).slice();
      const i = Math.floor(rng() * A); const s = sigma * normal(rng); const xi = piCur[i] * Math.exp(s);
      if (!(xi < 1)) continue;
      const g = (1 - xi) / (1 - piCur[i]); const piNew = piCur.map((x, j) => j === i ? xi : x * g);
      const eNew = new Map(extra); eNew.set('gtr.frequencies', { kind: 'RealArray', value: piNew });
      const stNew = eStep(eNew);
      const logHR = s + (A - 2) * (Math.log(1 - xi) - Math.log(1 - piCur[i]));
      if (Math.log(rng()) < logHR + (stNew.logL - cur.logL)) { extra = eNew; cur = stNew; acc++; }
    }
    return summary(extra, acc);
  };

  // Uniformization-style current-anchored data-informed move: per component,
  //   pi_j ~ Beta(a_pi + rootOcc_j + N_.j,  R_j),  R_j = N_.j (1-pi_j^cur)/pi_j^cur
  // (the hidden rejected-destination count), renormalised to the simplex.  Beta(a,b)
  // via Dirichlet([a,b]); approximate Hastings = product of marginal Beta densities
  // (renorm ≈ identity in the anchored regime).  Probes whether the anchoring works.
  const betaParams = (st: { rootOcc: Real[]; Nij: Real[][] }, piRef: Real[]): [Real[], Real[]] => {
    const al = new Array(A), be = new Array(A);
    for (let j = 0; j < A; j++) { let nIn = 0; for (let i = 0; i < A; i++) nIn += st.Nij[i][j]; const pj = Math.max(1e-9, piRef[j]); al[j] = aPi + st.rootOcc[j] + nIn; be[j] = Math.max(1e-9, nIn * (1 - pj) / pj); }
    return [al, be];
  };
  const betaLogPdf = (x: Real, a: Real, b: Real): Real => logDirichletDensity([Math.min(1 - 1e-12, Math.max(1e-12, x)), Math.min(1 - 1e-12, Math.max(1e-12, 1 - x))], [a, b]);
  const runUnif = () => {
    const rng = seededRNG(20260623); let extra = startExtra(); let cur = eStep(extra); let acc = 0;
    for (let it = 0; it < ITERS; it++) {
      const piCur = extra.get('gtr.frequencies')!.value as Real[];
      const [alF, beF] = betaParams(cur, piCur);
      const y = new Array(A); for (let j = 0; j < A; j++) y[j] = sampleDirichlet([alF[j], beF[j]], rng)[0];
      let zy = 0; for (const v of y) zy += v; const piNew = y.map(v => v / zy);
      const eNew = new Map(extra); eNew.set('gtr.frequencies', { kind: 'RealArray', value: piNew });
      const stNew = eStep(eNew);
      const [alR, beR] = betaParams(stNew, piNew);
      let logHR = 0; for (let j = 0; j < A; j++) logHR += betaLogPdf(piCur[j], alR[j], beR[j]) - betaLogPdf(piNew[j], alF[j], beF[j]);
      if (Math.log(rng()) < logHR + (stNew.logL - cur.logL)) { extra = eNew; cur = stNew; acc++; }
    }
    return summary(extra, acc);
  };

  // Current-anchored Dirichlet (the uniformization result with the arbitrary M
  // replaced by a chosen concentration S).  aFwd = S·π_cur  ('anchor'), or
  // aFwd = a_pi + rootOcc + S·π_cur  ('anchorRoot', keeping the surviving root drift).
  const runAnchor = (S: number, useRoot: boolean) => {
    const rng = seededRNG(20260623); let extra = startExtra(); let cur = eStep(extra); let acc = 0;
    const aFwdOf = (st: { rootOcc: Real[] }, pi: Real[]): Real[] => pi.map((p, x) => (useRoot ? aPi + st.rootOcc[x] : 0) + S * p);
    for (let it = 0; it < ITERS; it++) {
      const piCur = extra.get('gtr.frequencies')!.value as Real[];
      const aF = aFwdOf(cur, piCur);
      const piNew = sampleDirichlet(aF, rng);
      const eNew = new Map(extra); eNew.set('gtr.frequencies', { kind: 'RealArray', value: piNew });
      const stNew = eStep(eNew);
      const aR = aFwdOf(stNew, piNew);
      const logHR = logDirichletDensity(piCur, aR) - logDirichletDensity(piNew, aF);
      if (Math.log(rng()) < logHR + (stNew.logL - cur.logL)) { extra = eNew; cur = stNew; acc++; }
    }
    return summary(extra, acc);
  };

  function summary(extra: Map<string, StateSlot>, acc: number) {
    const last = extra.get('gtr.frequencies')!.value as Real[];
    let tv = 0, mx = 0; for (let i = 0; i < A; i++) { const d = Math.abs(last[i] - seed.frequencies[i]); tv += d; mx = Math.max(mx, d); } tv /= 2;
    return { accPct: (100 * acc / ITERS).toFixed(1), tv: tv.toFixed(4), mx: mx.toFixed(4) };
  }

  console.log(`# freq-move probe — ${FAMILY}: ${sequences.length} AA seqs, A=${A}, ${ITERS} moves/arm; raw conjugate Σα≈1800`);
  console.log(`# proposal                         accept%   TV(π,seed)   |π−seed|∞`);
  const row = (label: string, r: { accPct: string; tv: string; mx: string }) => console.log(`  ${label.padEnd(32)} ${r.accPct.padStart(6)}    ${r.tv.padStart(8)}    ${r.mx.padStart(8)}`);
  for (const K of [2, 4, 8, 12, 20]) row(`freq block K=${K}  S=40`, runFreqBlock(K, 40));
  for (const S of [10, 160]) row(`freq block K=4   S=${S}`, runFreqBlock(4, S));
  for (const sig of [0.2, 0.4]) row(`logit-RW σ=${sig}`, runRW(sig));
})();
