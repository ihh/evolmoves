/**
 * Branch-length-bottleneck diagnostic (#103) — production-faithful rewrite.
 *
 * Hypothesis (from the BAli-Phy comparison, [[baliphy-topology-mixing]]):
 * BB12029's topology freezes because our SPR/regraft grafts at a RANDOM split
 * (l_lm = u·l_ln, u~U(0,1); pendant l_mx inherited) → the proposed state's
 * likelihood craters → 0% acceptance.  BAli-Phy resamples branch lengths around
 * the regraft and mixes.  If branch lengths ARE the bottleneck, a proposed
 * neighbour should sit far below the frozen state H0 with the random split but
 * climb to within a few nats of H0 once its branch lengths are optimized.
 *
 * Why this is a REWRITE: the earlier leaf-only version was structurally invalid.
 * This codebase's Felsenstein (`computeFelsensteinMatrix`) only prunes over
 * internal nodes that are PRESENT in each MSA column, so internal-node presence
 * is part of the (tree-dependent) alignment — you cannot score a fixed leaf
 * alignment on a varying tree.  So we score REAL proposed histories built by the
 * production `pruneGraftAlignForward` (re-threaded alignment, internal nodes
 * present), exactly as the runner's prune-graft-align move does.
 *
 * Method:
 *   1. Load the frozen warm-init H0 via the production `parseStockholm` (so node
 *      ids / seqs / tree are mutually consistent).
 *   2. Draw N attachment points with the runner's own `proposeAttachmentPoint`,
 *      graft via `pruneGraftAlignForward` with the runner's random split →
 *      a valid proposed history h' and its likelihood at the random split.
 *   3. Coordinate-ascent ALL of h''s branch lengths on the full TKF92 likelihood
 *      (logIndel+logSub).  This is the MLE upper bound: if even MLE branch
 *      lengths leave h' far below H0, branch-length resampling cannot rescue it.
 *   4. Report Δ vs H0(optimized) for the random split vs the optimized split.
 *
 * Read: best Δoptimized ≈ 0 while best Δrandom ≪ 0  ⇒  branch lengths ARE the
 * bottleneck ⇒ build the in-proposal Gibbs-within-MH branch-length resample.
 *
 * Usage: npx tsx ts/experiments/branchlen-spr-diagnostic.ts [warm.stk] [N] [sweeps] [gssIters]
 */
import * as fs from 'fs';
import { parseStockholm, BuildMSA, History } from '../history';
import {
  makeTKFLogLikelihoodComponents, pruneGraftAlignForward,
} from '../mcmc';
import { proposeAttachmentPoint } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params, TKF92JointPairHMM, tkf92MarginalLengthLogProb } from '../tkf';
import { logPairAlignGapProb } from '../hmm';
import {
  BranchLengthMap, BranchKey, Node, makeBranchKey, parseBranch, GetTreeNodes, degree,
} from '../tree';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { seededRNG } from '../rng';
import { branchExpInner, memoParamsHash } from '../cache/felsenstein-cache';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';

const STK = process.argv[2] ?? '/tmp/bandtest/BB12029.warm.stk';
const NSAMP = Number(process.argv[3] ?? 10);
const SWEEPS = Number(process.argv[4] ?? 2);
const GSS_ITERS = Number(process.argv[5] ?? 10);

// Match the CLI defaults the warm-init was built with (evolmoves.ts:70-83).
const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = {
  sub: denseRateMatrixFromJSON(lg),
  indel: { lambda: 0.01, mu: 0.011, r: 0.5 },
};
const untempered: TKF92Params = { ...params, temperature: 1, temperatureSub: 1, temperatureIndel: 1 };
// Persistent exp(Q·ℓ) cache: coordinate-ascent varies ONE branch per eval, so
// the other ~20 branches' exponentials are cache hits (the ~20× speedup the
// fast-ll relies on).  Keyed by length, complete & node-id-free.
const expCache = branchExpInner(memoParamsHash(params.sub));

// CRITICAL: parse residues against the RATE MATRIX's OWN alphabet (lg.json:
// 'arndcqeghilkmfpstwyv', PAML order) — NOT a hand-typed 'ACDEFG…'.  The matrix
// mapping and the residue indices must share one ordering or residues are
// silently scrambled (cysteine indexed as arginine, etc.), inflating logSub by
// ~2230 nats vs the CLI.  This is exactly what the CLI does (json.alphabet).
const ALPHABET = (lg.alphabet as string).split('');
const ext = extendedObservedAlphabet(ALPHABET);
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');

/** Cache-aware replica of `makeTKFLogLikelihoodComponents` (mcmc.ts:870-904):
 *  same formula (logIndel over pairwise gap-probs − per-node marginal length;
 *  logSub via Felsenstein columns) but with the length-keyed exp cache so the
 *  inner optimizer loop is fast.  Validated bit-close against the ground-truth
 *  components on H0 before any optimization (see the assert below). */
function llComponents(h: History): { logIndel: number; logSub: number } {
  let logIndel = 0;
  for (const [branch, alignment] of h.pairwise) {
    const [m, n] = parseBranch(branch);
    const jointHMM = new TKF92JointPairHMM(untempered, h.branchLength.get(branch)!);
    logIndel += logPairAlignGapProb(jointHMM, alignment, h.seqLen.get(m)!, h.seqLen.get(n)!);
  }
  for (const node of GetTreeNodes(h.tree)) {
    const deg = degree(node, h.tree);
    if (deg <= 1) continue;
    logIndel -= (deg - 1) * tkf92MarginalLengthLogProb(h.seqLen.get(node)!, untempered.indel, 1);
  }
  const msa = BuildMSA(h);
  const nodes = Array.from(GetTreeNodes(h.tree));
  const rootNode = nodes[nodes.length - 1];
  const prefels = precomputeFelsensteinParams(untempered.sub, h.branchLength, h.tree, rootNode, expCache);
  let logSub = 0;
  for (const col of msa)
    logSub += ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, prefels, rootNode);
  return { logIndel, logSub };
}
// Optional iid Exp(rate) branch-length prior so the optimizer finds the POSTERIOR
// mode, not the unregularized MLE (which over-extends the l–m–n path toward the
// substitution saturation plateau — inflating the local-3 "free ℓ_ln" benefit).
// arg[6]: prior rate; 0 = MLE (no prior, the original behaviour); default 0.
const PRIOR_RATE = Number(process.argv[6] ?? 0);
function priorLogProb(h: History): number {
  if (!(PRIOR_RATE > 0)) return 0;
  let s = 0;
  for (const v of h.branchLength.values()) s += Math.log(PRIOR_RATE) - PRIOR_RATE * v;
  return s;
}
// The optimisation / scoring objective is the POSTERIOR (logL + log prior).
const ll = (h: History): number => { const c = llComponents(h); return c.logIndel + c.logSub + priorLogProb(h); };
const withBL = (h: History, bl: BranchLengthMap): History => ({ ...h, branchLength: bl });

/** 1D golden-section maximize. */
function gss(f: (x: number) => number, lo: number, hi: number, iters: number): number {
  const gr = (Math.sqrt(5) - 1) / 2;
  let a = lo, b = hi, c = b - gr * (b - a), d = a + gr * (b - a);
  let fc = f(c), fd = f(d);
  for (let i = 0; i < iters; i++) {
    if (fc > fd) { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = f(c); }
    else { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = f(d); }
  }
  return (a + b) / 2;
}

/** Coordinate-ascent a SUBSET of branch lengths (free) to maximize the full likelihood. */
function optimizeSubset(h: History, branches: BranchKey[], sweeps: number, iters: number): { ll: number; logSub: number; logIndel: number } {
  const bl = new Map(h.branchLength);
  for (let s = 0; s < sweeps; s++)
    for (const b of branches) {
      const x = gss((v) => { bl.set(b, v); return ll(withBL(h, bl)); }, 1e-4, 5, iters);
      bl.set(b, x);
    }
  const hOpt = withBL(h, bl);
  const c = llComponents(hOpt);
  // Report the POSTERIOR at the optimum (logL + prior), matching the objective.
  return { ll: c.logIndel + c.logSub + priorLogProb(hOpt), logSub: c.logSub, logIndel: c.logIndel };
}
const optimizeBL = (h: History) => optimizeSubset(h, [...h.tree], SWEEPS, GSS_ITERS);

/** OFFSET-ONLY: vary the split fraction of (eA,eB) at FIXED total ℓ_eA+ℓ_eB,
 *  all other branches fixed.  This is EXACTLY the reachable set of an offset-MTM
 *  (the current proposal already preserves the target-branch total). */
function optimizeOffset(h: History, eA: BranchKey, eB: BranchKey, iters: number): number {
  const bl = new Map(h.branchLength);
  const total = bl.get(eA)! + bl.get(eB)!;
  const f = gss((t) => { bl.set(eA, t * total); bl.set(eB, (1 - t) * total); return ll(withBL(h, bl)); }, 1e-3, 1 - 1e-3, iters);
  bl.set(eA, f * total); bl.set(eB, (1 - f) * total);
  return ll(withBL(h, bl));
}

/** OFFSET + PENDANT: alternate the fixed-total offset slice with a free pendant edge. */
function optimizeOffsetPendant(h: History, eA: BranchKey, eB: BranchKey, ePend: BranchKey, sweeps: number, iters: number): number {
  const bl = new Map(h.branchLength);
  const total = bl.get(eA)! + bl.get(eB)!;
  for (let s = 0; s < sweeps; s++) {
    const f = gss((t) => { bl.set(eA, t * total); bl.set(eB, (1 - t) * total); return ll(withBL(h, bl)); }, 1e-3, 1 - 1e-3, iters);
    bl.set(eA, f * total); bl.set(eB, (1 - f) * total);
    const p = gss((t) => { bl.set(ePend, t); return ll(withBL(h, bl)); }, 1e-4, 5, iters);
    bl.set(ePend, p);
  }
  return ll(withBL(h, bl));
}

/** The three edges incident to the regraft node m in h' (split eA,eB + pendant to x). */
function localEdges(h: History, m: Node, x: Node): { eA: BranchKey; eB: BranchKey; ePend: BranchKey } | null {
  const nbrs: Node[] = [];
  for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === m) nbrs.push(b); else if (b === m) nbrs.push(a); }
  if (nbrs.length !== 3 || !nbrs.includes(x)) return null;
  const others = nbrs.filter((nb) => nb !== x);
  if (others.length !== 2) return null;
  return { eA: makeBranchKey(m, others[0]), eB: makeBranchKey(m, others[1]), ePend: makeBranchKey(m, x) };
}

(async () => {
  const { history: H0 } = parseStockholm(fs.readFileSync(STK, 'utf8'), ext.alphabet, '-', decodeChar);

  // Sanity: my cache-aware fast-ll must match the ground-truth components on H0.
  const truth = makeTKFLogLikelihoodComponents(params)(H0);
  const mine = llComponents(H0);
  const drift = Math.abs((truth.logIndel + truth.logSub) - (mine.logIndel + mine.logSub));
  console.log(`# branch-length-bottleneck diagnostic — ${STK}`);
  console.log(`# fast-ll vs ground-truth components on H0: drift=${drift.toExponential(2)} ` +
    `(truth logL=${(truth.logIndel + truth.logSub).toFixed(2)}, indel=${truth.logIndel.toFixed(2)}, sub=${truth.logSub.toFixed(2)})`);
  if (drift > 1e-4) { console.error(`FATAL: fast-ll drifts from components by ${drift} — diagnostic invalid.`); process.exit(3); }

  const H0opt = optimizeBL(H0);
  const baseline = H0opt.ll;
  console.log(`# H0 frozen: logL=${(truth.logIndel + truth.logSub).toFixed(2)}   H0 optimized-bl: logL=${baseline.toFixed(2)} (indel ${H0opt.logIndel.toFixed(2)}, sub ${H0opt.logSub.toFixed(2)})`);
  console.log(`# Drawing ${NSAMP} real prune-graft-align proposals from H0 (full band). Δ = logL − H0(all-opt). Scopes:`);
  console.log(`#   rand   = runner's random split (l_lm=u·l_ln); offset = best u at FIXED l_ln total (== offset-MTM ceiling);`);
  console.log(`#   +pend  = offset + pendant l_mx;  local3 = l_lm,l_mn,l_mx free;  all = every branch (upper bound)\n`);
  console.log(`  ${'#'.padStart(3)}  ${'Δrand'.padStart(8)}  ${'Δoffset'.padStart(8)}  ${'Δ+pend'.padStart(8)}  ${'Δlocal3'.padStart(8)}  ${'Δall'.padStart(8)}`);

  const rng = seededRNG(20260617);
  const best = { rand: -Infinity, offset: -Infinity, pend: -Infinity, local3: -Infinity, all: -Infinity };
  let nValid = 0;
  for (let s = 0; s < NSAMP; s++) {
    process.stderr.write(`  ...proposal ${s + 1}/${NSAMP}\r`);
    const att = proposeAttachmentPoint(rng, H0, false);
    if (!att) continue;
    const { i, j, x, l, n, targetBranch } = att;
    const l_ln = H0.branchLength.get(targetBranch)!;
    const l_lm = rng() * l_ln;                                   // runner's random graft split
    const l_mx = H0.branchLength.get(makeBranchKey(j, x))!;      // pendant inherited
    let bd;
    try {
      bd = await pruneGraftAlignForward(rng, i, j, x, l, n, H0, l_lm, l_mx, Infinity, params);
    } catch { continue; }
    if (!bd.valid || !Number.isFinite(bd.logLHPrime)) continue;
    nValid++;
    const hp = bd.h_prime;
    const e = localEdges(hp, j, x);   // m === j (pruneGraftAlignForward reuses j as the regraft node)
    const rand = bd.logLHPrime + priorLogProb(hp);   // posterior, matching the optimized scopes
    let offset = NaN, pend = NaN, local3 = NaN;
    if (e) {
      offset = optimizeOffset(hp, e.eA, e.eB, GSS_ITERS);
      pend = optimizeOffsetPendant(hp, e.eA, e.eB, e.ePend, 2, GSS_ITERS);
      local3 = optimizeSubset(hp, [e.eA, e.eB, e.ePend], 2, GSS_ITERS).ll;
    }
    const all = optimizeSubset(hp, [...hp.tree], 1, 6).ll;       // cheap upper bound
    const d = (v: number) => v - baseline;
    best.rand = Math.max(best.rand, d(rand));
    if (e) { best.offset = Math.max(best.offset, d(offset)); best.pend = Math.max(best.pend, d(pend)); best.local3 = Math.max(best.local3, d(local3)); }
    best.all = Math.max(best.all, d(all));
    const fmt = (v: number) => (Number.isNaN(v) ? '   n/a' : d(v).toFixed(2)).padStart(8);
    console.log(`  ${String(s).padStart(3)}  ${fmt(rand)}  ${fmt(offset)}  ${fmt(pend)}  ${fmt(local3)}  ${fmt(all)}`);
  }
  console.log(`\n${nValid}/${NSAMP} proposals valid.  BEST neighbour Δ vs H0(all-opt):`);
  console.log(`  rand=${best.rand.toFixed(2)}  offset=${best.offset.toFixed(2)}  +pend=${best.pend.toFixed(2)}  local3=${best.local3.toFixed(2)}  all=${best.all.toFixed(2)}`);
  console.log(`(Δ ≥ 0 ⇒ that scope makes the best neighbour competitive-or-better than the frozen state.)`);
  const offsetRecovers = best.offset - best.rand;
  console.log(`\n=> Offset-MTM ceiling (best u, fixed total) recovers ${offsetRecovers.toFixed(1)} nats vs random, landing the best neighbour at Δ=${best.offset.toFixed(1)}.`);
  console.log(best.offset >= -2
    ? `   The OFFSET ALONE makes a favorable neighbour acceptable ⇒ offset-MTM (single-try, fixed-total) is the right scope.`
    : best.pend >= -2 || best.local3 >= -2
      ? `   Offset alone falls short but offset+pendant/local-3 reaches it ⇒ resample the local regraft edges, not just the offset.`
      : `   Even local-3 edges fall short ⇒ branch lengths necessary but not sufficient; pair with indel/alignment relief.`);
})().catch(e => { console.error('DIAG ERROR:', e); process.exit(2); });
