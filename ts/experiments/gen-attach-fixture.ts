/**
 * GOLD-STANDARD attachment-locus fixture generator (frozen, committed, ratchet substrate).
 *
 * Anchored on a REAL bali-phy accepted single-SPR move (before/after history pair from the instrumented
 * fork, $BALIPHY_SPR_DUMP_DIR / the committed dumps).  Bali-phy PROPOSED and ACCEPTED the move, so we KNOW
 * a good attachment exists and WHERE (the after-topology edge).  We build the TRUE attachment-locus
 * posterior for that prune and freeze it, so a cheap committed test can re-score any surrogate against it
 * forever (the ratchet: a mixing claim must beat the pinned numbers).
 *
 * TRUE posterior (per candidate edge (l,n)): densely sample the proposal coordinates
 *     split u  ×  pendant length l_mx  ×  midpoint-to-endpoint alignment  (the SampleMidpoint output)
 * and at each, score the EXACT pendant-alignment MARGINAL `deferredReattachWeightFromSplit(h_m,…)`
 * (= `logSumExp_{DISTINCT φ_mx} logTarget(H'(φ_mx))`, validated to 2.8e-14 by
 * `deferred-reattach-weight-gapped.test.ts`; NOT `logAlignMarginalFwd`, which is only getLogForward, a
 * component).  The midpoint alignment axis = the internal midpoint-sampling seed of
 * `pruneGraftAlignForward`; each distinct sampled midpoint gives a distinct `h_m` (m's column set may be
 * all-match-to-l or gapped) — `deferredWeightPrep` handles each correctly, so the fixture DIRECTLY probes
 * the all-match-midpoint surrogate assumption (mCols vs lCols is recorded per sample).
 *   truthEdge = logSumExp over all (u,l_mx,seed) samples of deferredWeight   (attachment mass on the edge,
 *                                                                              coordinate-proposal marginalised)
 * SURROGATE (what reattachMTM's likelihood-weighted policy actually selects by): `scoreCarriedEdgeSub`
 * (carried logSub at the geometric midpoint) — one number per edge.
 *
 * Emits a self-describing JSON fixture: per edge { surrogate, truthEdge, isCorrect, grid:[{u,l_mx,seed,
 * deferredWeight,mCols,lCols}] } + the correct-edge rank under truth vs surrogate.  The target likelihood
 * is trusted + stable, so the fixture is frozen and committed; the ratchet test re-scores cheaply.
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/gen-attach-fixture.ts <dumpDir> <moveIdx> <family> [out.json] [nSeeds]
 * Params: LG + indel λ=0.02 μ=0.021 r=0.5 (documented default; matches the surrogate-fidelity harness).
 */
import * as fs from 'fs';
import { parseTreeAndMSA, History, DeleteBranch, BuildMSA } from '../history';
import { pruneGraftAlignForward } from '../mcmc';
import { proposeAttachmentPoint, enumerateAttachmentCandidates, neighboursOf, scoreCarriedEdgeSub } from '../mcmc-runner';
import { deferredReattachWeightFromSplit } from '../reattach-marginal';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, GetTreeNodes, parseBranch, degree, makeBranchKey } from '../tree';
import { ColumnNodes } from '../msa';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { seededRNG } from '../rng';
import { logSumExp } from '../mathutil';

const DIR = process.argv[2] ?? '/tmp/bp-spr-globins';
const IDX = Number(process.argv[3] ?? 0);
const FAMILY = process.argv[4] ?? 'globins';
const OUT = process.argv[5];
const N_SEEDS = Number(process.argv[6] ?? 4);       // # distinct sampled midpoint alignments per (edge,u,l_mx)
const U_GRID = [0.15, 0.35, 0.5, 0.65, 0.85];        // split fraction along the target edge (m sits u·ℓ from l)
const T_FACS = [0.25, 0.5, 1.0, 2.0, 4.0];           // pendant length l_mx = factor × inherited (j,x) length

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');

function parseFasta(p: string): Map<string, string> {
  const rows = new Map<string, string>(); let nm = ''; let buf: string[] = [];
  const flush = () => { if (nm) rows.set(nm, buf.join('')); };
  for (const l of fs.readFileSync(p, 'utf8').split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim(); buf = []; } else buf.push(l.trim()); }
  flush(); return rows;
}
function load(stem: string): History {
  const nwk = fs.readFileSync(`${stem}.tree`, 'utf8').trim().replace(/'/g, '');
  return parseTreeAndMSA(nwk, parseFasta(`${stem}.fasta`), ext.alphabet, '-', decodeChar).history;
}
function bips(h: History): Set<string> {
  const leaf = new Set<number>(); for (const n of GetTreeNodes(h.tree)) if (degree(n, h.tree) <= 1) leaf.add(n);
  const nm = (n: number) => h.nodeName!.nodeToName.get(n) ?? String(n);
  const reach = (s: number, b: number): Set<number> => { const o = new Set<number>(); const seen = new Set<number>([b]); const st = [s];
    while (st.length) { const v = st.pop()!; if (seen.has(v)) continue; seen.add(v); if (leaf.has(v)) o.add(v);
      for (const bk of h.tree) { const [a, c] = parseBranch(bk); if (a === v && !seen.has(c)) st.push(c); if (c === v && !seen.has(a)) st.push(a); } } return o; };
  const out = new Set<string>();
  for (const bk of h.tree) { const [a, b] = parseBranch(bk); const la = [...reach(a, b)].map(nm).sort(), lb = [...reach(b, a)].map(nm).sort();
    if (la.length < 2 || lb.length < 2) continue; const sa = la.join(','), sb = lb.join(','); out.add(sa < sb ? `${sa}|${sb}` : `${sb}|${sa}`); }
  return out;
}
const sd = (x: Set<string>, y: Set<string>) => { let d = 0; for (const e of x) if (!y.has(e)) d++; for (const e of y) if (!x.has(e)) d++; return d; };
const rankOf = (arr: number[], idx: number) => arr.map((v, i) => ({ v, i })).filter(o => o.v > -1e8).sort((a, b) => b.v - a.v).findIndex(o => o.i === idx);

(async () => {
  const Ha = load(`${DIR}/move_${IDX}.before`), Hb = load(`${DIR}/move_${IDX}.after`);
  const bl = (a: Node, b: Node) => Ha.branchLength.get(makeBranchKey(a, b)) ?? NaN;
  const bipsHb = bips(Hb);
  const rf0 = sd(bips(Ha), bipsHb);
  console.log(`# ${FAMILY} move ${IDX} in ${DIR}: RF(before,after)=${rf0} (expect 2)`);

  // Find the prune (j,x) + correct edge (l,n) whose regraft reaches the after-topology.
  const rng = seededRNG(99); const seen = new Map<string, any>();
  for (let t = 0; t < 60000; t++) { const ap = proposeAttachmentPoint(rng, Ha, false); if (!ap) continue; const key = `${ap.j},${ap.x},${ap.l},${ap.n}`; if (!seen.has(key)) seen.set(key, ap); }
  // Collect ALL (j,x,l,n) whose regraft reaches the after-topology, then pick the prune (j,x) with the
  // MOST candidate edges — an SPR move is realizable from either end; the low-candidate (cherry) end is
  // non-discriminating, so prefer the free end.
  const rng2 = seededRNG(7); const reaching: any[] = [];
  for (const [, c] of seen) { const lLn = bl(c.l, c.n), lJx = bl(c.j, c.x);
    try { const bd = await pruneGraftAlignForward(rng2, c.i, c.j, c.x, c.l, c.n, Ha, 0.5 * (Number.isFinite(lLn) ? lLn : 0.1), Number.isFinite(lJx) ? lJx : 0.1, Infinity, params);
      if (bd.valid && sd(bips(bd.h_prime), bipsHb) === 0) reaching.push(c); } catch { /* skip */ } }
  if (reaching.length === 0) { console.log(`# NO EvolMoves attachment reaches the after-topology (reachability failure) — skip`); process.exit(2); }
  const nCandOf = (c: any) => enumerateAttachmentCandidates(Ha.tree, c.j, c.x, neighboursOf(c.j, Ha.tree), false).length;
  const correct = reaching.reduce((best, c) => nCandOf(c) > nCandOf(best) ? c : best, reaching[0]);

  const j = correct.j, x = correct.x;
  const cands = enumerateAttachmentCandidates(Ha.tree, j, x, neighboursOf(j, Ha.tree), false);
  const correctKey = makeBranchKey(correct.l, correct.n);
  const pend0 = Number.isFinite(bl(j, x)) ? bl(j, x) : 0.1;
  console.log(`# prune j=${j} x=${x} (${Ha.nodeName!.nodeToName.get(x)})  #candidateEdges=${cands.length}  correct=(${correct.l},${correct.n})  grid=${U_GRID.length}u×${T_FACS.length}l_mx×${N_SEEDS}seeds`);

  // maxProposalSeqLen cap: must exceed the longest sequence or every proposal is rejected (SYFA is ~485
  // residues, so the globins-era 500 cap binds).  Never binds for short families ⇒ byte-identical there.
  let maxLeafLen = 0; for (const [, s] of Ha.seqs) maxLeafLen = Math.max(maxLeafLen, s.length);
  const PROPOSAL_CAP = Math.max(600, 3 * maxLeafLen);
  console.log(`# maxLeafLen=${maxLeafLen}  maxProposalSeqLen cap=${PROPOSAL_CAP}`);

  const surr: number[] = [], truth: number[] = []; const edges: any[] = [];
  for (const c of cands) {
    const s = await scoreCarriedEdgeSub(params, Ha, j, x, c.i, c.l, c.n, c.targetBranch);
    surr.push(Number.isFinite(s) ? (s as number) : -1e9);
    const edgeLen = Number.isFinite(bl(c.l, c.n)) ? bl(c.l, c.n) : 0.1;
    const lCols = Ha.seqLen.get(c.l) ?? -1;
    const grid: any[] = []; const gridVals: number[] = [];
    for (const u of U_GRID) for (const tf of T_FACS) {
      const l_mx = tf * pend0;
      for (let s2 = 0; s2 < N_SEEDS; s2++) {
        try {
          const bd = await pruneGraftAlignForward(seededRNG(4000 + s2 * 97), c.i, j, x, c.l, c.n, Ha, u * edgeLen, l_mx, Infinity, params, PROPOSAL_CAP);
          if (!bd.valid) continue;
          const [h_m, hx] = DeleteBranch(j, x, bd.h_prime);   // m = j
          let mCols = 0; for (const col of BuildMSA(h_m)) if (ColumnNodes(col).has(j)) mCols++;
          const dw = await deferredReattachWeightFromSplit(h_m, hx, j, x, l_mx, params);
          if (!Number.isFinite(dw.deferredWeight)) continue;
          grid.push({ u, l_mx, seed: 4000 + s2 * 97, deferredWeight: dw.deferredWeight, mCols, lCols });
          gridVals.push(dw.deferredWeight);
        } catch { /* skip degenerate coordinate */ }
      }
    }
    truth.push(gridVals.length ? logSumExp(gridVals) : -1e9);
    edges.push({ edge: `${c.l},${c.n}`, l: c.l, n: c.n, isCorrect: c.targetBranch === correctKey, surrogate: surr[surr.length - 1], truthEdge: truth[truth.length - 1], lCols, grid });
  }

  const ci = cands.findIndex(c => c.targetBranch === correctKey);
  const nE = cands.filter((_, i) => surr[i] > -1e8 && truth[i] > -1e8).length;
  const truthRank = rankOf(truth, ci), surrRank = rankOf(surr, ci);
  const gapped = edges.flatMap(e => e.grid).filter((g: any) => g.mCols !== g.lCols).length;
  const total = edges.flatMap(e => e.grid).length;
  console.log(`# correct-edge rank: TRUTH ${truthRank}/${nE}   SURROGATE ${surrRank}/${nE}   (0 = top pick)`);
  console.log(`# midpoint alignments: ${gapped}/${total} sampled midpoints were GAPPED (m cols ≠ l cols) — the rest all-match`);

  const fixture = {
    name: `${FAMILY}-${IDX}`, family: FAMILY, dumpDir: DIR, moveIdx: IDX, rf: rf0,
    model: 'LG', indel: params.indel, uGrid: U_GRID, tFacs: T_FACS, nSeeds: N_SEEDS,
    prune: { j, x, xName: Ha.nodeName!.nodeToName.get(x) }, correctEdge: `${correct.l},${correct.n}`,
    nEdges: nE, truthRank, surrRank, edges,
  };
  if (OUT) { fs.writeFileSync(OUT, JSON.stringify(fixture)); console.error(`fixture → ${OUT} (${edges.length} edges, ${total} coordinate samples)`); }
})().catch(e => { console.error(e); process.exit(1); });
