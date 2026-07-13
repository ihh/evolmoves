/**
 * SURROGATE-MISS FINDER: over EVERY bali-phy accepted SPR move, how well would reattachMTM's carried-logSub
 * surrogate rank the edge bali-phy actually moved to?  Finds the moves bali-phy makes that WE would rarely
 * propose (high surrRank / low surrProb) — the diagnostic cases for the topology-mixing gap.  Cheap: only the
 * surrogate (`scoreCarriedEdgeSub`) is scored, not the expensive true marginal (that's for the frozen fixtures).
 *
 * Per move (prune chosen = the MAX-candidate reachable prune, matching gen-attach-fixture.ts):
 *   surrRank  rank of the accepted edge among candidates under exp(β·carried-logSub)  (0 = our top pick)
 *   surrProb  our forward selection prob of the accepted edge  (softmax at β)
 *   fullRank  (optional, --full) rank under the FULL Felsenstein logL of the carried regraft — what BALI-PHY
 *             selects by (its candidate score); lets us separate "surrogate is a bad ranker" from "the move is
 *             genuinely low-likelihood (accepted stochastically)".
 * Emits a per-move TSV + a rank histogram + the list of MISS moves (surrRank ≥ 2) to stdout / --out.
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/surrogate-miss-finder.ts <dumpDir> [beta] [--full] [--out tsv]
 */
import * as fs from 'fs';
import { parseTreeAndMSA, History } from '../history';
import { pruneGraftAlignForward, makeTKFLogLikelihoodComponents } from '../mcmc';
import { proposeAttachmentPoint, enumerateAttachmentCandidates, neighboursOf, scoreCarriedEdgeSub, selectionLogQ } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, GetTreeNodes, parseBranch, degree, makeBranchKey } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { seededRNG } from '../rng';

const DIR = process.argv[2] ?? '/tmp/bp-spr-globins';
const BETA = Number(process.argv[3] ?? 0.1);
const FULL = process.argv.includes('--full');
const OUT = process.argv[process.argv.indexOf('--out') + 1];
const BUDGET = 60000;

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const dc = (c: string) => decodeResidue(c, ext, 'lenient');
const comps = makeTKFLogLikelihoodComponents(params);

const parseFasta = (p: string): Map<string, string> => { const rows = new Map<string, string>(); let nm = ''; let buf: string[] = [];
  const flush = () => { if (nm) rows.set(nm, buf.join('')); };
  for (const l of fs.readFileSync(p, 'utf8').split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim(); buf = []; } else buf.push(l.trim()); } flush(); return rows; };
const load = (stem: string): History => { const nwk = fs.readFileSync(`${stem}.tree`, 'utf8').trim().replace(/'/g, '');
  return parseTreeAndMSA(nwk, parseFasta(`${stem}.fasta`), ext.alphabet, '-', dc).history; };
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

(async () => {
  const moves = fs.readdirSync(DIR).filter(f => /^move_\d+\.before\.tree$/.test(f)).map(f => Number(f.match(/\d+/)![0])).sort((a, b) => a - b);
  const rows: { idx: number; nCand: number; surrRank: number; surrProb: number; fullRank: number; dLL: number }[] = [];
  const lines: string[] = [`# ${DIR}: ${moves.length} bali-phy accepted SPR moves, surrogate β=${BETA}${FULL ? ', +full-logL rank' : ''}`,
    `# move\tnCand\tsurrRank\tsurrProb\t${FULL ? 'fullRank\tdLL' : ''}`];
  for (const N of moves) {
    let Ha: History, Hb: History;
    try { Ha = load(`${DIR}/move_${N}.before`); Hb = load(`${DIR}/move_${N}.after`); } catch { continue; }
    const bl = (a: Node, b: Node) => Ha.branchLength.get(makeBranchKey(a, b)) ?? NaN;
    const bipsHb = bips(Hb);
    // reachable prunes → pick MAX-candidate one
    const rng = seededRNG(99); const seen = new Map<string, any>();
    for (let t = 0; t < BUDGET; t++) { const ap = proposeAttachmentPoint(rng, Ha, false); if (!ap) continue; const key = `${ap.j},${ap.x},${ap.l},${ap.n}`; if (!seen.has(key)) seen.set(key, ap); }
    const rng2 = seededRNG(7); const reaching: any[] = [];
    for (const [, c] of seen) { const lLn = bl(c.l, c.n), lJx = bl(c.j, c.x);
      try { const bd = await pruneGraftAlignForward(rng2, c.i, c.j, c.x, c.l, c.n, Ha, 0.5 * (Number.isFinite(lLn) ? lLn : 0.1), Number.isFinite(lJx) ? lJx : 0.1, Infinity, params);
        if (bd.valid && sd(bips(bd.h_prime), bipsHb) === 0) reaching.push(c); } catch { /* skip */ } }
    if (!reaching.length) { lines.push(`# ${N}\tNA\t-\t-\t${FULL ? '-\t-' : ''}`); continue; }
    const nCandOf = (c: any) => enumerateAttachmentCandidates(Ha.tree, c.j, c.x, neighboursOf(c.j, Ha.tree), false).length;
    const correct = reaching.reduce((b, c) => nCandOf(c) > nCandOf(b) ? c : b, reaching[0]);
    const cands = enumerateAttachmentCandidates(Ha.tree, correct.j, correct.x, neighboursOf(correct.j, Ha.tree), false);
    const correctKey = makeBranchKey(correct.l, correct.n);
    const ci = cands.findIndex(c => c.targetBranch === correctKey);
    const surr = await Promise.all(cands.map(c => scoreCarriedEdgeSub(params, Ha, correct.j, correct.x, c.i, c.l, c.n, c.targetBranch)));
    const logW = surr.map(s => Number.isFinite(s) ? BETA * (s as number) : -Infinity);
    const finite = logW.map((v, i) => ({ v, i })).filter(o => Number.isFinite(o.v)).sort((a, b) => b.v - a.v);
    const surrRank = finite.findIndex(o => o.i === ci);
    const surrProb = ci >= 0 ? Math.exp(selectionLogQ(logW, ci)) : 0;
    // full logL rank (what bali-phy selects by): the carried regraft's full substitution logL per edge.
    let fullRank = -1, dLL = NaN;
    if (FULL) {
      const subBefore = comps(Ha).logSub;
      const full: number[] = [];
      for (const c of cands) {
        const lLn = bl(c.l, c.n), lJx = bl(correct.j, correct.x);
        try { const bd = await pruneGraftAlignForward(seededRNG(31), c.i, correct.j, correct.x, c.l, c.n, Ha, 0.5 * (Number.isFinite(lLn) ? lLn : 0.1), Number.isFinite(lJx) ? lJx : 0.1, Infinity, params);
          full.push(bd.valid && Number.isFinite(bd.logLHPrime) ? bd.logLHPrime : -1e9); } catch { full.push(-1e9); }
      }
      const ff = full.map((v, i) => ({ v, i })).filter(o => o.v > -1e8).sort((a, b) => b.v - a.v);
      fullRank = ff.findIndex(o => o.i === ci);
      dLL = ci >= 0 && full[ci] > -1e8 ? full[ci] - subBefore : NaN;
    }
    rows.push({ idx: N, nCand: finite.length, surrRank, surrProb, fullRank, dLL });
    lines.push(`# ${N}\t${finite.length}\t${surrRank}\t${surrProb.toFixed(3)}\t${FULL ? `${fullRank}\t${dLL.toFixed(2)}` : ''}`);
  }
  // histogram + miss list
  const disc = rows.filter(r => r.nCand >= 3);
  const hist = new Map<number, number>(); for (const r of disc) hist.set(Math.min(r.surrRank, 5), (hist.get(Math.min(r.surrRank, 5)) ?? 0) + 1);
  const miss = disc.filter(r => r.surrRank >= 2).sort((a, b) => b.surrRank - a.surrRank);
  lines.push(``, `## discriminating moves (≥3 candidates): ${disc.length}/${rows.length}`);
  lines.push(`## surrRank histogram (0=our top pick, 5+=deep miss): ${[0, 1, 2, 3, 4, 5].map(r => `${r === 5 ? '5+' : r}:${hist.get(r) ?? 0}`).join('  ')}`);
  lines.push(`## surrProb median: ${(() => { const s = disc.map(r => r.surrProb).sort((a, b) => a - b); return s.length ? s[s.length >> 1].toFixed(3) : 'NA'; })()}`);
  lines.push(`## MISS moves (surrRank≥2, we'd rarely propose): ${miss.map(m => `${m.idx}(rank${m.surrRank}/${m.nCand}${FULL ? `,fullRank${m.fullRank},dLL${m.dLL.toFixed(0)}` : ''})`).join(' ') || 'none'}`);
  const text = lines.join('\n');
  console.log(text);
  if (OUT) { fs.writeFileSync(OUT, text); console.error(`→ ${OUT}`); }
})().catch(e => { console.error(e); process.exit(1); });
