/**
 * Cheap scan: for each bali-phy accepted SPR move, report the prune's #candidate edges + RF, so we can
 * pick discriminating moves (many candidates) for the frozen fixtures.  No dense grid — just reachability.
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/scan-attach-moves.ts <dumpDir>
 */
import * as fs from 'fs';
import { parseTreeAndMSA, History } from '../history';
import { pruneGraftAlignForward } from '../mcmc';
import { proposeAttachmentPoint, enumerateAttachmentCandidates, neighboursOf } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, GetTreeNodes, parseBranch, degree, makeBranchKey } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { seededRNG } from '../rng';

const DIR = process.argv[2] ?? '/tmp/bp-spr-globins';
const BUDGET = Number(process.argv[3] ?? 15000);   // proposeAttachmentPoint tries per move (reachability search)
const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');
const parseFasta = (p: string): Map<string, string> => { const rows = new Map<string, string>(); let nm = ''; let buf: string[] = [];
  const flush = () => { if (nm) rows.set(nm, buf.join('')); };
  for (const l of fs.readFileSync(p, 'utf8').split('\n')) { if (l.startsWith('>')) { flush(); nm = l.slice(1).trim(); buf = []; } else buf.push(l.trim()); } flush(); return rows; };
const load = (stem: string): History => { const nwk = fs.readFileSync(`${stem}.tree`, 'utf8').trim().replace(/'/g, '');
  return parseTreeAndMSA(nwk, parseFasta(`${stem}.fasta`), ext.alphabet, '-', decodeChar).history; };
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
  const ntax = (() => { const h = load(`${DIR}/move_${moves[0]}.before`); return [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) <= 1).length; })();
  console.log(`# ${DIR}: ${moves.length} moves, ${ntax} taxa`);
  console.log(`# move\tRF\treach\t#candEdges\tcorrect(l,n)`);
  const good: { idx: number; nc: number }[] = [];
  for (const N of moves) {
    let Ha: History, Hb: History;
    try { Ha = load(`${DIR}/move_${N}.before`); Hb = load(`${DIR}/move_${N}.after`); } catch { continue; }
    const bl = (a: Node, b: Node) => Ha.branchLength.get(makeBranchKey(a, b)) ?? NaN;
    const bipsHb = bips(Hb); const rf0 = sd(bips(Ha), bipsHb);
    const rng = seededRNG(99); const seen = new Map<string, any>();
    for (let t = 0; t < BUDGET; t++) { const ap = proposeAttachmentPoint(rng, Ha, false); if (!ap) continue; const key = `${ap.j},${ap.x},${ap.l},${ap.n}`; if (!seen.has(key)) seen.set(key, ap); }
    const rng2 = seededRNG(7); let correct: any = null;
    for (const [, c] of seen) { const lLn = bl(c.l, c.n), lJx = bl(c.j, c.x);
      try { const bd = await pruneGraftAlignForward(rng2, c.i, c.j, c.x, c.l, c.n, Ha, 0.5 * (Number.isFinite(lLn) ? lLn : 0.1), Number.isFinite(lJx) ? lJx : 0.1, Infinity, params);
        if (bd.valid && sd(bips(bd.h_prime), bipsHb) === 0) { correct = c; break; } } catch { /* skip */ } }
    if (!correct) { console.log(`# ${N}\t${rf0}\tNO\t-\t-`); continue; }
    const nc = enumerateAttachmentCandidates(Ha.tree, correct.j, correct.x, neighboursOf(correct.j, Ha.tree), false).length;
    console.log(`# ${N}\t${rf0}\tYES\t${nc}\t${correct.l},${correct.n}`);
    good.push({ idx: N, nc });
  }
  good.sort((a, b) => b.nc - a.nc);
  console.log(`\n## reachable moves by #candEdges (desc): ${good.slice(0, 12).map(g => `${g.idx}(${g.nc})`).join(' ')}`);
})().catch(e => { console.error(e); process.exit(1); });
