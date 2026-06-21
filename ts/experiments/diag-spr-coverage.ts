/**
 * DIAGNOSTIC: why can't our SPR reach bali-phy's after-topology for some moves?
 * For one move dir/index, enumerate proposeAttachmentPoint's full support (dedup
 * (j,x,l,n)), apply pruneGraftAlignForward to each, and classify: threw / invalid /
 * valid(+RF to Hb).  Reports whether the needed topology is MISSING from the support,
 * present-but-THROWS, present-but-INVALID, or present-and-valid (=> findSpr bug).
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/diag-spr-coverage.ts [N] [dir]
 */
import * as fs from 'fs';
import { parseTreeAndMSA, History } from '../history';
import { pruneGraftAlignForward } from '../mcmc';
import { proposeAttachmentPoint } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, GetTreeNodes, parseBranch, degree } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { seededRNG } from '../rng';

const N = Number(process.argv[2] ?? 2);
const DIR = process.argv[3] ?? '/home/yam/baliphy/exp/spr-moves-v3';
const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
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

(async () => {
    const Ha = load(`${DIR}/move_${N}.before`), Hb = load(`${DIR}/move_${N}.after`);
    const bipsHb = bips(Hb);
    const nm = (nd: Node) => Ha.nodeName!.nodeToName.get(nd) ?? `#${nd}`;
    console.log(`# move ${N}: RF(before,after)=${sd(bips(Ha), bipsHb)} (expect 2)`);
    const rng = seededRNG(99); const seen = new Map<string, { i: Node; j: Node; x: Node; k: Node; l: Node; n: Node }>();
    for (let t = 0; t < 60000; t++) {
        const ap = proposeAttachmentPoint(rng, Ha, false); if (!ap) continue;
        const key = `${ap.j},${ap.x},${ap.l},${ap.n}`;
        if (!seen.has(key)) seen.set(key, { i: ap.i, j: ap.j, x: ap.x, k: ap.k, l: ap.l, n: ap.n });
    }
    const bl = (a: Node, b: Node): number => { for (const bk of Ha.tree) { const [u, v] = parseBranch(bk); if ((u === a && v === b) || (u === b && v === a)) return Ha.branchLength.get(bk)!; } return NaN; };
    // REALISTIC lengths (what the move actually proposes): offset = mid of target edge
    // (l,n); pendant = inherited (j,x).  Compare to the fixed 0.1/0.1 the first pass used.
    const LENMODE = process.argv[4] ?? 'realistic'; // 'realistic' | 'tiny'
    let threw = 0, invalid = 0, valid = 0, minRF = Infinity; let best: any = null;
    const rng2 = seededRNG(7);
    const rfZeroCands: string[] = []; const threwMETJA: string[] = [];
    for (const [, c] of seen) {
        const lLn = bl(c.l, c.n), lJx = bl(c.j, c.x);
        const l_lm = LENMODE === 'tiny' ? 0.1 : 0.5 * (Number.isFinite(lLn) ? lLn : 0.1);
        const l_mx = LENMODE === 'tiny' ? 0.1 : (Number.isFinite(lJx) ? lJx : 0.1);
        try {
            const bd = await pruneGraftAlignForward(rng2, c.i, c.j, c.x, c.l, c.n, Ha, l_lm, l_mx, Infinity, params);
            if (!bd.valid) { invalid++; continue; }
            const rf = sd(bips(bd.h_prime), bipsHb);
            valid++;
            if (rf < minRF) { minRF = rf; best = { j: nm(c.j), x: nm(c.x), l: nm(c.l), n: nm(c.n), rf }; }
            if (rf === 0) rfZeroCands.push(`j=${nm(c.j)} x=${nm(c.x)} l=${nm(c.l)} n=${nm(c.n)}`);
        } catch (e) {
            threw++;
            if (nm(c.x) === 'SYFA_METJA') threwMETJA.push(`j=${nm(c.j)} x=${nm(c.x)} l=${nm(c.l)} n=${nm(c.n)} (l_lm=${l_lm.toFixed(3)},l_mx=${l_mx.toFixed(3)}): ${(e as Error).message.slice(0, 70)}`);
        }
    }
    console.log(`# LENMODE=${LENMODE}  support: ${seen.size} distinct (j,x,l,n);  valid=${valid} invalid=${invalid} threw=${threw}`);
    if (threwMETJA.length) console.log(`# METJA-prune candidates that THREW (${threwMETJA.length}):\n#   ${threwMETJA.slice(0, 6).join('\n#   ')}`);
    console.log(`# min RF(h', after) among valid = ${minRF};  best candidate = ${JSON.stringify(best)}`);
    console.log(`# candidates reaching after (RF=0): ${rfZeroCands.length}${rfZeroCands.length ? ' -> ' + rfZeroCands.slice(0, 3).join(' | ') : ''}`);
    // Does the support contain a prune of the leaf that bali-phy moved? Print the (j,x) pairs whose x is a leaf.
    const leafPrunes = [...seen.values()].filter(c => degree(c.x, Ha.tree) <= 1).map(c => `${nm(c.x)}@${nm(c.j)}`);
    console.log(`# distinct leaf-prune (x@j) in support: ${[...new Set(leafPrunes)].join(' ')}`);
})().catch(e => { console.error(e); process.exit(1); });
