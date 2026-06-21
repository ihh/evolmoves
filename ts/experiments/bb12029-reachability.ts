/**
 * BB12029 diagnosis — REACHABILITY of bali-phy's real SPR moves by OUR move.
 *
 * For each dumped bali-phy single-SPR move (before/after FULL histories, loaded with
 * NO reconstruction — see bb12029-targetgap.ts), we:
 *   1. load H_a = before, H_b = after; compute the target gap Δ = logL(H_b) − logL(H_a)
 *      under OUR model (the "fixed-alignment" gap; H_b at bali-phy's own alignment).
 *   2. find the SPR (i,j,x,l,n) on H_a whose h' topology == H_b's (our parameterisation).
 *   3. run OUR actual forward kernel `pruneGraftAlignForward` from H_a toward that
 *      topology, over many proposal draws (uniform offset × {inherited, Exp} pendant),
 *      and record:
 *        - logL(h') : the target OUR move reaches (with OUR resampled alignment), vs
 *          logL(H_b) (bali-phy's) and logL(H_a).  Does our realignment reach the good
 *          after-alignment, or only a worse one?
 *        - realized single-try logHR = W − W̃ (the EXACT reattach weight, mcmc-runner
 *          :1590-1593): does the move accept?
 *
 * This separates the proposal sub-mechanisms WITHOUT any independent equilibration:
 *   (a) logL(h') ≈ logL(H_b)  AND  logHR ≥ 0   → move SHOULD accept; if the real chain
 *       doesn't, the deficit is proposal FREQUENCY (attachment never selected).
 *   (b) logL(h') ≈ logL(H_b)  AND  logHR ≪ 0   → HASTINGS/weight deficit.
 *   (c) logL(h') ≪ logL(H_b)                    → REALIGNMENT-localization deficit
 *       (our move's DP can't reach the after-topology's good alignment from H_a).
 *
 * Full envelope (bandWidth=Infinity) per the no-band rule.  DIAGNOSIS ONLY.
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/bb12029-reachability.ts [dir] [N] [maxMoves]
 */
import * as fs from 'fs';
import { parseTreeAndMSA, History } from '../history';
import { makeTKFLogLikelihood, pruneGraftAlignForward } from '../mcmc';
import { proposeAttachmentPoint } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, makeBranchKey, GetTreeNodes, parseBranch, degree } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { seededRNG } from '../rng';

const DIR = process.argv[2] ?? '/home/yam/baliphy/exp/spr-moves-v3';
const NDRAWS = Number(process.argv[3] ?? 200);
const MAXMOVES = Number(process.argv[4] ?? 50);

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');
const logTarget = makeTKFLogLikelihood(params);
const priorOf = (_h: History) => 0; // Mode-1: no prior terms; cancels in W − W̃ anyway.

function parseFasta(path: string): Map<string, string> {
    const rows = new Map<string, string>(); let name = ''; let buf: string[] = [];
    const flush = () => { if (name) rows.set(name, buf.join('')); };
    for (const line of fs.readFileSync(path, 'utf8').split('\n')) {
        if (line.startsWith('>')) { flush(); name = line.slice(1).trim(); buf = []; }
        else buf.push(line.trim());
    }
    flush(); return rows;
}
function loadHistory(stem: string): History {
    const newick = fs.readFileSync(`${stem}.tree`, 'utf8').trim().replace(/'/g, '');
    const { history } = parseTreeAndMSA(newick, parseFasta(`${stem}.fasta`), ext.alphabet, '-', decodeChar);
    return history;
}
function bipartitions(h: History): Set<string> {
    const leafSet = new Set<number>();
    for (const n of GetTreeNodes(h.tree)) if (degree(n, h.tree) <= 1) leafSet.add(n);
    const name = (n: number) => h.nodeName!.nodeToName.get(n) ?? String(n);
    const reach = (start: number, blocked: number): Set<number> => {
        const out = new Set<number>(); const seen = new Set<number>([blocked]); const stk = [start];
        while (stk.length) {
            const v = stk.pop()!; if (seen.has(v)) continue; seen.add(v);
            if (leafSet.has(v)) out.add(v);
            for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === v && !seen.has(b)) stk.push(b); if (b === v && !seen.has(a)) stk.push(a); }
        }
        return out;
    };
    const bips = new Set<string>();
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const la = [...reach(a, b)].map(name).sort(); const lb = [...reach(b, a)].map(name).sort();
        if (la.length < 2 || lb.length < 2) continue;
        const sa = la.join(','), sb = lb.join(',');
        bips.add(sa < sb ? `${sa}|${sb}` : `${sb}|${sa}`);
    }
    return bips;
}
const symDiff = (x: Set<string>, y: Set<string>): number => {
    let d = 0; for (const e of x) if (!y.has(e)) d++; for (const e of y) if (!x.has(e)) d++; return d;
};

// Find the SPR (i,j,x,l,n) on H_a whose forward image has the target topology.
async function findSpr(Ha: History, bipsTarget: Set<string>):
    Promise<{ i: Node; j: Node; x: Node; l: Node; n: Node; k: Node; distinct: number; minSD: number } | null> {
    const rng = seededRNG(99); const seen = new Set<string>();
    let minSD = Infinity;
    const blOf = (a: Node, b: Node): number => { for (const bk of Ha.tree) { const [u, v] = parseBranch(bk); if ((u === a && v === b) || (u === b && v === a)) return Ha.branchLength.get(bk)!; } return 0.1; };
    for (let t = 0; t < 40000; t++) {
        const ap = proposeAttachmentPoint(rng, Ha, false);
        if (!ap) continue;
        const key = `${ap.j},${ap.x},${ap.l},${ap.n}`;
        if (seen.has(key)) continue; seen.add(key);
        try {
            // REALISTIC search lengths (mid offset, inherited pendant). Fixed 0.1/0.1
            // triggers a triad-matrix NaN edge-case for short-branch protein data, which
            // would make valid candidates THROW and be wrongly skipped (corrupting the search).
            const lLn = blOf(ap.l, ap.n), lJx = blOf(ap.j, ap.x);
            const bd = await pruneGraftAlignForward(rng, ap.i, ap.j, ap.x, ap.l, ap.n, Ha, 0.5 * lLn, lJx, Infinity, params);
            if (!bd.valid) continue;
            const sd = symDiff(bipartitions(bd.h_prime), bipsTarget);
            if (sd < minSD) minSD = sd;
            if (sd === 0)
                return { i: ap.i, j: ap.j, x: ap.x, l: ap.l, n: ap.n, k: ap.k, distinct: seen.size, minSD: 0 };
        } catch { /* skip */ }
    }
    return { i: -1, j: -1, x: -1, l: -1, n: -1, k: -1, distinct: seen.size, minSD } as any;
}

const lse = (a: number[]) => { if (!a.length) return -Infinity; const m = Math.max(...a); return m + Math.log(a.reduce((s, v) => s + Math.exp(v - m), 0)); };

(async () => {
    console.log(`# BB12029 reachability of bali-phy's real SPR moves by OUR pruneGraftAlign forward`);
    console.log(`# dir=${DIR}  draws/move=${NDRAWS}  full envelope`);
    console.log(`# columns: Δ=logL(Hb)−logL(Ha); bestL'(−Ha)=best logL(our h') reached, rel. to Ha; logHR stats; accept%`);
    console.log('');
    for (let N = 0; N < MAXMOVES; N++) {
        const base = `${DIR}/move_${N}`;
        const files = ['before.tree', 'before.fasta', 'after.tree', 'after.fasta'];
        if (!files.every(f => { try { return fs.statSync(`${base}.${f}`).size > 0; } catch { return false; } })) break;
        const Ha = loadHistory(`${base}.before`);
        const Hb = loadHistory(`${base}.after`);
        const lHa = await logTarget(Ha), lHb = await logTarget(Hb);
        const delta = lHb - lHa;
        const found = await findSpr(Ha, bipartitions(Hb));
        if (!found || found.minSD !== 0) {
            console.log(`move ${N}: Δ=${delta >= 0 ? '+' : ''}${delta.toFixed(1)}  [our SPR to this topology NOT FOUND — `
                + `tried ${found?.distinct ?? 0} distinct (j,x,l,n), closest RF=${found?.minSD ?? '?'}]`);
            continue;
        }
        const { i, j, x, l, n, k } = found;
        const lLn = Ha.branchLength.get(makeBranchKey(l, n))!;
        const lJx = Ha.branchLength.get(makeBranchKey(j, x))!;
        const lMerge = Ha.branchLength.get(makeBranchKey(i, j))! + Ha.branchLength.get(makeBranchKey(j, k))!;
        const bls = [...Ha.branchLength.values()];
        const pendRate = 1 / (bls.reduce((s, v) => s + v, 0) / bls.length);
        const expLog = (ell: number, rate: number) => Math.log(rate) - rate * ell;
        const logQTilde = expLog(lJx, pendRate) - Math.log(lMerge);

        const rng = seededRNG(20260620 + N);
        const hrs: number[] = []; const lprimes: number[] = [];
        let nValid = 0, nAcc = 0, bestHR = -Infinity, bestLp = -Infinity;
        // include one inherited-length draw (offset small) up front, then MC draws.
        for (let t = 0; t < NDRAWS; t++) {
            const u = t === 0 ? 0.5 : rng();
            const l_lm = u * lLn;
            const l_mx = t === 0 ? lJx : (-Math.log(rng()) / pendRate); // first draw inherited pendant
            let bd;
            try { bd = await pruneGraftAlignForward(rng, i, j, x, l, n, Ha, l_lm, l_mx, Infinity, params); }
            catch { continue; }
            if (!bd.valid || !Number.isFinite(bd.logLHPrime)) continue;
            const logQ = expLog(l_mx, pendRate) - Math.log(lLn);
            const W = (bd.logLHPrime - bd.logProbAlignFwd) + priorOf(bd.h_prime) + bd.destLiftSum - bd.logProbMidFwd - logQ;
            const WHome = (bd.logLHistory - bd.logProbAlignRev) + priorOf(Ha) + bd.srcLiftSum - bd.logProbMidRev - logQTilde;
            const hr = W - WHome;
            const lp = await logTarget(bd.h_prime); // the target our move actually reaches
            nValid++; hrs.push(hr); lprimes.push(lp);
            if (hr >= 0) nAcc++;
            if (hr > bestHR) bestHR = hr;
            if (lp > bestLp) bestLp = lp;
        }
        const accProb = hrs.reduce((s, d) => s + Math.min(1, Math.exp(d)), 0) / Math.max(1, hrs.length);
        const medHR = [...hrs].sort((a, b) => a - b)[Math.floor(hrs.length / 2)] ?? NaN;
        // marginal (K-sample alignment-marginal) logHR at the BEST single draw region: lse(W)-logK style not needed;
        // report median + best single + accept prob + the target our move reaches.
        console.log(
            `move ${N}: Δ=${delta >= 0 ? '+' : ''}${delta.toFixed(1)}`
            + `  bestL'(−Ha)=${(bestLp - lHa >= 0 ? '+' : '')}${(bestLp - lHa).toFixed(1)}  [Hb−Ha=${delta >= 0 ? '+' : ''}${delta.toFixed(1)}]`
            + `  logHR: med=${medHR.toFixed(1)} best=${bestHR.toFixed(1)}`
            + `  accept=${nAcc}/${nValid} (E[min1,e^hr]=${accProb.toExponential(1)})`,
        );
        void lse;
    }
})().catch((e) => { console.error(e); process.exit(1); });
