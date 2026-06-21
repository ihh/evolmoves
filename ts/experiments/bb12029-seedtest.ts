/**
 * BB12029 diagnosis — does our REAL topology move (uniform attachment selection)
 * accept when seeded at bali-phy's actual before-history, vs at our own equilibrium?
 *
 * Resolves the apparent inconsistency between:
 *   - the earlier 0%-topology-acceptance probe, seeded at OUR equilibrium T0
 *     (bb12029-eq.stk, logL≈−12800), and
 *   - the per-SPR reachability test (9.6% accept), which (a) hand-picks the exact SPR
 *     and (b) seeds at bali-phy's before-history (logL≈−15561, ~2700 nats BELOW our
 *     equilibrium — deep in our tail, where uphill is easy).
 *
 * Here we run the ACTUAL runMCMC dispatcher (uniform attachment, real move mix) from
 * bali-phy's before-history and report topology-move acceptance + the logL trajectory.
 * If logL climbs steeply toward our equilibrium and topo-moves accept, the seed was
 * simply off-equilibrium (not a mixing statement).  If it freezes at ≈−15561 with 0%
 * topo accept, that matches the equilibrium behaviour.
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/bb12029-seedtest.ts [moveIdx] [secs]
 */
import * as fs from 'fs';
import { parseTreeAndMSA, History } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { runMCMC } from '../mcmc-runner';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { GetTreeNodes, parseBranch, degree } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';

const MOVE = Number(process.argv[2] ?? 0);
const SECS = Number(process.argv[3] ?? 90);
const DIR = process.argv[4] ?? '/home/yam/baliphy/exp/spr-moves-v3';

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');
const logTarget = makeTKFLogLikelihood(params);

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
function bips(h: History): Set<string> {
    const leafSet = new Set<number>();
    for (const n of GetTreeNodes(h.tree)) if (degree(n, h.tree) <= 1) leafSet.add(n);
    const name = (n: number) => h.nodeName!.nodeToName.get(n) ?? String(n);
    const reach = (s: number, b: number): Set<number> => {
        const out = new Set<number>(); const seen = new Set<number>([b]); const stk = [s];
        while (stk.length) { const v = stk.pop()!; if (seen.has(v)) continue; seen.add(v); if (leafSet.has(v)) out.add(v);
            for (const bk of h.tree) { const [a, c] = parseBranch(bk); if (a === v && !seen.has(c)) stk.push(c); if (c === v && !seen.has(a)) stk.push(a); } }
        return out;
    };
    const out = new Set<string>();
    for (const bk of h.tree) { const [a, b] = parseBranch(bk); const la = [...reach(a, b)].map(name).sort(), lb = [...reach(b, a)].map(name).sort();
        if (la.length < 2 || lb.length < 2) continue; const sa = la.join(','), sb = lb.join(','); out.add(sa < sb ? `${sa}|${sb}` : `${sb}|${sa}`); }
    return out;
}
const sd = (x: Set<string>, y: Set<string>) => { let d = 0; for (const e of x) if (!y.has(e)) d++; for (const e of y) if (!x.has(e)) d++; return d; };

(async () => {
    const Ha = loadHistory(`${DIR}/move_${MOVE}.before`);
    const Hb = loadHistory(`${DIR}/move_${MOVE}.after`);
    const lHa = await logTarget(Ha), lHb = await logTarget(Hb);
    const bipsHa = bips(Ha), bipsHb = bips(Hb);
    console.log(`# seed = bali-phy move_${MOVE} BEFORE-history`);
    console.log(`# logL(before)=${lHa.toFixed(1)}  logL(after,bali-phy align)=${lHb.toFixed(1)}  Δ=${(lHb - lHa).toFixed(1)}  RF(before,after)=${sd(bipsHa, bipsHb)}`);
    console.log(`# (for scale: our own equilibrated T0 bb12029-eq.stk is ~−12800 under these params)`);
    console.log(`# running real runMCMC (uniform attachment) ${SECS}s, topology moves ON ...`);

    let reachedHb = false, minRF = sd(bipsHa, bipsHb), topoChanges = 0, lastSig: Set<string> | null = null;
    const res = await runMCMC(Ha, {
        seed: 7, numIterations: 100_000_000, thinning: 1, burnIn: 0,
        bandWidth: Infinity, params, subtreeExpansionProb: 0.6, logScaleBound: 0.5,
        maxWallClockSeconds: SECS, pendantTries: 8,
        skipSampledHistoriesStorage: true,
        moveWeights: {
            alignSubtree: 2, alignBranch: 2, alignNode: 1, branchSlide: 2, treeScale: 1,
            reattachMtm: 4, pruneGraftAlign: 2, nniAlign: 2, nni: 1, pruneGraft: 0, gibbsSpr: 0,
        } as any,
        onSampleState: (h: History) => {
            const s = bips(h); const rf = sd(s, bipsHb);
            if (rf < minRF) minRF = rf; if (rf === 0) reachedHb = true;
            if (lastSig && sd(s, lastSig) > 0) topoChanges++; lastSig = s;
        },
    } as any);

    const acc = res.acceptanceCounts as any;
    const ll = res.logLikelihoods;
    console.log(`# iters=${ll.length}  logL: ${ll[0]?.toFixed(1)} → ${ll[ll.length - 1]?.toFixed(1)} (max=${Math.max(...ll).toFixed(1)})`);
    console.log(`# topoChanges(sampled)=${topoChanges}  minRF-to-after=${minRF}  reachedAfterTopology=${reachedHb}`);
    console.log(`# acceptanceCounts: ${Object.entries(acc).filter(([, v]: any) => v.proposed > 0).map(([k, v]: any) => `${k}=${v.accepted}/${v.proposed}`).join('  ')}`);
    const errc = (res as any).errorCounts;
    console.log(`# errorCounts: ${errc && Object.keys(errc).length ? Object.entries(errc).map(([k, v]) => `${k}=${v}`).join(' ') : '(none)'}`);
})().catch((e) => { console.error(e); process.exit(1); });
