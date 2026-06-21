/**
 * BB12029 — does likelihood-guided attachment selection lift topology-change
 * acceptance?  A/B: run reattachMtm-dominant chains from a bali-phy before-history,
 * once with `reattachAttach:'uniform'` (today's default) and once with
 * `reattachAttach:'likelihood'` (the new bali-phy-style ∝-likelihood edge selection),
 * same seed/time, and compare reattachMtm accepted/proposed + topology changes.
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/bb12029-attach-ab.ts [moveIdx] [secs] [beta]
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
const SECS = Number(process.argv[3] ?? 150);
const BETA = Number(process.argv[4] ?? 1);
const DIR = process.argv[5] ?? '/home/yam/baliphy/exp/spr-moves-v3';

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');
const logTarget = makeTKFLogLikelihood(params);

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
    const leaf = new Set<number>(); for (const v of GetTreeNodes(h.tree)) if (degree(v, h.tree) <= 1) leaf.add(v);
    const nm = (v: number) => h.nodeName!.nodeToName.get(v) ?? String(v);
    const reach = (s: number, b: number): Set<number> => { const o = new Set<number>(); const seen = new Set<number>([b]); const st = [s];
        while (st.length) { const v = st.pop()!; if (seen.has(v)) continue; seen.add(v); if (leaf.has(v)) o.add(v);
            for (const bk of h.tree) { const [a, c] = parseBranch(bk); if (a === v && !seen.has(c)) st.push(c); if (c === v && !seen.has(a)) st.push(a); } } return o; };
    const out = new Set<string>();
    for (const bk of h.tree) { const [a, b] = parseBranch(bk); const la = [...reach(a, b)].map(nm).sort(), lb = [...reach(b, a)].map(nm).sort();
        if (la.length < 2 || lb.length < 2) continue; const sa = la.join(','), sb = lb.join(','); out.add(sa < sb ? `${sa}|${sb}` : `${sb}|${sa}`); }
    return out;
}
const sd = (x: Set<string>, y: Set<string>) => { let d = 0; for (const e of x) if (!y.has(e)) d++; for (const e of y) if (!x.has(e)) d++; return d; };

async function arm(Ha: History, attach: 'uniform' | 'likelihood'): Promise<void> {
    let topoChanges = 0; let lastSig: Set<string> | null = null;
    const res = await runMCMC(Ha, {
        seed: 7, numIterations: 100_000_000, thinning: 1, burnIn: 0,
        bandWidth: Infinity, params, subtreeExpansionProb: 0.6, logScaleBound: 0.5,
        maxWallClockSeconds: SECS, pendantTries: 4,
        reattachAttach: attach, reattachAttachBeta: BETA,
        skipSampledHistoriesStorage: true,
        moveWeights: {
            alignBranch: 2, alignNode: 1, branchSlide: 1,
            reattachMtm: 10, pruneGraftAlign: 0, nni: 0, nniAlign: 0, pruneGraft: 0,
        } as any,
        onSampleState: (h: History) => {
            const s = bips(h);
            if (lastSig && sd(s, lastSig) > 0) topoChanges++;
            lastSig = s;
        },
    } as any);
    const acc = (res.acceptanceCounts as any).reattachMtm;
    const ll = res.logLikelihoods;
    const errc = (res as any).errorCounts;
    console.log(
        `# attach=${attach.padEnd(10)} iters=${ll.length}  reattachMtm=${acc.accepted}/${acc.proposed}`
        + ` (${acc.proposed ? (100 * acc.accepted / acc.proposed).toFixed(1) : '0.0'}%)  topoChanges=${topoChanges}`
        + `  logL ${ll[0]?.toFixed(0)}→${ll[ll.length - 1]?.toFixed(0)}`
        + `${errc && Object.keys(errc).length ? '  errorCounts=' + JSON.stringify(errc) : ''}`,
    );
}

async function armWith(Ha: History, attach: 'uniform' | 'likelihood', beta: number): Promise<void> {
    let topoChanges = 0; let lastSig: Set<string> | null = null;
    const res = await runMCMC(Ha, {
        seed: 7, numIterations: 100_000_000, thinning: 1, burnIn: 0,
        bandWidth: Infinity, params, subtreeExpansionProb: 0.6, logScaleBound: 0.5,
        maxWallClockSeconds: SECS, pendantTries: 4,
        reattachAttach: attach, reattachAttachBeta: beta,
        skipSampledHistoriesStorage: true,
        moveWeights: { alignBranch: 2, alignNode: 1, branchSlide: 1, reattachMtm: 10, pruneGraftAlign: 0, nni: 0, nniAlign: 0, pruneGraft: 0 } as any,
        onSampleState: (h: History) => { const s = bips(h); if (lastSig && sd(s, lastSig) > 0) topoChanges++; lastSig = s; },
    } as any);
    const acc = (res.acceptanceCounts as any).reattachMtm;
    const ll = res.logLikelihoods;
    const errc = (res as any).errorCounts;
    const tag = attach === 'uniform' ? 'uniform   ' : `lik β=${beta.toString().padEnd(5)}`;
    console.log(
        `# attach=${tag} iters=${ll.length}  reattachMtm=${acc.accepted}/${acc.proposed}`
        + ` (${acc.proposed ? (100 * acc.accepted / acc.proposed).toFixed(1) : '0.0'}%)  topoChanges=${topoChanges}`
        + `  logL ${ll[0]?.toFixed(0)}→${ll[ll.length - 1]?.toFixed(0)}`
        + `${errc && Object.keys(errc).length ? '  err=' + JSON.stringify(errc) : ''}`,
    );
}

(async () => {
    const Ha = load(`${DIR}/move_${MOVE}.before`);
    console.log(`# seed=bali-phy move_${MOVE} before-history; logL=${(await logTarget(Ha)).toFixed(1)}; ${SECS}s/arm`);
    console.log(`# reattachMtm-dominant (w=10) + alignBranch/Node/branchSlide; compares topology acceptance vs β.`);
    void arm; void BETA;
    await armWith(Ha, 'uniform', 1);
    for (const b of [0.3, 0.1, 0.03, 0.01]) await armWith(Ha, 'likelihood', b);
})().catch(e => { console.error(e); process.exit(1); });
