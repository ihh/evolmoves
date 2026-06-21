/**
 * Mode-2 (time-tree) acceptance A/B for the likelihood-guided dated slide.
 * Reuses the 4-leaf relaxed-clock fixture from _stat_db_timevalid_slide_mtm: runs the
 * dated reattachMTM (timeValidSlideMtm) for N proposals with the time-valid target edge
 * chosen UNIFORMLY vs ∝ exp(beta·carried logSub), and compares topology-change acceptance.
 * (DB-correctness: the importance-ratio Hastings reduces to the validated |fwdSet|/|revSet|
 * count ratio at beta→0 and is the same formula the Mode-1 topo-calibration validated.)
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/mode2-attach-ab.ts [N] [beta] [K]
 */
import { reattachMTM } from '../mcmc-runner';
import { parseTreeAndMSA, History } from '../history';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } from '../tree-state';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, BranchKey, parseBranch, degree, GetTreeNodes } from '../tree';
import { StateSlot } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const N = Number(process.argv[2] ?? 4000);
const BETA = Number(process.argv[3] ?? 0.1);
const K = Number(process.argv[4] ?? 4);

const alphabet: Alphabet = ['0', '1'];
function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const m = createDummyAlphabetMapping(alphabet);
    const M = new DenseRateMatrix(m);
    M.setRate(0, 1, 1.0); M.setRate(1, 0, 1.0); M.setNegativeDiagonal();
    return { sub: M, indel: { lambda, mu, r } };
}
const params = dnaParams(0.08, 0.11, 0.37);
// 6-leaf time-tree for more topology room than the 4-leaf DB fixture.
const newick = `(((A:0.4,B:0.4)P:0.3,C:0.7)U:0.3,((D:0.4,E:0.4)Q:0.3,F:0.7)V:0.3)R;`;
const msa = new Map([['A', '0101'], ['B', '0111'], ['C', '1101'], ['D', '1001'], ['E', '1011'], ['F', '0011'],
                     ['P', '****'], ['Q', '****'], ['U', '****'], ['V', '****'], ['R', '****']]);
const h0parsed = parseTreeAndMSA(newick, msa, alphabet).history;
const id = (nm: string): Node => h0parsed.nodeName.nameToNode.get(nm)!;
const M_ucln = 0.0, sigma = 0.4, Ne = 0.8;
const terms = [constantCoalescentTermFixedNe(Ne), uclnClockTerm({ logMean: M_ucln, logSd: sigma })];
const nt = new Map<Node, number>([
    [id('A'), 0], [id('B'), 0], [id('C'), 0], [id('D'), 0], [id('E'), 0], [id('F'), 0],
    [id('P'), 0.4], [id('Q'), 0.4], [id('U'), 0.7], [id('V'), 0.7], [id('R'), 1.0]]);
const cr = new Map<BranchKey, number>(); for (const bk of h0parsed.tree) cr.set(bk, 1.0);
const extra0 = new Map<string, StateSlot>([
    ['tree.nodeTimes', nodeTimesStateSlot(nt)], ['tree.clockRates', clockRatesStateSlot(cr)], ['tree.root', rootStateSlot(id('R'))]]);
const h0: History = { ...h0parsed, branchLength: deriveBranchLengths(extra0, h0parsed.tree) };

const leafSet = new Set<number>([...GetTreeNodes(h0.tree)].filter(v => degree(v, h0.tree) <= 1));
function topoKey(h: History): string {
    const nm = (v: number) => h.nodeName!.nodeToName.get(v) ?? String(v);
    const reach = (s: number, b: number): Set<number> => { const o = new Set<number>(); const seen = new Set<number>([b]); const st = [s];
        while (st.length) { const v = st.pop()!; if (seen.has(v)) continue; seen.add(v); if (leafSet.has(v)) o.add(v);
            for (const bk of h.tree) { const [a, c] = parseBranch(bk); if (a === v && !seen.has(c)) st.push(c); if (c === v && !seen.has(a)) st.push(a); } } return o; };
    const bips: string[] = [];
    for (const bk of h.tree) { const [a, b] = parseBranch(bk); const la = [...reach(a, b)].map(nm).sort(), lb = [...reach(b, a)].map(nm).sort();
        if (la.length < 2 || lb.length < 2) continue; const sa = la.join(','), sb = lb.join(','); bips.push(sa < sb ? `${sa}|${sb}` : `${sb}|${sa}`); }
    return bips.sort().join(';');
}

async function arm(attachLikelihood: { beta: number } | undefined): Promise<void> {
    const rng = mersenneTwisterRNG(20260621);
    let h = h0, extra = extra0; let cur = topoKey(h);
    let attempted = 0, accepted = 0, topoAccepted = 0;
    for (let it = 0; it < N; it++) {
        attempted++;
        const outcome = await reattachMTM(rng, h, params, Infinity, () => 0, Infinity,
            { realign: true, K, pendant: 'inherited', attach: 'uniform', dated: { ucln: { logMean: M_ucln, logSd: sigma }, reach: Infinity, attachLikelihood } },
            extra, terms);
        if (outcome.accepted) {
            accepted++;
            const k2 = topoKey(outcome.h_prime);
            if (k2 !== cur) topoAccepted++;
            h = outcome.h_prime; extra = outcome.proposedExtra!; cur = k2;
        }
    }
    const tag = attachLikelihood ? `likelihood β=${attachLikelihood.beta}` : 'uniform        ';
    console.log(`# ${tag}: accepted ${accepted}/${attempted} (${(100 * accepted / attempted).toFixed(1)}%); topology-changing ${topoAccepted} (${(100 * topoAccepted / attempted).toFixed(2)}%)`);
}

(async () => {
    console.log(`# Mode-2 dated slide A/B (6-leaf time-tree), N=${N}/arm, K=${K}; topology acceptance uniform vs ∝-likelihood`);
    await arm(undefined);
    await arm({ beta: BETA });
})().catch(e => { console.error(e); process.exit(1); });
