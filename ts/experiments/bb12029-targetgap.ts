/**
 * BB12029 diagnosis — TARGET GAP on bali-phy's OWN dumped SPR moves.
 *
 * Reads the instrumented-fork move library ($DIR/move_<N>.{before,after}.{tree,fasta}),
 * where each pair is ONE accepted single-SPR transition from bali-phy's equilibrated
 * chain.  The dumped FASTA now carries a row for EVERY tree node — leaves with real
 * residues, internal/ancestral nodes with a '*' present-placeholder and '-' gap — so
 * we load bali-phy's EXACT internal indel structure with NO reconstruction (no Fitch,
 * no re-equilibration).  before/after differ only locally around the moved branch.
 *
 * For each move we compute, UNDER OUR TKF92 MODEL, logTarget(H_before) and
 * logTarget(H_after), decomposed into (indel, substitution).  The GAP
 *     Δ = logTarget(H_after) − logTarget(H_before)
 * answers the user's first question directly: at the place bali-phy lands, is the
 * target comparable (Δ≈0 → our 0%-acceptance is a PROPOSAL failure) or much worse
 * under our model (Δ≪0 → our rejection is at least partly CORRECT; model/target
 * mismatch, which would REFUTE a pure-proposal diagnosis)?
 *
 * This is a pure target read-out: NO move kernel, NO proposal, NO Hastings.  It
 * characterises the target independently of the proposal mechanism.
 *
 * Usage:  EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/bb12029-targetgap.ts [dir] [maxMoves]
 */
import * as fs from 'fs';
import { parseTreeAndMSA, History } from '../history';
import { makeTKFLogLikelihood, makeTKFLogLikelihoodComponents } from '../mcmc';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { GetTreeNodes, parseBranch, degree } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';

const DIR = process.argv[2] ?? '/home/yam/baliphy/exp/spr-moves-v2';
const MAXMOVES = Number(process.argv[3] ?? 50);

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
// OUR bench params (intentionally NOT bali-phy's indel model): the question is
// whether H_after is a good state under OUR target, since OUR sampler samples it.
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const ALPHABET = (lg.alphabet as string).split('');
const ext = extendedObservedAlphabet(ALPHABET);
const decodeChar = (c: string) => decodeResidue(c, ext, 'lenient');
const logTarget = makeTKFLogLikelihood(params);
const components = makeTKFLogLikelihoodComponents(params);

// ---- FASTA parser: trailing-space names, multi-line rows, '*'/'-' allowed ----
function parseFasta(path: string): Map<string, string> {
    const rows = new Map<string, string>();
    let name = '';
    let buf: string[] = [];
    const flush = () => { if (name) rows.set(name, buf.join('')); };
    for (const line of fs.readFileSync(path, 'utf8').split('\n')) {
        if (line.startsWith('>')) { flush(); name = line.slice(1).trim(); buf = []; }
        else buf.push(line.trim());
    }
    flush();
    return rows;
}

// count of present (non-gap) characters in a gapped row
function presentCount(row: string): number {
    let n = 0; for (const c of row) if (c !== '-' && c !== '.' && c.trim() !== '') n++; return n;
}

function loadHistory(stem: string): { history: History; rows: Map<string, string> } {
    // bali-phy quotes leaf labels ('SYFA_PYRAE'); the FASTA writes them unquoted,
    // and parseNewick keeps the quotes in the node name (its tokenizer only breaks
    // on /[\s():;,]/).  Strip surrounding single quotes so the FASTA row names
    // match the tree node names — otherwise leaves silently fail to map and
    // Felsenstein sees no residues.
    const newick = fs.readFileSync(`${stem}.tree`, 'utf8').trim().replace(/'/g, '');
    const rows = parseFasta(`${stem}.fasta`);
    const { history } = parseTreeAndMSA(newick, rows, ext.alphabet, '-', decodeChar);
    return { history, rows };
}

// ---- unrooted leaf-bipartition signature (for RF sanity) ----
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

// ---- round-trip sanity: EVERY row (leaf AND internal) must map to a tree node
//      whose parsed seqLen equals its present-char count.  Validates that we loaded
//      bali-phy's EXACT homology — leaves carry residues, internals carry '*' — and
//      that nothing silently failed to map (the quoted-leaf-name footgun). ----
function checkRoundTrip(h: History, rows: Map<string, string>): string {
    const problems: string[] = [];
    let okCount = 0;
    for (const [nm, row] of rows) {
        const node = h.nodeName!.nameToNode.get(nm);
        if (node === undefined) { problems.push(`${nm}:NO-NODE`); continue; }
        const sl = h.seqLen.get(node) ?? -1;
        const pc = presentCount(row);
        if (sl !== pc) problems.push(`${nm}:seqLen=${sl}!=present=${pc}`);
        else okCount++;
    }
    return problems.length
        ? `MISMATCH[${problems.slice(0, 8).join(' ')}${problems.length > 8 ? ' …' : ''}]`
        : `ok(${okCount}/${rows.size} rows)`;
}

(async () => {
    console.log(`# BB12029 target-gap on bali-phy dumped SPR moves`);
    console.log(`# dir=${DIR}`);
    console.log(`# params: lg08, indel lambda=${params.indel.lambda} mu=${params.indel.mu} r=${params.indel.r}`);
    console.log(`# Δ = logTarget(after) − logTarget(before), under OUR model. Δ≈0/>0 ⇒ proposal failure; Δ≪0 ⇒ target/model mismatch.`);
    console.log('');

    const deltas: number[] = [];
    const deltasIndel: number[] = [];
    const deltasSub: number[] = [];
    for (let N = 0; N < MAXMOVES; N++) {
        const base = `${DIR}/move_${N}`;
        // require all 4 files present and non-empty (after.fasta is written last),
        // so we never read a move mid-dump while the chain is still collecting.
        const files = ['before.tree', 'before.fasta', 'after.tree', 'after.fasta'];
        if (!files.every(f => { try { return fs.statSync(`${base}.${f}`).size > 0; } catch { return false; } })) break;
        const { history: hb, rows: rb } = loadHistory(`${base}.before`);
        const { history: ha, rows: ra } = loadHistory(`${base}.after`);

        const rt = checkRoundTrip(hb, rb);
        if (rt.startsWith('MISMATCH')) {
            console.log(`move ${N}: ROUND-TRIP ${rt} — skipping (loader did not reproduce bali-phy homology)`);
            continue;
        }

        const lb = await logTarget(hb);
        const la = await logTarget(ha);
        const cb = components(hb);
        const ca = components(ha);
        const d = la - lb;
        const dIndel = ca.logIndel - cb.logIndel;
        const dSub = ca.logSub - cb.logSub;
        deltas.push(d); deltasIndel.push(dIndel); deltasSub.push(dSub);

        const rf = symDiff(bipartitions(hb), bipartitions(ha));
        // component cross-check: la ≈ ca.logIndel+ca.logSub (temperature 1)
        const reB = cb.logIndel + cb.logSub, reA = ca.logIndel + ca.logSub;
        const consistent = Math.abs(reB - lb) < 1e-6 && Math.abs(reA - la) < 1e-6;
        console.log(
            `move ${N}: RF=${rf} ${rt}`
            + `  logL before=${lb.toFixed(2)} after=${la.toFixed(2)}`
            + `  Δtotal=${d >= 0 ? '+' : ''}${d.toFixed(2)}`
            + `  (Δindel=${dIndel >= 0 ? '+' : ''}${dIndel.toFixed(2)}  Δsub=${dSub >= 0 ? '+' : ''}${dSub.toFixed(4)})`
            + `  [subB=${cb.logSub.toFixed(3)} subA=${ca.logSub.toFixed(3)}]`
            + `${consistent ? '' : '  [WARN: component sum≠total]'}`,
        );
    }

    if (deltas.length === 0) { console.log('\n# no moves loaded.'); return; }
    const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
    const sorted = [...deltas].sort((p, q) => p - q);
    const med = sorted[Math.floor(sorted.length / 2)];
    const nFavor = deltas.filter(d => d >= -2).length; // within 2 nats or better
    const nBad = deltas.filter(d => d < -10).length;
    console.log('');
    console.log(`# ===== SUMMARY over ${deltas.length} bali-phy single-SPR moves (under OUR target) =====`);
    console.log(`# Δtotal: mean=${mean(deltas).toFixed(2)} median=${med.toFixed(2)} min=${sorted[0].toFixed(2)} max=${sorted[sorted.length - 1].toFixed(2)}`);
    console.log(`#   Δindel mean=${mean(deltasIndel).toFixed(2)}   Δsub mean=${mean(deltasSub).toFixed(2)}`);
    console.log(`# moves with Δ ≥ −2 nats (target says ~reachable): ${nFavor}/${deltas.length}`);
    console.log(`# moves with Δ < −10 nats (target strongly disfavours after): ${nBad}/${deltas.length}`);
    console.log('');
    if (nBad > deltas.length / 2) {
        console.log(`# INTERPRETATION: most of bali-phy's accepted moves go strongly DOWNHILL under our target.`);
        console.log(`#   => a pure-proposal diagnosis is REFUTED for those: our rejection is (partly) correct; bali-phy`);
        console.log(`#      accepts them because its indel model/priors differ. The gap is target/model, not proposal.`);
    } else if (nFavor > deltas.length / 2) {
        console.log(`# INTERPRETATION: most of bali-phy's accepted moves are target-comparable under our model (Δ≈0).`);
        console.log(`#   => the target says we SHOULD be able to accept them; 0% acceptance is consistent with a`);
        console.log(`#      PROPOSAL/Hastings failure (next: characterise whether our proposal can reach a comparable after-state).`);
    } else {
        console.log(`# INTERPRETATION: mixed — some moves target-comparable, some downhill. Needs per-move follow-up.`);
    }
})().catch((e) => { console.error(e); process.exit(1); });
