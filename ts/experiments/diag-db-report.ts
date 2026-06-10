/**
 * Detailed Balance Report generator.
 *
 * Runs the AS-only chain on a fixture and produces a Markdown report
 * cataloguing every "biased" state (|z|>3, visits ≥ 3) with:
 *   - State ID (rank by |z|)
 *   - Rendered MSA
 *   - Tree topology (shown once at top — assumed constant)
 *   - logπ, visits, expected (under refRatio), bias factor, z-score
 *
 * Plus a per-pair table showing N_prop(A→B), N_acc(A→B), and the
 * reverse counts N_prop(B→A), N_acc(B→A), for inspecting DB violations.
 *
 * Output: ./db-report.md (or path from STAT_REPORT_PATH env).
 *
 * Run with: STAT_N_CHAIN=200000 npx tsx ts/experiments/diag-db-report.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { ColumnResidues } from '../msa';
import { runMCMC, MoveType } from '../mcmc-runner';
import { watchParent } from './parent-watchdog';

watchParent();

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function fullHistoryKey(h: History): string {
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b);
    const parts: string[] = [];
    const treeBranches = [...h.tree].sort();
    const pwKeys: string[] = [];
    for (const bk of treeBranches) {
        const [a, b] = parseBranch(bk);
        const pw = h.pairwise.get(a, b);
        if (!pw) continue;
        const pairs = pw.getPairs();
        pwKeys.push(`${bk}:${pairs.map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pwKeys.join('|'));
    const seqEntries: string[] = [];
    for (const n of nodes) {
        const s = h.seqs.get(n);
        seqEntries.push(`${n}=${s ?? '?'}`);
    }
    parts.push('SEQS=' + seqEntries.join(','));
    const lenEntries: string[] = [];
    for (const n of nodes) {
        const l = h.seqLen.get(n);
        lenEntries.push(`${n}=${l ?? '?'}`);
    }
    parts.push('LENS=' + lenEntries.join(','));
    return parts.join('||');
}

function renderMSA(h: History, alphabet: Alphabet, gapChar = '-'): string {
    const msa = BuildMSA(h);
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b);
    const nameByNode = h.nodeName.nodeToName;
    // For each column, find which nodes have a residue
    const rows: string[][] = nodes.map(() => []);
    for (const col of msa) {
        const residues = ColumnResidues(col, h.seqs);
        for (let i = 0; i < nodes.length; i++) {
            const n = nodes[i];
            const r = residues.get(n);
            if (r !== undefined) {
                // r could be a string symbol or a numeric index
                const sym = typeof r === 'string' ? r : alphabet[r as number];
                rows[i].push(sym);
            } else if (col.has(n)) {
                // node is in column but no residue? (shouldn't happen for valid MSA)
                rows[i].push('?');
            } else {
                rows[i].push(gapChar);
            }
        }
    }
    // Format each row with node name prefix
    const maxName = Math.max(...nodes.map(n => (nameByNode.get(n) ?? `n${n}`).length));
    const out: string[] = [];
    out.push('```');
    for (let i = 0; i < nodes.length; i++) {
        const name = nameByNode.get(nodes[i]) ?? `n${nodes[i]}`;
        const padded = name.padEnd(maxName);
        out.push(`${padded}  ${rows[i].join('')}`);
    }
    out.push('```');
    return out.join('\n');
}

function renderTree(h: History): string {
    const lines: string[] = [];
    const nameByNode = h.nodeName.nodeToName;
    const branches = [...h.tree].sort();
    lines.push(`Branches (canonical \`min,max\`):`);
    for (const bk of branches) {
        const [a, b] = parseBranch(bk);
        const t = h.branchLength.get(bk);
        const aName = nameByNode.get(a) ?? `n${a}`;
        const bName = nameByNode.get(b) ?? `n${b}`;
        lines.push(`- (${aName}, ${bName}) [${bk}]  t = ${t?.toFixed(3) ?? '?'}`);
    }
    return lines.join('\n');
}

interface PairStat { nProposed: number; nAccepted: number; }

async function main() {
    const N_CHAIN = parseInt(process.env.STAT_N_CHAIN ?? '200000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const REPORT_PATH = process.env.STAT_REPORT_PATH ?? './db-report.md';
    const JSON_PATH = process.env.STAT_JSON_PATH;  // if set, dump per-seed JSON instead of markdown
    const BIAS_THRESHOLD_Z = parseFloat(process.env.STAT_BIAS_Z ?? '3');
    const MIN_VISITS = parseInt(process.env.STAT_MIN_VISITS ?? '3', 10);
    const FIXTURE = process.env.STAT_FIXTURE ?? 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;

    const visits = new Map<string, number>();
    const logPi = new Map<string, number>();
    const snapshots = new Map<string, History>();   // first h_pre per key
    const pairFwd = new Map<string, Map<string, PairStat>>();  // src → tgt → stat

    interface BD {
        logTargetHistory: number;
        logTargetHistoryPrime: number;
    }

    const onProposal = (
        h_pre: History, h_proposed: History,
        _iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown,
    ) => {
        if (moveType !== 'alignSubtree') return;
        if (breakdown === undefined) return;
        const b = breakdown as BD;
        const srcKey = fullHistoryKey(h_pre);
        const tgtKey = fullHistoryKey(h_proposed);
        visits.set(srcKey, (visits.get(srcKey) ?? 0) + 1);
        if (!logPi.has(srcKey)) logPi.set(srcKey, b.logTargetHistory);
        if (!logPi.has(tgtKey)) logPi.set(tgtKey, b.logTargetHistoryPrime);
        if (!snapshots.has(srcKey)) snapshots.set(srcKey, h_pre);
        if (!snapshots.has(tgtKey)) snapshots.set(tgtKey, h_proposed);
        let row = pairFwd.get(srcKey);
        if (!row) { row = new Map(); pairFwd.set(srcKey, row); }
        let s = row.get(tgtKey);
        if (!s) { s = { nProposed: 0, nAccepted: 0 }; row.set(tgtKey, s); }
        s.nProposed++;
        if (accepted) s.nAccepted++;
    };

    process.stderr.write(`Running chain ${N_CHAIN} iter (seed=${SEED})...\n`);
    await runMCMC(h0, {
        seed: SEED, numIterations: N_CHAIN, params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity,
        thinning: 1, burnIn: 0, logScaleBound: 0.5,
        onProposal, skipSampledHistoriesStorage: true,
    });
    process.stderr.write(`Done. ${visits.size} distinct visited states.\n`);

    // JSON-dump mode: write raw per-seed data, skip markdown.  Used by the
    // multi-seed orchestrator (diag-db-report-multi.ts) to aggregate
    // independent chains and compute proper sample stderr (instead of
    // naive Poisson sigma which ignores MCMC autocorrelation).
    if (JSON_PATH) {
        const pairsJson: Record<string, Record<string, { nProposed: number; nAccepted: number }>> = {};
        for (const [src, row] of pairFwd) {
            pairsJson[src] = {};
            for (const [tgt, s] of row) pairsJson[src][tgt] = { nProposed: s.nProposed, nAccepted: s.nAccepted };
        }
        const dump = {
            seed: SEED,
            iterations: N_CHAIN,
            fixture: FIXTURE,
            visits: Object.fromEntries(visits),
            logPi: Object.fromEntries(logPi),
            pairs: pairsJson,
        };
        fs.writeFileSync(JSON_PATH, JSON.stringify(dump));
        process.stderr.write(`Per-seed JSON written to ${JSON_PATH}\n`);
        return;
    }

    // Compute z-scores, bias factors
    const rows: Array<{ key: string; visits: number; lp: number; ratio: number; bias: number; z: number }> = [];
    for (const [k, v] of visits) {
        const lp = logPi.get(k)!;
        const ratio = v / Math.exp(lp);
        rows.push({ key: k, visits: v, lp, ratio, bias: 1, z: 0 });
    }
    rows.sort((a, b) => b.visits - a.visits);
    const top10 = rows.slice(0, 10);
    const refRatio = top10.length > 0
        ? top10.map(h => h.ratio).sort((a, b) => a - b)[Math.floor(top10.length / 2)]
        : 1;
    for (const r of rows) {
        r.bias = r.ratio / refRatio;
        const expected = Math.exp(r.lp) * refRatio;
        const sigma = Math.sqrt(expected);
        r.z = sigma > 0 ? (r.visits - expected) / sigma : 0;
    }
    rows.sort((a, b) => Math.abs(b.z) - Math.abs(a.z));

    const biased = rows.filter(r => Math.abs(r.z) > BIAS_THRESHOLD_Z && r.visits >= MIN_VISITS);

    // Assign state IDs (1-indexed by |z|-rank within biased set)
    const stateIdByKey = new Map<string, number>();
    biased.forEach((r, i) => stateIdByKey.set(r.key, i + 1));

    // Build the report
    const md: string[] = [];
    md.push(`# Detailed Balance Report`);
    md.push('');
    md.push(`Generated: ${new Date().toISOString()}`);
    md.push(`Fixture: ${FIXTURE}`);
    md.push(`Chain seed: ${SEED}, iterations: ${N_CHAIN}, ref ratio: ${refRatio.toExponential(3)}`);
    md.push(`Distinct states visited: ${visits.size}`);
    md.push(`Biased states (|z|>${BIAS_THRESHOLD_Z}, visits ≥ ${MIN_VISITS}): **${biased.length}**`);
    md.push('');
    md.push(`## Tree (constant across all states)`);
    md.push('');
    md.push(renderTree(h0));
    md.push('');
    md.push(`Leaf sequences: A=\`${c.seq_A}\`, B=\`${c.seq_B}\`, C=\`${c.seq_C}\`. Internal nodes (P, R) have wildcard sequences (length L=${L}).`);
    md.push('');
    md.push(`## State catalog`);
    md.push('');
    md.push(`Each biased state has an MSA rendering. State IDs are sorted by |z|-score descending.`);
    md.push('');
    md.push(`| ID | visits | logπ | expected | z | bias | key (first 60 chars of PW) |`);
    md.push(`|---|---|---|---|---|---|---|`);
    for (const b of biased) {
        const id = stateIdByKey.get(b.key)!;
        const expected = Math.exp(b.lp) * refRatio;
        const keyShort = b.key.match(/PW=([^|]+)/)?.[1].slice(0, 60) ?? b.key.slice(0, 60);
        md.push(`| ${id} | ${b.visits} | ${b.lp.toFixed(3)} | ${expected.toFixed(3)} | ${b.z.toFixed(2)} | ${b.bias.toFixed(2)}× | \`${keyShort}\` |`);
    }
    md.push('');
    md.push(`### State MSAs`);
    md.push('');
    for (const b of biased) {
        const id = stateIdByKey.get(b.key)!;
        const snap = snapshots.get(b.key);
        if (!snap) { md.push(`**State ${id}**: snapshot unavailable`); continue; }
        md.push(`#### State ${id}  (visits=${b.visits}, logπ=${b.lp.toFixed(3)}, bias=${b.bias.toFixed(2)}×, z=${b.z.toFixed(2)})`);
        md.push('');
        md.push(`Full key:`);
        md.push('');
        md.push('```');
        md.push(b.key);
        md.push('```');
        md.push('');
        md.push(`MSA:`);
        md.push('');
        md.push(renderMSA(snap, alphabet));
        md.push('');
    }

    md.push(`## Detailed Balance pair-counts`);
    md.push('');
    md.push(`For every (A, B) pair where A is in the biased-state catalog AND there's nonzero traffic in EITHER direction. Empirical chain stationary DB (Cat A) requires nAcc(A→B) ≈ nAcc(B→A). Empirical chain target DB requires visit_T(A)/visit_T(B) = exp(ΔlogPi(A-B)).`);
    md.push('');
    md.push(`| A → B | logπ(A) | logπ(B) | ΔlogPi(B-A) | nProp(A→B) | nAcc(A→B) | nProp(B→A) | nAcc(B→A) | nAcc_diff | A→B α_emp | B→A α_emp |`);
    md.push(`|---|---|---|---|---|---|---|---|---|---|---|`);

    // Collect all pairs where A is biased and has nonzero traffic in either direction.
    const pairRows: Array<{
        aId: string; bId: string; aLp: number; bLp: number;
        nF: number; nAF: number; nR: number; nAR: number;
    }> = [];

    for (const A of biased) {
        const fwdRow = pairFwd.get(A.key);
        // Outgoing
        if (fwdRow) {
            for (const [tgtKey, s] of fwdRow) {
                if (tgtKey === A.key) continue;  // skip self-loops; they don't move the chain
                const tgtId = stateIdByKey.get(tgtKey);
                const tgtLp = logPi.get(tgtKey)!;
                const revRow = pairFwd.get(tgtKey);
                const sRev = revRow?.get(A.key);
                pairRows.push({
                    aId: String(stateIdByKey.get(A.key)!),
                    bId: tgtId !== undefined ? String(tgtId) : `(unbiased)`,
                    aLp: A.lp, bLp: tgtLp,
                    nF: s.nProposed, nAF: s.nAccepted,
                    nR: sRev?.nProposed ?? 0, nAR: sRev?.nAccepted ?? 0,
                });
            }
        }
    }
    // Also include pairs where A is unbiased but B is biased — captured by reverse-direction recording
    // (already covered if we also iterate where B is the biased one, but to avoid double-counting,
    // we skip those that have a biased state in either slot already covered above).
    const seenPairs = new Set<string>();
    for (const pr of pairRows) seenPairs.add(`${pr.aId}|${pr.bId}`);
    for (const B of biased) {
        for (const [srcKey, fr] of pairFwd) {
            const s = fr.get(B.key);
            if (!s) continue;
            const srcBiased = stateIdByKey.has(srcKey);
            if (srcBiased) continue;  // A-is-biased version already covered
            if (srcKey === B.key) continue;
            const srcLp = logPi.get(srcKey)!;
            const revRow = pairFwd.get(B.key);
            const sRev = revRow?.get(srcKey);
            pairRows.push({
                aId: `(unbiased)`,
                bId: String(stateIdByKey.get(B.key)!),
                aLp: srcLp, bLp: B.lp,
                nF: s.nProposed, nAF: s.nAccepted,
                nR: sRev?.nProposed ?? 0, nAR: sRev?.nAccepted ?? 0,
            });
        }
    }

    pairRows.sort((a, b) => (b.nF + b.nR) - (a.nF + a.nR));

    for (const r of pairRows) {
        const fluxDiff = r.nAF - r.nAR;
        const aEmp = r.nF > 0 ? (r.nAF / r.nF).toFixed(3) : '-';
        const bEmp = r.nR > 0 ? (r.nAR / r.nR).toFixed(3) : '-';
        md.push(`| ${r.aId} → ${r.bId} | ${r.aLp.toFixed(2)} | ${r.bLp.toFixed(2)} | ${(r.bLp - r.aLp).toFixed(2)} | ${r.nF} | ${r.nAF} | ${r.nR} | ${r.nAR} | ${fluxDiff} | ${aEmp} | ${bEmp} |`);
    }

    fs.writeFileSync(REPORT_PATH, md.join('\n'));
    process.stderr.write(`\nReport written to ${REPORT_PATH}\n`);
}

await main();
