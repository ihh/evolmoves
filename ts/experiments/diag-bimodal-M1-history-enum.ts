/**
 * Enumerate the ~23 distinct chain histories in the M1 bucket of the
 * bimodal fixture, with full structural info per history:
 *   - seqLens for each node
 *   - per-branch alignment matched-pair sets
 *   - logπ (makeTKFLogLikelihood)
 *
 * Goal: see what distinguishes the visited from the unvisited within
 * M1, and whether AlignSubtree could in principle transition between
 * them.
 */
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import {
    TKF92Params, TKF92JointPairHMM,
    tkf92MarginalLengthLogProb,
} from '../tkf';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { parseTreeAndMSA, isValidHistory, BuildMSA, History } from '../history';
import { GetTreeNodes, degree, parseBranch } from '../tree';
import { logPairAlignGapProb } from '../hmm';
import { ColumnLogProb, precomputeFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import {
    tokensToMultiLeafPartialOrder, multiLeafMatchKey, TreeShape,
} from '../../experiments/oracle/boss-dp';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } },
    right: { kind: 'leaf', leaf: 2 },
};

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}
function* kSubsets(n: number, k: number): Generator<number[]> {
    if (k === 0) { yield []; return; }
    if (k > n) return;
    function* recurse(start: number, picked: number[]): Generator<number[]> {
        if (picked.length === k) { yield picked.slice(); return; }
        for (let i = start; i <= n - (k - picked.length); i++) {
            picked.push(i);
            yield* recurse(i + 1, picked);
            picked.pop();
        }
    }
    yield* recurse(0, []);
}
function buildRow(totalCols: number, positions: number[], residues: string): string {
    const out = new Array(totalCols).fill('-');
    for (let k = 0; k < positions.length; k++) out[positions[k]] = residues[k];
    return out.join('');
}
function buildInternalRow(totalCols: number, pat: number): string {
    let s = '';
    for (let k = 0; k < totalCols; k++) s += (pat & (1 << k)) ? '*' : '-';
    return s;
}
function allColumnsNonEmpty(totalCols: number, rows: string[]): boolean {
    for (let k = 0; k < totalCols; k++) {
        let any = false;
        for (const r of rows) if (r[k] !== '-') { any = true; break; }
        if (!any) return false;
    }
    return true;
}
function historyHash(history: History): string {
    const parts: string[] = [];
    const seqLenEntries: [number, number][] = [];
    for (const [node, len] of history.seqLen) seqLenEntries.push([node, len]);
    seqLenEntries.sort((a, b) => a[0] - b[0]);
    parts.push('seqLen=' + seqLenEntries.map(([n, l]) => `${n}:${l}`).join(','));
    const branchEntries: string[] = [];
    for (const [branch, alignment] of history.pairwise) {
        const pairs = alignment.getPairs().map(([i, j]) => `${i}-${j}`).sort().join(',');
        branchEntries.push(`${branch}:${pairs}`);
    }
    branchEntries.sort();
    parts.push('pairwise=[' + branchEntries.join(';') + ']');
    return parts.join('|');
}
function makeTarget(params: TKF92Params): (h: History) => number {
    return (history: History): number => {
        let logL = 0;
        for (const [branch, alignment] of history.pairwise) {
            const [m, n] = parseBranch(branch);
            const jHMM = new TKF92JointPairHMM(params, history.branchLength.get(branch)!);
            logL += logPairAlignGapProb(jHMM, alignment, history.seqLen.get(m)!, history.seqLen.get(n)!);
        }
        for (const node of GetTreeNodes(history.tree)) {
            const d = degree(node, history.tree);
            if (d <= 1) continue;
            logL -= (d - 1) * tkf92MarginalLengthLogProb(history.seqLen.get(node)!, params.indel);
        }
        const msa = BuildMSA(history);
        const nodes = Array.from(GetTreeNodes(history.tree));
        const rootNode = nodes[nodes.length - 1];
        const prefels = precomputeFelsensteinParams(
            params.sub, history.branchLength, history.tree, rootNode,
        );
        for (const col of msa) {
            logL += ColumnLogProb(
                ColumnResidues(col, history.seqs), col, history.tree, prefels, rootNode,
            );
        }
        return logL;
    };
}
function historyToMultiLeafKey(h: History): string {
    const msa = BuildMSA(h);
    const cursor = new Array(3).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(idx);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) {
            matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        }
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(0.08, 0.11, 0.37, alphabet);
const newick = '((A:0.25,B:0.55)P:0.12,C:0.80)R;';
const A_seq = '0101', B_seq = '01', C_seq = '01';
const M1_KEY = '0@2,1@0,2@0|0@3,1@1,2@1';  // X[2,3] match BC
const M2_KEY = '0@0,1@0,2@0|0@1,1@1,2@1';  // X[0,1] match BC

const target = makeTarget(params);
const MAX = parseInt(process.env.MAX_TC ?? '5', 10);
const minCols = Math.max(A_seq.length, B_seq.length, C_seq.length);
const m1Histories: Array<{
    hash: string; ll: number; seqLens: string; A_str: string; B_str: string; C_str: string;
    P_str: string; R_str: string; tc: number;
}> = [];
const m2Histories: typeof m1Histories = [];

console.log(`Enumerating histories at maxTotalCols=${MAX}...`);
for (let totalCols = minCols; totalCols <= MAX; totalCols++) {
    for (const A_cols of kSubsets(totalCols, A_seq.length)) {
        for (const B_cols of kSubsets(totalCols, B_seq.length)) {
            for (const C_cols of kSubsets(totalCols, C_seq.length)) {
                for (let P_pat = 0; P_pat < (1 << totalCols); P_pat++) {
                    for (let R_pat = 0; R_pat < (1 << totalCols); R_pat++) {
                        const A_str = buildRow(totalCols, A_cols, A_seq);
                        const B_str = buildRow(totalCols, B_cols, B_seq);
                        const C_str = buildRow(totalCols, C_cols, C_seq);
                        const P_str = buildInternalRow(totalCols, P_pat);
                        const R_str = buildInternalRow(totalCols, R_pat);
                        if (!allColumnsNonEmpty(totalCols, [A_str, B_str, C_str, P_str, R_str])) continue;
                        let parsed;
                        try {
                            parsed = parseTreeAndMSA(newick, new Map([
                                ['A', A_str], ['B', B_str], ['C', C_str],
                                ['P', P_str], ['R', R_str],
                            ]), alphabet);
                        } catch { continue; }
                        if (!isValidHistory(parsed.history)) continue;
                        const hh = historyHash(parsed.history);
                        const mlkey = historyToMultiLeafKey(parsed.history);
                        if (mlkey !== M1_KEY && mlkey !== M2_KEY) continue;
                        const ll = target(parsed.history);
                        if (!Number.isFinite(ll)) continue;
                        const slens = Array.from(parsed.history.seqLen.entries()).sort((a, b) => a[0] - b[0]).map(([n, l]) => `${n}:${l}`).join(',');
                        const entry = { hash: hh, ll, seqLens: slens, A_str, B_str, C_str, P_str, R_str, tc: totalCols };
                        const list = mlkey === M1_KEY ? m1Histories : m2Histories;
                        // Dedupe by hash
                        if (!list.find(x => x.hash === hh)) list.push(entry);
                    }
                }
            }
        }
    }
}

console.log(`\nM1 bucket: ${m1Histories.length} unique histories`);
console.log(`M2 bucket: ${m2Histories.length} unique histories`);

m1Histories.sort((a, b) => b.ll - a.ll);
m2Histories.sort((a, b) => b.ll - a.ll);

function printHistoryList(label: string, list: typeof m1Histories) {
    console.log(`\n=== ${label} HISTORIES (sorted by logπ descending) ===`);
    console.log(`# Top 30 (or all if fewer):`);
    for (let i = 0; i < Math.min(30, list.length); i++) {
        const h = list[i];
        console.log(`[${i+1}] logπ=${h.ll.toFixed(4)}  tc=${h.tc}  seqLens=${h.seqLens}`);
        console.log(`     A: ${h.A_str}`);
        console.log(`     B: ${h.B_str}`);
        console.log(`     C: ${h.C_str}`);
        console.log(`     P: ${h.P_str}`);
        console.log(`     R: ${h.R_str}`);
    }
}

printHistoryList('M1', m1Histories);
printHistoryList('M2', m2Histories);

// Summary stats per logπ class
function summarizeByLogPi(label: string, list: typeof m1Histories) {
    const byLL = new Map<string, number>();
    for (const h of list) {
        const k = h.ll.toFixed(3);
        byLL.set(k, (byLL.get(k) ?? 0) + 1);
    }
    console.log(`\n${label}: distribution of logπ values:`);
    const sorted = [...byLL.entries()].sort((a, b) => parseFloat(b[0]) - parseFloat(a[0]));
    for (const [ll, count] of sorted.slice(0, 15)) {
        console.log(`  logπ=${ll}: ${count} histories`);
    }
}
summarizeByLogPi('M1', m1Histories);
summarizeByLogPi('M2', m2Histories);
