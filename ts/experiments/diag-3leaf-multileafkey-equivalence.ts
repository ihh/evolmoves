/**
 * Per-bucket comparator on brute-force-able 3-leaf case (A=01, B=10, C=1),
 * using the SAME multiLeafMatchKey bucketing as the bimodal mh_vs_exact
 * test.  This verifies that chain and boss agree at the "all matches of
 * subset size >= 2" coarsening level on a 3-leaf example.
 *
 * If agreement holds here but the bimodal test fails, the failure is a
 * MCMC convergence issue, not a model-definition difference.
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

// ((A,B)P, C)R: inner pair {A=0, B=1} on the left, leaf C=2 on the right.
const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: {
        kind: 'pair',
        left: { kind: 'leaf', leaf: 0 },
        right: { kind: 'leaf', leaf: 1 },
    },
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
function logsumexp(values: number[]): number {
    const finite = values.filter(v => Number.isFinite(v));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((acc, v) => acc + Math.exp(v - m), 0));
}

const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(0.08, 0.11, 0.37, alphabet);
const newick = '((A:0.25,B:0.55)P:0.12,C:0.80)R;';
const A_seq = '01', B_seq = '10', C_seq = '1';

const fixturePath = path.join(__dirname, '../../experiments/oracle/fixtures/cases/marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json');
const bossFixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
console.log(`Boss fixture: ${bossFixture.per_alignment.length} alignments, log_z=${bossFixture.log_z.toFixed(6)}`);

// Coarsen boss by multiLeafMatchKey
const bossByKey = new Map<string, number[]>();
for (const entry of bossFixture.per_alignment) {
    const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
    const key = multiLeafMatchKey(matches);
    if (!bossByKey.has(key)) bossByKey.set(key, []);
    bossByKey.get(key)!.push(entry.log_p);
}

const target = makeTarget(params);
const maxTotalCols = 5;  // 3-leaf with leaves 2+2+1=5; allow only 0-1 internal-only cols
const minCols = Math.max(A_seq.length, B_seq.length, C_seq.length);
const chainByKey = new Map<string, number[]>();
const uniqueHistories = new Map<string, true>();

let enumerated = 0;
for (let totalCols = minCols; totalCols <= maxTotalCols; totalCols++) {
    for (const A_cols of kSubsets(totalCols, A_seq.length)) {
        for (const B_cols of kSubsets(totalCols, B_seq.length)) {
            for (const C_cols of kSubsets(totalCols, C_seq.length)) {
                for (let P_pat = 0; P_pat < (1 << totalCols); P_pat++) {
                    for (let R_pat = 0; R_pat < (1 << totalCols); R_pat++) {
                        enumerated++;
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
                        if (uniqueHistories.has(hh)) continue;
                        uniqueHistories.set(hh, true);
                        const ll = target(parsed.history);
                        if (!Number.isFinite(ll)) continue;
                        const key = historyToMultiLeafKey(parsed.history);
                        if (!chainByKey.has(key)) chainByKey.set(key, []);
                        chainByKey.get(key)!.push(ll);
                    }
                }
            }
        }
    }
}

console.log(`Enumerated: ${enumerated}, unique histories: ${uniqueHistories.size}`);
console.log(`Chain multi-leaf-match buckets: ${chainByKey.size}`);
console.log(`Boss  multi-leaf-match buckets: ${bossByKey.size}`);

const allKeys = new Set<string>();
for (const k of chainByKey.keys()) allKeys.add(k);
for (const k of bossByKey.keys()) allKeys.add(k);

const rows: Array<{ key: string; chainLogZ: number; bossLogZ: number; delta: number }> = [];
for (const key of allKeys) {
    const cLogZ = logsumexp(chainByKey.get(key) ?? []);
    const bLogZ = logsumexp(bossByKey.get(key) ?? []);
    rows.push({ key, chainLogZ: cLogZ, bossLogZ: bLogZ, delta: cLogZ - bLogZ });
}
rows.sort((a, b) => b.chainLogZ - a.chainLogZ);

let maxDelta = 0;
console.log('\nTop 30 buckets by chain mass:');
for (const r of rows.slice(0, 30)) {
    if (Math.abs(r.delta) > Math.abs(maxDelta)) maxDelta = r.delta;
    const cStr = Number.isFinite(r.chainLogZ) ? r.chainLogZ.toFixed(6) : '-Inf';
    const bStr = Number.isFinite(r.bossLogZ) ? r.bossLogZ.toFixed(6) : '-Inf';
    console.log(`  ${cStr.padStart(10)}  ${bStr.padStart(10)}  Δ=${r.delta.toFixed(6).padStart(10)}  ${r.key.slice(0, 50) || '(empty)'}`);
}
console.log(`\nmax |Δ| across all multi-leaf-match buckets: ${maxDelta.toFixed(6)}`);
