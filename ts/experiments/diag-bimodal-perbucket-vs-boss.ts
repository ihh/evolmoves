/**
 * Brute-force chain bucket-marginal vs boss on the bimodal fixture itself.
 * Bucket by multiLeafMatchKey (same as bimodal mh_vs_exact test).
 *
 * Direct test: do P_chain(M1), P_chain(M4) equal P_boss(M1), P_boss(M4)?
 * If yes → bimodal failure is MCMC convergence.
 * If no  → still a residual model-equivalence-class difference.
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
const A_seq = '0101', B_seq = '01', C_seq = '01';

const fixturePath = path.join(__dirname, '../../experiments/oracle/fixtures/cases/marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
const bossFixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
const logZTarget = bossFixture.log_z_exact ?? bossFixture.log_z;
console.log(`Boss fixture: ${bossFixture.per_alignment.length} alignments, log_z=${logZTarget.toFixed(6)}`);

const bossByKey = new Map<string, number[]>();
for (const entry of bossFixture.per_alignment) {
    const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
    const key = multiLeafMatchKey(matches);
    if (!bossByKey.has(key)) bossByKey.set(key, []);
    bossByKey.get(key)!.push(entry.log_p);
}
console.log(`Boss buckets (multiLeafMatchKey): ${bossByKey.size}`);

const target = makeTarget(params);
const MAX = parseInt(process.env.MAX_TC ?? '5', 10);
console.log(`Running chain brute-force at maxTotalCols=${MAX} ...`);
const minCols = Math.max(A_seq.length, B_seq.length, C_seq.length);
const chainByKey = new Map<string, number[]>();
const uniqueHistories = new Map<string, true>();

let enumerated = 0, considered = 0;
const startMs = Date.now();
for (let totalCols = minCols; totalCols <= MAX; totalCols++) {
    for (const A_cols of kSubsets(totalCols, A_seq.length)) {
        for (const B_cols of kSubsets(totalCols, B_seq.length)) {
            for (const C_cols of kSubsets(totalCols, C_seq.length)) {
                for (let P_pat = 0; P_pat < (1 << totalCols); P_pat++) {
                    for (let R_pat = 0; R_pat < (1 << totalCols); R_pat++) {
                        enumerated++;
                        if (enumerated % 1000000 === 0) {
                            const elapsed = (Date.now() - startMs) / 1000;
                            process.stderr.write(`  enumerated ${enumerated/1e6}M, considered ${considered}, unique ${uniqueHistories.size}, elapsed ${elapsed.toFixed(0)}s\n`);
                        }
                        const A_str = buildRow(totalCols, A_cols, A_seq);
                        const B_str = buildRow(totalCols, B_cols, B_seq);
                        const C_str = buildRow(totalCols, C_cols, C_seq);
                        const P_str = buildInternalRow(totalCols, P_pat);
                        const R_str = buildInternalRow(totalCols, R_pat);
                        if (!allColumnsNonEmpty(totalCols, [A_str, B_str, C_str, P_str, R_str])) continue;
                        considered++;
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

console.log(`\nEnumerated: ${enumerated}, considered: ${considered}, unique histories: ${uniqueHistories.size}`);
console.log(`Chain buckets: ${chainByKey.size}, Boss buckets: ${bossByKey.size}`);

const allKeys = new Set<string>();
for (const k of chainByKey.keys()) allKeys.add(k);
for (const k of bossByKey.keys()) allKeys.add(k);

const rows: Array<{ key: string; chainLogZ: number; bossLogZ: number; delta: number; chainMass: number; bossMass: number }> = [];
const chainTotal = logsumexp(Array.from(chainByKey.values()).flat());
for (const key of allKeys) {
    const cLogZ = logsumexp(chainByKey.get(key) ?? []);
    const bLogZ = logsumexp(bossByKey.get(key) ?? []);
    rows.push({
        key, chainLogZ: cLogZ, bossLogZ: bLogZ, delta: cLogZ - bLogZ,
        chainMass: Number.isFinite(cLogZ) ? Math.exp(cLogZ - chainTotal) : 0,
        bossMass:  Number.isFinite(bLogZ) ? Math.exp(bLogZ - logZTarget) : 0,
    });
}
console.log(`\nChain log_z (sum of all buckets) = ${chainTotal.toFixed(6)}`);
console.log(`Boss  log_z = ${logZTarget.toFixed(6)}`);
console.log(`Total log_z Δ = ${(chainTotal - logZTarget).toFixed(6)}`);

rows.sort((a, b) => b.bossMass - a.bossMass);
console.log('\nTop 20 boss buckets:');
console.log('  chain.logZ      boss.logZ        Δ      P_chain      P_boss     key');
for (const r of rows.slice(0, 20)) {
    const cStr = Number.isFinite(r.chainLogZ) ? r.chainLogZ.toFixed(6) : '-Inf';
    const bStr = Number.isFinite(r.bossLogZ) ? r.bossLogZ.toFixed(6) : '-Inf';
    const dStr = Number.isFinite(r.delta) ? r.delta.toFixed(6) : '?';
    console.log(`  ${cStr.padStart(10)}  ${bStr.padStart(10)}  ${dStr.padStart(8)}  ${r.chainMass.toFixed(4).padStart(7)}  ${r.bossMass.toFixed(4).padStart(7)}  ${r.key.slice(0, 60) || '(empty)'}`);
}
