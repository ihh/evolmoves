/**
 * Verify chain-vs-boss agreement after coarsening by matched-residue-pair set.
 *
 * Per user: chain's makeTKFLogLikelihood sums out indel orderings via the
 * 2F1 hypergeometric in logGapProb.  So at the per-leaf-MSA-string level,
 * chain and boss disagree (they sum different equivalence classes).
 *
 * But: if we coarsen by "set of (A_i, B_j) matched pairs" (ignoring indel
 * column orderings), the two should agree.  We re-bucket the 2-leaf result
 * accordingly and compare.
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

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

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
function logsumexp(values: number[]): number {
    const finite = values.filter(v => Number.isFinite(v));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((acc, v) => acc + Math.exp(v - m), 0));
}

/**
 * Extract the matched-pair set from an alignment.  Two leaves: A and B.
 * Each column of the alignment is one of: 'a:b' (match), 'a:' (A-only),
 * ':b' (B-only).  We walk the columns and track the cursor position in
 * each leaf, recording (A_i, B_j) for matched columns.
 */
function matchedPairSet2leafFromTokens(tokens: string[]): string {
    let i = -1, j = -1;
    const pairs: string[] = [];
    for (const tok of tokens) {
        // Parse 'a:b' (where a or b may be empty)
        const colonIdx = tok.indexOf(':');
        if (colonIdx < 0) throw new Error(`bad token: ${tok}`);
        const a = tok.slice(0, colonIdx);
        const b = tok.slice(colonIdx + 1);
        if (a !== '') i++;
        if (b !== '') j++;
        if (a !== '' && b !== '') pairs.push(`A${i}:B${j}`);
    }
    pairs.sort();
    return pairs.join(',');
}

function leafMSAToken2leaf(history: History): string[] {
    const msa = BuildMSA(history);
    const A = history.nodeName.nameToNode.get('A')!;
    const B = history.nodeName.nameToNode.get('B')!;
    const tokens: string[] = [];
    for (const col of msa) {
        const residues = ColumnResidues(col, history.seqs);
        const a = residues.get(A) ?? '';
        const b = residues.get(B) ?? '';
        if (a === '' && b === '') continue;
        tokens.push(`${a}:${b}`);
    }
    return tokens;
}

const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(0.10, 0.12, 0.50, alphabet);
const newick = '(A:0.3,B:0.4)R;';
const A_seq = '01', B_seq = '01';

const fixturePath = path.join(__dirname, '../../experiments/oracle/fixtures/cases/marginal_binary_lam010_mu012_r050_tA030_tB040_01v01.json');
const bossFixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
console.log(`Boss fixture: ${bossFixture.per_alignment.length} alignments, log_z=${bossFixture.log_z.toFixed(6)}`);

// Coarsen boss alignments by matched-pair-set
const bossByPairSet = new Map<string, number[]>();
for (const entry of bossFixture.per_alignment) {
    const pairSet = matchedPairSet2leafFromTokens(entry.alignment);
    if (!bossByPairSet.has(pairSet)) bossByPairSet.set(pairSet, []);
    bossByPairSet.get(pairSet)!.push(entry.log_p);
}

const target = makeTarget(params);
const maxTotalCols = 10;
const minCols = Math.max(A_seq.length, B_seq.length);
const chainByPairSet = new Map<string, number[]>();
const uniqueHistories = new Map<string, true>();

for (let totalCols = minCols; totalCols <= maxTotalCols; totalCols++) {
    for (const A_cols of kSubsets(totalCols, A_seq.length)) {
        for (const B_cols of kSubsets(totalCols, B_seq.length)) {
            for (let R_pat = 0; R_pat < (1 << totalCols); R_pat++) {
                const A_str = buildRow(totalCols, A_cols, A_seq);
                const B_str = buildRow(totalCols, B_cols, B_seq);
                const R_str = buildInternalRow(totalCols, R_pat);
                if (!allColumnsNonEmpty(totalCols, [A_str, B_str, R_str])) continue;
                let parsed;
                try {
                    parsed = parseTreeAndMSA(newick, new Map([
                        ['A', A_str], ['B', B_str], ['R', R_str],
                    ]), alphabet);
                } catch { continue; }
                if (!isValidHistory(parsed.history)) continue;
                const hh = historyHash(parsed.history);
                if (uniqueHistories.has(hh)) continue;
                uniqueHistories.set(hh, true);
                const ll = target(parsed.history);
                if (!Number.isFinite(ll)) continue;
                const tokens = leafMSAToken2leaf(parsed.history);
                const pairSet = matchedPairSet2leafFromTokens(tokens);
                if (!chainByPairSet.has(pairSet)) chainByPairSet.set(pairSet, []);
                chainByPairSet.get(pairSet)!.push(ll);
            }
        }
    }
}

console.log(`Unique chain histories: ${uniqueHistories.size}`);
console.log(`Chain matched-pair-set buckets: ${chainByPairSet.size}`);
console.log(`Boss  matched-pair-set buckets: ${bossByPairSet.size}`);

// Compare coarsened buckets
const allKeys = new Set<string>();
for (const k of chainByPairSet.keys()) allKeys.add(k);
for (const k of bossByPairSet.keys()) allKeys.add(k);

console.log('\nCoarsened (matched-pair-set) comparison:');
console.log('  matched-pair-set                      chain.logZ    boss.logZ          Δ');
const rows: Array<{ key: string; chainLogZ: number; bossLogZ: number; delta: number }> = [];
for (const key of allKeys) {
    const cLogZ = logsumexp(chainByPairSet.get(key) ?? []);
    const bLogZ = logsumexp(bossByPairSet.get(key) ?? []);
    rows.push({ key, chainLogZ: cLogZ, bossLogZ: bLogZ, delta: cLogZ - bLogZ });
}
rows.sort((a, b) => b.chainLogZ - a.chainLogZ);
let maxDelta = 0;
for (const r of rows) {
    if (Math.abs(r.delta) > Math.abs(maxDelta)) maxDelta = r.delta;
    const cStr = Number.isFinite(r.chainLogZ) ? r.chainLogZ.toFixed(6) : '-Inf';
    const bStr = Number.isFinite(r.bossLogZ) ? r.bossLogZ.toFixed(6) : '-Inf';
    console.log(`  ${(r.key || '(empty set)').padEnd(38)}  ${cStr.padStart(10)}  ${bStr.padStart(10)}  ${r.delta.toFixed(6).padStart(10)}`);
}
console.log(`\nmax |Δ| across matched-pair-set buckets: ${maxDelta.toFixed(6)}`);
