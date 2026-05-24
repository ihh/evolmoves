/**
 * Per-bucket 2-leaf comparator: brute-force chain bucket marginal vs boss.
 * Fixture: (A:0.3, B:0.4)R; with A=01, B=01.  λ=0.10, μ=0.12, r=0.50.
 *
 * In 2-leaf, the root R has degree 2.  Histories vary in L_R (root
 * length) and in the pairwise alignments R-A, R-B.
 *
 * Boss per-alignment log_p is given by a sum over root sequences of
 * the pairwise probabilities.  If the chain's makeTKFLogLikelihood is
 * the same target, summing over chain histories within a leaf-MSA
 * bucket should give boss's per-alignment log_p.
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
        const pairs = alignment.getPairs()
            .map(([i, j]) => `${i}-${j}`).sort().join(',');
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

/** Boss 2-leaf token format: 'a:b' (no inner pair wrappers). */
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

function logsumexp(values: number[]): number {
    const finite = values.filter(v => Number.isFinite(v));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((acc, v) => acc + Math.exp(v - m), 0));
}

const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(0.10, 0.12, 0.50, alphabet);
const newick = '(A:0.3,B:0.4)R;';
const A_seq = '01', B_seq = '01';

const fixturePath = path.join(__dirname, '../../experiments/oracle/fixtures/cases/marginal_binary_lam010_mu012_r050_tA030_tB040_01v01.json');
const bossFixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
console.log(`Boss fixture: ${bossFixture.per_alignment.length} alignments, log_z=${bossFixture.log_z.toFixed(6)}`);

const bossByKey = new Map<string, number>();
for (const entry of bossFixture.per_alignment) {
    const key = entry.alignment.join('|');
    bossByKey.set(key, entry.log_p);
}

const target = makeTarget(params);
const maxTotalCols = 8;  // 2-leaf is fast; go larger
const minCols = Math.max(A_seq.length, B_seq.length);

const buckets = new Map<string, { logLs: number[]; nMSAs: number }>();
const uniqueHistories = new Map<string, true>();

let enumerated = 0, invalid = 0;
for (let totalCols = minCols; totalCols <= maxTotalCols; totalCols++) {
    for (const A_cols of kSubsets(totalCols, A_seq.length)) {
        for (const B_cols of kSubsets(totalCols, B_seq.length)) {
            for (let R_pat = 0; R_pat < (1 << totalCols); R_pat++) {
                enumerated++;
                const A_str = buildRow(totalCols, A_cols, A_seq);
                const B_str = buildRow(totalCols, B_cols, B_seq);
                const R_str = buildInternalRow(totalCols, R_pat);
                if (!allColumnsNonEmpty(totalCols, [A_str, B_str, R_str])) {
                    invalid++; continue;
                }
                let parsed;
                try {
                    parsed = parseTreeAndMSA(newick, new Map([
                        ['A', A_str], ['B', B_str], ['R', R_str],
                    ]), alphabet);
                } catch { invalid++; continue; }
                if (!isValidHistory(parsed.history)) { invalid++; continue; }
                const hh = historyHash(parsed.history);
                if (uniqueHistories.has(hh)) continue;
                uniqueHistories.set(hh, true);
                const ll = target(parsed.history);
                if (!Number.isFinite(ll)) continue;
                const tokens = leafMSAToken2leaf(parsed.history);
                const bucketKey = tokens.join('|');
                if (!buckets.has(bucketKey)) buckets.set(bucketKey, { logLs: [], nMSAs: 0 });
                const b = buckets.get(bucketKey)!;
                b.logLs.push(ll);
                b.nMSAs++;
            }
        }
    }
}

console.log(`Enumerated: ${enumerated}.  Invalid: ${invalid}.`);
console.log(`Unique histories: ${uniqueHistories.size}.`);
console.log(`Distinct buckets: ${buckets.size}.`);

let nMatch = 0, nMissingFromBoss = 0;
let maxDelta = 0, minDelta = 0;
const bucketRows: Array<{ key: string; chainLogZ: number; bossLogP: number; nHist: number; delta: number }> = [];
for (const [key, { logLs }] of buckets) {
    const chainLogZ = logsumexp(logLs);
    const bossLogP = bossByKey.get(key);
    if (bossLogP === undefined) {
        nMissingFromBoss++;
        bucketRows.push({ key, chainLogZ, bossLogP: NaN, nHist: logLs.length, delta: NaN });
        continue;
    }
    nMatch++;
    const delta = chainLogZ - bossLogP;
    if (Math.abs(delta) > Math.abs(maxDelta)) maxDelta = delta;
    if (delta < minDelta) minDelta = delta;
    bucketRows.push({ key, chainLogZ, bossLogP, nHist: logLs.length, delta });
}
let nMissingFromChain = 0;
for (const k of bossByKey.keys()) if (!buckets.has(k)) nMissingFromChain++;
console.log(`\nMatched: ${nMatch}, missing-from-boss: ${nMissingFromBoss}, missing-from-chain: ${nMissingFromChain}`);
console.log(`max |Δ|: ${maxDelta.toFixed(6)}, min Δ: ${minDelta.toFixed(6)}`);

bucketRows.sort((a, b) => b.chainLogZ - a.chainLogZ);
console.log('\nAll buckets:');
console.log('  chain.logZ    boss.log_p          Δ    #h  key');
for (const r of bucketRows) {
    const dStr = Number.isFinite(r.delta) ? r.delta.toFixed(6) : '(no boss)';
    const bStr = Number.isFinite(r.bossLogP) ? r.bossLogP.toFixed(6) : '(no boss)';
    console.log(`  ${r.chainLogZ.toFixed(6).padStart(9)}  ${bStr.padStart(10)}  ${dStr.padStart(10)}  ${r.nHist.toString().padStart(3)}  ${r.key}`);
}

const allChainLLs: number[] = [];
for (const { logLs } of buckets.values()) for (const ll of logLs) allChainLLs.push(ll);
const chainTotalLogZ = logsumexp(allChainLLs);
console.log(`\nTotal: chain log_z=${chainTotalLogZ.toFixed(6)}, boss log_z=${bossFixture.log_z.toFixed(6)}, Δ=${(chainTotalLogZ - bossFixture.log_z).toFixed(6)}`);
