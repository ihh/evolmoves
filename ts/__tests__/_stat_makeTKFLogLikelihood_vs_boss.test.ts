/**
 * Brute-force log_z with History deduplication.
 *
 * Per user's note: "Multiple MSAs do indeed collapse to the same
 * History because the evolmoves History doesn't track insert/delete
 * order".  Specifically, the relative position of internal-only
 * columns (cols with only P or R residues) doesn't affect any
 * pairwise alignment — those MSAs all map to the same History.  My
 * earlier brute force counted them separately.
 *
 * Dedup approach: build the History from each enumerated MSA, hash it
 * by (seqLens, per-branch pairwise alignments), keep one
 * makeTKFLogLikelihood per unique History.
 *
 * Compares to:
 *   - target boss oracle    (standard TKF92, our right answer)    = -9.6195
 *   - proposal boss oracle  (ν-singlet evolmoves preset)          = -10.0063
 */
import {
    TKF92Params, TKF92JointPairHMM,
    tkf92MarginalLengthLogProb, tkf92RegularizedSingletLogProb,
} from '../tkf';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { parseTreeAndMSA, isValidHistory, BuildMSA, History } from '../history';
import { GetTreeNodes, degree, parseBranch } from '../tree';
import { logPairAlignGapProb } from '../hmm';
import { ColumnLogProb, precomputeFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';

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

/** Hash a history canonically: seqLens + sorted per-branch pairwise alignments.
 *  Two MSAs that map to the same set of pairwise alignments (= same matched
 *  pairs per branch) give the same hash. */
function historyHash(history: History): string {
    const parts: string[] = [];
    // seqLens (sorted by node id).
    const seqLenEntries: [number, number][] = [];
    for (const [node, len] of history.seqLen) seqLenEntries.push([node, len]);
    seqLenEntries.sort((a, b) => a[0] - b[0]);
    parts.push('seqLen=' + seqLenEntries.map(([n, l]) => `${n}:${l}`).join(','));
    // Pairwise alignments (sorted by branch key).
    const branchEntries: string[] = [];
    for (const [branch, alignment] of history.pairwise) {
        const pairs = alignment.getPairs()
            .map(([i, j]) => `${i}-${j}`)
            .sort()
            .join(',');
        branchEntries.push(`${branch}:${pairs}`);
    }
    branchEntries.sort();
    parts.push('pairwise=[' + branchEntries.join(';') + ']');
    return parts.join('|');
}

function makeTarget(
    params: TKF92Params,
    correctionLogProbFn: (L: number, indel: TKF92Params['indel']) => number,
): (h: History) => number {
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
            logL -= (d - 1) * correctionLogProbFn(history.seqLen.get(node)!, params.indel);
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

describe('Deduplicated brute-force log_z', () => {
    it('enumerates MSAs, deduplicates Histories, sums makeTKFLogLikelihood', async () => {
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.08, 0.11, 0.37, alphabet);
        const newick = '((A:0.25,B:0.55)P:0.12,C:0.80)R;';
        const A_seq = '01', B_seq = '10', C_seq = '1';
        const log_z_target_boss     = -9.619516;
        const log_z_proposal_oracle = -10.006333;

        const target_TKF92root = makeTarget(params, tkf92MarginalLengthLogProb);
        const target_nuSinglet = makeTarget(params, tkf92RegularizedSingletLogProb);

        const uniqueHistories = new Map<string, { ll_TKF92root: number; ll_nuSinglet: number; nMSAsMappedHere: number }>();

        const maxTotalCols = 4;
        let enumerated = 0, invalid = 0, duplicates = 0;
        const minCols = Math.max(A_seq.length, B_seq.length, C_seq.length);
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
                                if (!allColumnsNonEmpty(totalCols, [A_str, B_str, C_str, P_str, R_str])) {
                                    invalid++; continue;
                                }
                                let history;
                                try {
                                    history = parseTreeAndMSA(newick, new Map([
                                        ['A', A_str], ['B', B_str], ['C', C_str],
                                        ['P', P_str], ['R', R_str],
                                    ]), alphabet).history;
                                } catch { invalid++; continue; }
                                if (!isValidHistory(history)) { invalid++; continue; }
                                const hash = historyHash(history);
                                if (uniqueHistories.has(hash)) {
                                    uniqueHistories.get(hash)!.nMSAsMappedHere++;
                                    duplicates++;
                                    continue;
                                }
                                const ll1 = target_TKF92root(history);
                                const ll2 = target_nuSinglet(history);
                                if (!Number.isFinite(ll1)) continue;
                                uniqueHistories.set(hash, {
                                    ll_TKF92root: ll1,
                                    ll_nuSinglet: ll2,
                                    nMSAsMappedHere: 1,
                                });
                            }
                        }
                    }
                }
            }
        }

        // Sum exp(ll) over unique histories (NOT weighted by nMSAs).
        let mx_TKF = -Infinity, sm_TKF = 0;
        let mx_nu  = -Infinity, sm_nu  = 0;
        const collisionCounts: number[] = [];
        for (const { ll_TKF92root, ll_nuSinglet, nMSAsMappedHere } of uniqueHistories.values()) {
            collisionCounts.push(nMSAsMappedHere);
            if (ll_TKF92root > mx_TKF) {
                if (mx_TKF !== -Infinity) sm_TKF *= Math.exp(mx_TKF - ll_TKF92root);
                mx_TKF = ll_TKF92root;
                sm_TKF += 1;
            } else sm_TKF += Math.exp(ll_TKF92root - mx_TKF);
            if (ll_nuSinglet > mx_nu) {
                if (mx_nu !== -Infinity) sm_nu *= Math.exp(mx_nu - ll_nuSinglet);
                mx_nu = ll_nuSinglet;
                sm_nu += 1;
            } else sm_nu += Math.exp(ll_nuSinglet - mx_nu);
        }
        const log_z_TKF_dedup = mx_TKF + Math.log(sm_TKF);
        const log_z_nu_dedup  = mx_nu  + Math.log(sm_nu);

        const totalCollisions = collisionCounts.reduce((a, b) => a + b, 0);
        const maxCollisions = collisionCounts.reduce((a, b) => Math.max(a, b), 0);

        // eslint-disable-next-line no-console
        console.log(`\n=== Deduplicated brute force ===`);
        // eslint-disable-next-line no-console
        console.log(`Enumerated: ${enumerated}.  Invalid: ${invalid}.  Duplicates: ${duplicates}.`);
        // eslint-disable-next-line no-console
        console.log(`Unique Histories: ${uniqueHistories.size}.  Total MSAs mapped: ${totalCollisions}.`);
        // eslint-disable-next-line no-console
        console.log(`Mean MSAs/History: ${(totalCollisions / uniqueHistories.size).toFixed(2)}.  Max: ${maxCollisions}.`);
        // eslint-disable-next-line no-console
        console.log(``);
        // eslint-disable-next-line no-console
        console.log(`log_z_target_boss      = ${log_z_target_boss.toFixed(6)}`);
        // eslint-disable-next-line no-console
        console.log(`log_z_proposal_oracle  = ${log_z_proposal_oracle.toFixed(6)}`);
        // eslint-disable-next-line no-console
        console.log(`variant (dedup'd)                                        log_z          Δ vs target     Δ vs proposal`);
        // eslint-disable-next-line no-console
        console.log(`TKF92-root  (current makeTKFLogLikelihood)              ${log_z_TKF_dedup.toFixed(6).padStart(9)}     ${(log_z_TKF_dedup - log_z_target_boss).toFixed(6).padStart(9)}     ${(log_z_TKF_dedup - log_z_proposal_oracle).toFixed(6).padStart(9)}`);
        // eslint-disable-next-line no-console
        console.log(`ν-singlet   (boss-evolmoves preset root)               ${log_z_nu_dedup.toFixed(6).padStart(9)}     ${(log_z_nu_dedup  - log_z_target_boss).toFixed(6).padStart(9)}     ${(log_z_nu_dedup  - log_z_proposal_oracle).toFixed(6).padStart(9)}`);

        expect(true).toBe(true);
    }, 1800000);
});
