/**
 * Direct SampleMidpoint reproducer. Call SampleMidpoint N times with
 * the exact same inputs as the bimodal AS std iter's context, and
 * compare empirical to claim.
 *
 * If empirical matches claim here but not in the AS context, then the
 * inputs differ (and the bug is in AS-level construction).
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { mersenneTwisterRNG } from '../rng';
import { SampleMidpoint, logSampledMidpointPathProb } from '../mcmc';
import { SmideStatePath, SmideStateIndex } from '../smide';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function main() {
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(0.08, 0.11, 0.37, alphabet);
    // 2-node history: R (root, 4 wildcard residues) and B (leaf, '01' padded with gaps to 4)
    // R-B branch length = 0.67 (= t_RP + t_PB)
    // R-B alignment: matches the std iter's input (post-deg state). We use a placeholder
    // alignment of length 4 (4 R residues, 2 B residues) — actual alignment doesn't
    // affect SampleMidpoint (only branchLength.get(l, n) is read).
    const h = parseTreeAndMSA(
        '(B:0.67)R;',
        new Map([
            ['R', '****'],
            ['B', '01--'],
        ]),
        alphabet,
    ).history;
    const R = h.nodeName.nameToNode.get('R')!;
    const B = h.nodeName.nameToNode.get('B')!;

    // phi_ln = [S, D, M, M, D, E] (4 R-residues, 2 B-residues)
    // This is the R→B path computed at peel time as ComposeSmideStatePaths of
    // initial ψ_RP and ψ_PB (from the bimodal fixture's std iter context).
    const phi_ln: SmideStatePath = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE,
    ];

    const t_lm = 0.12;

    // To call SampleMidpoint, we need to pretend there's an m node that we'll insert.
    // SampleMidpoint internally constructs h_m via SplitBranch. The choice of m's
    // numeric ID is arbitrary (as long as it doesn't collide); let's pick 2.
    const M_node = 2;

    const N = 10000;
    const outcomes = new Map<string, { count: number; claims: number[] }>();
    for (let i = 0; i < N; i++) {
        const rng = mersenneTwisterRNG(700000 + i);
        try {
            const [phi_lm, phi_mn, h_m, logProb] = SampleMidpoint(
                rng, R, M_node, B, h, phi_ln, t_lm, params,
            );
            const key = `lm=[${phi_lm.join(',')}] mn=[${phi_mn.join(',')}]`;
            if (!outcomes.has(key)) outcomes.set(key, { count: 0, claims: [] });
            const o = outcomes.get(key)!;
            o.count++;
            o.claims.push(logProb);
        } catch (e) {
            console.log(`call ${i} failed: ${(e as Error).message}`);
        }
    }

    console.log(`\nN=${N}, distinct outcomes: ${outcomes.size}\n`);
    const rows: Array<{ key: string; n: number; empFreq: number; logEmp: number; claimMin: number; claimMax: number }> = [];
    for (const [key, o] of outcomes) {
        const empFreq = o.count / N;
        const logEmp = Math.log(empFreq);
        rows.push({
            key, n: o.count, empFreq, logEmp,
            claimMin: Math.min(...o.claims),
            claimMax: Math.max(...o.claims),
        });
    }
    rows.sort((a, b) => b.n - a.n);

    console.log(' count  emp_freq    log_emp  claim_min  claim_max  Δemp_vs_claim  key (≤60)');
    let sumExpClaim = 0;
    for (const r of rows.slice(0, 12)) {
        sumExpClaim += Math.exp(r.claimMin);
        const delta = r.logEmp - r.claimMin;
        console.log(
            `${String(r.n).padStart(6)}  ${r.empFreq.toFixed(5).padStart(10)}  ${r.logEmp.toFixed(4).padStart(10)}  ${r.claimMin.toFixed(4).padStart(9)}  ${r.claimMax.toFixed(4).padStart(9)}  ${delta.toFixed(4).padStart(14)}  ${r.key.slice(0, 60)}`
        );
    }
    let sumAll = 0;
    for (const r of rows) sumAll += Math.exp(r.claimMin);
    console.log(`\nΣ exp(claim) over observed = ${sumAll.toFixed(6)}`);
    console.log(`Σ exp(claim) top 12        = ${sumExpClaim.toFixed(6)}`);
}

main();
