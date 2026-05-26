/**
 * Direct reproducer for the SampleMidpoint sampler/density mismatch.
 *
 * Bypasses AS, history, peel machinery. Just:
 *   1. Build triadHMM + elimHMM from bimodal-fixture-matching params.
 *   2. With a fixed input sigma (derived from phi_ln), run
 *      TriadForwardMatrix(elimHMM, sigma) → traceback → restore K times.
 *   3. For each sample, get the kernel's claimed logProb (=
 *      logReducedProb + logRestoredProb) AND record the outcome (the
 *      restored triad path).
 *   4. For each distinct outcome, compare empirical frequency to the
 *      kernel's claim AND to the independent
 *      analytical density (computed from triadHMM transitions / forward
 *      likelihood directly).
 *
 * If empirical ≠ kernel claim: sampler is biased relative to its own claim.
 * If kernel claim ≠ analytical: density formula has a bug.
 * If both agree: the JSONL grouping analysis was misleading.
 */
import { TKF92Params, TKF92JointPairHMM, TKF92CondPairHMM, TriadHMM, TriadElim,
         TriadForwardMatrix, TriadRestoreNullState, SplitTriadPath,
         TriadStateIndex, MidAlphabetSymIndex } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { logPathTransProb, StripPath } from '../hmm';
import { SmideStatePath, SmideStateIndex } from '../smide';
import { mersenneTwisterRNG } from '../rng';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function main() {
    // Bimodal fixture parameters
    const params = dnaParams(0.08, 0.11, 0.37, ['0', '1']);
    // Branch lengths from the bimodal fixture: t_RP=0.12, t_PB=0.55
    // For SampleMidpoint's std iter: t_lm = t_RP, t_mn = t_PB
    // Hence t_ln = t_RP + t_PB = 0.67
    const t_lm = 0.12;
    const t_mn = 0.55;

    const joint = new TKF92JointPairHMM(params, t_lm);
    const cond = new TKF92CondPairHMM(params, t_mn);
    const triadHMM = new TriadHMM(joint, cond);
    const elimHMM = TriadElim(triadHMM);

    // From the JSONL: phi_ln (R→B path) was composed from initial ψ. Sigma is
    // the mid-symbol sequence derived from phi_ln via StripPath.
    // The JSONL recorded the std iter's outcome that empirically appeared 256/257
    // times: phi_lm = [S,M,M,M,M,E], phi_mn = [S,D,M,M,D,E].
    //
    // For this to be consistent with phi_ln, the input phi_ln must be the
    // composition of these two. Sigma = StripPath of that composed path.
    // From data: phi_ln was [S,D,M,M,D,E] (R→B direction, 4 R-residues, 2 B).
    //
    // Equivalently, sigma in the triadHMM is the mid-alphabet symbol sequence
    // that the reducedTrace must emit:
    //   for phi_1 = [SS, MD, MM, MM, MD, EE] (the target outcome's triad path):
    //   emitted sigma = [D, M, M, D] (MD→D, MM→M, MM→M, MD→D)
    const phi_ln: SmideStatePath = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE,
    ];
    // StripPath removes S and E.
    const stripped = StripPath(phi_ln);

    // The stripped path elements are SMIDE states {M, I, D}. The Triad forward
    // DP takes MidAlphabet symbols {M, I, D}. SMIDE M=1, I=2, D=3; MidAlphabet
    // M=0, I=1, D=2 typically — let's check.
    // Per ts/tkf.ts (MidAlphabet): the convention is needed. Let's just print.
    console.log('phi_ln =', phi_ln);
    console.log('stripped =', stripped);

    // The TriadForwardMatrix takes MidAlphabetSymIndex inputs. The internal
    // mapping should align; but if there's a renumbering issue, here's where
    // it would manifest.
    const sigma: MidAlphabetSymIndex[] = stripped.map(s => {
        if (s === SmideStateIndex.SmideStateM) return MidAlphabetSymIndex.M;
        if (s === SmideStateIndex.SmideStateI) return MidAlphabetSymIndex.I;
        if (s === SmideStateIndex.SmideStateD) return MidAlphabetSymIndex.D;
        throw new Error(`bad SMIDE state in stripped: ${s}`);
    });
    console.log('sigma =', sigma);
    console.log('MidAlphabetSymIndex.M =', MidAlphabetSymIndex.M);
    console.log('MidAlphabetSymIndex.I =', MidAlphabetSymIndex.I);
    console.log('MidAlphabetSymIndex.D =', MidAlphabetSymIndex.D);

    // Compute forward DP normalizer
    const fwdMatrix = new TriadForwardMatrix(elimHMM, sigma);
    const logForwardLikelihood = fwdMatrix.logF[fwdMatrix.pathLength][TriadStateIndex.EE];
    console.log(`logForwardLikelihood = ${logForwardLikelihood.toFixed(6)}`);

    // ========================================================================
    // Sample N times
    // ========================================================================
    const N = 10000;
    const outcomes = new Map<string, { count: number; sampleLogProbs: number[] }>();

    for (let i = 0; i < N; i++) {
        const rng = mersenneTwisterRNG(900000 + i);
        // Build a NEW forward matrix per call (in case it has state)
        const fwd = new TriadForwardMatrix(elimHMM, sigma);
        const { path: reducedTrace, logProb: logReducedProb } = fwd.traceback(rng);
        const { path: restoredTrace, logProb: logRestoredProb } = TriadRestoreNullState(triadHMM, reducedTrace, rng);
        const [phi_lm, phi_mn_cond] = SplitTriadPath(restoredTrace);

        const key = `lm=[${phi_lm.join(',')}] mn=[${phi_mn_cond.join(',')}] triad=[${restoredTrace.join(',')}]`;
        if (!outcomes.has(key)) outcomes.set(key, { count: 0, sampleLogProbs: [] });
        const o = outcomes.get(key)!;
        o.count++;
        o.sampleLogProbs.push(logReducedProb + logRestoredProb);
    }

    // ========================================================================
    // Analytical claim: for each distinct outcome's triad path phi_1, compute
    //   logP1 + logP2 = logPathProb_1 - logForwardLikelihood
    //   (since logP1+logP2 = logPathTransProb(triadHMM, phi_1) - logFwdLik)
    // ========================================================================
    console.log(`\nN=${N} samples, ${outcomes.size} distinct outcomes\n`);
    const rows: Array<{ key: string; n: number; empFreq: number; logEmp: number; logSampleClaim: number; logAnalytical: number }> = [];
    for (const [key, o] of outcomes) {
        const empFreq = o.count / N;
        const logEmp = Math.log(empFreq);
        const logSampleClaim = o.sampleLogProbs[0]; // constant across calls
        // Independent analytical: phi_1's triad-path-transition prob / forward likelihood
        const triadPath: TriadStateIndex[] = key.match(/triad=\[(.*?)\]/)![1].split(',').map(s => parseInt(s) as TriadStateIndex);
        const logPathProb1 = logPathTransProb(triadHMM, triadPath);
        const logAnalytical = logPathProb1 - logForwardLikelihood;
        rows.push({ key, n: o.count, empFreq, logEmp, logSampleClaim, logAnalytical });
    }
    rows.sort((a, b) => b.n - a.n);

    console.log(' count  emp_freq    log_emp  sample_claim  analytical  Δemp_vs_claim  Δsmp_vs_anly');
    let sumExpSampleClaim = 0;
    let sumExpAnalytical = 0;
    for (const r of rows.slice(0, 12)) {
        sumExpSampleClaim += Math.exp(r.logSampleClaim);
        sumExpAnalytical += Math.exp(r.logAnalytical);
        const diff_emp_claim = r.logEmp - r.logSampleClaim;
        const diff_sample_anly = r.logSampleClaim - r.logAnalytical;
        console.log(
            `${String(r.n).padStart(6)}  ${r.empFreq.toFixed(5).padStart(10)}  ${r.logEmp.toFixed(4).padStart(10)}  ${r.logSampleClaim.toFixed(4).padStart(13)}  ${r.logAnalytical.toFixed(4).padStart(11)}  ${diff_emp_claim.toFixed(4).padStart(14)}  ${diff_sample_anly.toFixed(4).padStart(13)}`
        );
    }
    // Sum over ALL outcomes
    let sumAll1 = 0, sumAll2 = 0;
    for (const r of rows) {
        sumAll1 += Math.exp(r.logSampleClaim);
        sumAll2 += Math.exp(r.logAnalytical);
    }
    console.log(`\nΣ exp(sample_claim) over observed = ${sumAll1.toFixed(6)}  (should ≈ 1 if all reachable outcomes covered)`);
    console.log(`Σ exp(analytical) over observed   = ${sumAll2.toFixed(6)}`);
    console.log(`Σ exp(sample_claim) top 12        = ${sumExpSampleClaim.toFixed(6)}`);
}

main();
