/**
 * Build LG+C10 / LG+C20 / LG+C60 empirical profile-mixture model files.
 *
 * "LG+CK" (IQ-TREE convention): a K-component empirical profile mixture in
 * which every component shares the LG exchangeabilities S_LG but carries its
 * own equilibrium distribution pi_c (an amino-acid composition profile) and
 * mixture weight w_c.  Per component:
 *
 *     Q_c[i][j] = S_LG[i][j] * pi_c[j]   (i != j),   normalized to mean rate 1
 *
 * Per-component rate-1 normalization is deliberate: the C-series models
 * among-site COMPOSITION heterogeneity, not rate heterogeneity (that is +Gamma's
 * job).  So all classes evolve at the same speed and differ only in their
 * equilibrium amino-acid frequencies.  The weighted mixture is therefore also
 * mean-rate-1, keeping branch lengths comparable with plain LG and LG+Gamma4.
 *
 * Profiles are the Le, Lartillot & Gascuel (2008) C-series, sourced verbatim
 * from bali-phy's haskell/SModel/CXX/C{10,20,60}.hs (numerically identical to
 * IQ-TREE2 and to the tkf-mixdom sister project).  Those vectors are in the
 * PAML/HMMER amino-acid order ARNDCQEGHILKMFPSTWYV, which is exactly lg.json's
 * `alphabet` ("arndcqeghilkmfpstwyv"), so NO reordering is required.
 *
 * Output: ts/__tests__/__data__/lg-c{10,20,60}.json in the BlockyRateMatrix
 * mixture format {mixture:[{weight,subrate,rootprob}]}, loadable via
 * blockyRateMatrixFromJSON and the CLI `-m` flag.  Pure data; no kernel changes.
 *
 * Run from the repo root:  node_modules/.bin/tsx ts/experiments/build-cseries-models.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import { blockyRateMatrixFromJSON } from '../submat';

const DATA_DIR = path.resolve(process.cwd(), 'ts/__tests__/__data__');
const HS_DIR = '/home/yam/baliphy/haskell/SModel/CXX';

const normalize = (xs: number[]): number[] => {
    const s = xs.reduce((a, b) => a + b, 0);
    return xs.map((x) => x / s);
};

/** Parse a bali-phy C-series Haskell module: every `piN = normalize $ [..20..]`
 *  line is a component profile (1-indexed); the `cKKMixtureWeights = normalize $
 *  [..K..]` line is the mixture weights.  Both are re-normalized (the `normalize`
 *  applied in the Haskell source). */
function parseHsProfiles(hsPath: string): { profiles: number[][]; weights: number[] } {
    const text = fs.readFileSync(hsPath, 'utf8');
    const piMap = new Map<number, number[]>();
    let weights: number[] | null = null;
    for (const line of text.split('\n')) {
        let m = line.match(/^pi(\d+)\s*=\s*normalize\s*\$\s*\[([^\]]*)\]/);
        if (m) {
            const idx = parseInt(m[1], 10);
            const nums = m[2].split(',').map((s) => parseFloat(s.trim())).filter((x) => Number.isFinite(x));
            if (nums.length !== 20) throw new Error(`${hsPath}: pi${idx} has ${nums.length} entries, expected 20`);
            piMap.set(idx, normalize(nums));
            continue;
        }
        m = line.match(/^c\d+MixtureWeights\s*=\s*normalize\s*\$\s*\[([^\]]*)\]/);
        if (m) {
            const nums = m[1].split(',').map((s) => parseFloat(s.trim())).filter((x) => Number.isFinite(x));
            weights = normalize(nums);
        }
    }
    if (!weights) throw new Error(`${hsPath}: no MixtureWeights line found`);
    const K = weights.length;
    const profiles: number[][] = [];
    for (let i = 1; i <= K; i++) {
        const p = piMap.get(i);
        if (!p) throw new Error(`${hsPath}: missing pi${i} (have ${piMap.size} profiles for K=${K})`);
        profiles.push(p);
    }
    return { profiles, weights };
}

/** Mean substitution rate of a rate matrix Q under equilibrium pi:
 *  sum_i pi_i * (-Q_ii) = sum_i pi_i * sum_{j!=i} Q_ij. */
function meanRate(Q: number[][], pi: number[]): number {
    const A = pi.length;
    let m = 0;
    for (let i = 0; i < A; i++) {
        let row = 0;
        for (let j = 0; j < A; j++) if (j !== i) row += Q[i][j];
        m += pi[i] * row;
    }
    return m;
}

function main(): void {
    const lg = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'lg.json'), 'utf8'));
    const alphabet: string[] = lg.alphabet.split('');
    const A = alphabet.length;
    if (A !== 20) throw new Error(`lg.json alphabet length ${A}, expected 20`);

    const piLG = alphabet.map((s) => {
        const v = lg.rootprob?.[s];
        if (v == null) throw new Error(`lg.json rootprob missing '${s}'`);
        return v as number;
    });
    // Q_LG[i][j] (off-diagonal rate i->j) from lg.json's subrate.
    const subLG = lg.subrate || lg.submat;
    const Qlg: number[][] = alphabet.map((ri) =>
        alphabet.map((cj) => (ri === cj ? 0 : (subLG[ri]?.[cj] ?? 0))),
    );
    // Recover symmetric exchangeabilities S[i][j] = Q_LG[i][j] / pi_LG[j], then
    // symmetrize defensively (lg.json is reversible to ~1e-15, so this is a no-op
    // to numerical precision but guards against asymmetric inputs).
    const S: number[][] = Array.from({ length: A }, () => Array(A).fill(0));
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) S[i][j] = Qlg[i][j] / piLG[j];
    for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) {
        const s = (S[i][j] + S[j][i]) / 2;
        S[i][j] = s;
        S[j][i] = s;
    }
    console.log(`LG self-check: mean rate from lg.json = ${meanRate(Qlg, piLG).toFixed(6)} (LG is normalized to 1)`);

    // The Le-Gascuel-Lartillot (2008) empirical profile series is C10..C60 in
    // steps of 10 (bali-phy / IQ-TREE ship exactly these; there is no "C5").
    for (const K of [10, 20, 30, 40, 50, 60]) {
        const { profiles, weights } = parseHsProfiles(path.join(HS_DIR, `C${K}.hs`));
        if (profiles.length !== K) throw new Error(`C${K}: parsed ${profiles.length} components, expected ${K}`);

        const mixture = profiles.map((piC, c) => {
            const Qc: number[][] = Array.from({ length: A }, () => Array(A).fill(0));
            for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Qc[i][j] = S[i][j] * piC[j];
            const scale = 1 / meanRate(Qc, piC); // normalize this component to mean rate 1
            const subrate: Record<string, Record<string, number>> = {};
            for (let i = 0; i < A; i++) {
                const row: Record<string, number> = {};
                for (let j = 0; j < A; j++) if (i !== j) row[alphabet[j]] = Qc[i][j] * scale;
                subrate[alphabet[i]] = row;
            }
            const rootprob: Record<string, number> = {};
            for (let i = 0; i < A; i++) rootprob[alphabet[i]] = piC[i];
            return { weight: weights[c], subrate, rootprob };
        });

        const model = {
            alphabet: lg.alphabet,
            insrate: lg.insrate,
            delrate: lg.delrate ?? lg.insrate,
            insextprob: lg.insextprob,
            delextprob: lg.delextprob ?? lg.insextprob,
            mixture,
        };
        const outPath = path.join(DATA_DIR, `lg-c${K}.json`);
        fs.writeFileSync(outPath, JSON.stringify(model, null, 1));

        // Load-back validation through the real loader.
        const brm = blockyRateMatrixFromJSON(model);
        const eqm = brm.getEqmProbs();
        const esum = eqm.reduce((a, b) => a + b, 0);
        const wsum = weights.reduce((a, b) => a + b, 0);
        // Per-component normalized mean rate (should each be ~1).
        const compRates = profiles.map((piC, c) => {
            const Qc: number[][] = Array.from({ length: A }, () => Array(A).fill(0));
            const sub = model.mixture[c].subrate;
            for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Qc[i][j] = sub[alphabet[i]][alphabet[j]];
            return meanRate(Qc, piC);
        });
        const minR = Math.min(...compRates), maxR = Math.max(...compRates);
        console.log(
            `lg-c${K}.json: K=${K} comps | weightSum=${wsum.toFixed(8)} | ` +
            `augStates=${eqm.length} (expect ${A * K}) | eqmSum=${esum.toFixed(8)} | ` +
            `per-comp rate in [${minR.toFixed(6)}, ${maxR.toFixed(6)}] | -> ${outPath}`,
        );
    }
}

main();
