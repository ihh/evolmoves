/**
 * Generate the MixDom block-DP parity fixture (#239 WGSL tier): for each d3f1 simulator-oracle
 * history, dump the FLATTENED MixDom precompute (`mixdomPrecompute` → flat typed arrays, the same
 * layout the Rust/WASM/WGSL kernels consume) plus the f64 reference `expected_log_z`
 * (`mixdomForwardDP`).  The Rust test `rust/tests/wgpu_mixdom_parity.rs` loads this, runs the GPU
 * block-DP + host inter-block, and compares to the f64 reference within 1e-3 (f32 WGSL tolerance).
 *
 *   npx tsx ts/experiments/rust-port/gen-mixdom-fixtures.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA, BuildMSA, History } from '../../history';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping, Alphabet } from '../../sequence';
import { mixdomPrecompute, mixdomForwardDP, MixDomParams, MixDomDomain, MixDomDPInputs } from '../../substmodels/mixdom';

const REPO = process.cwd();   // run from the repo root
const ORACLE = JSON.parse(fs.readFileSync(
    path.join(REPO, 'ts', '__tests__', '__data__', 'mixdom-sim-oracle.json'), 'utf8'));

const ALPHA: Alphabet = 'ARNDCQEGHILKMFPSTWYV'.split('');
const GAP = -1;

function domainQ(Sx: number[][], pi: number[]): DenseRateMatrix {
    const A = pi.length;
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPHA), pi);
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) if (a !== b) Q.setRate(a, b, Sx[a][b] * pi[b]);
    Q.setNegativeDiagonal();
    return Q;
}
function mixDomParamsFromModel(model: typeof ORACLE.model): MixDomParams {
    const domains: MixDomDomain[] = [];
    for (let d = 0; d < model.n_dom; d++) {
        domains.push({
            insRate: model.dom_ins[d], delRate: model.dom_del[d],
            rateMatrix: domainQ(model.S_exch[d], model.pi[d]),
            extMatrix: model.ext_matrix[d], fragDist: model.frag_weights[d],
        });
    }
    return { kappaMain: model.kappa_main, domDist: model.dom_weights, domains };
}
function historyFromFixture(fx: typeof ORACLE.fixtures[number]): History {
    const rowMap = new Map<string, string>();
    for (const [name, seq] of Object.entries(fx.leaf_seqs)) {
        rowMap.set(name, (seq as number[]).map((r) => (r === GAP ? '-' : ALPHA[r])).join(''));
    }
    for (const [name, pres] of Object.entries(fx.presence)) {
        if (name in fx.leaf_seqs) continue;
        rowMap.set(name, (pres as number[]).map((x) => (x === 1 ? '*' : '-')).join(''));
    }
    return parseTreeAndMSA(fx.newick, rowMap as never, ALPHA).history;
}

/** Flatten MixDomDPInputs to the kernels' row-major layout (uniform F asserted). */
function flatten(inp: MixDomDPInputs) {
    const { L, ndom, nb, logU, logBreal, logBroot, logExt, logNotext, logFrag, typeReal, typeRoot, profileId, logV, logKappa, log1mKappa } = inp;
    const F = logFrag[0].length;
    for (let d = 0; d < ndom; d++) if (logFrag[d].length !== F) throw new Error('non-uniform F');
    const log_u: number[] = [];
    for (let l = 0; l < L; l++) for (let d = 0; d < ndom; d++) log_u.push(logU[l][d]);
    const log_breal: number[] = [];
    for (let r = 0; r < nb; r++) for (let d = 0; d < ndom; d++) for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) log_breal.push(logBreal[r][d][i][j]);
    const log_broot: number[] = [];
    for (let d = 0; d < ndom; d++) for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) log_broot.push(logBroot[d][i][j]);
    const log_ext: number[] = [];
    for (let d = 0; d < ndom; d++) for (let f = 0; f < F; f++) for (let g = 0; g < F; g++) log_ext.push(logExt[d][f][g]);
    const log_notext: number[] = [];
    for (let d = 0; d < ndom; d++) for (let f = 0; f < F; f++) log_notext.push(logNotext[d][f]);
    const log_frag: number[] = [];
    for (let d = 0; d < ndom; d++) for (let g = 0; g < F; g++) log_frag.push(logFrag[d][g]);
    const type_real: number[] = [];
    for (let r = 0; r < nb; r++) for (let l = 0; l < L; l++) type_real.push(typeReal[r][l]);
    return {
        l: L, ndom, nb, f_frag: F,
        log_u, log_breal, log_broot, log_ext, log_notext, log_frag,
        type_real, type_root: [...typeRoot], profile_id: [...profileId], log_v: [...logV],
        log_kappa: logKappa, log_1m_kappa: log1mKappa,
    };
}

function main() {
    const params = mixDomParamsFromModel(ORACLE.model);
    const fixtures = ORACLE.fixtures.map((fx: typeof ORACLE.fixtures[number]) => {
        const history = historyFromFixture(fx);
        const inp = mixdomPrecompute(BuildMSA(history), history, params);
        const flat = flatten(inp);
        const expected_log_z = mixdomForwardDP(inp);
        return { name: fx.name, ...flat, expected_log_z };
    });
    const out = path.join(REPO, 'rust', 'tests', 'fixtures', 'mixdom_dp.json');
    // JSON.stringify maps ±Infinity/NaN to null; the log tables carry -Infinity (NEG_INF), so emit
    // explicit string sentinels the Rust loader maps back to true f64 ±inf/nan (NOT a finite proxy,
    // which would change the log-space arithmetic).
    const replacer = (_k: string, v: unknown) =>
        (typeof v === 'number' && !Number.isFinite(v))
            ? (v === Infinity ? 'inf' : v === -Infinity ? '-inf' : 'nan')
            : v;
    fs.writeFileSync(out, JSON.stringify({ fixtures }, replacer, 1));
    // eslint-disable-next-line no-console
    console.log(`wrote ${fixtures.length} fixtures → ${out}`);
    for (const f of fixtures) console.log(`  ${f.name}: L=${f.l} ndom=${f.ndom} nb=${f.nb} F=${f.f_frag} expected_log_z=${f.expected_log_z}`);
}
main();
