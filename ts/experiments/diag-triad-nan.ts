/** DIAGNOSTIC: find which (ellY, ellZ) make the triad logT[ID][ID] NaN, and which
 * intermediate (TKFProbs field / joint / cond matrix entry) is the first non-finite. */
import * as fs from 'fs';
import { TriadHMM, TriadStateIndex, ComputeTKFProbs, buildTKF91JointMatrixLog, buildTKF91CondMatrixLog } from '../tkf';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
const ID = TriadStateIndex.ID;

const grid = [-0.05, -0.001, 0, 1e-5, 1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.05, 0.08, 0.1, 0.2, 0.5, 1, 2, 5];
function nonfiniteFields(t: number): string {
    const p = ComputeTKFProbs(params, t) as any;
    const out: string[] = [];
    for (const k of ['logAlpha', 'log1mAlpha', 'logBeta', 'log1mBeta', 'logGamma', 'log1mGamma', 'alpha', 'beta', 'gamma']) {
        const v = p[k];
        if (typeof v === 'number' && Number.isNaN(v)) out.push(`${k}=NaN`);
        else if (typeof v === 'number' && !Number.isFinite(v) && v !== -Infinity) out.push(`${k}=${v}`);
    }
    return out.join(',');
}
function matNaN(m: number[][]): string {
    const out: string[] = [];
    for (let i = 0; i < m.length; i++) for (let j = 0; j < m[i].length; j++)
        if (Number.isNaN(m[i][j])) out.push(`[${i}][${j}]`);
    return out.join(' ');
}

console.log(`# scan triad logT[ID=${ID}][ID] over (ellY,ellZ); params λ=0.01 μ=0.011 r=0.5`);
let firstNaN: { y: number; z: number } | null = null;
for (const ellY of grid) {
    const row: string[] = [];
    for (const ellZ of grid) {
        const hmm = new TriadHMM(params, ellY, ellZ);
        const v = hmm.getLogTransitionMatrix()[ID][ID];
        row.push(Number.isNaN(v) ? 'NaN' : (v === -Infinity ? '-inf' : 'ok'));
        if (Number.isNaN(v) && !firstNaN) firstNaN = { y: ellY, z: ellZ };
    }
    console.log(`ellY=${ellY.toString().padStart(7)}: ${row.join(' ')}`);
}
if (firstNaN) {
    const { y, z } = firstNaN;
    console.log(`\n# FIRST NaN at ellY=${y}, ellZ=${z}. Tracing intermediates:`);
    console.log(`#   ComputeTKFProbs(ellY) nonfinite: ${nonfiniteFields(y) || '(none)'}`);
    console.log(`#   ComputeTKFProbs(ellZ) nonfinite: ${nonfiniteFields(z) || '(none)'}`);
    const jY = buildTKF91JointMatrixLog(ComputeTKFProbs(params, y));
    const cZ = buildTKF91CondMatrixLog(ComputeTKFProbs(params, z));
    console.log(`#   buildTKF91JointMatrixLog(ellY) NaN cells: ${matNaN(jY) || '(none)'}`);
    console.log(`#   buildTKF91CondMatrixLog(ellZ) NaN cells: ${matNaN(cZ) || '(none)'}`);
    // also try swapped and same-small
    console.log(`#   joint(ellZ) NaN: ${matNaN(buildTKF91JointMatrixLog(ComputeTKFProbs(params, z))) || '(none)'}`);
    console.log(`#   cond(ellY) NaN: ${matNaN(buildTKF91CondMatrixLog(ComputeTKFProbs(params, y))) || '(none)'}`);
} else {
    console.log('\n# no NaN found on this grid');
}
