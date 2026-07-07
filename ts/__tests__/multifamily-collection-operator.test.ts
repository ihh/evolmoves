/**
 * F2.8 — the pooled-Gibbs CollectionOperator (cross-family shared-parameter
 * resampling).  A CollectionOperator proposes a data-informed step pooled across
 * ALL families; the multi-family runner accepts it through the DB-validated
 * `globalMetropolisStep` (the Σ_f M-H test, shared prior once).
 *
 * Two things this gate establishes:
 *  (a) SAFETY (DB-correctness is INHERITED): the composition samples the EXACT
 *      pooled posterior regardless of how good the pooled proposal is — even a
 *      proposal that (buggily) pools only one family still has the correct
 *      stationary, because the Σ_f accept corrects it.
 *  (b) VALUE (pooling): an EXACT pooled-conditional proposal is an independence
 *      sampler from the posterior ⇒ ~100% accept; pooling only one family is far
 *      less efficient (lower accept).  This is why the operator pools all families.
 */
import { globalMetropolisStep, GlobalMoveTarget } from '../multifamily-mcmc';
import { CollectionOperator, StateSlot } from '../priors';
import { mersenneTwisterRNG, forkRng } from '../rng';

const G = 21; // grid theta ∈ {0..20}
const llF = (theta: number, peak: number) => -0.5 * ((theta - peak) / 4) ** 2;
const FAM_PEAKS = [6, 14]; // two families
const prior = (theta: number) => -0.5 * ((theta - 3) / 5) ** 2;
const sumFam = (theta: number) => FAM_PEAKS.reduce((a, p) => a + llF(theta, p), 0);

const softmaxGrid = (logw: number[]) => {
    const m = Math.max(...logw);
    const w = logw.map((x) => Math.exp(x - m));
    const Z = w.reduce((a, b) => a + b, 0);
    return w.map((x) => x / Z);
};
const grid = [...Array(G).keys()];
const exactPooled = softmaxGrid(grid.map((t) => sumFam(t) + prior(t)));
const fam0Only = softmaxGrid(grid.map((t) => llF(t, FAM_PEAKS[0]) + prior(t))); // ignores family 1
const tv = (p: number[], q: number[]) => 0.5 * p.reduce((a, x, i) => a + Math.abs(x - q[i]), 0);

const gExtra = (theta: number): Map<string, StateSlot> => new Map([['theta', { kind: 'RealArray', value: [theta] }]]);
const getTheta = (g: Map<string, StateSlot>): number => (g.get('theta')!.value as number[])[0];

const target: GlobalMoveTarget = {
    familyDataLogLik: (g) => FAM_PEAKS.map((p) => llF(getTheta(g), p)),
    globalLogPrior: (g) => prior(getTheta(g)),
};

/** An independence-sampler CollectionOperator drawing θ' from grid-distribution
 *  `q` (its idea of the pooled conditional), with the matching logHR. */
function makeOp(name: string, q: number[]): CollectionOperator {
    return {
        name,
        proposeCollection: (_families, globalExtra, rng) => {
            const u = rng();
            let acc = 0, tp = G - 1;
            for (let t = 0; t < G; t++) { acc += q[t]; if (u < acc) { tp = t; break; } }
            const cur = getTheta(globalExtra);
            // independence sampler: logHR = log q(cur) − log q(prop)
            const logHR = Math.log(Math.max(q[cur], 1e-300)) - Math.log(Math.max(q[tp], 1e-300));
            return { proposed: gExtra(tp), logHR };
        },
    };
}

async function runChain(op: CollectionOperator, steps: number, burn: number) {
    const rng = mersenneTwisterRNG(20260629);
    let g = gExtra(10);
    let ll = target.familyDataLogLik(g) as number[];
    const counts = new Array<number>(G).fill(0);
    let accepted = 0;
    for (let s = 0; s < steps; s++) {
        const p = (await op.proposeCollection([], g, forkRng(rng)))!;
        const res = await globalMetropolisStep(rng, g, ll, { proposed: p.proposed, logHR: p.logHR }, target);
        if (res.accepted) { g = res.globalExtra; ll = res.currentLL; accepted++; }
        if (s >= burn) counts[getTheta(g)]++;
    }
    const total = steps - burn;
    return { emp: counts.map((c) => c / total), accRate: accepted / steps };
}

describe('CollectionOperator + globalMetropolisStep — pooled cross-family resampling', () => {
    test('the two proposal distributions genuinely differ (so the test can tell pooling apart)', () => {
        expect(tv(exactPooled, fam0Only)).toBeGreaterThan(0.1);
    });

    test('SAFETY: exact-pooled proposal samples the exact pooled posterior at ~100% accept', async () => {
        const r = await runChain(makeOp('exactPooled', exactPooled), 40000, 4000);
        expect(tv(r.emp, exactPooled)).toBeLessThan(0.04);
        // an independence sampler FROM the posterior ⇒ M-H accept ratio is exactly 1.
        expect(r.accRate).toBeGreaterThan(0.99);
    });

    test('SAFETY+VALUE: pooling only ONE family STILL samples the correct pooled posterior (Σ_f accept corrects it), but is far less efficient', async () => {
        const exact = await runChain(makeOp('exactPooled', exactPooled), 60000, 6000);
        const fam0 = await runChain(makeOp('fam0Only', fam0Only), 60000, 6000);
        // DB-correctness is INHERITED: both chains have the correct stationary.
        expect(tv(fam0.emp, exactPooled)).toBeLessThan(0.05);
        // ...but pooling all families is the efficient choice (much higher accept).
        expect(fam0.accRate).toBeLessThan(exact.accRate);
        expect(exact.accRate - fam0.accRate).toBeGreaterThan(0.1);
    });
});
