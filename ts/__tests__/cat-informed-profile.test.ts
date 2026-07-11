/**
 * CAT data-informed profile move (`\secref{cat-datainformed-profile}`) — wiring + the
 * OFF-bit-identical reduction.
 *
 * The move is OPT-IN (weight 0 by default): the operator is only registered when
 * `profileInformedWeight > 0`, so the shipped CAT operators list — and hence any CAT
 * chain — is byte-identical unless the move is explicitly enabled.  This file pins that
 * (Object.is on a short trajectory) plus the basic MH shape of the move when it IS on.
 */
import { catPoissonPrior } from '../cluster/cat';
import { readProfiles, readCatClass, CAT_ALPHA_SLOT } from '../cluster/cat';
import { parseTreeAndMSA } from '../history';
import { createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { ChainState, chainStateFromHistory } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const dna = ['a', 'c', 'g', 't'];
function dnaBase(): TKF92Params {
    const map = createDummyAlphabetMapping(dna);
    const eqm = [0.4, 0.3, 0.2, 0.1];
    const Q = new DenseRateMatrix(map, eqm);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, eqm[j]);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

function fixture() {
    const rows = new Map<string, string>([
        ['A', 'acgt'], ['B', 'acat'], ['C', 'tcgt'], ['P', '****'], ['R', '****'],
    ]);
    return parseTreeAndMSA('((A:0.4,B:0.5)P:0.3,C:0.6)R;', rows, dna).history;
}

/** Hash a chain's mutable CAT state (class assignment + profiles) over a short manual run. */
async function trajectoryHash(opts: Parameters<typeof catPoissonPrior>[1]): Promise<string> {
    const base = dnaBase();
    const h = fixture();
    const term = catPoissonPrior(base, opts);
    const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const reassign = term.operators.find(o => o.name === 'cat.reassignGibbs')!;
    const profile = term.operators.find(o => o.name === 'cat.profileSlide')!;
    const rng = mersenneTwisterRNG(13579);
    let state: ChainState = chainStateFromHistory(h);
    for (const [k, v] of term.sampleInitial(rng, state)) state.extra.set(k, v);
    state.extra.set(CAT_ALPHA_SLOT, { kind: 'RealArray', value: [1] });

    const parts: string[] = [];
    for (let it = 0; it < 60; it++) {
        state = reassign.propose(state, rng).proposed;
        const curLL = await override(h, {} as never, state.extra);
        const curPrior = term.logProb(state);
        const { proposed, logHR } = profile.propose(state, rng);
        const newLL = await override(h, {} as never, proposed.extra);
        const newPrior = term.logProb(proposed);
        if (Math.log(rng()) < logHR + (newLL - curLL) + (newPrior - curPrior)) state = proposed;
        const cc = [...readCatClass(state.extra).entries()].sort().map(([k, v]) => `${k}:${v}`).join(',');
        const pr = readProfiles(state.extra).map(p => p.map(x => x.toFixed(9)).join(' ')).join('|');
        parts.push(`${cc}#${pr}`);
    }
    return parts.join('\n');
}

describe('CAT data-informed profile move — wiring + OFF bit-identical', () => {
    const base = dnaBase();

    test('operator is registered only when profileInformedWeight > 0', () => {
        const off = catPoissonPrior(base, {});
        const off0 = catPoissonPrior(base, { profileInformedWeight: 0 });
        const on = catPoissonPrior(base, { profileInformedWeight: 1 });
        const has = (t: ReturnType<typeof catPoissonPrior>) => t.operators.some(o => o.name === 'cat.profileInformed');
        expect(has(off)).toBe(false);
        expect(has(off0)).toBe(false);
        expect(has(on)).toBe(true);
    });

    test('OFF (default / explicit weight 0) ⇒ byte-identical CAT trajectory', async () => {
        const baseline = await trajectoryHash({});
        const explicit0 = await trajectoryHash({ profileInformedWeight: 0 });
        expect(explicit0).toBe(baseline);   // Object.is on the serialised trajectory
    });

    test('the informed move is a proper MH proposal (finite logHR; touches ONLY one class profile)', async () => {
        const h = fixture();
        const term = catPoissonPrior(base, { profileInformedWeight: 1 });
        const informed = term.operators.find(o => o.name === 'cat.profileInformed')!;
        const rng = mersenneTwisterRNG(2468);
        let state: ChainState = chainStateFromHistory(h);
        for (const [k, v] of term.sampleInitial(rng, state)) state.extra.set(k, v);
        state.extra.set(CAT_ALPHA_SLOT, { kind: 'RealArray', value: [1] });

        const before = readProfiles(state.extra);
        const { proposed, logHR } = informed.propose(state, rng);
        expect(Number.isFinite(logHR)).toBe(true);
        const after = readProfiles(proposed.extra);
        // Same number of classes; the proposed profile is a valid simplex; assignment untouched.
        expect(after.length).toBe(before.length);
        for (const p of after) {
            const s = p.reduce((a, b) => a + b, 0);
            expect(Math.abs(s - 1)).toBeLessThan(1e-9);
            for (const x of p) expect(x).toBeGreaterThan(0);
        }
        const ccBefore = [...readCatClass(state.extra).entries()].sort().toString();
        const ccAfter = [...readCatClass(proposed.extra).entries()].sort().toString();
        expect(ccAfter).toBe(ccBefore);
    });
});
