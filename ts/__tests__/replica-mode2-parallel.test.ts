/**
 * Task #69 — Mode-2 (dated time-tree) tree priors on the PARALLEL replica rung path.
 *
 * The worker-FREE half of the gate (the worker-pool end-to-end serial==parallel bit-identity needs the
 * tsx loader, so it lives in ts/experiments/diag-mode2-parallel-equiv.ts — run under `npx tsx`).  Here
 * we pin, under jest:
 *   1. DRIFT GUARD (the load-bearing one): for every non-structured tree-prior descriptor, the live term
 *      `build(opts, ctx)` and `buildTerm(buildSpec(opts, ctx))` are the SAME term — equal logProb on a
 *      Mode-2 fixture (and equal throw/finite/-Inf behaviour).  This is what makes the worker's
 *      `buildTerm(spec)` reconstruction faithful to the main thread's live term.
 *   2. CODEC CONSTRUCTION: every new Mode-2 term-codec spec round-trips through `buildTerm` (and
 *      `assertCloneableTermSpec` — the specs are structured-clone-safe for the worker boundary).
 *   3. STRUCTURED priors (BDMM/MASCO/SEIR-PhyDyn) intentionally have NO `buildSpec` (they read per-leaf
 *      demes from leafAnnotations, dropped by the cigar boundary — a named Increment-2 follow-up).
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes, Children, BranchKey, Node } from '../tree';
import { ChainState, StateSlot } from '../priors';
import { buildTerm, assertCloneableTermSpec, LogTargetTermSpec } from '../term-codec';
import { treePriorRegistry } from '../timetree/tree-prior-registry';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';

const alphabet: Alphabet = ['0', '1'];
function binParams(): TKF92Params {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
    Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.08, mu: 0.11, r: 0.37 } };
}
const h0 = parseTreeAndMSA(
    '((A:0.2,B:0.2)P:0.15,C:0.3)R;',
    new Map([['A', '011'], ['B', '010'], ['C', '001'], ['P', '***'], ['R', '***']] as any),
    alphabet,
).history;

function mode2State(): ChainState {
    const nodes = [...GetTreeNodes(h0.tree)].sort((a, b) => a - b);
    const r = Math.max(...nodes);
    const nt = new Map<Node, number>();
    const visit = (n: number): number => {
        const kids = Children(n, h0.tree, r);
        if (kids.length === 0) { nt.set(n, 0); return 0; }
        let t = 0; for (const c of kids) t = Math.max(t, visit(c) + 0.4);
        nt.set(n, t); return t;
    };
    visit(r);
    const cr = new Map<BranchKey, number>();
    for (const bk of h0.tree) cr.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nt)],
        ['tree.clockRates', clockRatesStateSlot(cr)],
        ['tree.root', rootStateSlot(r)],
    ]);
    return { history: h0, extra };
}

/** Construct a term (may throw at construction — a domain validator) THEN evaluate its logProb (may throw),
 *  capturing either throw.  Comparing this outcome between `build` and `buildTerm(buildSpec)` is the drift
 *  guard: identical opts ⇒ identical validator ⇒ identical throw-or-value; a drifted field (present in one,
 *  omitted in the other) surfaces as a different throw stage OR a different logProb. */
async function probe(make: () => { logProb: (s: ChainState) => number } | Promise<{ logProb: (s: ChainState) => number }>, st: ChainState): Promise<{ v?: number; threw: boolean }> {
    try { const term = await make(); return { v: term.logProb(st), threw: false }; }
    catch { return { threw: true }; }
}

describe('Mode-2 tree priors on the parallel replica rung path — worker-free gate (task #69)', () => {
    const params = binParams();
    // Non-empty demes so the STRUCTURED descriptors' `build` doesn't process.exit on empty deme data; the
    // drift guard then compares build vs buildTerm(buildSpec) construction + logProb (the structured priors'
    // logProb throws on the fixture's missing param slots / annotations — probe compares that symmetrically).
    const ctx = { mascoDemes: ['x', 'y'], bdmmTypes: ['x', 'y'], seirPhydynDemes: ['x', 'y'] };
    const st = mode2State();

    // Empty CLI opts ⇒ each descriptor's num()/int() coercions fall through to the term's own defaults;
    // enough to exercise that build and buildSpec resolve the SAME opts.
    const withSpec = treePriorRegistry.filter(d => typeof d.buildSpec === 'function');
    const structured = treePriorRegistry.filter(d => typeof d.buildSpec !== 'function');

    it('EVERY registry tree prior exposes a buildSpec (Inc 1 non-structured + Inc 2 structured)', () => {
        const names = withSpec.map(d => d.flagKey).sort();
        expect(names).toEqual([
            // Inc 1 (non-structured):
            'bdsir', 'bdsky', 'birthDeath', 'epiinf', 'fbd',
            'growthCoalescentExp', 'growthCoalescentLogistic', 'phydyn', 'yule',
            // Inc 2 (structured phylogeographic — via the name-keyed leafAnnotations channel):
            'bdmm', 'masco', 'seirPhydyn',
        ].sort());
        expect(structured.map(d => d.flagKey)).toEqual([]); // none left without a spec
    });

    // The drift guard runs BOTH empty opts (defaults) AND a fully-POPULATED opts (every optionKey set to a
    // distinct value): the populated case is what catches a field present in build() but omitted (or read
    // from a different key) in buildSpec() — a divergence invisible under empty opts (both resolve undefined).
    // Distinct per-key values also catch a SWAPPED opts key (build reads opts.A, buildSpec reads opts.B).
    function populatedOpts(optionKeys: string[] | undefined): Record<string, string> {
        const o: Record<string, string> = {};
        (optionKeys ?? []).forEach((k, i) => { o[k] = String(1.1 + i * 0.13); }); // parseable as num/int, splittable as a list, truthy as bool
        return o;
    }
    for (const d of treePriorRegistry.filter(x => typeof x.buildSpec === 'function')) {
        // The STRUCTURED priors' `build` has process.exit deme-length validators (mascoNe/initMig sized to K),
        // deliberately NOT mirrored in buildSpec (build runs first on the main thread) — the generic populator
        // would trip them (an uncatchable process.exit, not a drift).  So run empty-opts only for them.
        const isStructured = (d.requiresLeafAnnotations?.length ?? 0) > 0;
        const cases: (readonly [string, Record<string, unknown>])[] = isStructured
            ? [['empty opts', {}]]
            : [['empty opts', {}], ['populated opts', populatedOpts(d.optionKeys)]];
        for (const [label, cliOpts] of cases) {
            it(`${d.flagKey} [${label}]: buildSpec is clone-safe + buildTerm-constructs, and equals build (drift guard)`, async () => {
                const spec = d.buildSpec!(cliOpts, ctx);
                // Clone-safe (structured-clone-able for the worker boundary) + a valid discriminated spec.
                expect(() => assertCloneableTermSpec(spec)).not.toThrow();
                expect(JSON.parse(JSON.stringify(spec))).toEqual(spec); // no functions/Maps that break transport
                // The drift guard: the worker's buildTerm(spec) must be the SAME term as the main thread's
                // live build(opts) — identical construct-then-logProb behaviour on the Mode-2 fixture (finite,
                // -Inf, or both-throw, whether the throw is at construction [a domain validator] or logProb).
                const a = await probe(() => buildTerm(spec, { base: params }), st);
                const b = await probe(() => d.build(cliOpts, ctx), st);
                expect(a.threw).toBe(b.threw);
                if (!a.threw) expect(Object.is(a.v, b.v)).toBe(true);
            });
        }
    }
});
