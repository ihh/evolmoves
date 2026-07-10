/**
 * EvolBrew 0D — candidateScorer bit-identicality + fwd/rev symmetry gate.
 *
 * The `attachmentPolicy.candidateScorer` residual `f_θ` (`\secref{pluggableattach}`) is
 * added INSIDE the single `scoreAll` enumeration the likelihood-weighted attachment policy
 * uses for BOTH the forward `sample` and the reverse `logHRContribution`.  This test pins
 * the always-off / when-off contract with the repo's hex-f64 chain-trajectory pattern
 * (`branch-length-migration-bit-identical`, `attachment-proposal-bit-identical`):
 *
 *  (1) NO scorer  ==  a ZERO scorer  (bit-identical chain — the always-off gate).  `+0` is
 *      exact, so every logit/logSumExp/pick/branch-length matches to the bit.  Also:
 *      logTrajectory ON == OFF (the logger sink is chain-neutral — no extra rng).
 *
 *  (2) The zero case does NOT catch a one-path-only injection (batch CLV vs scoreCarriedEdge
 *      fallback).  So a SECOND suite uses a FORCED-FALLBACK fixture (a degree-4 pruning node
 *      makes `makeCarriedCLVScorer` throw ⇒ the per-edge fallback path runs) and asserts (a)
 *      a NON-constant candidate-dependent residual genuinely SHIFTS the ∝-weight pick (⇒ it
 *      WAS injected on the fallback path — the two-scoreAll-path landmine), and (b) a
 *      CONSTANT residual leaves the pick UNCHANGED (cancellation ⇒ the injection is
 *      symmetric across candidates; a constant is not bit-exact through logSumExp, so the
 *      cancellation is asserted at the pick level, not the full chain).
 *
 * Fast-suite regression (no underscore prefix): runs every commit.
 */
import { runMCMC, likelihoodWeightedAttachmentProposal, AttachmentPoint,
    enumerateAttachmentCandidates, neighboursOf } from '../mcmc-runner';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { LogTargetTerm, ChainState, AttachScorerCtx } from '../priors';
import { Real } from '../mathutil';
import { degree, GetTreeNodes } from '../tree';
import { makeLinearResidualScorer } from '../nn/attach/train';
import { extractCandidateFeatures } from '../nn/attach/features';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeTestHistory() {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'],
            ['e', '**-'], ['f', '-**'], ['g', '***'],
        ]),
        dnaAlphabet,
    ).history;
}

function f64hex(x: number): string {
    const buf = new ArrayBuffer(8);
    new Float64Array(buf)[0] = x;
    const bytes = new Uint8Array(buf);
    let hex = '';
    for (let i = 0; i < 8; i++) hex += bytes[i].toString(16).padStart(2, '0');
    return hex;
}

/** A no-op prior term (constant logProb ⇒ chain-neutral), optionally carrying an
 *  attachmentPolicy.candidateScorer.  When the scorer is present-and-zero (or a constant)
 *  the chain MUST be bit-identical to the term WITHOUT any attachmentPolicy. */
function noopTerm(scorer?: (ctx: AttachScorerCtx) => Real): LogTargetTerm {
    return {
        name: 'noop',
        stateSchema: [],
        requiredConstraints: {},
        logProb: (_state: ChainState): Real => 0,   // chain-neutral (identical in every variant)
        operators: [],
        sampleInitial: () => new Map(),
        ...(scorer ? { attachmentPolicy: { candidateScorer: scorer } } : {}),
    } as LogTargetTerm;
}

/** Run a short likelihood-policy reattach chain and capture a hex-f64 trajectory
 *  (per-iteration logHR + sorted branch-length snapshot).  `logTrajectory` toggles the 0D
 *  trace capture (which must be chain-bit-neutral). */
async function runTrajectory(
    terms: LogTargetTerm[], logTrajectory = false,
    attachmentResidual?: (ctx: AttachScorerCtx) => Real,
): Promise<string[]> {
    const h0 = makeTestHistory();
    const params = dnaTKFParams();
    const rows: string[] = [];
    let lastBL = '';
    await runMCMC(h0, {
        seed: 20260701,
        numIterations: 60,
        params,
        priorTerms: terms,
        // The residual only rides in the 'likelihood' attachment policy.
        reattachAttach: 'likelihood',
        reattachAttachBeta: 1,
        logTrajectory,
        attachmentResidual,
        moveWeights: {
            alignSubtree: 1,
            pruneGraftAlign: 2,
            pruneGraft: 2,
            reattachMtm: 2,
        } as any,
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        onProposal: (
            _hPre: any, _hProp: any, iter: number, moveType: string, accepted: boolean,
            _breakdown?: any, _rngBefore?: number, logHR?: number,
        ) => {
            rows.push(`${iter}|${moveType}|${accepted}|${f64hex(logHR ?? -Infinity)}`);
        },
        onSample: (h: History) => {
            const entries = [...h.branchLength.entries()].sort((a, b) => a[0] - b[0]);
            lastBL = entries.map(([b, l]) => `${b}:${f64hex(l)}`).join(',');
            rows[rows.length - 1] += `|${lastBL}`;
        },
    } as any);
    return rows;
}

describe('candidateScorer — bit-identicality (always-off / when-off contract)', () => {
    test('NO scorer == ZERO scorer (hex-f64 chain-identical): the always-off gate', async () => {
        // The load-bearing contract: a term carrying `candidateScorer: () => 0` (the
        // absent-net default) is BIT-IDENTICAL to the same term WITHOUT any attachmentPolicy.
        // `+0` is exact, so every logit, logSumExp, pick, and branch length matches to the bit.
        const baseline = await runTrajectory([noopTerm()]);                    // no attachmentPolicy
        const zero = await runTrajectory([noopTerm(() => 0)]);                  // present, returns 0
        expect(baseline.length).toBe(60);
        expect(zero).toEqual(baseline);
    });

    test('logTrajectory ON == logTrajectory OFF (hex-f64 chain-identical): the logger is chain-neutral', async () => {
        // Capturing the trajectory fills a sink from ALREADY-computed logits (no extra rng)
        // and never feeds back into the chain, so turning it on must not perturb a single bit.
        const off = await runTrajectory([noopTerm(() => 0)], false);
        const on = await runTrajectory([noopTerm(() => 0)], true);
        expect(on).toEqual(off);
    });

    // NOTE on the CONSTANT residual: it cancels EXACTLY in `selectionLogQ` and in the
    // `pickProportionalLog` draw (mathematically — the design's "constant residual"
    // reduction), so the SELECTION decision is invariant.  But adding `+c` to every logit is
    // not float-BIT exact through `logSumExp`, so the full chain need not be bit-identical.
    // The bit-exact selection-cancellation is therefore asserted at the PICK level (same
    // chosen candidate under the same rng) in the forced-fallback suite below, which is the
    // right granularity for that claim.
});

// ---------------------------------------------------------------------------- //
// P1 — the LIVE learned residual wired via `MCMCConfig.attachmentResidual`.
// ---------------------------------------------------------------------------- //

// PARKED (2026-07-10): `makeLinearResidualScorer` now throws — axis-C must migrate to the selectssm Mamba
// before deployment (see nn-kernel-status). The shared candidateScorer-seam bit-identity + fwd/rev symmetry
// describes above/below still run (BMTR on main uses the same seam).
describe.skip('nn-residual (P1) — makeLinearResidualScorer wired via config.attachmentResidual', () => {
    test('NO residual == a ZERO-WEIGHT linear residual (hex-f64 chain-identical): the deploy-at-w0 gate', async () => {
        // Deploying the trained residual with all-zero weights must reproduce the base
        // likelihood-weighted chain byte-for-byte (the primary P1 regression: wiring the
        // residual path in did not perturb the DB-exact move).  `w·features = 0` exactly.
        const baseline = await runTrajectory([noopTerm()]);
        const zeroW = await runTrajectory([noopTerm()], false, makeLinearResidualScorer(new Float64Array(6)));
        expect(baseline.length).toBe(60);
        expect(zeroW).toEqual(baseline);
    });

    test('a NONZERO learned residual is ACTIVE (chain differs) and stays VALID (finite acceptance)', async () => {
        // A non-trivial weight vector must actually reshape the selection (⇒ the residual IS
        // consumed live), while every move still produces a finite M-H acceptance (no NaN/blowup
        // from the injected term).  Correctness (DB) rests on the canonical featurizer + the
        // firewall lemma, NOT on this activity check.
        const baseline = await runTrajectory([noopTerm()]);
        const w = new Float64Array([0.7, -1.3, 0.9, 0.0, 0.4, -0.6]);
        const active = await runTrajectory([noopTerm()], false, makeLinearResidualScorer(w));
        expect(active).not.toEqual(baseline);                      // the residual changed the chain
        for (const row of active) {
            const hex = row.split('|')[3];                         // the logHR hex field
            // -Infinity (structural reject) is allowed; NaN is not (would be an injected blowup).
            expect(hex).not.toBe(f64hex(NaN));
        }
    });

    test('makeLinearResidualScorer reads the ctx edge endpoints and zeroes at w=0', () => {
        const h = makeTestHistory();
        // A valid candidate (j internal degree-3, x a neighbour, (l,n) an enumerated target edge).
        let j = -1;
        for (const v of GetTreeNodes(h.tree)) if (degree(v, h.tree) === 3) { j = v; break; }
        const nbrs = neighboursOf(j, h.tree);
        const x = nbrs[0];
        const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
        expect(cands.length).toBeGreaterThan(0);
        const c = cands[0];
        const ctx: AttachScorerCtx = {
            contracted: h.tree, root: j, j, x, edge: { l: c.l, n: c.n }, sSubst: -0.25, history: h,
        };
        // w = 0 ⇒ exactly 0 (bit-identical firewall).
        expect(makeLinearResidualScorer(new Float64Array(6))(ctx)).toBe(0);
        // Nonzero ⇒ w · features(ctx), read from the SAME featurizer — verifies the scorer maps
        // ctx.edge.{l,n}/sSubst to the featurizer's l/n/sSubst (a mis-wire would diverge).
        const w = [0.5, -0.3, 0.2, 0.1, -0.4, 0.7];
        const f = extractCandidateFeatures({ history: h, j, x, l: c.l, n: c.n, sSubst: -0.25 });
        let expected = 0;
        for (let d = 0; d < 6; d++) expected += w[d] * f[d];
        expect(makeLinearResidualScorer(w)(ctx)).toBe(expected);
    });
});

// ---------------------------------------------------------------------------- //
// (2) Forced-fallback fwd/rev symmetry with a NON-CONSTANT residual.
// ---------------------------------------------------------------------------- //

/** A history whose pruning node `g` is degree-4 ⇒ `makeCarriedCLVScorer` throws (`nbrs`
 *  after removing x has length 3 ≠ 2) ⇒ the likelihood proposal takes the per-edge
 *  `scoreCarriedEdgeSub` FALLBACK path.  Its neighbours carry DEEPER structure so there are
 *  6 non-j-incident candidate branches (a star would give 0 candidates, unable to show a
 *  pick change). */
function forcedFallbackHistory(): History {
    return parseTreeAndMSA(
        '((a:1,b:1)p:1,(c:1,d:1)q:1,(e:1,f:1)r:1,z:1)g;',
        new Map([
            ['a', 'AC'], ['b', 'AC'], ['c', 'AC'], ['d', 'AC'], ['e', 'AC'], ['f', 'AC'], ['z', 'AC'],
            ['p', '**'], ['q', '**'], ['r', '**'], ['g', '**'],
        ]),
        dnaAlphabet,
    ).history;
}

/** A fixed-seed LCG (deterministic, standalone) so two proposals see IDENTICAL draws. */
function mkLCG(seed: number): () => number {
    let s = (seed >>> 0) || 1;
    return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; };
}

describe('candidateScorer — forced-fallback fwd/rev symmetry (two-scoreAll-path landmine)', () => {
    test('a NON-constant residual is injected on the FALLBACK path (changes the pick)', async () => {
        const params = dnaTKFParams();
        const h = forcedFallbackHistory();
        // Confirm the fixture forces the fallback path (degree-4 pruning node ⇒
        // makeCarriedCLVScorer throws ⇒ scoreAll uses the per-edge scoreCarriedEdgeSub).
        let j = -1;
        for (const v of GetTreeNodes(h.tree)) if (degree(v, h.tree) === 4) j = v;
        expect(degree(j, h.tree)).toBe(4);

        // A non-constant, candidate-DEPENDENT residual (a deterministic function of the
        // canonical edge endpoints + base score) — artificial but valid for this structural
        // test.  A LARGE coefficient guarantees it reshapes the ∝exp(logit) selection.
        const residual = (ctx: AttachScorerCtx): Real =>
            5.0 * (ctx.edge.l % 3) + 3.0 * (ctx.edge.n % 4) + (Number.isFinite(ctx.sSubst) ? 0 : 0);

        const propNoRes = likelihoodWeightedAttachmentProposal(params, 1, []);
        const propRes = likelihoodWeightedAttachmentProposal(params, 1, [residual]);

        // Same rng stream to both proposals ⇒ if the residual is injected on the fallback
        // path it MUST (for at least one seed) shift the ∝-weight pick.  A one-path-only
        // injection that skipped the fallback could never change the pick here.
        let changed = false;
        for (let seed = 1; seed <= 60 && !changed; seed++) {
            const a = await propNoRes.sample(forkRng(mkLCG(seed * 2654435761)), h, false) as AttachmentPoint | null;
            const b = await propRes.sample(forkRng(mkLCG(seed * 2654435761)), h, false) as AttachmentPoint | null;
            if (a && b && a.targetBranch !== b.targetBranch) changed = true;
        }
        expect(changed).toBe(true);   // ⇒ the residual WAS consumed on the fallback path.
    });

    test('a CONSTANT residual on the fallback path does NOT change the pick (cancellation ⇒ symmetric injection)', async () => {
        const params = dnaTKFParams();
        const h = forcedFallbackHistory();
        const propNoRes = likelihoodWeightedAttachmentProposal(params, 1, []);
        const propConst = likelihoodWeightedAttachmentProposal(params, 1, [() => 42.0]);
        // A constant cancels in selectionLogQ AND in pickProportionalLog (the +c shift is
        // invariant), so IF it is added identically to every candidate the pick is unchanged.
        // A one-candidate-only or one-path-only constant injection WOULD change it.
        for (let seed = 1; seed <= 30; seed++) {
            const a = await propNoRes.sample(forkRng(mkLCG(seed * 40503)), h, false) as AttachmentPoint | null;
            const b = await propConst.sample(forkRng(mkLCG(seed * 40503)), h, false) as AttachmentPoint | null;
            expect(a === null).toBe(b === null);
            if (a && b) {
                expect(a.targetBranch).toBe(b.targetBranch);
                expect(a.l).toBe(b.l);
                expect(a.n).toBe(b.n);
            }
        }
    });
});
