/**
 * AttachmentProposal-factoring bit-identicality regression (#90 → guards #91).
 *
 * Pins the EXACT behaviour of the current attachment-point machinery
 * (`proposeAttachmentPoint` + the PG/PGA/NNI/NNIAlign Hastings ratios, which
 * presently OMIT the attachment-selection Q-ratio because the uniform proposal
 * is symmetric) so the upcoming refactor — factor the attachment proposal +
 * reverse density out as a pluggable `AttachmentProposal`, default
 * `UniformAttachmentProposal` — does not perturb proposal behaviour one bit.
 *
 * The refactor is bit-identical iff (a) `UniformAttachmentProposal.sample`
 * makes the identical rng draws in the identical order as today's
 * `proposeAttachmentPoint`, and (b) the restored attachment Q-ratio term is
 * EXACTLY 0.0 for the uniform proposal (forward == reverse density).  This
 * guard fails loudly if either breaks.
 *
 * Exercises all four `proposeAttachmentPoint` consumers — PruneGraft,
 * PruneGraftAlign, NNI, NNIAlign — plus AlignSubtree for realistic chain state.
 *
 * Golden captured PRE-refactor by running once with
 *   EVOLMOVES_WRITE_ATTACH_GOLDEN=1 npx jest attachment-proposal-bit-identical
 * and committing ts/__tests__/__data__/attachment-proposal-golden.json.
 *
 * RE-BASELINED 2026-07-14: the attachment enumeration now iterates the tree in CANONICAL
 * (sorted node/BranchKey) order instead of Set-insertion order, so the same RNG draw picks a
 * content-determined candidate (the checkpoint/resume bit-identicality fix — a reconstructed
 * tree has the same branches in a different Set order).  That legitimately re-labels which RNG
 * value maps to which candidate ⇒ a different (but equally valid, uniform-over-the-same-set)
 * trajectory.  The prior golden pinned the Set-insertion-order artifact; this one pins the
 * content-canonical behaviour.  (The pendant proposal also changed to a logNormal multiplier.)
 *
 * RE-BASELINED 2026-07-15: a SECOND, distinct mechanism of the same bug class — the Felsenstein
 * PEEL root was selected positionally (`GetTreeNodes(...)[last]`), which a checkpoint round trip
 * permutes; it is now `canonicalRoot` (max node id).  Reversibility makes the likelihood
 * root-independent only in exact arithmetic, so 8/40 records shifted at the ULP in `logHR_bits`
 * ONLY — no `accepted` / `moveType` flipped (the sampled path is structurally identical).  The
 * new golden pins the resume-safe rooting.  ([[checkpoint-resume-safety-class]].)
 *
 * RE-BASELINED 2026-09-24: the root-PSWM batch Felsenstein kernel
 * (`felsenstein_batch_columns_log_profile`) moved from LOG space to rescaled PROBABILITY space
 * (doc/plans/rust-port.md §5, P0.1).  `logHistoryRootPSWM` (the proposal-side root profile these
 * PGA/NNIA moves score) is machine-precision equal (~1e-12) but not byte-identical, so 4/40 records
 * shifted at the ULP in `logHR_bits` ONLY (max absΔ 3.6e-15; no `accepted` / `moveType` flip).  Pins
 * the probspace-profile behaviour.
 *
 * RE-BASELINED 2026-10-20: the native⇔wasm bit-identity fix (`detgemm`, #132/#133) routes the
 * reversible `exp(Q·t)` matmul through a deterministic `wide::f64x4` fixed-combine reduction instead
 * of the old wasm scalar-sequential order (bit-identical native/wasm/TS by construction, but a
 * different reduction order ⇒ every substitution-exp byte shifts).  5/40 records shifted at the ULP in
 * `logHR_bits` ONLY (no `accepted` / `moveType` flip — verified decision-preserving).  Pins the
 * detgemm-reduction behaviour.  ([[native-wasm-bit-identity]].)
 *
 * RE-BASELINED 2026-11-20: the TKF91 `γ` reformulation (#193) replaced the catastrophically
 * cancelling `1 − μβ/(λ(1−α))` — and its `(μ−λ)t < 1e-6` two-term Taylor cliff — with the
 * cancellation-free `α·S/(denomMix·(1−α))`, `S = d·φ(λt) + λ·φ(−dt)` (verified EXACT against
 * 80-digit mpmath).  `γ` is in the indel transition matrix, so every scored path density moves at
 * the ULP: 8/40 records shifted in `logHR_bits` ONLY — `moveType`, `accepted` and `branches` are
 * ALL unchanged across all 40 records (measured field by field, not read off the first jest
 * mismatch), i.e. NO accept flipped.  Worst |Δ logHR| 5.68e-14 (iter 18, nni).  One of the eight
 * is a logHR at the ULP floor of a Gibbs move (2.78e-15 → 2.66e-15), whose large RELATIVE change
 * carries no information — the absolute figure is the meaningful one.  The companion overflow
 * repair (the log-space `tkfLogGammaS` arm) is NOT involved here: it only engages for
 * λt > ~709.78 and this fixture's longest branch is 2.31.  Pins the cancellation-free γ.
 *
 * Fast-suite regression (no underscore prefix): must run every commit.
 */
import * as fs from 'fs';
import * as path from 'path';
import { runMCMC } from '../mcmc-runner';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.1);
        }
    }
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
        dnaAlphabet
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

function branchLengthsToSnapshot(h: History): Record<string, string> {
    const out: Record<string, string> = {};
    const entries = [...h.branchLength.entries()].sort((a, b) => a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0);
    for (const [b, l] of entries) out[b] = f64hex(l);
    return out;
}

interface IterRecord {
    iter: number;
    moveType: string;
    logHR: number;
    accepted: boolean;
    branchLengths: Record<string, string>;
}

describe('AttachmentProposal factoring — bit-identicality', () => {
    test('seeded PG/PGA/NNI/NNIAlign chain produces a bit-identical trace across the refactor', async () => {
        const h0 = makeTestHistory();
        const params = dnaTKFParams();
        const records: IterRecord[] = [];

        await runMCMC(h0, {
            seed: 20260616,
            numIterations: 40,
            params,
            // All four proposeAttachmentPoint consumers + AlignSubtree.
            moveWeights: {
                alignSubtree: 1,
                pruneGraft: 1,
                pruneGraftAlign: 1,
                nni: 1,
                nniAlign: 1,
            } as any,
            subtreeExpansionProb: 0.5,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.1,
            // F2.10 minimal-envelope features are DEFAULT-ON as of 2026-07-10, which changes the
            // PGA/NNIA proposal trajectory.  This golden pins the attachment-proposal-factoring
            // refactor trace (an UNRELATED invariant captured under the flags-OFF behaviour), so
            // we pin the flags OFF here to preserve its reference.  The flags-ON path is DB-gated
            // separately (_stat_db_minimal_envelope / _stat_db_realign_only_when_necessary).
            realignOnlyWhenNecessary: false,
            minimalRealignEnvelope: false,
            skipSampledHistoriesStorage: true,
            onProposal: (
                _hPre: any, _hProp: any, iter: number, moveType: string, accepted: boolean,
                _breakdown?: any, _rngCallCountBefore?: number, logHR?: number,
            ) => {
                // 1:1 per-proposal logHR; a structural reject → -Infinity, never
                // NaN (avoids the compacted result.logHRs misalignment false alarm).
                records.push({ iter, moveType, logHR: logHR ?? -Infinity, accepted, branchLengths: {} });
            },
            onSample: (h: History, iter: number, moveType: string, accepted: boolean) => {
                const r = records[records.length - 1];
                if (r.iter !== iter || r.moveType !== moveType || r.accepted !== accepted) {
                    throw new Error(
                        `onProposal/onSample mismatch: record(${r.iter},${r.moveType},${r.accepted}) ` +
                        `vs event(${iter},${moveType},${accepted})`,
                    );
                }
                r.branchLengths = branchLengthsToSnapshot(h);
            },
        } as any);
        expect(records.length).toBe(40);
        // logHR captured per-iteration in onProposal (1:1) — no back-fill needed.

        const trace = records.map(r => ({
            iter: r.iter,
            moveType: r.moveType,
            logHR_bits: f64hex(r.logHR),
            accepted: r.accepted,
            branches: r.branchLengths,
        }));

        const goldenPath = path.join(__dirname, '__data__', 'attachment-proposal-golden.json');
        if (process.env.EVOLMOVES_WRITE_ATTACH_GOLDEN === '1') {
            const dir = path.dirname(goldenPath);
            if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
            fs.writeFileSync(goldenPath, JSON.stringify(trace, null, 2));
            // eslint-disable-next-line no-console
            console.log(`[attachment-proposal] wrote golden to ${goldenPath}`);
            return;
        }

        if (!fs.existsSync(goldenPath)) {
            throw new Error(
                `Golden file missing: ${goldenPath}.\n` +
                `Capture the baseline (run once BEFORE the AttachmentProposal refactor):\n` +
                `  EVOLMOVES_WRITE_ATTACH_GOLDEN=1 npx jest attachment-proposal-bit-identical\n` +
                `then commit the golden file.`,
            );
        }

        const golden = JSON.parse(fs.readFileSync(goldenPath, 'utf8'));
        expect(trace.length).toBe(golden.length);
        for (let i = 0; i < trace.length; i++) {
            const expected = golden[i], actual = trace[i];
            expect(actual.iter).toBe(expected.iter);
            expect(actual.moveType).toBe(expected.moveType);
            expect(actual.logHR_bits).toBe(expected.logHR_bits);
            expect(actual.accepted).toBe(expected.accepted);
            expect(Object.keys(actual.branches).sort()).toEqual(Object.keys(expected.branches).sort());
            for (const b of Object.keys(expected.branches)) {
                expect(actual.branches[b]).toBe(expected.branches[b]);
            }
        }
    });
});
