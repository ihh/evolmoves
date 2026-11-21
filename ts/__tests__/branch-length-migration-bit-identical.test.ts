/**
 * F3.2 prerequisite — branch-length migration bit-identicality regression.
 *
 * This test pins down the EXACT behaviour of the current branch-length-as-
 * History-field setup so that the upcoming refactor (move branch lengths
 * to a canonical 'tree.branchLengths' slot in `ChainState.extra` and have
 * operators write via extraPatch instead of mutating
 * history.branchLength directly) does not perturb proposal behaviour
 * even one bit.
 *
 * The test runs a single seeded chain that exercises every topology-
 * changing move type (AlignSubtree, PG, PGA, NNI, NNIAlign, TreeScale,
 * BranchSlide) and captures a per-iteration trace of:
 *
 *   - move type sampled
 *   - logHR produced by the kernel
 *   - acceptance decision
 *   - final per-branch lengths after the move
 *
 * Assertions are against a GOLDEN snapshot embedded in the test (captured
 * by running the test once with `EVOLMOVES_WRITE_BL_GOLDEN=1` and pasting
 * the output into the file).  The golden is captured PRE-migration; the
 * refactor must reproduce it exactly.
 *
 * RE-BASELINED 2026-07-14: topology-move candidate enumeration is now CANONICAL (sorted-node/
 * BranchKey) order rather than Set-insertion order (the checkpoint/resume bit-identicality fix),
 * and the reattach pendant proposal is now a logNormal MULTIPLIER of the current pendant.  Both
 * legitimately change the trajectory (content-canonical selection + a state-scaled pendant); the
 * prior golden pinned the Set-order/Exp-pendant behaviour.  This one pins the corrected behaviour.
 *
 * RE-BASELINED 2026-07-15: a further mechanism of the same class — the Felsenstein PEEL root, once
 * `GetTreeNodes(...)[last]` (Set-insertion-ordered ⇒ resume-permuted), is now `canonicalRoot` (max
 * node id).  Root-independence holds only in exact arithmetic, so 8/30 records shifted at the ULP in
 * `logHR_bits` ONLY (no `accepted`/`moveType` flip).  Pins the resume-safe rooting.
 * ([[checkpoint-resume-safety-class]].)
 *
 * RE-BASELINED 2026-09-24: the root-PSWM batch Felsenstein kernel
 * (`felsenstein_batch_columns_log_profile`) moved from LOG space to rescaled PROBABILITY space
 * (doc/plans/rust-port.md §5, P0.1).  `logHistoryRootPSWM` — the proposal-side per-column root profile
 * that the alignment / attachment moves score — is machine-precision equal (~1e-12) but not
 * byte-identical to the log-space profile, so 5/30 records shifted at the ULP in `logHR_bits` ONLY
 * (max absΔ 3.6e-15; NO `accepted` / `moveType` / branch-length flip).  Pins the probspace-profile
 * behaviour; the probspace scalar path was already the shipped default.
 *
 * REGENERATED 2026-06-12: the prefels-cache root-orientation bug (see
 * ts/__tests__/prefels-cache-consistency.test.ts and ts/mcmc.ts
 * `makeTKFLogLikelihood`) was corrupting the target likelihood on same-tree/
 * different-root cache collisions — so the PREVIOUS golden enshrined corrupted
 * logHRs (first diverging at iter 16, a treeScale move: correct logHR ≈ 0 vs the
 * buggy golden's ≈ 3.07).  The fix makes the cache return exactly the uncached
 * (always-correct) value, verified bit-identical to a `EVOLMOVES_DISABLE_PREFELS_CACHE=1`
 * run; this golden was recaptured from that corrected trajectory.
 *
 * RE-BASELINED 2026-10-20: the native⇔wasm bit-identity fix (`detgemm`, #132/#133) changed the
 * reversible `exp(Q·t)` matmul reduction order (deterministic `wide::f64x4` fixed-combine, identical
 * native/wasm/TS by construction) ⇒ substitution-exp bytes shift.  5/30 records shifted at the ULP in
 * `logHR_bits` ONLY (no `accepted` / `moveType` flip — verified decision-preserving).  Pins the
 * detgemm-reduction behaviour.  ([[native-wasm-bit-identity]].)
 *
 * RE-BASELINED 2026-11-20: the TKF91 `γ` reformulation (#193) replaced the catastrophically
 * cancelling `1 − μβ/(λ(1−α))` — and its `(μ−λ)t < 1e-6` two-term Taylor cliff — with the
 * cancellation-free `α·S/(denomMix·(1−α))`, `S = d·φ(λt) + λ·φ(−dt)` (verified EXACT against
 * 80-digit mpmath).  `γ` is in the indel transition matrix, so every scored path density moves at
 * the ULP: 6/30 records shifted in `logHR_bits` ONLY — `moveType`, `accepted` and `branches` are
 * ALL unchanged across all 30 records (measured field by field, not read off the first jest
 * mismatch), i.e. NO accept flipped.  Worst |Δ logHR| 4.62e-14 (iter 5, pruneGraft).  Two of the
 * six are logHRs at the ULP floor of a Gibbs move (−1.44e-15 → −9.99e-16), whose large RELATIVE
 * change carries no information — the absolute figure is the meaningful one.  The companion
 * overflow repair (the log-space `tkfLogGammaS` arm) is NOT involved here: it only engages for
 * λt > ~709.78 and this fixture's longest branch is 2.01.  Pins the cancellation-free γ.
 *
 * Underscore-omitted from the filename per CLAUDE.md convention: this is
 * a *fast* suite regression, not a stat test — it must run every commit.
 */
import * as fs from 'fs';
import * as path from 'path';
import { runMCMC } from '../mcmc-runner';
import { parseTreeAndMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { History } from '../history';
import { parseBranch } from '../tree';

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
            ['a', 'AC-'],
            ['b', 'AC-'],
            ['c', '-AC'],
            ['d', '-AC'],
            ['e', '**-'],
            ['f', '-**'],
            ['g', '***'],
        ]),
        dnaAlphabet
    ).history;
}

// Stable serialisation of branch lengths: BranchKey is canonical "min,max".
function branchLengthsToSnapshot(h: History): Record<string, string> {
    const out: Record<string, string> = {};
    const entries = [...h.branchLength.entries()];
    entries.sort((a, b) => a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0);
    for (const [b, ℓ] of entries) {
        // Hex-encode the f64 bits for true bit-identicality (no
        // rounding via toString/toFixed).
        const buf = new ArrayBuffer(8);
        new Float64Array(buf)[0] = ℓ;
        const bytes = new Uint8Array(buf);
        let hex = '';
        for (let i = 0; i < 8; i++) hex += bytes[i].toString(16).padStart(2, '0');
        out[b] = hex;
    }
    return out;
}

interface IterRecord {
    iter: number;
    moveType: string;
    logHR: number;
    accepted: boolean;
    branchLengths: Record<string, string>;
}

describe('F3.2 prerequisite — branch-length migration bit-identicality', () => {
    test('seeded chain produces bit-identical trace across the refactor', async () => {
        const h0 = makeTestHistory();
        const params = dnaTKFParams();
        const records: IterRecord[] = [];

        await runMCMC(h0, {
            seed: 20260611,
            numIterations: 30,
            params,
            // Exercise every topology-changing move type roughly equally.
            // Order matters: this is the post-refactor invariant.
            moveWeights: {
                alignSubtree: 1,
                pruneGraftAlign: 1,
                pruneGraft: 1,
                nniAlign: 1,
                nni: 1,
                treeScale: 1,
                branchSlide: 1,
            } as any,
            subtreeExpansionProb: 0.5,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.1,
            // F2.10 minimal-envelope features are DEFAULT-ON as of 2026-07-10, which changes
            // the PGA/NNIA proposal trajectory.  This golden pins the PRE-migration (F3.2)
            // trajectory, an UNRELATED invariant captured under the flags-OFF behaviour, so we
            // pin the flags OFF here to preserve its reference trace.  The flags-ON path is
            // DB-gated separately (_stat_db_minimal_envelope / _stat_db_realign_only_when_necessary).
            realignOnlyWhenNecessary: false,
            minimalRealignEnvelope: false,
            skipSampledHistoriesStorage: true,
            onProposal: (
                _h_pre: any,
                _h_proposed: any,
                iter: number,
                moveType: string,
                accepted: boolean,
                _breakdown: any,
                _rngCallCountBefore?: number,
                logHR?: number,
            ) => {
                // Capture the move's actual full M-H logHR for THIS iteration
                // (1:1 per proposal).  A structural reject reports no logHR →
                // -Infinity (P(accept)=0), never NaN.  (Earlier this back-filled
                // from the COMPACTED result.logHRs, which misaligns by iteration
                // and produced spurious NaN tails — a recurring false alarm.)
                // branchLengths are back-filled in onSample (post-accept).
                records.push({
                    iter,
                    moveType,
                    logHR: logHR ?? -Infinity,
                    accepted,
                    branchLengths: {}, // back-filled at onSample
                });
            },
            onSample: (h: History, iter: number, moveType: string, accepted: boolean) => {
                // Find the matching record (same iter); back-fill the
                // post-move branch lengths.
                const r = records[records.length - 1];
                if (r.iter !== iter || r.moveType !== moveType || r.accepted !== accepted) {
                    throw new Error(
                        `onProposal / onSample iter mismatch: ` +
                        `record(${r.iter}, ${r.moveType}, ${r.accepted}) vs ` +
                        `event(${iter}, ${moveType}, ${accepted})`,
                    );
                }
                r.branchLengths = branchLengthsToSnapshot(h);
            },
        } as any);
        expect(records.length).toBe(30);

        // logHR is captured per-iteration in onProposal (1:1, no compacted-array
        // misalignment) — no back-fill needed.

        // Build a JSON trace.  Hex-encoded f64s make this true bit-identicality.
        const trace = records.map(r => ({
            iter: r.iter,
            moveType: r.moveType,
            // hex-encoded f64 bits of logHR
            logHR_bits: (() => {
                const buf = new ArrayBuffer(8);
                new Float64Array(buf)[0] = r.logHR;
                const bytes = new Uint8Array(buf);
                let hex = '';
                for (let i = 0; i < 8; i++) hex += bytes[i].toString(16).padStart(2, '0');
                return hex;
            })(),
            accepted: r.accepted,
            // sorted (BranchKey, f64-bits) pairs
            branches: r.branchLengths,
        }));

        const goldenPath = path.join(__dirname, '__data__', 'branch-length-migration-golden.json');
        if (process.env.EVOLMOVES_WRITE_BL_GOLDEN === '1') {
            // One-time capture: dump the trace to the golden file for
            // future regression tests.
            const dir = path.dirname(goldenPath);
            if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
            fs.writeFileSync(goldenPath, JSON.stringify(trace, null, 2));
            console.log(`[branch-length-migration] wrote golden to ${goldenPath}`);
            return;
        }

        if (!fs.existsSync(goldenPath)) {
            throw new Error(
                `Golden file missing: ${goldenPath}.\n` +
                `To capture the baseline (run once before the migration), execute:\n` +
                `  EVOLMOVES_WRITE_BL_GOLDEN=1 npx jest branch-length-migration-bit-identical.test.ts\n` +
                `and commit the resulting golden file.`,
            );
        }

        const golden = JSON.parse(fs.readFileSync(goldenPath, 'utf8'));

        // Bit-identicality assertion: trace must match the golden EXACTLY.
        // Per-iter mismatch reporting for debuggability.
        expect(trace.length).toBe(golden.length);
        for (let i = 0; i < trace.length; i++) {
            const expected = golden[i];
            const actual = trace[i];
            expect(actual.iter).toBe(expected.iter);
            expect(actual.moveType).toBe(expected.moveType);
            expect(actual.logHR_bits).toBe(expected.logHR_bits);
            expect(actual.accepted).toBe(expected.accepted);
            expect(Object.keys(actual.branches).sort()).toEqual(
                Object.keys(expected.branches).sort(),
            );
            for (const b of Object.keys(expected.branches)) {
                expect(actual.branches[b]).toBe(expected.branches[b]);
            }
        }
    });
});
