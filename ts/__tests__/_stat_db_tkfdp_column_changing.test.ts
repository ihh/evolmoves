/**
 * DP-6 correctness gate (statistical) — the column-changing realign's DETAILED BALANCE on the
 * JOINT (alignment, partition) posterior (LaTeX `\secref{tkfdp-column-changing}`,
 * eq tkfdp-column-changing-accept; born-only repair, `doc/archive/proposals/dp6-born-only-amendment.md`).
 *
 * EXACT-ORACLE across-chain gate (the gold standard, tau-FREE).  This replaced the earlier
 * within-chain visit-ratio driver (`stat-tkfdp-column-changing-db.ts`), whose
 * autocorrelation-adjusted CIs rely on a per-state Geyer tau that is UNDER-estimated 1.4-7x on the
 * sticky alignment-mode indicators — manufacturing borderline single-seed "violations" that average
 * to ~0 across seeds (the 2026-06-27 3-probe workflow finding; see `analyze-tkfdp-exact.ts`).  The
 * born-only repair exposed this directly: it accepts ~3.4x more often than the old region-based
 * repair (it no longer dissolves persisting couplings), and the different — better — mixing tripped
 * the tau-underestimated CI on one borderline state at the default seed even though the tau-free
 * exact-oracle says detailed balance holds.  So this gate now drives the exact oracle.
 *
 * Mechanism: spawn K independent chains of `stat-tkfdp-column-changing-exact.ts` (each emits, per
 * visited joint state, its visit count AND the EXACT unnormalised logπ from the runner's own target
 * composition — deterministic given the fixed tree/branches), then `analyze-tkfdp-exact.ts` compares
 * each chain's empirical frequency to the exact normalised π̂ (softmax of logπ over the visited
 * union) and sizes the MC error from the spread across the independent chains (no tau anywhere).
 *
 * Asserted (all stable across seeds; both born-only n=0 and n=1 cleared them with wide margin):
 *  - `maxLogPiDisagree ~ 0`: the SAME joint state scored the SAME logπ in every chain — the
 *    determinism/no-double-scoring check a born-only column-diff bug (e.g. mis-keying created vs
 *    persisting) would break.
 *  - aggregate `TV(meanEmp, exact π̂)` at/near the n=0 baseline floor (0.0138).
 *  - no gross per-state bias (`maxAbsZReliable` bounded); a real sign-error in the coupling-excess
 *    correction or repair ratio drives a reliable state's z far past this with an 8/0 above/below
 *    split (the broken DP-6b n>0 double-count hit TV 0.044).
 *  - non-vacuity: a large visited support with coupled (PAIR) reliable states, so the coupling-excess
 *    correction — the genuinely new physics — is actually exercised, not just the singleton path.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';
import * as fs from 'fs';
import * as os from 'os';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const CHAIN = path.join('ts', 'experiments', 'stat-tkfdp-column-changing-exact.ts');
const ANALYZE = path.join('ts', 'experiments', 'analyze-tkfdp-exact.ts');

const K_CHAINS = 8;
const NUM_ITER = process.env.STAT_NUM_ITER ?? '150000';
const BURN_IN = process.env.STAT_BURN_IN ?? '5000';
/** Annealed-repair rungs (0 ⇒ DP-6a prior-draw repair; >0 ⇒ DP-6b Neal tempered transition). */
const ANNEAL_RUNGS = process.env.STAT_ANNEAL_RUNGS ?? '0';

interface ExactResult {
    chains: number; potts: string; support: number; totalSamples: number;
    acceptAlign: number; maxLogPiDisagree: number; tailMass: number; maxPerChainMissed: number;
    tv: number; reliableStates: number; maxAbsZReliable: number; nSigReliable: number;
    topDetectNat: number | null;
    suspect: Array<{ pi: number; z: number; above: number; below: number }>;
}

describe('TKF-DP column-changing repair is detailed-balance-correct on the joint posterior (exact oracle)', () => {
    it('matches the exact π̂ across independent chains: no scoring disagreement, TV at floor, no gross bias', () => {
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tkfdp-exact-gate-'));
        try {
            // Spawn K independent chains in parallel (one tsx process each, distinct seed), then run
            // the across-chain analyzer.  Parallel keeps wall-time ~ one chain on a multicore box.
            const launches = Array.from({ length: K_CHAINS }, (_unused, i) => {
                const seed = 20260627 + i * 1000;
                const out = path.join(dir, `chain_${i}.json`);
                return `STAT_SEED=${seed} STAT_ANNEAL_RUNGS=${ANNEAL_RUNGS} STAT_NUM_ITER=${NUM_ITER} ` +
                    `STAT_BURN_IN=${BURN_IN} STAT_OUT=${out} npx tsx ${CHAIN} > ${path.join(dir, `log_${i}.txt`)} 2>&1 &`;
            }).join('\n');
            execFileSync('bash', ['-c', `set -e\n${launches}\nwait`], {
                cwd: REPO_ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'],
                maxBuffer: 64 * 1024 * 1024,
            });

            const stdout = execFileSync('npx', ['tsx', ANALYZE, dir], {
                cwd: REPO_ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'],
                maxBuffer: 64 * 1024 * 1024,
            });
            const marker = '---EXACT-RESULT--- ';
            const idx = stdout.indexOf(marker);
            if (idx < 0) throw new Error(`No exact-result marker in analyzer stdout:\n${stdout}`);
            const jsonEnd = stdout.indexOf('\n', idx + marker.length);
            const r: ExactResult = JSON.parse(
                stdout.substring(idx + marker.length, jsonEnd < 0 ? undefined : jsonEnd));

            // eslint-disable-next-line no-console
            console.log(`DB(col-changing, exact, n=${ANNEAL_RUNGS}): TV=${r.tv.toFixed(4)}, ` +
                `maxLogPiDisagree=${r.maxLogPiDisagree.toExponential(2)}, support=${r.support}, ` +
                `reliable=${r.reliableStates}, maxAbsZ=${r.maxAbsZReliable.toFixed(2)}, ` +
                `#|z|>3=${r.nSigReliable}, accept=${(r.acceptAlign * 100).toFixed(1)}%`);

            // (1) Determinism: a born-only column-diff bug (created/persisting mis-key) would score the
            // same physical state two ways across chains.  logπ is exact + deterministic ⇒ ~0 (float).
            expect(r.maxLogPiDisagree).toBeLessThan(1e-9);
            // (2) Aggregate DB: TV at/near the n=0 baseline floor (0.0138).  1.8x ceiling.
            expect(r.tv).toBeLessThan(0.025);
            // (3) No gross per-state bias.  Finite-sample tails reach ~3 over ~33 reliable states; a
            // real sign-error pushes a reliable state far past this (broken n>0 double-count: TV 0.044).
            expect(r.maxAbsZReliable).toBeLessThan(5);
            // (4) Closure + non-vacuity: a large visited support with enough reliable (mostly coupled
            // PAIR) states that the coupling-excess correction is genuinely exercised.
            expect(r.support).toBeGreaterThan(200);
            expect(r.reliableStates).toBeGreaterThanOrEqual(8);
            expect(r.maxPerChainMissed).toBeLessThan(0.02);
        } finally {
            fs.rmSync(dir, { recursive: true, force: true });
        }
    }, 1800000);
});
