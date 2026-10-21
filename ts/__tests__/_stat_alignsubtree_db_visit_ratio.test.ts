import { visitRatioIntervals } from './__test_helpers__/visit-ratio';
/**
 * Stat regression test for AlignSubtree DB-correctness on the bimodal
 * direct-repeat fixture.  Runs a long free chain and checks visit ratios
 * against target ratios for the top-visited states.
 *
 * Visit ratios cancel the normalization constant Z, so this test is
 * robust to chain incompleteness (the chain may not have visited the
 * full support).  Each state's visit count is compared to a chosen
 * reference state (the most-visited) via the ratio
 *     visit_ratio / exp(Δlogπ),
 * which should be 1 under DB.  Simultaneous, ratio-specific autocorrelation-adjusted 95% CIs are
 * used to assess significance.
 *
 * History: this test guards the fix in commit 7a6db4d (AS split-align
 * passing peel-time phi_ln to SplitAndAlign instead of the accumulating
 * \statepath_{ln}).  See `project_as_db_investigation_closed_2026_05_30`
 * memory for full investigation history.
 *
 * Pass criterion: every top-20 state's autocorr-adjusted log-bias CI
 * includes 0.  Fails if ANY state's CI excludes 0 (statistical alarm requiring investigation).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History, isValidHistory } from '../history';
import { AlignSubtree, SampleSubtree, makeTKFLogLikelihood } from '../mcmc';
import { GetTreeNodes, parseBranch } from '../tree';
import { mersenneTwisterRNG, forkRng } from '../rng';

const FIXTURE_ROOT = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases');
const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function historyKey(h: History): string {
    const tb = [...h.tree].sort();
    const pw: string[] = [];
    for (const bk of tb) {
        const [a, b] = parseBranch(bk);
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
    }
    const lens = [...h.seqLen.entries()].sort((a, b) => a[0] - b[0]).map(([n, l]) => `${n}=${l}`).join(',');
    return 'PW=' + pw.join('|') + '||LENS=' + lens;
}

describe('AlignSubtree DB visit-ratio regression on bimodal fixture', () => {
    it('Visit ratios match target ratios within autocorr-adjusted CI', async () => {
        const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const targetLogLik = await makeTKFLogLikelihood(params);

        // Start at the canonical alignment (highest-π state).
        const h_start = parseTreeAndMSA(newick, new Map([
            ['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****'],
        ]), alphabet).history;

        const N = 200000;
        const BURN = 2000;

        const visits = new Map<string, number>();
        const visits_logPi = new Map<string, number>();
        const keyTraj: string[] = [];
        let current = h_start;
        let currentKey = historyKey(current);
        let logPiCurrent = await targetLogLik(current);

        for (let i = -BURN; i < N; i++) {
            const rng = mersenneTwisterRNG(190_000_000 + (i < 0 ? -i + 100000 : i));
            try {
                const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, current.tree, 0.6);
                if (leaves.length >= 2) {
                    const filtered = leaves.filter(l => l !== subtreeRoot);
                    if (filtered.length >= 2) {
                        const nodesToRealign = new Set(GetTreeNodes(subtree));
                        nodesToRealign.add(subtreeRoot);
                        const [h_prime, logHR] = await AlignSubtree(
                            forkRng(rng), nodesToRealign, subtreeRoot, filtered, current, 50, params,
                        );
                        if (isValidHistory(h_prime) && Number.isFinite(logHR)) {
                            const u = rng();
                            if (Math.log(u) < logHR) {
                                current = h_prime;
                                currentKey = historyKey(h_prime);
                                logPiCurrent = await targetLogLik(h_prime);
                            }
                        }
                    }
                }
            } catch (_e) { /* */ }
            if (i >= 0) {
                visits.set(currentKey, (visits.get(currentKey) ?? 0) + 1);
                if (!visits_logPi.has(currentKey)) visits_logPi.set(currentKey, logPiCurrent);
                keyTraj.push(currentKey);
            }
        }

        // Top-visited states.
        const sorted = [...visits.entries()].sort((a, b) => b[1] - a[1]);
        expect(sorted.length).toBeGreaterThan(20);

        const rows = visitRatioIntervals(keyTraj, visits_logPi);
        expect(rows.length).toBe(19);
        const violations = rows.filter(r => r.ciLo > 0 || r.ciHi < 0);

        // Diagnostic info — printed on failure.
        if (violations.length > 0) {
            // eslint-disable-next-line no-console
            console.log(`\nDB violations detected (CI excludes 0):`);
            for (const v of violations) {
                // eslint-disable-next-line no-console
                console.log(`  visits=${v.visits}, logErr=${v.logErr.toFixed(4)}, CI=[${v.ciLo.toFixed(4)}, ${v.ciHi.toFixed(4)}], key="${v.key.slice(0, 60)}"`);
            }
            // eslint-disable-next-line no-console
            console.log(`Simultaneous 95% intervals, ${rows.length} held-out ratios; each ratio has its own lugsail variance.`);
        }

        expect(violations.length).toBe(0);
    }, 600_000);
});
