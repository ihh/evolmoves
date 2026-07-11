/**
 * plugin-reports — the per-plugin {@link ReportSource} builders for the trace-averaged
 * OutputType→renderer plumbing (`ts/output-renderers.ts`).
 *
 * Given the run's `opts` + model `params`, {@link buildTraceReportSources} returns the list of
 * ReportSources for whichever trace-rendering plugins are ACTIVE.  Each source declares its
 * `outputType` (a key into the CLOSED `OutputType` enum) + a per-sample `extract`; the renderer
 * registry does the shape/format work.  Adding a new trace-rendering plugin = add ONE builder here;
 * the CLI's render/write loop is generic (no per-plugin special-casing there).
 *
 * This module DOES import the heavy plugin closures (config builders + posterior readouts), so it
 * is loaded LAZILY by the CLI after a run (it is NOT on the browser kernel's static import path).
 *
 * WHICH plugins render, and WHAT each renders:
 *   - `--sample-site-omega`   (codon site-ω)   → site-quantity: per-site posterior-mean ω (from the
 *                                                 sampled ω-class trace — a full-posterior average).
 *   - `--sample-raser-persite` (per-site RASER) → site-quantity: per-site posterior ν̄; node-label:
 *                                                 per-branch expected #rate-shifting sites (endpoint
 *                                                 indicator); AND node-quantity: per-branch expected
 *                                                 NUMBER of class switches (full Nielsen-2002 count).
 *   - `--branch-site-omega`   (branch-site A)   → site-quantity: per-site P(positive selection).
 *   - `--bdsir`   → trajectory: R_e(age) skyline from the SIR-pinned susceptible trajectory.
 *   - `--phydyn`  → trajectory: prevalence I(t_forward) from the SIR solve.
 *   - `--growth-coalescent-exp` / `--growth-coalescent-logistic`
 *                 → trajectory: Ne(age) from the closed-form growth demography.
 *   - `--bdmm`    → trajectory: per-type PREVALENCE I_i(age) (one series per type) from the
 *                   deterministic multi-type birth-death-migration expected-trajectory ODE.
 */

import type { TKF92Params } from './tkf';
import type { StateSlot } from './priors';
import type { ReportSource, TraceSample } from './output-renderers';
import { mersenneTwisterRNG } from './rng';
import { Util } from './mathutil';

/** Read a scalar (RealArray[0]) slot from an `extra` map; undefined when absent. */
function readScalar(extra: Map<string, StateSlot>, slot: string): number | undefined {
    const s = extra.get(slot);
    if (!s) return undefined;
    const v = s.value as number[];
    return Array.isArray(v) && v.length > 0 ? v[0] : undefined;
}

/**
 * Build the ReportSources for every ACTIVE trace-rendering plugin.  `rngSeed` seeds any stochastic
 * extractor (only the RASER shift-branch node-label report needs one — a deterministic ancestral
 * decode).  Pure w.r.t. the trace: the extractors are called per recorded sample by the renderer.
 */
export async function buildTraceReportSources(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- raw commander opts, mirrors the CLI handler
    opts: any,
    params: TKF92Params,
    rngSeed: number,
    ctx?: { bdmmTypes?: string[] },
): Promise<ReportSource[]> {
    const sources: ReportSource[] = [];

    // --- codon site-ω: per-site posterior-mean ω from the sampled ω-class ---------------------
    if (opts.sampleSiteOmega) {
        const { readOmegaClass, defaultOmegaGrid } = await import('./substmodels/codon-site-omega');
        const { buildClusterContext } = await import('./cluster/cluster-likelihood');
        const grid: number[] = opts.siteOmegaGrid
            ? String(opts.siteOmegaGrid).split(',').map((x: string) => parseFloat(x.trim()))
            : defaultOmegaGrid(parseInt(opts.siteOmegaClasses, 10) || 4);
        sources.push({
            outputType: 'site-quantity', name: 'site-omega', label: 'omega_mean',
            extract(sample: TraceSample) {
                const ctx = buildClusterContext(sample.history);
                const assign = readOmegaClass(sample.extra);   // colKey -> class index
                const m = new Map<string, number>();
                for (const col of ctx.msa) {
                    const key = ctx.colHash.get(col)!;
                    const z = assign.get(key) ?? 0;             // unset ⇒ cell 0
                    m.set(key, grid[z] ?? 0);
                }
                return m;
            },
        });
    }

    // --- per-site RASER: per-site ν̄ (site-quantity) + shift-branch report (node-label) --------
    if (opts.sampleRaserPersite) {
        const { buildRaserPerSiteConfig, raserPerSiteNuPosterior, raserShiftReportSample, raserSwitchCountSample } =
            await import('./substmodels/raser-persite');
        const nuGrid = opts.raserPersiteNuGrid
            ? String(opts.raserPersiteNuGrid).split(',').map((x: string) => parseFloat(x.trim()))
            : undefined;
        const cfg = buildRaserPerSiteConfig(params, {
            gammaK: parseInt(opts.raserClasses, 10), gammaAlpha: parseFloat(opts.raserAlpha),
            nuGrid, gridSize: parseInt(opts.raserPersiteGrid, 10), dirichletConc: parseFloat(opts.raserPersiteConc),
        });
        sources.push({
            outputType: 'site-quantity', name: 'raser-persite', label: 'nu_mean',
            extract(sample: TraceSample) {
                return raserPerSiteNuPosterior(cfg, sample.history, sample.extra).nuMean;
            },
        });
        // node-label: per-branch expected number of rate-shifting sites (Σ over columns of the
        // per-branch endpoint class-change fraction).  Deterministic ancestral decode ⇒ one RNG.
        const shiftRng = mersenneTwisterRNG(rngSeed + 777);
        sources.push({
            outputType: 'node-label', name: 'raser-shift-branch', label: 'expected_shifting_sites',
            extract(sample: TraceSample) {
                const perSite = raserShiftReportSample(cfg, sample.history, sample.extra, shiftRng, 8);
                const perBranch = new Map<number, number>();
                for (const bs of perSite.values()) {
                    for (const [bk, frac] of bs) perBranch.set(bk, (perBranch.get(bk) ?? 0) + frac);
                }
                return perBranch;
            },
        });
        // node-quantity: per-branch EXPECTED NUMBER of class switches (Σ over columns), the full
        // Nielsen-2002 stochastic-mapping count (Van Loan / Minin-Suchard 2008) — a strict superset
        // of the endpoint indicator above (counts ≥2-switch branches the indicator misses).
        const countRng = mersenneTwisterRNG(rngSeed + 991);
        sources.push({
            outputType: 'node-quantity', name: 'raser-switch-count', label: 'expected_switch_count',
            extract(sample: TraceSample) {
                const perSite = raserSwitchCountSample(cfg, sample.history, sample.extra, countRng, 8);
                const perBranch = new Map<number, number>();
                for (const bc of perSite.values()) {
                    for (const [bk, c] of bc) perBranch.set(bk, (perBranch.get(bk) ?? 0) + c);
                }
                return perBranch;
            },
        });
    }

    // --- Rate4Site: per-site posterior-mean evolutionary rate + credibility band --------------
    // A PURE READOUT (no sampler): under the discretised-Γ rate mixture, each column's posterior
    // over the K rate categories gives the empirical-Bayes mean relative rate r̄_c (the classic
    // conservation score) + a discrete central-95% band.  Three site-quantity ReportSources share
    // ONE per-sample posterior via a WeakMap cache (the K Felsenstein passes are the expensive part).
    if (opts.rate4site) {
        const { buildRate4SiteConfig, rate4SitePosterior } = await import('./substmodels/rate4site');
        const cfg = buildRate4SiteConfig(params, {
            gammaK: parseInt(opts.rate4siteClasses, 10) || undefined,
            gammaAlpha: opts.rate4siteAlpha !== undefined ? parseFloat(opts.rate4siteAlpha) : undefined,
        });
        const postCache = new WeakMap<Map<string, StateSlot>, ReturnType<typeof rate4SitePosterior>>();
        const postFor = (sample: TraceSample) => {
            const hit = postCache.get(sample.extra);
            if (hit) return hit;
            const p = rate4SitePosterior(cfg, sample.history, sample.extra);
            postCache.set(sample.extra, p);
            return p;
        };
        sources.push({
            outputType: 'site-quantity', name: 'rate4site', label: 'rate_mean',
            extract(sample: TraceSample) { return postFor(sample).rateMean; },
        });
        sources.push({
            outputType: 'site-quantity', name: 'rate4site-lo', label: 'rate_lo',
            extract(sample: TraceSample) { return postFor(sample).rateLo; },
        });
        sources.push({
            outputType: 'site-quantity', name: 'rate4site-hi', label: 'rate_hi',
            extract(sample: TraceSample) { return postFor(sample).rateHi; },
        });
    }

    // --- branch-SITE ω: per-site P(positive selection) ---------------------------------------
    if (opts.branchSiteOmega) {
        const { buildBranchSiteOmegaConfig, branchSiteClassPosterior } =
            await import('./substmodels/branch-site-omega');
        const codonFreqs = params.sub.getEqmProbs();
        const foregroundTaxa = String(opts.branchSiteOmega).split(',').map((x: string) => x.trim()).filter((x: string) => x.length > 0);
        const mode = (String(opts.branchSiteOmegaMode) === 'clade') ? 'clade' : 'stem';
        const cfg = buildBranchSiteOmegaConfig({
            codonFreqs, foregroundTaxa, mode, kappa: parseFloat(opts.branchSiteOmegaKappa),
        });
        sources.push({
            outputType: 'site-quantity', name: 'branch-site-omega', label: 'p_positive',
            extract(sample: TraceSample) {
                return branchSiteClassPosterior(cfg, sample.history, sample.extra).pPositive;
            },
        });
    }

    // --- BDSIR: R_e(age) skyline from the SIR-pinned susceptible trajectory --------------------
    if (opts.bdsir) {
        const { sirSusceptibleVector } = await import('./timetree/bdsir');
        const { bdskyTreeStats, equidistantChangeTimes } = await import('./timetree/bdsky');
        const { nodeTimesFromState } = await import('./tree-state');
        const N = parseFloat(opts.bdsirPopulation) || 1000;
        const rho = opts.bdsirRho !== undefined ? parseFloat(opts.bdsirRho) : 0;
        const L = Math.max(1, parseInt(opts.bdsirIntervals, 10) || 10);
        sources.push({
            outputType: 'trajectory', name: 'bdsir-Re', label: 'Re', timeLabel: 'age',
            extract(sample: TraceSample) {
                const R0 = readScalar(sample.extra, 'bdsir.R0');
                const delta = readScalar(sample.extra, 'bdsir.delta');
                const Ns = readScalar(sample.extra, 'bdsir.N') ?? N;
                const nodeTimes = nodeTimesFromState(sample.extra);
                if (R0 === undefined || delta === undefined || !nodeTimes) return [];
                const { rootAge } = bdskyTreeStats(sample.history.tree, nodeTimes, rho);
                const changeTimes = equidistantChangeTimes(rootAge, L);
                const S = sirSusceptibleVector(R0, delta, Ns, 1, rootAge, changeTimes);
                if (!S) return [];
                // interval i sits at age α_i (α_0 = 0 = present); R_e(age) = R0·S(age)/N.
                return S.map((Si, i) => ({ time: i === 0 ? 0 : changeTimes[i - 1], value: R0 * Si / Ns }));
            },
        });
    }

    // --- PhyDyn: prevalence I(t_forward) from the SIR solve ------------------------------------
    if (opts.phydyn) {
        const { sirTrajectory, subStepsFor } = await import('./timetree/phydyn');
        const N = parseFloat(opts.phydynPopulation) || 1000;
        sources.push({
            outputType: 'trajectory', name: 'phydyn-prevalence', label: 'I', timeLabel: 't_forward',
            extract(sample: TraceSample) {
                const R0 = readScalar(sample.extra, 'phydyn.R0');
                const gamma = readScalar(sample.extra, 'phydyn.gamma');
                const origin = readScalar(sample.extra, 'phydyn.origin');
                const Ns = readScalar(sample.extra, 'phydyn.N') ?? N;
                if (R0 === undefined || gamma === undefined || origin === undefined) return [];
                const sub = opts.phydynSubsteps ? (parseInt(opts.phydynSubsteps, 10) || subStepsFor(R0, gamma, origin)) : subStepsFor(R0, gamma, origin);
                const traj = sirTrajectory(R0, gamma, Ns, 1, origin, sub);
                if (!traj) return [];
                // Subsample the RK4 grid to ~64 points (the renderer resamples anyway).
                const { IGrid, h, M } = traj;
                const stride = Math.max(1, Math.floor(M / 64));
                const out: { time: number; value: number }[] = [];
                for (let k = 0; k <= M; k += stride) out.push({ time: k * h, value: IGrid[k] });
                if (out[out.length - 1].time !== M * h) out.push({ time: M * h, value: IGrid[M] });
                return out;
            },
        });
    }

    // --- BDMM: per-node ancestral-type posterior (node-quantity, one source per type) ----------
    // The OUTSIDE (rootward) pass of `bdmm.ts` gives P(type=i | tree) at each internal node; we emit
    // K node-quantity ReportSources (one per type label), each writing the trace-averaged posterior
    // probability of THAT type per branch (branch = parent→child; the root as a self-branch).  A tiny
    // per-sample cache avoids recomputing the whole outside pass K times per sample.
    if (opts.bdmm) {
        const explicit = opts.bdmmResolvedTypes ?? (opts.bdmmTypes
            ? String(opts.bdmmTypes).split(',').map((x: string) => x.trim()).filter((x: string) => x.length > 0)
            : undefined);
        const types: string[] = Array.isArray(explicit) ? explicit : [];
        if (types.length > 0) {
            const { bdmmAncestralTypePosteriorsFromState } = await import('./timetree/bdmm');
            const rho = (opts.bdmmRho !== undefined && opts.bdmmRho !== '') ? parseFloat(opts.bdmmRho) : 0;
            const samplingFraction = types.map(() => rho);
            const cache = new WeakMap<Map<string, StateSlot>, Map<number, number[]>>();
            const posteriorsFor = (sample: TraceSample): Map<number, number[]> => {
                const hit = cache.get(sample.extra);
                if (hit) return hit;
                const per = bdmmAncestralTypePosteriorsFromState(sample.history, sample.extra, types, { samplingFraction });
                cache.set(sample.extra, per);
                return per;
            };
            types.forEach((label, ti) => {
                sources.push({
                    outputType: 'node-quantity', name: `bdmm-anctype-${label}`, label: `p_${label}`,
                    extract(sample: TraceSample) {
                        const per = posteriorsFor(sample);
                        const m = new Map<number, number>();
                        for (const [bk, post] of per) m.set(bk, post[ti] ?? 0);
                        return m;
                    },
                });
            });
        }
    }

    // --- growth coalescent (exponential): Ne(age) = Ne0·exp(−g·age) ----------------------------
    if (opts.growthCoalescentExp) {
        const { nodeTimesFromState } = await import('./tree-state');
        sources.push(makeNeAgeSource('growth-ne-exp', nodeTimesFromState, (extra, age) => {
            const Ne0 = readScalar(extra, 'growth.Ne0');
            const g = readScalar(extra, 'growth.growthRate');
            if (Ne0 === undefined || g === undefined) return undefined;
            return Ne0 * Util.exp(-g * age);
        }));
    }

    // --- growth coalescent (logistic): Ne(age) = K/(1 + q·exp(−g·age)), q=(K−N0)/N0 ------------
    if (opts.growthCoalescentLogistic) {
        const { nodeTimesFromState } = await import('./tree-state');
        sources.push(makeNeAgeSource('growth-ne-logistic', nodeTimesFromState, (extra, age) => {
            const N0 = readScalar(extra, 'growth.N0');
            const K = readScalar(extra, 'growth.K');
            const g = readScalar(extra, 'growth.growthRate');
            if (N0 === undefined || K === undefined || g === undefined || N0 <= 0) return undefined;
            const q = (K - N0) / N0;
            return K / (1 + q * Util.exp(-g * age));
        }));
    }

    // --- BDMM: per-type PREVALENCE I_i(age), one series per type ------------------------------
    // The deterministic multi-type birth-death-migration expected-trajectory (BDMM-Prime's
    // prevalence): forward ODE `dI/dτ = [diag(λ−μ−ψ) + Gᵀ] I`, seeded at the origin with the
    // uniform type-prior, mapped to the age axis (present = 0).  A pure READOUT of the sampled
    // (bdmm.Re, bdmm.delta, bdmm.s, bdmm.migration) slots — DB-neutral.
    if (opts.bdmm) {
        const { bdmmPrevalenceTrajectory } = await import('./timetree/bdmm');
        const { lambdaMuPsiFromReDeltaS, bdskyTreeStats } = await import('./timetree/bdsky');
        const { nodeTimesFromState } = await import('./tree-state');
        const types: string[] = (ctx?.bdmmTypes && ctx.bdmmTypes.length > 0) ? ctx.bdmmTypes : [];
        const rho = opts.bdmmRho !== undefined && opts.bdmmRho !== '' ? parseFloat(opts.bdmmRho) : 0;
        sources.push({
            outputType: 'trajectory', name: 'bdmm-prevalence', label: 'prevalence', timeLabel: 'age',
            extract(sample: TraceSample) {
                const re = sample.extra.get('bdmm.Re');
                const delta = readScalar(sample.extra, 'bdmm.delta');
                const s = readScalar(sample.extra, 'bdmm.s');
                const migSlot = sample.extra.get('bdmm.migration');
                const nodeTimes = nodeTimesFromState(sample.extra);
                if (!re || delta === undefined || s === undefined || !nodeTimes) return [];
                const ReFull = re.value as number[];
                // K from the type labels (the skyline slot is length L·K, interval-major); the
                // prevalence readout uses the PRESENT-interval (interval 0) R_e vector Re[0..K).
                const K = types.length > 0 ? types.length : ReFull.length;
                if (K < 1 || ReFull.length < K || ReFull.length % K !== 0) return [];
                const Re = ReFull.slice(0, K);
                const mig = migSlot ? (migSlot.value as number[]) : new Array<number>(K * (K - 1)).fill(0);
                const lambda: number[] = [], mu: number[] = [], psi: number[] = [];
                for (let i = 0; i < K; i++) {
                    const q = lambdaMuPsiFromReDeltaS(Re[i], delta, s);
                    lambda.push(q.lambda); mu.push(q.mu); psi.push(q.psi);
                }
                const { rootAge } = bdskyTreeStats(sample.history.tree, nodeTimes, rho);
                if (!(rootAge > 0)) return [];
                const traj = bdmmPrevalenceTrajectory(K, lambda, mu, psi, mig, rootAge);
                if (!traj) return [];
                const labelOf = (i: number) => (types[i] ?? `type${i}`);
                const pts = [];
                for (const p of traj) {
                    for (let i = 0; i < K; i++) pts.push({ time: p.age, value: p.prevalence[i], series: labelOf(i) });
                }
                return pts;
            },
        });
    }

    return sources;
}

/** Shared builder for a present-anchored Ne(age) trajectory ReportSource (exp / logistic). */
function makeNeAgeSource(
    name: string,
    nodeTimesFromState: (extra: Map<string, StateSlot>) => Map<number, number> | undefined,
    neAt: (extra: Map<string, StateSlot>, age: number) => number | undefined,
): ReportSource {
    const AGE_POINTS = 64;
    return {
        outputType: 'trajectory', name, label: 'Ne', timeLabel: 'age',
        extract(sample: TraceSample) {
            const nodeTimes = nodeTimesFromState(sample.extra);
            if (!nodeTimes) return [];
            let rootAge = 0;
            for (const a of nodeTimes.values()) rootAge = Math.max(rootAge, a);
            if (!(rootAge > 0)) return [];
            const out: { time: number; value: number }[] = [];
            for (let i = 0; i < AGE_POINTS; i++) {
                const age = (rootAge * i) / (AGE_POINTS - 1);
                const v = neAt(sample.extra, age);
                if (v !== undefined && Number.isFinite(v)) out.push({ time: age, value: v });
            }
            return out;
        },
    };
}

/** Whether any active plugin needs the trace-averaged report plumbing (⇒ record sampled extras). */
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- raw commander opts
export function wantsTraceReports(opts: any): boolean {
    return !!(opts.sampleSiteOmega || opts.sampleRaserPersite || opts.branchSiteOmega || opts.rate4site
        || opts.bdsir || opts.phydyn || opts.growthCoalescentExp || opts.growthCoalescentLogistic
        || opts.bdmm);
}
