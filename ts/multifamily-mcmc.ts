/**
 * F2.8 hierarchical linkage — multi-family MCMC runner (`\secref{linkage}`).
 *
 * Runs one model jointly over a COLLECTION of histories (families/loci).  This
 * is the Inc-2 skeleton: it handles the **uncoupled** case — families with no
 * shared (`'global'`-scoped) state are mutually independent, so each is run as
 * its own chain.  At N=1 with an empty `globalExtra` this reduces to a single
 * `runMCMC(history, config)` call, byte-for-byte the present single-`History`
 * behaviour (the bit-identicality invariant pinned by
 * `ts/__tests__/multifamily-n1-bit-identical.test.ts`).
 *
 * Cross-family coupling — global-parameter moves whose acceptance sums the
 * per-family likelihood change across all families, with shared priors counted
 * once (`\eqref{linkage-target}`) — is F2.8 Inc 3 and throws here for now.
 * Per-family-parallel evaluation via a worker pool is Inc 4.
 */
import { runMCMC, MCMCConfig, MCMCResult, buildTargetConfig, bindExtra } from './mcmc-runner';
import { CollectionState, StateSlot, ChainState, LogTargetTerm, Operator, CollectionOperator, mergedExtra, emptyExtraState } from './priors';
import { Real , Util } from './mathutil';
import { TKF92Params, tkf92ParamsFromState, TKF92_SLOT_SPECS } from './tkf';
import { makeTargetLogLikelihood } from './mcmc';
import { mersenneTwisterRNG, forkRng } from './rng';
import { History } from './history';
import { LinkageSpec, splitTermsByLinkage, linkShared } from './linkage';
import { gtrPooledFreqCollectionOperator } from './substmodels/gtr-pooled';
import { LogTargetTermSpec } from './term-codec';

export interface MultiFamilyResult {
    /** Per-family chain results, in the input family order.  In a coupled run
     *  these are the LAST per-family block's results (final history/extra live in
     *  `finalHistory`/`finalExtra`); full per-round sample aggregation is Inc 5. */
    families: MCMCResult[];
    /** The shared global state at the end of the run. */
    globalExtra: Map<string, StateSlot>;
    /** Cross-family global-move acceptance (coupled runs only; absent otherwise). */
    globalAcceptance?: { accepted: number; proposed: number };
}

/** Tuning for the coupled (global-linkage) interleave loop. */
export interface MultiFamilyOptions {
    /** The linkage specification: which slots are shared (`'global'`) vs
     *  per-family.  Resolved per-slot via {@link resolveScope}, winning over any
     *  term-declared scope.  Omitted ⇒ terms keep their declared scope (default
     *  per-family ⇒ uncoupled / independent families). */
    linkage?: LinkageSpec;
    /** Number of (per-family-block, global-sweep) rounds (default 8).  The
     *  per-family iterations `config.numIterations` are split across the rounds. */
    rounds?: number;
    /** Global MH moves per round (default = number of global operators). */
    globalMovesPerRound?: number;
    /** F2.8 parallel `FamilyWorkerPool`: max INDEPENDENT families to run
     *  concurrently across Node worker threads.  Applies ONLY to the UNCOUPLED
     *  path (families with no shared/global state — the case that runs serially
     *  today).  `≤ 1` (default) ⇒ the serial loop, byte-for-byte unchanged.  `> 1`
     *  ⇒ a bounded worker pool of `min(familyWorkers, N)` workers; the aggregate
     *  result is BYTE-IDENTICAL to serial (each family's seed is derived from the
     *  base seed + family INDEX, not scheduling order; a chain is a pure function
     *  of its seed + config).  Requires the tsx loader (like the replica ladder);
     *  the coupled path ignores this and stays serial. */
    familyWorkers?: number;
    /** Fresh per-family boundary wall-clock cap (seconds) applied inside each
     *  worker (the kernel owns no clock).  Default 1800 — the same unconditional
     *  cap the single-chain callers apply.  Only used on the worker-pool path. */
    maxWallClockSeconds?: number;
    /** Plain-data specs for any PER-FAMILY prior terms, required to transport them
     *  across the worker boundary (the live `LogTargetTerm`s are function-valued).
     *  When `config.priorTerms` is set but no specs are given, the pool declines
     *  and the run falls back to the serial loop (never silently dropping terms). */
    priorTermSpecs?: LogTargetTermSpec[];
}

/** The assembled default all-shared multi-family setup (see {@link buildMultiFamilyDefault}). */
export interface MultiFamilyDefault {
    collection: CollectionState;
    linkage: LinkageSpec;
    /** The prior terms with the shared GTR equipped with the pooled-frequency
     *  collection operator (the input terms are otherwise unchanged). */
    priorTerms: LogTargetTerm[];
}

/**
 * F2.8 Inc 5b core: assemble the DEFAULT all-shared multi-family run from a
 * collection of family histories + the single-family prior terms.  This is the
 * "give me N families with COMMON parameters, sample their trees+alignments
 * separately" one-call default (your multi-Stockholm CLI workflow).
 *
 * - Shares every canonical TKF92 parameter slot present in the terms (substitution
 *   `gtr.*` + indel `indel.*` from {@link TKF92_SLOT_SPECS}); each family's tree +
 *   alignment (and any per-family/override-plugin slots — e.g. TKF-DP partition,
 *   MixDom) stay PER-FAMILY.  (gamma/+I are not canonical-TKF slots ⇒ not shared
 *   by this v1 default — a noted follow-up.)
 * - Equips a shared GTR term (one owning `gtr.frequencies`) with the pooled-
 *   frequency {@link CollectionOperator}, so the shared frequencies are resampled
 *   across families — the term's single-family ops do NOT run once it is global
 *   (it's excluded from the per-family blocks).  Indel rates share via their
 *   existing MH slides.
 *
 * Pass the result to {@link runMultiFamilyMCMC}: `run(collection, {...config,
 * priorTerms}, { linkage })`.  Empty `globalSlots` (no param sampling) ⇒ an
 * uncoupled run (N independent families), which is correct. */
export function buildMultiFamilyDefault(
    histories: History[],
    priorTerms: LogTargetTerm[],
    base: TKF92Params,
    familyExtras?: (Map<string, StateSlot> | undefined)[],
    /** F2.8 Seam-1: additional GLOBAL (shared) slots beyond the canonical TKF92
     *  parameter slots — the override-plugin parameter slots
     *  (`mixfrag.mixture`, `mixdom.*`, `cluster.pottsMatrix`) computed by
     *  {@link import('./multifamily-override-sharing').prepareOverrideSharing}.
     *  Each must be OWNED by some (already-split) `'global'`-scoped term in
     *  `priorTerms`. */
    extraGlobalSlots: string[] = [],
): MultiFamilyDefault {
    if (histories.length === 0) throw new Error('buildMultiFamilyDefault: no families');
    const present = new Set(priorTerms.flatMap((t) => t.stateSchema.map((s) => s.slotName)));
    const canonicalGlobal = Object.keys(TKF92_SLOT_SPECS).filter((s) => present.has(s));
    const globalSlots = [...new Set([...canonicalGlobal, ...extraGlobalSlots.filter((s) => present.has(s))])];
    const linkage = linkShared(globalSlots);
    const priorTermsOut = priorTerms.map((t) =>
        t.stateSchema.some((s) => s.slotName === 'gtr.frequencies')
            ? { ...t, collectionOperators: [...(t.collectionOperators ?? []), gtrPooledFreqCollectionOperator(base)] }
            : t);
    const collection: CollectionState = {
        families: histories.map((h, i) => ({ history: h, extra: familyExtras?.[i] ?? emptyExtraState() })),
        globalExtra: emptyExtraState(),
    };
    return { collection, linkage, priorTerms: priorTermsOut };
}

/** Golden-ratio odd constant: decorrelates per-family LCG seed streams without
 *  the adjacent-seed correlation a `seed + f` stride would risk.  Family 0 keeps
 *  the original seed (so N=1 stays bit-identical). */
const FAMILY_SEED_STRIDE = 0x9e3779b9;

export async function runMultiFamilyMCMC(
    collection: CollectionState,
    config: MCMCConfig,
    options: MultiFamilyOptions = {},
): Promise<MultiFamilyResult> {
    const { families, globalExtra } = collection;
    if (families.length === 0) {
        throw new Error('runMultiFamilyMCMC: empty family collection');
    }

    const { globalTerms, localTerms } = splitTermsByLinkage(config.priorTerms ?? [], options.linkage);
    const coupled = globalTerms.length > 0 || globalExtra.size > 0;
    if (coupled) {
        if (globalTerms.length === 0) {
            throw new Error(
                'runMultiFamilyMCMC: globalExtra is non-empty but no prior term declares a ' +
                "'global'-scoped slot to own it — assign the shared slots to a global term " +
                "via stateSchema scope:'global'.",
            );
        }
        return runCoupledMultiFamilyMCMC(families, globalExtra, config, globalTerms, localTerms, options);
    }

    // ---- Uncoupled (no shared global state): families are independent. ----
    // N=1, empty extra, original seed ⇒ delegate with the ORIGINAL config object
    // (no spread) so the call is a literal pass-through to runMCMC — the
    // bit-identical guarantee.
    if (families.length === 1 && families[0].extra.size === 0) {
        return { families: [await runMCMC(families[0].history, config)], globalExtra };
    }

    // The per-family seed + resume-extra are a PURE function of the family INDEX
    // (family 0 keeps the base seed so N=1 stays bit-identical; the rest get a
    // golden-ratio-strided decorrelated seed), so they are identical whether the
    // families run serially or across the worker pool — the F2.8 determinism
    // firewall.  `effResumeExtra` mirrors the serial `{...config, seed[, resumeExtra]}`
    // spread exactly: use the family's own extra when present, else the config's.
    const familySeed = (f: number): number =>
        f === 0 ? config.seed : (config.seed + f * FAMILY_SEED_STRIDE) >>> 0;
    const effResumeExtra = (fam: ChainState): Map<string, StateSlot> | undefined =>
        fam.extra.size > 0 ? fam.extra : config.resumeExtra;

    // ---- F2.8 parallel path: run the INDEPENDENT families across a bounded
    // worker pool, aggregating BYTE-IDENTICALLY to the serial loop below. ----
    const workers = Math.max(1, Math.floor(options.familyWorkers ?? 1));
    if (workers > 1 && families.length > 1) {
        const pooled = await tryRunFamiliesParallel(
            families, config, options, workers, familySeed, effResumeExtra);
        if (pooled) return { families: pooled, globalExtra };
        // (Declined — an incompatible config; fall through to the serial loop.)
    }

    // ---- Serial path (the default; also the fallback for a pool-incompatible config). ----
    const results: MCMCResult[] = [];
    for (let f = 0; f < families.length; f++) {
        const fam = families[f];
        const seed = familySeed(f);
        const famConfig: MCMCConfig = fam.extra.size === 0
            ? { ...config, seed }
            : { ...config, seed, resumeExtra: fam.extra };
        results.push(await runMCMC(fam.history, famConfig));
    }
    return { families: results, globalExtra };
}

/**
 * F2.8 parallel `FamilyWorkerPool` driver (uncoupled path).  Builds one task per
 * family — each carrying its index-derived seed + effective resume-extra — and
 * runs them across `min(workers, N)` Node worker threads.  Returns the per-family
 * `MCMCResult`s in family order, BYTE-IDENTICAL to the serial loop, OR `null`
 * when the config cannot cross the worker boundary (the caller then runs serial).
 *
 * Lazily imports `./family-worker-pool` so single-family / jest runs (which never
 * set `familyWorkers > 1`) never parse its `worker_threads` / `import.meta`.
 */
async function tryRunFamiliesParallel(
    families: ChainState[],
    config: MCMCConfig,
    options: MultiFamilyOptions,
    workers: number,
    familySeed: (f: number) => number,
    effResumeExtra: (fam: ChainState) => Map<string, StateSlot> | undefined,
): Promise<MCMCResult[] | null> {
    // Decide eligibility with the worker-FREE helpers first, so a declined config
    // never loads the `worker_threads` module (`family-worker-pool`).
    const { familyPoolIncompatibility, cloneableFamilyConfig } = await import('./family-pool-config');
    // Function-valued / observer config cannot cross the boundary ⇒ run serial.
    if (familyPoolIncompatibility(config)) return null;
    // Per-family prior terms are function-valued; without plain-data specs we
    // cannot transport them (never silently drop them) ⇒ run serial.
    if ((config.priorTerms?.length ?? 0) > 0 && (options.priorTermSpecs?.length ?? 0) === 0) {
        return null;
    }
    const { runFamiliesInPool } = await import('./family-worker-pool');
    const alphabet = config.alphabet ?? config.params.sub.getAlphabetMapping().observedAlph;
    const tasks = families.map((fam, f) => ({
        familyIndex: f,
        history: fam.history,
        resumeExtra: effResumeExtra(fam),
        seed: familySeed(f),
    }));
    return runFamiliesInPool(tasks, {
        concurrency: Math.min(workers, families.length),
        alphabet,
        params: config.params,
        termSpecs: options.priorTermSpecs,
        scalarConfig: cloneableFamilyConfig(config),
        maxWallClockSeconds: options.maxWallClockSeconds,
    });
}

/**
 * Build the {@link GlobalMoveTarget} for a coupled run from the REAL likelihood
 * machinery: each family's data log-likelihood is `makeTargetLogLikelihood` over
 * its history with `mergedExtra(globalExtra, familyExtra)` (so the shared global
 * parameters fold into every family's `TKF92Params` via `tkf92ParamsFromState`),
 * and the global prior is the sum of the global terms' `logProb` — read once.
 *
 * `families` are read (history + local extra) but not mutated. */
export function buildCoupledGlobalTarget(
    families: { history: History; extra: Map<string, StateSlot> }[],
    config: MCMCConfig,
    globalTerms: LogTargetTerm[],
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- TargetConfig is internal to mcmc-runner
    targetConfig: any,
): GlobalMoveTarget {
    const dataLL = (globalExtra: Map<string, StateSlot>, f: number): Promise<Real> => {
        const merged = mergedExtra(globalExtra, families[f].extra);
        const params: TKF92Params = tkf92ParamsFromState(merged, config.params);
        return makeTargetLogLikelihood(params, bindExtra(targetConfig, merged))(families[f].history);
    };
    return {
        familyDataLogLik: (globalExtra) => Promise.all(families.map((_, f) => dataLL(globalExtra, f))),
        // The shared global prior: summed over global terms, read ONCE for the
        // whole collection (the terms read only their global slot; history is a
        // placeholder).  globalMetropolisStep differences this once.
        globalLogPrior: (globalExtra) => {
            const st: ChainState = { history: families[0].history, extra: globalExtra };
            let s = 0;
            for (const t of globalTerms) s += t.logProb(st);
            return s;
        },
    };
}

/**
 * Coupled multi-family MCMC (F2.8 Inc 3): Metropolis-within-Gibbs interleaving
 * per-family blocks (each family's history + local params resampled by `runMCMC`
 * with the shared global parameters held FIXED — baked into `config.params`) with
 * shared-global-parameter moves ({@link globalMetropolisStep}, accepting over
 * `Σ_f ΔLL_f` + the global prior counted once).
 *
 * Two channels of shared parameter are supported:
 *  - PARAMS-channel (GTR / indel / +Γ …): folds into `TKF92Params`; baked into
 *    each per-family block's `config.params` via `tkf92ParamsFromState`.
 *  - OVERRIDE-channel (Seam 1; MixFrag / MixDom …): a global term registering a
 *    likelihood-factor override.  The block must score its alignment+tree under
 *    the SHARED override, so an operator-stripped copy of the override term is
 *    added to the block's terms and the block's bound extra carries the shared
 *    override slots (held fixed there; resampled only in the global sweep).  The
 *    global sweep already evaluates overrides correctly via
 *    {@link buildCoupledGlobalTarget} (full targetConfig + `mergedExtra`).
 *
 * One restriction remains, enforced with a throw: global operators must be MH (a
 * single-family Gibbs conditional ≠ the pooled conditional — use a
 * {@link CollectionOperator} for pooled data-informed sharing). */
async function runCoupledMultiFamilyMCMC(
    families0: ChainState[],
    globalExtra0: Map<string, StateSlot>,
    config: MCMCConfig,
    globalTerms: LogTargetTerm[],
    localTerms: LogTargetTerm[],
    options: MultiFamilyOptions,
): Promise<MultiFamilyResult> {
    for (const t of globalTerms) {
        for (const op of t.operators ?? []) {
            if (op.kind === 'gibbs') {
                throw new Error(
                    `runMultiFamilyMCMC: global Gibbs operator '${t.name}.${op.name}' is not supported ` +
                    `across families (its single-family conditional is not the pooled conditional); ` +
                    `use an MH operator, or a collectionOperator for pooled data-informed sharing.`,
                );
            }
        }
    }
    // Seam 1: global terms registering a likelihood-factor OVERRIDE (MixFrag /
    // MixDom …) must stay ACTIVE inside each per-family block so the block scores
    // its alignment+tree under the SHARED override.  We add operator-stripped
    // copies to the block (their params are resampled only in the global sweep)
    // and feed the block a merged extra (shared override slots + family-local
    // slots).  Param-channel global terms (GTR / indel) stay baked into famParams.
    const globalOverrideTerms = globalTerms.filter((t) => (t.likelihoodFactorOverrides?.size ?? 0) > 0);
    const globalOverrideSlots = new Set(globalOverrideTerms.flatMap((t) => t.stateSchema.map((s) => s.slotName)));
    const blockOverrideTerms: LogTargetTerm[] = globalOverrideTerms.map((t) => ({ ...t, operators: [], collectionOperators: [] }));
    const blockTerms: LogTargetTerm[] = [...localTerms, ...blockOverrideTerms];
    const globalOps = globalTerms.flatMap((t) => (t.operators ?? []).map((op) => ({ term: t, op })));
    // F2.8 Inc 3b: collection-level operators (pooled data-informed moves across
    // ALL families) — the scalable mover for shared params that lack a single-
    // ChainState MH slide (GTR/dynfield/MixDom).  Their proposal goes through the
    // same Σ_f globalMetropolisStep accept, so DB-correctness is inherited.
    const collectionOps = globalTerms.flatMap((t) => t.collectionOperators ?? []);
    if (globalOps.length === 0 && collectionOps.length === 0) {
        throw new Error('runMultiFamilyMCMC: no global or collection operators to sample the shared parameters.');
    }

    // targetConfig built from ALL terms (per-family AND global overrides), so the
    // global sweep's per-family likelihood (buildCoupledGlobalTarget) scores under
    // every override reading its shared slots from mergedExtra.
    const { targetConfig } = buildTargetConfig(config.priorTerms, config.finalTarget);

    // Seed any global slots the caller did not pre-populate, via the global terms.
    const seedRng = mersenneTwisterRNG((config.seed ^ 0x1234567) >>> 0);
    const globalExtra = new Map(globalExtra0);
    for (const t of globalTerms) {
        if (!t.stateSchema.every((s) => globalExtra.has(s.slotName))) {
            const init = t.sampleInitial(seedRng, { history: families0[0].history, extra: globalExtra });
            for (const [k, v] of init) globalExtra.set(k, v);
        }
    }

    // Working per-family states (copied so the inputs are not mutated).
    const families = families0.map((cs) => ({ history: cs.history, extra: new Map(cs.extra) }));
    const N = families.length;

    // Seed each family's PER-FAMILY (local) term slots that the caller did not
    // pre-populate — e.g. the MixDom within-gap ordering ψ (`indel.ordering`) or a
    // TKF-DP column partition.  Each family seeds against its OWN history (ψ depends
    // on the history's gaps), with the shared global params visible.  This MUST run
    // before the first `familyDataLogLik` below: a GLOBAL override may read a
    // per-family latent slot (the MixDom override reads ψ), so an unseeded family
    // extra would make the override throw on the slot's absence.  (In the
    // single-family runner the block's `runMCMC` seeds these; the coupled path
    // evaluates the global target FIRST, so it must seed them here.)
    for (let f = 0; f < N; f++) {
        for (const t of localTerms) {
            if (t.stateSchema.length === 0) continue;
            if (t.stateSchema.every((s) => families[f].extra.has(s.slotName))) continue;
            const init = t.sampleInitial(seedRng, { history: families[f].history, extra: mergedExtra(globalExtra, families[f].extra) });
            for (const [k, v] of init) if (!families[f].extra.has(k)) families[f].extra.set(k, v);
        }
    }

    const target = buildCoupledGlobalTarget(families, config, globalTerms, targetConfig);
    let currentGlobal = globalExtra;
    let currentLL = await target.familyDataLogLik(currentGlobal);

    // The global-sweep pool: single-`ChainState` ops (proposed against globalExtra)
    // AND collection ops (pooled across families).  Both route through the same
    // Σ_f globalMetropolisStep accept.  Each carries its move WEIGHT.
    const allMovers: Array<{ kind: 'single'; op: Operator; weight: Real } | { kind: 'collection'; op: CollectionOperator; weight: Real }> = [
        ...globalOps.map(({ op }) => ({ kind: 'single' as const, op, weight: op.weight ?? 1 })),
        ...collectionOps.map((op) => ({ kind: 'collection' as const, op, weight: op.weight ?? 1 })),
    ];
    // Honour the move weights, exactly as the single-chain runner does (which
    // selects moves ∝ weight): a weight-0 operator (e.g. `--weight-gtr-exch 0`)
    // is OFF and must NOT be resampled across families, and a heavier operator is
    // proposed proportionally more often.  Round-robin would do neither.
    const globalMovers = allMovers.filter((m) => m.weight > 0);
    if (globalMovers.length === 0) {
        throw new Error('runMultiFamilyMCMC: every global/collection operator has weight 0 — nothing to sample the shared parameters.');
    }
    const totalMoverWeight = globalMovers.reduce((a, m) => a + m.weight, 0);

    const rounds = options.rounds ?? 8;
    const blockIters = Math.max(1, Math.floor(config.numIterations / rounds));
    const globalMovesPerRound = options.globalMovesPerRound ?? globalMovers.length;
    const gRng = mersenneTwisterRNG((config.seed ^ 0x9e3779b9) >>> 0);

    let gAccepted = 0;
    let gProposed = 0;
    const lastBlocks: MCMCResult[] = new Array(N);

    for (let round = 0; round < rounds; round++) {
        // ---- per-family block: resample each family with the global params FIXED ----
        const famParams: TKF92Params = tkf92ParamsFromState(currentGlobal, config.params);
        for (let f = 0; f < N; f++) {
            const seed = (config.seed + (round * N + f + 1) * FAMILY_SEED_STRIDE) >>> 0;
            // Block resume extra: the SHARED override slots (held fixed here) +
            // the family's local slots.  Param-channel global slots are baked into
            // famParams, so they are NOT placed here.  No overrides ⇒ this is the
            // family's local extra by reference (the original path, unchanged).
            const overrideSlots = new Map<string, StateSlot>();
            for (const k of globalOverrideSlots) { const v = currentGlobal.get(k); if (v) overrideSlots.set(k, v); }
            const blockResume = mergedExtra(overrideSlots, families[f].extra);
            const block = await runMCMC(families[f].history, {
                ...config,
                params: famParams,
                priorTerms: blockTerms.length > 0 ? blockTerms : undefined,
                numIterations: blockIters,
                resumeExtra: blockResume.size > 0 ? blockResume : undefined,
                seed,
                skipSampledHistoriesStorage: true,
            });
            // Split the block's finalExtra: the shared override slots are unchanged
            // (operators stripped); keep only the family's LOCAL slots so the next
            // round's mergedExtra(currentGlobal, …) stays collision-free.
            const localExtra = globalOverrideSlots.size > 0
                ? new Map([...block.finalExtra].filter(([k]) => !globalOverrideSlots.has(k)))
                : block.finalExtra;
            families[f] = { history: block.finalHistory, extra: localExtra };
            lastBlocks[f] = block;
        }
        // families changed ⇒ refresh the cached per-family LL under the current global.
        currentLL = await target.familyDataLogLik(currentGlobal);

        // ---- global sweep: resample the shared parameters with families FIXED ----
        for (let m = 0; m < globalMovesPerRound; m++) {
            // Weighted pick (∝ move weight), drawn from the global RNG stream.
            let pick = gRng() * totalMoverWeight, mi = 0;
            for (; mi < globalMovers.length - 1; mi++) { pick -= globalMovers[mi].weight; if (pick < 0) break; }
            const mover = globalMovers[mi];
            const opParams: TKF92Params = tkf92ParamsFromState(currentGlobal, config.params);
            // Both kinds yield a proposed GLOBAL extra + logHR; overlay onto the
            // current global so a partial proposal preserves the other slots.
            let proposal: GlobalProposal;
            if (mover.kind === 'single') {
                const { proposed, logHR } = mover.op.propose({ history: families[0].history, extra: currentGlobal }, gRng, opParams);
                const candidate = new Map(currentGlobal);
                for (const [k, v] of proposed.extra) candidate.set(k, v);
                proposal = { proposed: candidate, logHR };
            } else {
                const p = await mover.op.proposeCollection(families, currentGlobal, forkRng(gRng), opParams);
                if (p === null) { proposal = null; } else {
                    const candidate = new Map(currentGlobal);
                    for (const [k, v] of p.proposed) candidate.set(k, v);
                    proposal = { proposed: candidate, logHR: p.logHR };
                }
            }
            const res = await globalMetropolisStep(gRng, currentGlobal, currentLL, proposal, target);
            gProposed++;
            if (res.accepted) {
                currentGlobal = res.globalExtra;
                currentLL = res.currentLL;
                gAccepted++;
            }
        }
    }

    return {
        families: lastBlocks,
        globalExtra: currentGlobal,
        globalAcceptance: { accepted: gAccepted, proposed: gProposed },
    };
}

// ============================================================================
// F2.8 Inc 3 — cross-family coupling: the global-parameter Metropolis step.
// ============================================================================

/**
 * The collection-level target a global-parameter move scores against, with the
 * per-family histories and local state held FIXED (a Metropolis-within-Gibbs
 * block: resample the shared global parameters given everything else).
 *
 * Both methods take the candidate `globalExtra`; the caller supplies a target
 * built from the real likelihood machinery (`makeTargetLogLikelihood` over each
 * family's history with `mergedExtra(globalExtra, familyExtra)`), or — for
 * isolated validation — a tractable analytic target. */
export interface GlobalMoveTarget {
    /** Per-family DATA log-likelihood under the candidate global state.  The
     *  returned array length equals the number of families.  Only the data
     *  likelihood — local priors are unchanged by a global-parameter move (they
     *  depend on the fixed local state) and cancel in the acceptance ratio. */
    familyDataLogLik(globalExtra: Map<string, StateSlot>): Promise<Real[]> | Real[];
    /** The SHARED global prior log-density.  Counted ONCE for the whole
     *  collection (`\eqref{linkage-target}`) — this is what distinguishes a
     *  shared global parameter from `F` independent copies of it. */
    globalLogPrior(globalExtra: Map<string, StateSlot>): Real;
}

/** A proposed global state plus the move's log proposal-Hastings ratio
 *  `log q(cur|prop)/q(prop|cur)` (including any deterministic-map Jacobian); `0`
 *  for a symmetric proposal.  `null` ⇒ the proposal declined (auto-reject). */
export type GlobalProposal = { proposed: Map<string, StateSlot>; logHR: Real } | null;

export interface GlobalMoveResult {
    accepted: boolean;
    globalExtra: Map<string, StateSlot>;
    /** Per-family data log-likelihood under the resulting global state (updated
     *  on accept, unchanged on reject) — caller threads this as the new cache. */
    currentLL: Real[];
    logAccept: Real;
}

/**
 * One Metropolis update of the shared global parameters with all families'
 * histories and local state held fixed.  The acceptance log-ratio is
 *
 *     Σ_f [ LL_f(proposed) − LL_f(current) ]              (per-family data likelihood)
 *   + [ globalPrior(proposed) − globalPrior(current) ]    (the shared prior, ONCE)
 *   + logHR                                               (proposal Hastings ratio)
 *
 * exactly `\eqref{linkage-target}` differenced in the global block.  The global
 * prior enters as a single difference — never summed over families — which is
 * the load-bearing "counted once" property (counting it `F` times would target
 * `globalPrior^F` and skew the stationary distribution; the DB gate checks this).
 *
 * `currentLL` must be the cached per-family data log-likelihoods under
 * `currentGlobal` (so the difference is exact and no redundant re-evaluation of
 * the current state is needed). */
export async function globalMetropolisStep(
    rng: () => number,
    currentGlobal: Map<string, StateSlot>,
    currentLL: Real[],
    proposal: GlobalProposal,
    target: GlobalMoveTarget,
): Promise<GlobalMoveResult> {
    if (proposal === null) {
        return { accepted: false, globalExtra: currentGlobal, currentLL, logAccept: -Infinity };
    }
    const propLL = await target.familyDataLogLik(proposal.proposed);
    if (propLL.length !== currentLL.length) {
        throw new Error(
            `globalMetropolisStep: familyDataLogLik returned ${propLL.length} values for ` +
            `${currentLL.length} families.`,
        );
    }
    let dData = 0;
    for (let f = 0; f < currentLL.length; f++) dData += propLL[f] - currentLL[f];
    // The shared global prior is counted ONCE (a single difference) — NOT summed
    // over families.  This is the eq:linkage-target single-counting.
    const dPrior = target.globalLogPrior(proposal.proposed) - target.globalLogPrior(currentGlobal);
    const logAccept = dData + dPrior + proposal.logHR;
    if (Number.isNaN(logAccept)) {
        throw new Error('globalMetropolisStep: NaN logAccept (likelihood/prior bug).');
    }
    if (Util.log(rng()) < logAccept) {
        return { accepted: true, globalExtra: proposal.proposed, currentLL: [...propLL], logAccept };
    }
    return { accepted: false, globalExtra: currentGlobal, currentLL, logAccept };
}
