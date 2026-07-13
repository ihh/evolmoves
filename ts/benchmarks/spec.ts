/**
 * Cross-tool benchmark spec (F4.5) — the SHARED, tool-agnostic description of one benchmark case.
 *
 * A `BenchmarkCase` is the single source of truth that every tool adapter (EvolMoves, BEAST2, RevBayes,
 * BAli-Phy) renders into its own config/command, so the four tools run the SAME model on the SAME data.
 * The harness then compares them on two axes:
 *   - PERFORMANCE  — effective samples per second (ESS/s), our `effectiveSampleSize` over each tool's trace.
 *   - CONSISTENCY  — do the tools agree on the marginal posteriors of shared quantities, within MC error?
 *
 * Everything here is pure data (JSON-cloneable) so a case round-trips through `benchmarks/cases/*.json`.
 */

/** Sequence alphabet — picks the substitution-model family the adapters emit. */
export type SeqType = 'dna' | 'aa' | 'codon';

/** Substitution model, named tool-neutrally; each adapter maps it to that tool's spelling
 *  (e.g. `GTR` → BEAST `<gtr>`, RevBayes `fnGTR`, BAli-Phy `gtr`, EvolMoves a GTR model JSON). */
export type SubstModel =
    | 'JC' | 'K80' | 'HKY' | 'GTR'          // nucleotide
    | 'LG' | 'WAG' | 'JTT'                  // amino-acid
    | 'GY94';                               // codon (dN/dS)

/** Molecular-clock / branch-rate treatment. `none` = unrooted, free branch lengths (no clock). */
export type ClockModel = 'none' | 'strict';

/** Tree prior. `uniform` = the unrooted/free-branch-length default (no dated tree). */
export type TreePrior = 'uniform' | 'yule' | 'coalescent';

/** A shared, tool-neutral quantity we extract from every trace for the ESS + consistency comparison.
 *  Each adapter provides a `columnMap` from these to its own log-column names. */
export type SharedQuantity =
    | 'posterior'      // log posterior density
    | 'likelihood'     // log likelihood
    | 'prior'          // log prior
    | 'treeLength'     // total tree length (Σ branch lengths)
    | 'treeHeight'     // root height / TMRCA (dated trees)
    | 'kappa'          // HKY/K80 transition-transversion ratio
    | 'gammaShape'     // +Γ shape α
    | 'omega';         // GY94 dN/dS

/**
 * Shared prior hyperparameters (audit H2, 2026-07-13).  Lifted here so every adapter emits the SAME
 * prior instead of each baking its own divergent default (which is why the *likelihood* agreed across
 * tools but the *prior/posterior* did not — the old comparison conflated the tool with its adapter's
 * prior).  All fields optional; `resolvePriors` fills the documented defaults below.  Tools parameterise
 * priors differently, so a field maps to each tool's nearest equivalent (documented per-field); where a
 * tool cannot express a prior (e.g. BEAST is a time-tree sampler with no free-branch-length prior) the
 * adapter notes the residual rather than silently diverging.
 */
export interface BenchmarkPriors {
    /** Free-branch-length trees (clock:none): MEAN of the iid Exp per-branch-length prior.  Default 0.1.
     *  RevBayes `bl ~ dnExponential(1/mean)`; EvolMoves `--bl-prior-rate 1/mean`.  BAli-Phy sets it via
     *  its `--smodel` branch prior (default); BEAST (time-tree) has no free-branch prior. */
    branchLengthMean?: number;
    /** +Γ shape α: MEAN of the Exp prior on α.  Default 1.0.  RevBayes `alpha ~ dnExponential(1/mean)`;
     *  BEAST initial `gammaShape`; EvolMoves +Γ. */
    gammaShapeMean?: number;
    /** HKY/K80 transition/transversion κ: LogNormal(logMean, logSd) prior.  Default (0, 1) ⇒ median 1.
     *  RevBayes `kappa ~ dnLognormal(logMean, logSd)`; BEAST fixes κ at exp(logMean) (no operator). */
    kappaLogMean?: number;
    kappaLogSd?: number;
    /** Dated-tree Yule birth rate (per lineage), used for the "uniform"-analog tree prior.  Default 1.0. */
    birthRate?: number;
    /** Coalescent constant population size (clock + coalescent).  Default 1.0. */
    popSize?: number;
}

/** Fill the documented defaults for any unset prior field. */
export function resolvePriors(c: BenchmarkCase): Required<BenchmarkPriors> {
    const p = c.priors ?? {};
    return {
        branchLengthMean: p.branchLengthMean ?? 0.1,
        gammaShapeMean: p.gammaShapeMean ?? 1.0,
        kappaLogMean: p.kappaLogMean ?? 0,
        kappaLogSd: p.kappaLogSd ?? 1,
        birthRate: p.birthRate ?? 1.0,
        popSize: p.popSize ?? 1.0,
    };
}

export interface BenchmarkCase {
    /** Stable slug — names the output dir + report rows. */
    name: string;
    /** One-line human description. */
    description?: string;
    /** Path (relative to the case file, or absolute) to the input alignment — FASTA or Stockholm.
     *  For the FIXED-alignment comparison this alignment is held constant across all tools. */
    data: string;
    seqType: SeqType;
    substModel: SubstModel;
    /** +Γ rate categories (0 / undefined = off). */
    gammaCategories?: number;
    /** +I invariable-sites class. */
    invariant?: boolean;
    clock: ClockModel;
    treePrior: TreePrior;

    /** MCMC length (post-any-tool-internal-burn-in is handled by `burnInFraction`). */
    chainLength: number;
    /** Record a sample every this many iterations (thinning). */
    sampleEvery: number;
    /** Fraction of the recorded trace discarded as burn-in before ESS + consistency (e.g. 0.1). */
    burnInFraction: number;
    /** RNG seed (each tool seeded identically where it accepts one). */
    seed: number;

    /** FIXED alignment (true) ⇒ all four tools are comparable (BEAST/RevBayes never move the MSA).
     *  Joint alignment+tree (false) ⇒ only BAli-Phy and EvolMoves apply; BEAST/RevBayes are skipped
     *  with a note (they cannot co-sample the alignment). */
    fixedAlignment: boolean;

    /** Shared prior hyperparameters (audit H2).  Omit to use the documented defaults (`resolvePriors`);
     *  set to force every applicable tool to emit the SAME prior for a fair posterior comparison. */
    priors?: BenchmarkPriors;
}

/** Minimal validation — throws on a nonsensical case so the harness fails loudly, not mid-run. */
export function validateCase(c: BenchmarkCase): void {
    const err = (m: string) => { throw new Error(`benchmark case "${c.name}": ${m}`); };
    if (!c.name || /[^a-z0-9_-]/i.test(c.name)) err('name must be a non-empty slug ([A-Za-z0-9_-])');
    if (!c.data) err('data (alignment path) is required');
    if (c.chainLength <= 0 || c.sampleEvery <= 0) err('chainLength and sampleEvery must be positive');
    if (c.burnInFraction < 0 || c.burnInFraction >= 1) err('burnInFraction must be in [0, 1)');
    const aa = c.seqType === 'aa';
    const nuc = c.seqType === 'dna';
    const cod = c.seqType === 'codon';
    const aaModel = c.substModel === 'LG' || c.substModel === 'WAG' || c.substModel === 'JTT';
    const nucModel = c.substModel === 'JC' || c.substModel === 'K80' || c.substModel === 'HKY' || c.substModel === 'GTR';
    if (aa && !aaModel) err(`amino-acid data needs an aa model (LG/WAG/JTT), got ${c.substModel}`);
    if (nuc && !nucModel) err(`nucleotide data needs a nucleotide model (JC/K80/HKY/GTR), got ${c.substModel}`);
    if (cod && c.substModel !== 'GY94') err(`codon data needs GY94, got ${c.substModel}`);
    if (c.clock === 'none' && c.treePrior !== 'uniform')
        err(`treePrior ${c.treePrior} needs a clock (dated tree); use clock:"strict" or treePrior:"uniform"`);
}
