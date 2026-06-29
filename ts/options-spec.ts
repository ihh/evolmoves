/**
 * Single-source CLI option registry (web-readiness §8).
 *
 * One declarative {@link OptionSpec} per CLI option.  Every other option surface
 * is a PROJECTION of this registry, so each option is declared exactly once:
 *   - the commander generator (`applyOptionSpecs` in `cli/evolmoves.ts`) registers
 *     the flags — replacing the inline `.option()` calls;
 *   - {@link parseOptions} coerces raw commander strings to typed values, driven
 *     by `kind`/`choices` (the same coercion the web form will use);
 *   - the run-manifest valid-key set is derived from the `mcmc` specs;
 *   - the web config form reads `kind`/`choices`/`group` to build controls.
 *
 * This module is PLATFORM-AGNOSTIC and browser-safe: it imports NOTHING (no
 * `commander`, no `fs`).  Keep it that way — the CLI-only projection
 * (`applyOptionSpecs`) lives in the CLI layer, not here.
 *
 * The registry is the literal transcription of the previous hand-written
 * `.option()` chains; `cli.test.ts` + `cli-manifest-drift.test.ts` pin that the
 * generated commander surface is bit-identical to them.
 */

export type OptionKind = 'int' | 'number' | 'string' | 'enum' | 'boolean' | 'file';

export type CommandName =
  | 'mcmc' | 'init' | 'consensus-alignment' | 'consensus-tree'
  | 'score-msa' | 'posterior-predictive' | 'marginal-likelihood';

export interface OptionSpec {
  /** Which subcommand registers this option. */
  command: CommandName;
  /** camelCase attribute commander derives from the long flag (`opts[key]`). */
  key: string;
  /** Exact commander flags string, e.g. `'-i, --input <file>'`, `'--mixfrag [file]'`,
   *  `'--no-gtr-normalize'`.  Encodes short+long, value placeholder, and negation. */
  cliFlag: string;
  /** Coercion + form-control kind.  `int`/`number` → numeric; `enum` → `choices`;
   *  `file` → upload/paste widget; `boolean` → flag/toggle.  (Non-`mcmc` kinds are
   *  form metadata only — `parseOptions` coerces the `mcmc` command.) */
  kind: OptionKind;
  /** Help/form grouping (mirrors the old section-comment headers). */
  group: string;
  /** Commander description (the help text / form tooltip). */
  help: string;
  /** RAW commander default, verbatim (the string commander registers, e.g. `'42'`,
   *  `'Infinity'`).  Omitted when the option has no default.  The TYPED default for
   *  the form is `parseOptions`-of-this, so there is exactly one default to drift. */
  default?: string;
  /** `requiredOption` — must be present (vs a defaultable `option`). */
  mandatory?: boolean;
  /** Allowed values for `kind:'enum'` (parseOptions falls back to `default`). */
  choices?: string[];
  /** Custom commander argParser (rare; e.g. `parseFloat`).  Browser-safe pure fn. */
  parseArg?: (value: string) => unknown;
}

/**
 * The registry.  Order within a command MATTERS — it is the commander
 * registration order, which determines `--help` listing order.
 */
export const OPTION_SPECS: OptionSpec[] = [
  { command: 'mcmc', key: "input", cliFlag: "-i, --input <file>", kind: 'file', group: "Model", mandatory: true, help: "Input Stockholm alignment file (with #=GF NH tree)" },
  { command: 'mcmc', key: "model", cliFlag: "-m, --model <file>", kind: 'file', group: "Model", mandatory: true, help: "Model parameters JSON file (alphabet, subrate, insrate, delrate, insextprob). Used for BOTH the proposal and the accept/reject target unless --final-target is given." },
  { command: 'mcmc', key: "families", cliFlag: "--families <files...>", kind: 'file', group: "Model", help: "F2.8 multi-family mode: additional Stockholm alignment files (each with its own #=GF NH tree). The chain runs the primary -i input PLUS these as a COLLECTION of families that SHARE common substitution+indel parameters (the canonical GTR/indel slots present in the sampling terms, e.g. with --gtr / --sample-indel) while each samples its OWN tree + alignment (\\secref{linkage}). Shared frequencies are resampled by a pooled-across-families collection operator; with no --gtr/--sample-indel the families just share the FIXED -m parameters. Per-family output is written to <output>.fam<N>.sto. Single-chain only — not compatible with --replica / --time-tree / --auto, nor (yet) the factor-override plugins (--mixdom / --sample-tkfdp / --mixfrag / --sample-cmixture); use per-file runs for those until cross-family override sharing lands." },
  { command: 'mcmc', key: "sharedTree", cliFlag: "--shared-tree", kind: 'boolean', group: "Model", help: "F2.8 mode-b (with --families): the families SHARE ONE tree (topology + branch lengths) instead of each sampling its own — the partitioned-analysis / IQ-TREE -p setup (F2.6).  Each family keeps its own alignment and carries a per-locus rate multiplier r_f (family 0 is the reference, r_0=1).  REQUIRES every family to carry the SAME #=GF NH Newick tree (identical topology + node labelling).  Sample the shared tree's branch lengths globally; resample per-family rates; sample the shared TOPOLOGY with --shared-topology-moves." },
  { command: 'mcmc', key: "sharedTopologyMoves", cliFlag: "--shared-topology-moves <n>", kind: 'int', group: "Model", default: "0", help: "With --shared-tree: shared-topology (NNI/SPR) moves per round (default 0 = fixed shared topology).  Each move applies ONE reattachment to the shared tree, realigns every family, and accepts over Σ_f (DB-validated)." },
  { command: 'mcmc', key: "sharedTopologyBeta", cliFlag: "--shared-topology-beta <b>", kind: 'number', group: "Model", default: "0", help: "With --shared-tree + --shared-topology-moves: data-guided reattachment — draw the shared target edge ∝ exp(Σ_f β·carried-substitution-logSub) (the corpus-pooled tempered surrogate).  0 = uniform NNI selection; β≤0.3 is the validated range." },
  { command: 'mcmc', key: "sharedTopologyMtm", cliFlag: "--shared-topology-mtm <K>", kind: 'int', group: "Model", default: "1", help: "With --shared-tree + --shared-topology-moves: multiple-try (MTM) outer tries for the shared-topology move (default 1 = single-try).  K>1 recovers acceptance the single-try Σ_f loses for larger family counts." },
  { command: 'mcmc', key: "finalTarget", cliFlag: "--final-target <file>", kind: 'file', group: "Model", help: "Pluggable final-target model JSON (#145B): the chain PROPOSES with -m (cheap) but ACCEPTS against this substitution model (e.g. an LG+C10/C20/C60 mixture). Substitution-only — the indel terms stay -m's; the per-column substitution likelihood is rescored under this model (column-memoised). Lets a cheap LG-proposal chain sample a mixture posterior without paying the O(L²·C·A) mixture Forward in the proposal. Indel params come from -m, so match -m's indel to this model's for a clean comparison." },
  { command: 'mcmc', key: "output", cliFlag: "-o, --output <file>", kind: 'file', group: "Output", help: "Output Stockholm file for final history (default: stdout)" },
  { command: 'mcmc', key: "trace", cliFlag: "--trace <file>", kind: 'file', group: "Output", help: "Write per-iteration trace to TSV file" },
  { command: 'mcmc', key: "samples", cliFlag: "--samples <file>", kind: 'file', group: "Output", help: "Write thinned post-burn-in sampled histories as a multi-record Stockholm trace (the posterior trace consumed by consensus-alignment / consensus-tree / posterior-predictive)" },
  { command: 'mcmc', key: "manifest", cliFlag: "--manifest <file>", kind: 'file', group: "Output", help: "Write a JSON run-manifest (CLI options + git SHA + tool version) suitable for `evolmoves rerun`" },
  { command: 'mcmc', key: "diagnosticsJson", cliFlag: "--diagnostics-json <file>", kind: 'file', group: "Output", help: "Write a machine-readable per-move observability profile (acceptance + wall + ESJD + topology RF-jump per move type, with per-second rates) for the BAli-Phy-bar benchmark harness" },
  { command: 'mcmc', key: "iterations", cliFlag: "-n, --iterations <n>", kind: 'int', group: "MCMC parameters", default: "1000", help: "Number of MCMC iterations" },
  { command: 'mcmc', key: "maxSeconds", cliFlag: "--max-seconds <s>", kind: 'number', group: "MCMC parameters", help: "Wall-clock cap in seconds; the chain stops early once exceeded (default: runner default of 1800)" },
  { command: 'mcmc', key: "seed", cliFlag: "-s, --seed <n>", kind: 'int', group: "MCMC parameters", default: "42", help: "Random seed" },
  { command: 'mcmc', key: "thinning", cliFlag: "-t, --thinning <n>", kind: 'int', group: "MCMC parameters", default: "10", help: "Record trace every N iterations" },
  { command: 'mcmc', key: "burnIn", cliFlag: "-b, --burn-in <n>", kind: 'int', group: "MCMC parameters", default: "0", help: "Discard first N iterations as burn-in (output uses post-burn-in state)" },
  { command: 'mcmc', key: "autoBurnIn", cliFlag: "--auto-burn-in", kind: 'boolean', group: "MCMC parameters", help: "Auto-detect burn-in from the log-likelihood trace (Geweke-based) and discard it from trace output + diagnostics (applied on top of any fixed --burn-in)" },
  { command: 'mcmc', key: "auto", cliFlag: "--auto", kind: 'boolean', group: "Hands-free", help: "Hands-free mode: enables --auto-burn-in, prints live mixing diagnostics, and a full mixing report at the end. By DEFAULT it auto-stops on TOPOLOGY convergence — ASDSF across --chains independent chains < --asdsf (a single chain cannot certify the tree converged; see doc/findings/balibase-5method-10x-2026-06-14.md). Pass --target-ess to switch to the older single-chain alignment/logL-ESS stop instead." },
  { command: 'mcmc', key: "chains", cliFlag: "--chains <K>", kind: 'int', group: "Hands-free", default: "2", help: "Hands-free ASDSF stop: number of INDEPENDENT chains (different seeds) whose split-frequency agreement is the convergence signal (>=2)." },
  { command: 'mcmc', key: "asdsf", cliFlag: "--asdsf <thresh>", kind: 'number', group: "Hands-free", default: "0.01", help: "Hands-free ASDSF stop: stop once the Average Standard Deviation of Split Frequencies across chains drops below this (MrBayes: 0.01 good, 0.05 acceptable)." },
  { command: 'mcmc', key: "targetEss", cliFlag: "--target-ess <N>", kind: 'number', group: "Hands-free", help: "Switch hands-free to the single-chain ESS stop: stop once the post-burn-in ESS (see --ess-metric) reaches N (upper-bounded by -n / --max-seconds). Implies --auto. NOTE: a single chain cannot certify topology convergence — prefer the default ASDSF stop for tree-sensitive work." },
  { command: 'mcmc', key: "essMetric", cliFlag: "--ess-metric <metric>", kind: 'enum', group: "Hands-free", default: "alignment", choices: ["logL","alignment","topology","mixed"], help: "For the --target-ess single-chain stop: \"alignment\" (alignment-trace ESS), \"topology\" (RF-distance tree-trace ESS — the right signal when the goal is sampling TREES, since alignment ESS saturates first), \"mixed\" (min of the two over whichever actually varies — robust when one is frozen: a strong-mode topology or an ungapped alignment), or \"logL\". Default alignment." },
  { command: 'mcmc', key: "diagnosticInterval", cliFlag: "--diagnostic-interval <samples>", kind: 'int', group: "Hands-free", default: "50", help: "Cadence (in recorded samples per chain) of live diagnostics + the convergence check in --auto mode" },
  { command: 'mcmc', key: "replica", cliFlag: "--replica", kind: 'boolean', group: "Replica exchange", help: "Use replica exchange: run a temperature ladder with periodic swaps; the cold (T=1) chain is the posterior trace. Pass --target-ess to auto-stop once the cold chain reaches that ESS (per --ess-metric, checked after each swap block); otherwise runs the full -n / --max-seconds budget. Rungs run concurrently across worker threads when no priorTerms are set." },
  { command: 'mcmc', key: "rungs", cliFlag: "--rungs <K>", kind: 'int', group: "Replica exchange", default: "4", help: "Replica exchange: number of temperature rungs (cold T=1 .. hot)" },
  { command: 'mcmc', key: "hotTemp", cliFlag: "--hot-temp <T>", kind: 'number', group: "Replica exchange", default: "4", help: "Replica exchange: hottest-rung temperature; ladder is geometric from 1 to T" },
  { command: 'mcmc', key: "swapInterval", cliFlag: "--swap-interval <n>", kind: 'int', group: "Replica exchange", default: "10", help: "Replica exchange: MCMC iterations between adjacent-pair swap attempts" },
  { command: 'mcmc', key: "rungConcurrency", cliFlag: "--rung-concurrency <n>", kind: 'int', group: "Replica exchange", default: "1", help: "Replica exchange: rungs to run concurrently across worker threads (default 1 = serial; >1 needs the tsx loader and no priorTerms)" },
  { command: 'mcmc', key: "adaptLadder", cliFlag: "--adapt-ladder", kind: 'boolean', group: "Replica exchange", help: "Replica exchange: adaptively re-space the interior temperatures during the run to equalise adjacent-pair swap acceptance (endpoints T=1 and the hot rung stay fixed; serial rungs only). The cold-chain samples stay valid throughout." },
  { command: 'mcmc', key: "indelTemperFraction", cliFlag: "--indel-temper-fraction <f>", kind: 'number', group: "Replica exchange", default: "1", help: "Replica exchange: temper the indel/length likelihood by only this fraction of the substitution tempering — hot-rung indel temperature is 1+(T-1)·f. f=1 (default) tempers indels fully (can cause hot-rung length runaway on protein); f=0 tempers substitution only (recommended for hard protein families); ~0.3 is a good moderate value. The cold (T=1) rung is unaffected, so the posterior is unchanged." },
  { command: 'mcmc', key: "sCoup", cliFlag: "--s-coup <s>", kind: 'number', group: "Replica exchange", default: "0", help: "Replica exchange (with --sample-tkfdp): enable the THIRD coupling tempering axis (LaTeX \\secref{tkfdp-tempering}). Rung c gets T_coup = 2^(s·c) (cold rung T_coup=1). The coupling factor f_coup = Σ coupling-excess (the data-driven coupling excess; the CRP partition prior stays untempered) is tempered by 1/T_coup, freeing trapped pairing structure on hot rungs. Default 0 = axis OFF (T_coup=1 everywhere, two-axis swap, identical to today). Recipe: s∈[0.5,1.0] with ≥4 rungs when posterior pairing is mode-trapped. Serial rungs only (forces --rung-concurrency 1)." },
  { command: 'mcmc', key: "ladderCoup", cliFlag: "--ladder-coup <list>", kind: 'string', group: "Replica exchange", default: "", help: "Replica exchange (with --sample-tkfdp): explicit comma-separated per-rung coupling temperatures T_coup (length = --rungs, first entry must be 1), overriding the geometric --s-coup form. E.g. '1,1.5,2.5,4'. Serial rungs only." },
  { command: 'mcmc', key: "strictInput", cliFlag: "--strict-input", kind: 'boolean', group: "Input tolerance", help: "Reject sequences containing unknown characters instead of decoding them as wildcards. Default (lenient): uppercase, decode IUPAC degenerate codes (R/Y/N, B/Z/X) to multi-one-hot wildcards, and map any unrecognized character to a full wildcard." },
  { command: 'mcmc', key: "weightAlign", cliFlag: "--weight-align <w>", kind: 'number', group: "Move weights", default: "5", help: "Weight for subtree realignment moves" },
  { command: 'mcmc', key: "weightBranch", cliFlag: "--weight-branch <w>", kind: 'number', group: "Move weights", default: "3", help: "Weight for single-branch (Holmes-Bruno) realignment moves" },
  { command: 'mcmc', key: "weightNode", cliFlag: "--weight-node <w>", kind: 'number', group: "Move weights", default: "3", help: "Weight for node-centred (Redelings-Suchard 3-branch) realignment moves" },
  { command: 'mcmc', key: "weightSpra", cliFlag: "--weight-spra <w>", kind: 'number', group: "Move weights", default: "1", help: "Weight for subtree prune-regraft with alignment (SPRA) moves" },
  { command: 'mcmc', key: "weightSpr", cliFlag: "--weight-spr <w>", kind: 'number', group: "Move weights", default: "1", help: "Weight for subtree prune-regraft (SPR) moves" },
  { command: 'mcmc', key: "weightNnia", cliFlag: "--weight-nnia <w>", kind: 'number', group: "Move weights", default: "2", help: "Weight for NNI-with-realignment (NNIA) moves — local topology + localized realign; the topology-mixing fix at scale (BAli-Phy mechanism)" },
  { command: 'mcmc', key: "weightNni", cliFlag: "--weight-nni <w>", kind: 'number', group: "Move weights", default: "2", help: "Weight for NNI (topology-only) moves" },
  { command: 'mcmc', key: "weightScale", cliFlag: "--weight-scale <w>", kind: 'number', group: "Move weights", default: "2", help: "Weight for tree-scaling moves" },
  { command: 'mcmc', key: "weightSlide", cliFlag: "--weight-slide <w>", kind: 'number', group: "Move weights", default: "3", help: "Weight for branch-sliding moves" },
  { command: 'mcmc', key: "weightSliceBranch", cliFlag: "--weight-slice-branch <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for SliceBranch moves — Gibbs slice-sample one branch length in log-space. Default 0 (off)" },
  { command: 'mcmc', key: "weightSlideNode", cliFlag: "--weight-slide-node <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for SlideNode moves — local (distance-weighted) fixed-MSA prune-graft, single MH. Default 0 (off)" },
  { command: 'mcmc', key: "weightSlideNodeAlign", cliFlag: "--weight-slide-node-align <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for SlideNodeAlign moves — local realign prune-graft-align, single MH. Default 0 (off)" },
  { command: 'mcmc', key: "weightSpraPendantMtm", cliFlag: "--weight-spra-pendant-mtm <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for reattachMtm moves — single-target SPRA that RESAMPLES the pendant length via a K-try MTM over (offset, pendant) pairs (#103). Default 0 (off)" },
  { command: 'mcmc', key: "pendantTries", cliFlag: "--pendant-tries <K>", kind: 'int', group: "Move weights", default: "4", help: "Number of (offset, pendant) MTM trials for reattachMtm" },
  { command: 'mcmc', key: "pendantRate", cliFlag: "--pendant-rate <r>", kind: 'number', group: "Move weights", default: "0", help: "Rate of the fixed Exp pendant proposal for reattachMtm (a run constant); 0 = auto (1/mean-initial-branch-length)" },
  { command: 'mcmc', key: "reattachAttach", cliFlag: "--reattach-attach <mode>", kind: 'enum', group: "Move weights", default: "likelihood", choices: ["likelihood","uniform"], help: "Attachment-edge selection for the global prune-regraft moves SPRA/SPR/reattachMtm: \"likelihood\" (default — the bali-phy-style proposal: draw the edge ∝ exp(β·carried-substitution-logSub); lifts per-attempt topology acceptance on divergent families) | \"uniform\" (pick the target edge uniformly). NNI/NNIA (symmetric) and SlideNode (distance-weighted) keep their own policies. Hastings-corrected, DB-exact either way." },
  { command: 'mcmc', key: "reattachAttachBeta", cliFlag: "--reattach-attach-beta <b>", kind: 'number', group: "Move weights", default: "0.1", help: "Inverse-temperature β for --reattach-attach likelihood (sharper selection as β grows; validated range ≤0.3). Hastings-corrected, so DB-exact for any β." },
  { command: 'mcmc', key: "weightTimevalidSlideMtm", cliFlag: "--weight-timevalid-slide-mtm <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for the time-valid subtree-slide MTM — gibbsSPR-in-Mode-2 over time-valid attachment edges, exploiting the relaxed-clock reattachment freedom (#111). REQUIRES a Mode-2 (time-tree) chain with a UCLN clock term. Default 0 (off)" },
  { command: 'mcmc', key: "weightTimevalidSlide", cliFlag: "--weight-timevalid-slide <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for the SINGLE-TRY time-valid subtree-slide — one realignment DP at one drawn edge, single-MH accept (bali-phy-shaped; lengths optimised by the cheap time/rate moves). REQUIRES --time-tree. Default 0 (off)" },
  { command: 'mcmc', key: "slideReach", cliFlag: "--slide-reach <d>", kind: 'number', group: "Move weights", default: "Infinity", help: "SlideNode-family graph-distance reach for the local candidate set (Infinity = whole tree). Default Infinity" },
  { command: 'mcmc', key: "slideDecay", cliFlag: "--slide-decay <r>", kind: 'number', group: "Move weights", default: "1", help: "SlideNode/SlideNodeAlign distance decay per extra edge (1 = uniform within reach)" },
  { command: 'mcmc', key: "sliceWidth", cliFlag: "--slice-width <w>", kind: 'number', group: "Move weights", default: "1", help: "Slice initial width (SliceBranch / sliced variants)" },
  { command: 'mcmc', key: "sliceSteps", cliFlag: "--slice-steps <m>", kind: 'int', group: "Move weights", default: "10", help: "Slice step-out cap (SliceBranch / sliced variants)" },
  { command: 'mcmc', key: "adaptWeights", cliFlag: "--adapt-weights", kind: 'boolean', group: "Move weights", help: "Auto-tune the move-mix weights during the run: periodically re-weight the built-in moves toward those producing the largest expected squared jump in log-target (ESJD), via diminishing adaptation (stays ergodic, no freeze). Only moves with a positive --weight-* are adapted; an ergodicity floor keeps each ≥10% of its equal share. Works with or without --replica." },
  { command: 'mcmc', key: "adaptWeightsInterval", cliFlag: "--adapt-weights-interval <n>", kind: 'int', group: "Move weights", default: "200", help: "Iterations between move-weight re-tunings (with --adapt-weights)" },
  { command: 'mcmc', key: "adaptWeightsGain", cliFlag: "--adapt-weights-gain <g>", kind: 'number', group: "Move weights", default: "0.4", help: "Initial diminishing-adaptation gain for move-weight re-tuning (with --adapt-weights)" },
  { command: 'mcmc', key: "adaptObjective", cliFlag: "--adapt-objective <obj>", kind: 'enum', group: "Move weights", default: "esjd", choices: ["esjd","mixed"], help: "With --adapt-weights: \"esjd\" (default — re-weight toward the largest squared jump in log-target, which is alignment-dominated and starves topology moves) or \"mixed\" (share-balance alignment-ESJD and topology RF-jump² so the tree movers keep a fair share — the right objective when sampling TREES matters; robust if alignment OR topology is frozen)." },
  { command: 'mcmc', key: "expansionProb", cliFlag: "--expansion-prob <p>", kind: 'number', group: "Algorithm parameters", default: "0.5", help: "Subtree expansion probability for SampleSubtree" },
  { command: 'mcmc', key: "bandWidth", cliFlag: "--band-width <k>", kind: 'int', group: "Algorithm parameters", default: "Infinity", help: "Band width for alignment envelopes (Infinity for full)" },
  { command: 'mcmc', key: "localEnvelope", cliFlag: "--local-envelope", kind: 'boolean', group: "Algorithm parameters", help: "Realign the subtree (--weight-align move) within a LOCAL envelope: pick two anchor columns of the guide MSA uniformly and resample only the alignment between them (a banded window flanked by those two anchors as matches), instead of the whole subtree. The augmented-MH Hastings ratio folds the anchor-pair proposal density, so it stays detailed-balance-correct. OFF by default (the move realigns the full subtree). Useful for large alignments where a windowed realign mixes the interior cheaply; combine with --band-width <k> to also band inside the window." },
  { command: 'mcmc', key: "scaleBound", cliFlag: "--scale-bound <a>", kind: 'number', group: "Algorithm parameters", default: "0.1", help: "Log-scaling factor bound A for tree-scaling move" },
  { command: 'mcmc', key: "forwardMemoryBudget", cliFlag: "--forward-memory-budget <cells>", kind: 'int', group: "Algorithm parameters", default: "Infinity", help: "Cap SMIDE Forward memory: subrectangles above this envelope-cell count use linear-space strips instead of the full Lx*Ly matrix (Infinity = full matrix)" },
  { command: 'mcmc', key: "gtr", cliFlag: "--gtr", kind: 'boolean', group: "Sampling terms", help: "Sample GTR substitution parameters via the data-informed Holmes-Rubin block-Gibbs moves (\\secref{subparamgibbs}; F2.1). Frequencies sampled by default (--weight-gtr-freq, default 1); exchangeabilities OFF by default (--weight-gtr-exch, default 0 — weakly identified for protein). Seeded from the model. Conflicts with nothing; replaces the retired log-Gaussian simplex moves." },
  { command: 'mcmc', key: "gtrNormalize", cliFlag: "--no-gtr-normalize", kind: 'boolean', group: "Sampling terms", help: "With --gtr: DISABLE unit-rate Q normalization (for experiments). Normalization is ON by default (#163): Q is rescaled to unit expected substitution rate (−Σπ_i Q_ii=1) so branch lengths are expected-substitutions-per-site (MrBayes/BEAST convention) and seeding from the model reproduces it exactly." },
  { command: 'mcmc', key: "gamma", cliFlag: "--gamma <K>", kind: 'int', group: "Sampling terms", help: "Register +Γ IID rate mixture with K rate categories (F2.4; Yang 1994 median method)" },
  { command: 'mcmc', key: "invariable", cliFlag: "--invariable", kind: 'boolean', group: "Sampling terms", help: "Register +I (invariable-sites) class (F2.4)" },
  { command: 'mcmc', key: "blPriorRate", cliFlag: "--bl-prior-rate <rate>", kind: 'number', group: "Sampling terms", help: "Register iid Exp(rate) per-branch length prior" },
  { command: 'mcmc', key: "timeTree", cliFlag: "--time-tree", kind: 'boolean', group: "Sampling terms", help: "Mode-2 (time-tree): reparameterize branch lengths as node-time × per-branch clock-rate; enables the time-valid subtree-slide MTM + time/rate moves. Adds a constant-size coalescent (Ne) + UCLN relaxed-clock prior; node times/rates are derived from the warm-start tree (exact, likelihood-preserving). Single-chain only." },
  { command: 'mcmc', key: "coalescentNe", cliFlag: "--coalescent-ne <Ne>", kind: 'number', group: "Sampling terms", help: "Mode-2 coalescent effective size Ne (default: coalescent MLE of the warm-start node times)" },
  { command: 'mcmc', key: "clockSd", cliFlag: "--clock-sd <sigma>", kind: 'number', group: "Sampling terms", help: "Mode-2 UCLN clock log-sd (default: fit to the warm-start per-branch rates, floored at 0.25)" },
  { command: 'mcmc', key: "clockMean", cliFlag: "--clock-mean <M>", kind: 'number', group: "Sampling terms", help: "Mode-2 UCLN clock log-mean (default: fit to the warm-start per-branch rates)" },
  { command: 'mcmc', key: "tabulateTimeGrid", cliFlag: "--tabulate-time-grid <spec>", kind: 'string', group: "Sampling terms", help: "Register the F5.10 tabulated-likelihood approximator: spec is \"cMin:ratio:K\" (e.g. 1e-4:1.414:30). Tabulates both exp(Q·t) AND α/β/γ(t) on the shared geometric grid; piecewise-constant lookup. Combined with cross-eval caching (v2), gives cache hits on iterations where branch lengths stay in the same cells." },
  { command: 'mcmc', key: "weightGtrExch", cliFlag: "--weight-gtr-exch <w>", kind: 'number', group: "Sampling terms", default: "0", help: "With --gtr: selection weight of the Holmes-Rubin exchangeability block-Gibbs move. Default 0 (exch fixed at the model — weakly identified for protein); set >0 to sample exchangeabilities." },
  { command: 'mcmc', key: "weightGtrFreq", cliFlag: "--weight-gtr-freq <w>", kind: 'number', group: "Sampling terms", default: "1", help: "With --gtr: selection weight of the Holmes-Rubin frequency (Dirichlet-from-occupancy) block-Gibbs move." },
  { command: 'mcmc', key: "gtrBlockSize", cliFlag: "--gtr-block-size <K>", kind: 'int', group: "Sampling terms", default: "8", help: "With --gtr and a positive --weight-gtr-exch: initial exchangeability block size (adapts toward the throughput optimum during burn-in)" },
  { command: 'mcmc', key: "weightGammaAlpha", cliFlag: "--weight-gamma-alpha <w>", kind: 'number', group: "Sampling terms", default: "1", help: "Selection weight of the +Γ alphaSlide operator" },
  { command: 'mcmc', key: "weightInvariablePinv", cliFlag: "--weight-invariable-pinv <w>", kind: 'number', group: "Sampling terms", default: "1", help: "Selection weight of the +I pInvSlide operator" },
  { command: 'mcmc', key: "sampleIndel", cliFlag: "--sample-indel", kind: 'boolean', group: "Sampling terms", help: "Resample the TKF92 indel parameters (λ, μ, r) under the priors of \\secref{indelparam}: three Metropolis moves — ratio (κ=λ/μ, holding μ), overall rate (scale λ,μ together preserving κ), and fragment-extension r. Starts from the model's configured (λ,μ,r)." },
  { command: 'mcmc', key: "weightIndelKappa", cliFlag: "--weight-indel-kappa <w>", kind: 'number', group: "Sampling terms", default: "1", help: "Selection weight of the indel ratio (κ=λ/μ) resampling move (with --sample-indel)" },
  { command: 'mcmc', key: "weightIndelRate", cliFlag: "--weight-indel-rate <w>", kind: 'number', group: "Sampling terms", default: "1", help: "Selection weight of the indel overall-rate (joint λ,μ scale) move (with --sample-indel)" },
  { command: 'mcmc', key: "weightIndelR", cliFlag: "--weight-indel-r <w>", kind: 'number', group: "Sampling terms", default: "1", help: "Selection weight of the indel fragment-extension (r) move (with --sample-indel)" },
  { command: 'mcmc', key: "indelRatePriorMean", cliFlag: "--indel-rate-prior-mean <m>", kind: 'number', group: "Sampling terms", help: "Mean of the Exp prior on λ for --sample-indel (rate h = 1/mean). Default = the model's configured λ." },
  { command: 'mcmc', key: "mixfrag", cliFlag: "--mixfrag [file]", kind: 'file', group: "Sampling terms", help: "Use the MixFrag fragment-mixture indel model (LaTeX Appendix \\secref{mixfrag}) as the indel TARGET factor instead of TKF92: each fragment draws a categorical \"fragtype\" with its own geometric extension r_f and weight w_f. No argument ⇒ the bundled trained F=2 Pfam mixture (a short- and a long-fragment class); a JSON file {\"exts\":[...],\"weights\":[...]} ⇒ that mixture. λ,μ CONTRACT: MixFrag uses the model's TKF92 (λ,μ) as the per-fragment birth/death rates and replaces only the extension r with the fragtype mixture. (λ,μ) are HELD FIXED unless you also pass --sample-indel, which resamples them under their TKF92 priors (λ~Exp, κ=λ/μ~U(0,1)); MixFrag reads the resampled (λ,μ) automatically, and the TKF92 r-slide is auto-disabled (r is replaced by the mixture), so no moves are wasted on r. Proposals stay TKF92 (valid M-H)." },
  { command: 'mcmc', key: "sampleMixfrag", cliFlag: "--sample-mixfrag [file]", kind: 'file', group: "Sampling terms", help: "Use the MixFrag indel model AND RESAMPLE its fragtype mixture {(r_f, w_f)} (LaTeX \\secref{mixfragsample}): per-fragtype extension r_f ~ U(0,1) and weight simplex w ~ Dir(1), via scalar Metropolis logit-slides. No argument ⇒ start from the bundled trained F=2 Pfam mixture; a JSON {\"exts\":[...],\"weights\":[...]} ⇒ start there. Mutually exclusive with --mixfrag (which holds the mixture FIXED). λ,μ CONTRACT: this resamples only the fragtype mixture {(r_f,w_f)}; the per-fragment (λ,μ) are the model's TKF92 rates, HELD FIXED unless you also pass --sample-indel (which resamples them under their TKF92 priors and feeds MixFrag the new values; the TKF92 r-slide is auto-disabled since MixFrag owns r, so no wasted moves). Proposals stay TKF92." },
  { command: 'mcmc', key: "sampleCmixture", cliFlag: "--sample-cmixture", kind: 'boolean', group: "Sampling terms", help: "Resample the site-class substitution MIXTURE (LG+C-style profile mixture) via the data-informed Holmes-Rubin block-Gibbs moves of \\secref{subparamgibbsmix}: mixing weights w ~ Dirichlet(α_w + n_c) from the mixture E-step's class masses, per-class profiles π^(c) (uniformization-Dirichlet sub-simplex block, one class/move), and the shared exchangeabilities ρ (pooled Gamma). Requires a profile-mixture model (BlockyRateMatrix base, e.g. lg-c10.json); seeded from the model. Weights + profiles sampled by default; exch OFF by default (weakly identified). Mutually exclusive with --gtr / +Γ / +I." },
  { command: 'mcmc', key: "weightCmixtureWeights", cliFlag: "--weight-cmixture-weights <w>", kind: 'number', group: "Sampling terms", default: "1", help: "With --sample-cmixture: selection weight of the mixing-weight (Dirichlet-from-class-mass) block-Gibbs move." },
  { command: 'mcmc', key: "weightCmixtureProfiles", cliFlag: "--weight-cmixture-profiles <w>", kind: 'number', group: "Sampling terms", default: "1", help: "With --sample-cmixture: selection weight of the per-class profile (uniformization-Dirichlet sub-simplex) block-Gibbs move." },
  { command: 'mcmc', key: "weightCmixtureExch", cliFlag: "--weight-cmixture-exch <w>", kind: 'number', group: "Sampling terms", default: "0", help: "With --sample-cmixture: selection weight of the shared-exchangeability (pooled-Gamma) block-Gibbs move. Default 0 (exch fixed at the model — the profile mixture's point is varying profiles at fixed exchangeabilities); set >0 to sample ρ." },
  { command: 'mcmc', key: "cmixtureNormalize", cliFlag: "--no-cmixture-normalize", kind: 'boolean', group: "Sampling terms", help: "With --sample-cmixture: DISABLE per-class unit-rate Q normalization (for experiments). Normalization is ON by default: each class Q_c is rescaled to unit expected rate under its own π^(c) so branch lengths are expected-substitutions-per-site and seeding from the model reproduces it." },
  { command: 'mcmc', key: "mixdom", cliFlag: "--mixdom", kind: 'boolean', group: "Sampling terms", help: "Use the MixDom generalised Phylo-HMM (LaTeX \\secref{mixdom}) as the JOINT substitution+indel target: the alignment is partitioned into contiguous DOMAIN segments, each evolving under its own TKF92 indel + substitution profile, marginalised over per-column domain assignments by an O(L²) Forward run over the columns in chain order (\\secref{mixdom-colorder}). The within-gap insert/delete ordering ψ — which determines the domain membership of inserted columns — is co-sampled (the indel-ordering plugin's resampleOrdering move). Requires the 20-amino-acid PAML alphabet (the bundled d3f1 model overrides the substitution matrix). Owns BOTH likelihood factors, so it is mutually exclusive with --gtr / --sample-cmixture / --sample-tkfdp / --mixfrag / --sample-mixfrag. Single-chain and FIXED-TOPOLOGY in v1 (the alignment + ψ are co-sampled; topology moves are disabled because ψ is branch-keyed)." },
  { command: 'mcmc', key: "sampleMixdom", cliFlag: "--sample-mixdom", kind: 'boolean', group: "Sampling terms", help: "Use the MixDom generalised Phylo-HMM (as --mixdom) AND RESAMPLE all its parameters under proper priors (LaTeX \\secref{mixdomtrain}): per-domain equilibria π^(d) (uniformization-Dirichlet block move) and exchangeabilities S^(d) (conjugate Gamma block, S_ij~Gamma(a_S,b_S)), per-domain TKF92 (λ_d,μ_d) (scalar κ/rate Metropolis slides, λ_d~Exp(h), λ_d/μ_d~U(0,1)), the top-level domain distribution ν~Dirichlet(1), and κ_main~Beta(2,2). The data-informed moves share a segmentation forward-backward + per-domain Holmes-Rubin E-step; all are detailed-balance-exact Metropolis-Hastings. Mutually exclusive with --mixdom (which holds parameters fixed) and with --gtr / --sample-cmixture / --sample-tkfdp / --mixfrag / --sample-mixfrag (MixDom owns both likelihood factors). Single-chain and FIXED-TOPOLOGY in v1 (alignment + ψ co-sampled)." },
  { command: 'mcmc', key: "sampleTkfdp", cliFlag: "--sample-tkfdp", kind: 'boolean', group: "Sampling terms", help: "Use the cap-2 TKF-DP coevolution model (LaTeX \\secref{tkfdp}): MSA columns are partitioned into independent singletons or coevolving PAIRS scored under a shared Potts coupling H (site classes marginalised). Resamples the column partition (CRP-cap2 Gibbs sweep) + H (per-entry Metropolis slide). Requires a profile-mixture model (BlockyRateMatrix base, e.g. lg-c10.json); the Potts H is seeded from the bundled trained K_c8 default when the alphabet is the 20 amino acids, else zeros. FIXED ALIGNMENT in this version — the alignment + topology moves are forced to weight 0 (column-changing realignment is a later increment). Mutually exclusive with --gtr / --sample-cmixture / --mixfrag (each owns the substitution factor)." },
  { command: 'mcmc', key: "weightTkfdpReassign", cliFlag: "--weight-tkfdp-reassign <w>", kind: 'number', group: "Sampling terms", default: "1", help: "With --sample-tkfdp: selection weight of the cap-2 column-reassignment Gibbs sweep (\\algoref{tkfdp-reassign})." },
  { command: 'mcmc', key: "weightTkfdpPotts", cliFlag: "--weight-tkfdp-potts <w>", kind: 'number', group: "Sampling terms", default: "1", help: "With --sample-tkfdp: selection weight of the Potts entry-slide (per-entry symmetric Metropolis on H)." },
  { command: 'mcmc', key: "tkfdpSigmaH", cliFlag: "--tkfdp-sigma-h <s>", kind: 'number', group: "Sampling terms", default: "1", help: "With --sample-tkfdp: standard deviation σ_H of the iid N(0, σ_H²) prior on the Potts coupling entries." },
  { command: 'mcmc', key: "tkfdpReassignSubsample", cliFlag: "--tkfdp-reassign-subsample <f>", kind: 'number', group: "Sampling terms", default: "0.01", help: "With --sample-tkfdp: fraction of columns swept per reassignment Gibbs call (default 1%, for incremental mixing on large MSAs; raise toward 1.0 for small alignments / faster partition mixing)." },
  { command: 'mcmc', key: "tkfdpPairCacheMax", cliFlag: "--tkfdp-pair-cache-max <n>", kind: 'number', group: "Sampling terms", default: "1000000", help: "With --sample-tkfdp: live-entry ceiling of the per-class-pair pPmarg memo cache (~301 B/entry, so 1e6 ≈ 300 MB). The cache is a DETERMINISTIC key→value memo, so this is a pure RAM bound — eviction is correctness-neutral (a re-miss recomputes the identical value; bit-identical trajectory). Bounds long-run RAM (the cache grows unbounded otherwise). Raise (e.g. 4000000 ≈ 1.2 GB) for big protein families whose per-sweep working set candPairs·C² exceeds 1e6; 0 disables the cache (recompute always)." },
  { command: 'mcmc', key: "tkfdpAnnealRungs", cliFlag: "--tkfdp-anneal-rungs <n>", kind: 'number', group: "Sampling terms", default: "0", help: "With --sample-tkfdp: number of Neal tempered-transition rungs the column-changing repair anneals the coupling axis through (\\secref{tkfdp-column-changing}, 'Annealed repair'; eq:tkfdp-annealed-R). Default 0 = the DP-6a single CRP-prior-draw repair. >0 melts the realigned region's couplings off (beta: 1/T_coup->0), realigns decoupled, re-freezes them on (beta: 0->1/T_coup) in one accept — trading cost for acceptance, NOT bias (exact for any n). DB-VALIDATED (exact-oracle 8x360k matched gate: TV 0.012 ~ the n=0 baseline floor 0.0138, max|z| dropping with samples = convergence). EXPERIMENTAL: opt-in, perf-unoptimized (an extra pair-Felsenstein per rung); off by default (n=0 = the DP-6a prior-draw repair)." },
  { command: 'mcmc', key: "tkfdpRealign", cliFlag: "--tkfdp-realign", kind: 'boolean', group: "Sampling terms", help: "With --sample-tkfdp: enable the 'real S-1' PINNED-PAIR REALIGN (\\secref{tkfdp-column-changing}) — keep alignBranch (Holmes-Bruno single-branch) LIVE at --weight-branch and confine each realign to the partition-PRESERVING span between two coupled match-columns, so the alignment co-samples WITHOUT changing the cap-2 partition (no re-seat, no cap-2 decline). Default OFF (fixed alignment). Topology + the other alignment moves (alignNode/alignSubtree) stay zeroed. EXPERIMENTAL — opt-in until the statistical detailed-balance gate lands." },
  { command: 'mcmc', key: "weightTkfdpTopology", cliFlag: "--weight-tkfdp-topology <w>", kind: 'number', group: "Sampling terms", default: "0", help: "With --sample-tkfdp: selection weight of the TKF-DP TOPOLOGY co-sampling move (\\secref{tkfdp-column-changing}; mcmc-runner.ts tryTkfdpTopology) — a symmetric NNI + decoupled realign routed through the born-only column-changing repair, so the tree is sampled JOINTLY with the alignment and the coevolution partition (the 'third leg'). Default 0 (off; TKF-DP is fixed-alignment unless a realign/topology weight is set). DB-validated by the per-pair flux gate (_stat_db_tkfdp_topology). Composes with --tkfdp-realign (alignBranch) and the partition/Potts/α_z operators." },
  { command: 'mcmc', key: "sampleTkfdpAlphaz", cliFlag: "--sample-tkfdp-alphaz", kind: 'boolean', group: "Sampling terms", help: "With --sample-tkfdp: ALSO resample the CRP concentration α_z (log-α_z slice; Gamma(1,1) prior). Off by default (α_z fixed at --tkfdp-alphaz). NB the cap-2 restriction tilts the sampled α_z toward larger values (\\secref{tkfdp-other-moves})." },
  { command: 'mcmc', key: "weightTkfdpAlphaz", cliFlag: "--weight-tkfdp-alphaz <w>", kind: 'number', group: "Sampling terms", default: "1", help: "With --sample-tkfdp-alphaz: selection weight of the α_z concentration slice." },
  { command: 'mcmc', key: "tkfdpAlphaz", cliFlag: "--tkfdp-alphaz <a>", kind: 'number', group: "Sampling terms", default: "1", help: "With --sample-tkfdp: the CRP concentration α_z (initial value; held fixed unless --sample-tkfdp-alphaz)." },
  { command: 'mcmc', key: "quiet", cliFlag: "-q, --quiet", kind: 'boolean', group: "Display", help: "Suppress progress output" },
  { command: 'mcmc', key: "verbose", cliFlag: "-v, --verbose", kind: 'boolean', group: "Display", help: "Print acceptance rates and diagnostics after run" },

  { command: 'init', key: "input", cliFlag: "-i, --input <fasta>", kind: 'file', group: "Warm-start", mandatory: true, help: "Input FASTA file (unaligned or pre-aligned; gaps detected automatically)" },
  { command: 'init', key: "model", cliFlag: "-m, --model <file>", kind: 'file', group: "Warm-start", mandatory: true, help: "Model parameters JSON file (alphabet + TKF92 + sub matrix)" },
  { command: 'init', key: "output", cliFlag: "-o, --output <file>", kind: 'file', group: "Warm-start", help: "Output Stockholm file with #=GF NH tree (default: stdout)" },
  { command: 'init', key: "newick", cliFlag: "--newick <file>", kind: 'file', group: "Warm-start", help: "Optional Newick tree; if given, skip BioNJ and go from step B to D directly" },
  { command: 'init', key: "seed", cliFlag: "-s, --seed <n>", kind: 'int', group: "Warm-start", default: "42", help: "Random seed for AMAP pair selection" },
  { command: 'init', key: "tauInit", cliFlag: "--tau-init <tau>", kind: 'number', group: "Warm-start", default: "1.0", help: "Initial τ for per-pair Newton-Raphson distance fit" },
  { command: 'init', key: "posteriorThreshold", cliFlag: "--posterior-threshold <eps>", kind: 'number', group: "Warm-start", default: "0.01", help: "Sparse-match-posterior reporting threshold" },
  { command: 'init', key: "gapFactor", cliFlag: "--gap-factor <g>", kind: 'number', group: "Warm-start", default: "1.0", help: "Gap factor for sequence annealing (larger ⇒ more conservative; lower ⇒ more merges)" },
  { command: 'init', key: "topKFactor", cliFlag: "--top-k-factor <k>", kind: 'number', group: "Warm-start", help: "Keep top ceil(k·L·lnL) match posteriors per pair instead of a fixed --posterior-threshold (adaptive; rescues near-diagonal warm-starts on divergent/deep families). Pair with --gap-factor 0." },
  { command: 'init', key: "matchProbThreshold", cliFlag: "--match-prob-threshold <p>", kind: 'number', group: "Warm-start", help: "Min match posterior for an annealer merge candidate (default 0.01; set 0 with --top-k-factor)" },
  { command: 'init', key: "newtonIters", cliFlag: "--newton-iters <n>", kind: 'int', group: "Warm-start", default: "5", help: "Number of Newton-Raphson iterations per pair" },
  { command: 'init', key: "pairStrategy", cliFlag: "--pair-strategy <s>", kind: 'string', group: "Warm-start", default: "auto", help: "Pair selection strategy: full | erdos_renyi | auto" },
  { command: 'init', key: "aligner", cliFlag: "--aligner <a>", kind: 'string', group: "Warm-start", default: "viterbi-sl", help: "Warm-start aligner for the MSA step: viterbi-sl (Viterbi + single-linkage; highest initial likelihood, default) | fsa (consistency-annealing; the only WASM-accelerated option) | profile-nj (profile neighbour-joining; cleanest MSA, slowest). See doc/findings/warmstart-alternatives.md." },
  { command: 'init', key: "strictInput", cliFlag: "--strict-input", kind: 'boolean', group: "Warm-start", help: "Reject unknown characters instead of tidying them. Default (lenient): uppercase, treat -/./~ as gaps, and collapse IUPAC degenerate / unknown codes to a representative base for the warm-start (run `mcmc` on the original alignment for ambiguity-aware likelihood)." },
  { command: 'init', key: "quiet", cliFlag: "-q, --quiet", kind: 'boolean', group: "Warm-start", help: "Suppress progress output" },

  { command: 'consensus-alignment', key: "input", cliFlag: "-i, --input <stk>", kind: 'file', group: "Consensus", mandatory: true, help: "Multi-record Stockholm trace file" },
  { command: 'consensus-alignment', key: "model", cliFlag: "-m, --model <file>", kind: 'file', group: "Consensus", mandatory: true, help: "Model JSON (for alphabet)" },
  { command: 'consensus-alignment', key: "output", cliFlag: "-o, --output <prefix>", kind: 'file', group: "Consensus", help: "Output file prefix (writes <prefix>.fasta + <prefix>.reliabilities.tsv)" },
  { command: 'consensus-alignment', key: "objective", cliFlag: "--objective <mode>", kind: 'string', group: "Consensus", default: "tcs", help: "MEA objective: \"tcs\" (expected total-column score, default) or \"sps\" (expected sum-of-pairs: each column weighted by its #ungapped-row pairs r(r-1)/2, favouring dense columns)" },
  { command: 'consensus-alignment', key: "method", cliFlag: "--method <m>", kind: 'string', group: "Consensus", default: "mea", help: "Consensus method: \"mea\" (column-DAG MEA decoder, default) or \"fsa\" (FSA sequence-annealing on the trace-implied pairwise residue-alignment marginals)" },
  { command: 'consensus-alignment', key: "gapFactor", cliFlag: "--gap-factor <x>", kind: 'number', group: "Consensus", parseArg: parseFloat, help: "FSA method only: AMAP gap/TGF factor (1.0 = AMA-accuracy default; higher = fewer gaps)" },
  { command: 'consensus-alignment', key: "matchProbThreshold", cliFlag: "--match-prob-threshold <x>", kind: 'number', group: "Consensus", parseArg: parseFloat, help: "FSA method only: minimum trace marginal for a residue pair to be a merge candidate (default 0.01)" },
  { command: 'consensus-alignment', key: "quiet", cliFlag: "-q, --quiet", kind: 'boolean', group: "Consensus", help: "Suppress progress output" },

  { command: 'consensus-tree', key: "input", cliFlag: "-i, --input <stk>", kind: 'file', group: "Consensus", mandatory: true, help: "Multi-record Stockholm trace file" },
  { command: 'consensus-tree', key: "model", cliFlag: "-m, --model <file>", kind: 'file', group: "Consensus", mandatory: true, help: "Model JSON (for alphabet)" },
  { command: 'consensus-tree', key: "output", cliFlag: "-o, --output <prefix>", kind: 'file', group: "Consensus", help: "Output prefix (writes <prefix>.nex + <prefix>.nwk + <prefix>.clades.tsv)" },
  { command: 'consensus-tree', key: "quiet", cliFlag: "-q, --quiet", kind: 'boolean', group: "Consensus", help: "Suppress progress output" },

  { command: 'score-msa', key: "test", cliFlag: "-t, --test <msa>", kind: 'file', group: "Score", mandatory: true, help: "Test alignment (FASTA or Stockholm)" },
  { command: 'score-msa', key: "reference", cliFlag: "-r, --reference <msa>", kind: 'file', group: "Score", mandatory: true, help: "Reference alignment (FASTA or Stockholm)" },
  { command: 'score-msa', key: "tsv", cliFlag: "--tsv", kind: 'boolean', group: "Score", help: "Emit a single tab-separated line (sps, precision, tcs, refPairs, testPairs, sharedPairs, refCols, matchedCols, nCommon) instead of the human-readable report" },
  { command: 'score-msa', key: "coreBlocks", cliFlag: "--core-blocks", kind: 'boolean', group: "Score", help: "Restrict scoring to BAliBASE core blocks: only reference residues whose character is upper-case (the reliable columns) are counted" },
  { command: 'score-msa', key: "quiet", cliFlag: "-q, --quiet", kind: 'boolean', group: "Score", help: "Suppress the taxon-overlap warnings" },

  { command: 'posterior-predictive', key: "observed", cliFlag: "--observed <stk>", kind: 'file', group: "Posterior-predictive", mandatory: true, help: "Observed (truth) history in Stockholm format" },
  { command: 'posterior-predictive', key: "posterior", cliFlag: "--posterior <stk>", kind: 'file', group: "Posterior-predictive", mandatory: true, help: "Posterior trace (multi-record Stockholm)" },
  { command: 'posterior-predictive', key: "model", cliFlag: "-m, --model <file>", kind: 'file', group: "Posterior-predictive", mandatory: true, help: "Model JSON for simulator (TKF92 + sub matrix)" },
  { command: 'posterior-predictive', key: "output", cliFlag: "-o, --output <prefix>", kind: 'file', group: "Posterior-predictive", help: "Output prefix (writes <prefix>.tsv + <prefix>.html); default: stdout TSV only" },
  { command: 'posterior-predictive', key: "numSamples", cliFlag: "-K, --num-samples <K>", kind: 'int', group: "Posterior-predictive", default: "0", help: "Number of posterior samples to use (default: all)" },
  { command: 'posterior-predictive', key: "seed", cliFlag: "-s, --seed <n>", kind: 'int', group: "Posterior-predictive", default: "42", help: "RNG seed for the simulator" },
  { command: 'posterior-predictive', key: "maxLeafLength", cliFlag: "--max-leaf-length <L>", kind: 'int', group: "Posterior-predictive", default: "500", help: "Reject-resample if any simulated leaf exceeds this length" },
  { command: 'posterior-predictive', key: "quiet", cliFlag: "-q, --quiet", kind: 'boolean', group: "Posterior-predictive", help: "Suppress progress output" },

  { command: 'marginal-likelihood', key: "input", cliFlag: "-i, --input <file>", kind: 'file', group: "Stepping-stone", mandatory: true, help: "Input Stockholm alignment file" },
  { command: 'marginal-likelihood', key: "model", cliFlag: "-m, --model <file>", kind: 'file', group: "Stepping-stone", mandatory: true, help: "Model parameters JSON file" },
  { command: 'marginal-likelihood', key: "rungs", cliFlag: "-K, --rungs <K>", kind: 'int', group: "Stepping-stone", default: "50", help: "Number of stepping-stone increments (ladder has K+1 points)" },
  { command: 'marginal-likelihood', key: "alpha", cliFlag: "--alpha <a>", kind: 'number', group: "Stepping-stone", default: "0.3", help: "Beta(α, 1.0) ladder shape (denser near β=0; smaller α → denser)" },
  { command: 'marginal-likelihood', key: "numIterPerRung", cliFlag: "--num-iter-per-rung <n>", kind: 'int', group: "Stepping-stone", default: "500", help: "MCMC iterations PER RUNG (post-burnIn)" },
  { command: 'marginal-likelihood', key: "burnInPerRung", cliFlag: "--burn-in-per-rung <n>", kind: 'int', group: "Stepping-stone", default: "200", help: "Burn-in iterations discarded BEFORE the sample window" },
  { command: 'marginal-likelihood', key: "seed", cliFlag: "-s, --seed <n>", kind: 'int', group: "Stepping-stone", default: "20260610", help: "Random seed (per-rung seed is seed + k * 1000003)" },
  { command: 'marginal-likelihood', key: "bootstrapReplicates", cliFlag: "--bootstrap-replicates <n>", kind: 'int', group: "Stepping-stone", default: "200", help: "Bootstrap replicates for SE (0 to skip)" },
  { command: 'marginal-likelihood', key: "priorRate", cliFlag: "--prior-rate <rate>", kind: 'number', group: "Stepping-stone", default: "1.0", help: "Rate for the iid Exp(rate) per-branch prior (REQUIRED proper for β=0)" },
  { command: 'marginal-likelihood', key: "weightAlign", cliFlag: "--weight-align <w>", kind: 'number', group: "Move weights", default: "5", help: "Weight for subtree realignment moves" },
  { command: 'marginal-likelihood', key: "weightSpra", cliFlag: "--weight-spra <w>", kind: 'number', group: "Move weights", default: "1", help: "Weight for SPRA moves" },
  { command: 'marginal-likelihood', key: "weightSpr", cliFlag: "--weight-spr <w>", kind: 'number', group: "Move weights", default: "1", help: "Weight for SPR moves" },
  { command: 'marginal-likelihood', key: "weightScale", cliFlag: "--weight-scale <w>", kind: 'number', group: "Move weights", default: "2", help: "Weight for tree-scaling moves" },
  { command: 'marginal-likelihood', key: "weightSlide", cliFlag: "--weight-slide <w>", kind: 'number', group: "Move weights", default: "3", help: "Weight for branch-sliding moves" },
  { command: 'marginal-likelihood', key: "weightSliceBranch", cliFlag: "--weight-slice-branch <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for SliceBranch moves — Gibbs slice-sample one branch length in log-space. Default 0 (off)" },
  { command: 'marginal-likelihood', key: "weightSlideNode", cliFlag: "--weight-slide-node <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for SlideNode moves — local (distance-weighted) fixed-MSA prune-graft, single MH. Default 0 (off)" },
  { command: 'marginal-likelihood', key: "weightSlideNodeAlign", cliFlag: "--weight-slide-node-align <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for SlideNodeAlign moves — local realign prune-graft-align, single MH. Default 0 (off)" },
  { command: 'marginal-likelihood', key: "weightSpraPendantMtm", cliFlag: "--weight-spra-pendant-mtm <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for reattachMtm moves — single-target SPRA that RESAMPLES the pendant length via a K-try MTM over (offset, pendant) pairs (#103). Default 0 (off)" },
  { command: 'marginal-likelihood', key: "pendantTries", cliFlag: "--pendant-tries <K>", kind: 'int', group: "Move weights", default: "4", help: "Number of (offset, pendant) MTM trials for reattachMtm" },
  { command: 'marginal-likelihood', key: "pendantRate", cliFlag: "--pendant-rate <r>", kind: 'number', group: "Move weights", default: "0", help: "Rate of the fixed Exp pendant proposal for reattachMtm (a run constant); 0 = auto (1/mean-initial-branch-length)" },
  { command: 'marginal-likelihood', key: "reattachAttach", cliFlag: "--reattach-attach <mode>", kind: 'enum', group: "Move weights", default: "likelihood", choices: ["likelihood","uniform"], help: "Attachment-edge selection for the global prune-regraft moves SPRA/SPR/reattachMtm: \"likelihood\" (default — the bali-phy-style proposal: draw the edge ∝ exp(β·carried-substitution-logSub); lifts per-attempt topology acceptance on divergent families) | \"uniform\" (pick the target edge uniformly). NNI/NNIA (symmetric) and SlideNode (distance-weighted) keep their own policies. Hastings-corrected, DB-exact either way." },
  { command: 'marginal-likelihood', key: "reattachAttachBeta", cliFlag: "--reattach-attach-beta <b>", kind: 'number', group: "Move weights", default: "0.1", help: "Inverse-temperature β for --reattach-attach likelihood (sharper selection as β grows; validated range ≤0.3). Hastings-corrected, so DB-exact for any β." },
  { command: 'marginal-likelihood', key: "weightTimevalidSlideMtm", cliFlag: "--weight-timevalid-slide-mtm <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for the time-valid subtree-slide MTM — gibbsSPR-in-Mode-2 over time-valid attachment edges, exploiting the relaxed-clock reattachment freedom (#111). REQUIRES a Mode-2 (time-tree) chain with a UCLN clock term. Default 0 (off)" },
  { command: 'marginal-likelihood', key: "weightTimevalidSlide", cliFlag: "--weight-timevalid-slide <w>", kind: 'number', group: "Move weights", default: "0", help: "Weight for the SINGLE-TRY time-valid subtree-slide — one realignment DP at one drawn edge, single-MH accept (bali-phy-shaped; lengths optimised by the cheap time/rate moves). REQUIRES --time-tree. Default 0 (off)" },
  { command: 'marginal-likelihood', key: "slideReach", cliFlag: "--slide-reach <d>", kind: 'number', group: "Move weights", default: "Infinity", help: "SlideNode-family graph-distance reach for the local candidate set (Infinity = whole tree). Default Infinity" },
  { command: 'marginal-likelihood', key: "slideDecay", cliFlag: "--slide-decay <r>", kind: 'number', group: "Move weights", default: "1", help: "SlideNode/SlideNodeAlign distance decay per extra edge (1 = uniform within reach)" },
  { command: 'marginal-likelihood', key: "sliceWidth", cliFlag: "--slice-width <w>", kind: 'number', group: "Move weights", default: "1", help: "Slice initial width (SliceBranch / sliced variants)" },
  { command: 'marginal-likelihood', key: "sliceSteps", cliFlag: "--slice-steps <m>", kind: 'int', group: "Move weights", default: "10", help: "Slice step-out cap (SliceBranch / sliced variants)" },
  { command: 'marginal-likelihood', key: "bandWidth", cliFlag: "--band-width <k>", kind: 'int', group: "Move weights", default: "Infinity", help: "Band width for alignment envelopes (Infinity = full)" },
  { command: 'marginal-likelihood', key: "expansionProb", cliFlag: "--expansion-prob <p>", kind: 'number', group: "Move weights", default: "0.5", help: "Subtree expansion probability for SampleSubtree" },
  { command: 'marginal-likelihood', key: "scaleBound", cliFlag: "--scale-bound <a>", kind: 'number', group: "Move weights", default: "0.1", help: "Log-scaling factor bound A for tree-scaling move" },
  { command: 'marginal-likelihood', key: "json", cliFlag: "--json", kind: 'boolean', group: "Stepping-stone", help: "Output result as JSON instead of human-readable text" },
  { command: 'marginal-likelihood', key: "quiet", cliFlag: "-q, --quiet", kind: 'boolean', group: "Stepping-stone", help: "Suppress progress output (per-rung dots)" },
];

/** All specs for one command, in registration order. */
export function optionSpecsFor(command: CommandName): OptionSpec[] {
  return OPTION_SPECS.filter((s) => s.command === command);
}

/** A typed-but-loose coerced option bag (one entry per spec for `command`). */
export type ParsedOptions = Record<string, unknown>;

/**
 * Coerce a raw commander option object to typed values, driven by each spec's
 * `kind`/`choices`.  The SAME coercion backs the CLI handler and (eventually)
 * the web config form, so both surfaces agree byte-for-byte.
 *
 * Per-option ONLY: cross-option derivations (`--target-ess` implies `--auto`)
 * and single-option clamps (`--chains` floored at 2) stay in the caller
 * (web-readiness §8.3).  This reproduces exactly the scalar coercion the handler
 * used inline — `parseInt`/`parseFloat`/enum-fallback-to-default/`!!` — including
 * the `'Infinity'` sentinel for integer caps (e.g. `--band-width`) and
 * `parseFloat('Infinity')` for unbounded floats.  An absent flag with no default
 * coerces to `undefined` (numbers/strings) or `false` (booleans, matching `!!`).
 */
export function parseOptions(raw: ParsedOptions, command: CommandName = 'mcmc'): ParsedOptions {
  const out: ParsedOptions = {};
  for (const s of optionSpecsFor(command)) out[s.key] = coerceOption(s, raw[s.key]);
  return out;
}

function coerceOption(s: OptionSpec, v: unknown): unknown {
  // Booleans first so an absent flag is `false` (matches the old `!!opts.x`),
  // not `undefined`.
  if (s.kind === 'boolean') return !!v;
  if (v === undefined) return undefined;   // absent value-flag without a default
  switch (s.kind) {
    case 'int':
      // Integer caps register the sentinel 'Infinity' (e.g. --band-width,
      // --forward-memory-budget); everything else is a base-10 integer.
      return v === 'Infinity' ? Infinity : parseInt(v as string, 10);
    case 'number':
      return parseFloat(v as string);          // parseFloat('Infinity') === Infinity
    case 'enum': {
      const sv = String(v);
      return s.choices && s.choices.includes(sv) ? sv : s.default;
    }
    case 'file':
    case 'string':
    default:
      return v;   // pass through (string, or `true` for optional-value flags)
  }
}
