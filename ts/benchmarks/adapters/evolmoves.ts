/**
 * EvolMoves tool adapter (F4.5) — the reference tool, and the only one that runs on the smoke box.
 *
 * Emits an `evolmoves mcmc` command using the `--subst-model` / `--alphabet` front-door (no model-JSON file
 * needed) + `--trace <file>` (the tab-delimited, Tracer-readable per-iteration log this harness parses).
 * `--electric-monk` gives the FIXED-alignment comparison (gaps-as-missing, indel off — matched to what
 * BEAST/RevBayes do); dropping it gives the JOINT alignment+tree run (matched to BAli-Phy).
 */

import type { ToolAdapter, EmitResult, EmitContext } from '../adapter';
import { type BenchmarkCase, type SubstModel, type SeqType, resolvePriors } from '../spec';

const SUBST_MODEL_FLAG: Record<SubstModel, string> = {
    JC: 'jc69', K80: 'k80', HKY: 'hky85', GTR: 'gtr',
    LG: 'lg', WAG: 'wag', JTT: 'jtt', GY94: 'gy94',
};

const ALPHABET_FLAG: Record<SeqType, string> = { dna: 'dna', aa: 'protein', codon: 'codon' };

/** A single shell-safe token (paths are wrapped in double-quotes; the harness runs via a shell). */
function q(s: string): string { return `"${s}"`; }

export const evolmovesAdapter: ToolAdapter = {
    name: 'evolmoves',
    displayName: 'EvolMoves',
    iterationUnit: 'ONE proposal (a single move)',

    appliesTo() { return true; },   // fixed OR joint alignment — EvolMoves does both

    binaryCandidates() { return ['evolmoves']; },   // + a fallback CLI invocation the runner can use

    emit(c: BenchmarkCase, ctx: EmitContext): EmitResult {
        const logFile = `${ctx.runName}.evolmoves.log`;
        const args: string[] = [
            'mcmc',
            '-i', q(ctx.dataAbsPath),
            '--alphabet', ALPHABET_FLAG[c.seqType],
            '--subst-model', SUBST_MODEL_FLAG[c.substModel],
            '-n', String(c.chainLength),
            '--thinning', String(c.sampleEvery),
            '--seed', String(c.seed),
            '--trace', q(logFile),
            '-o', q(`${ctx.runName}.evolmoves.stk`),
            '--quiet',
            // (WASM is required by DEFAULT now — a benchmark that silently ran on the slow TS reference
            //  would give misleading timings; no flag needed.  Pass --allow-ts-fallback only to opt out.)
        ];
        // Shared branch-length prior (audit H2): emit the iid Exp(1/mean) per-branch prior so EvolMoves,
        // RevBayes, and BAli-Phy share the same free-branch-length prior (rather than EvolMoves' implicit
        // default). Only for free-branch-length (clock:none) cases — a dated tree gets its length scale
        // from the clock+tree prior instead.
        const pr = resolvePriors(c);
        if (c.clock === 'none') args.push('--bl-prior-rate', String(1 / pr.branchLengthMean));
        if (c.gammaCategories && c.gammaCategories > 0) args.push('--gamma', '--gamma-categories', String(c.gammaCategories));
        if (c.invariant) args.push('--invariable');
        if (c.fixedAlignment) {
            // --electric-monk disables ALL re-aligning moves (alignSubtree/Branch/Node, nniAlign, SPRA,
            // reattachMtm) — they co-sample the alignment. Under a FIXED alignment EvolMoves can only use
            // topology-only SPR/NNI (~0.7% accept on divergent protein). So the fixed-alignment case does
            // NOT exercise EvolMoves' strength (joint alignment+tree via reattachMtm/SPRA); keep defaults.
            args.push('--electric-monk');
        } else {
            // JOINT alignment: use reattachMTM (K-try MTM over (offset, pendant) + likelihood-weighted
            // attachment) as the PRIMARY global topology move — the acceptance-lifting move for divergent
            // data. It is off by default (`--weight-spra-pendant-mtm 0`); enable it and supersede plain SPRA/SPR.
            args.push('--weight-spra-pendant-mtm', '4', '--weight-spra', '0', '--weight-spr', '0');
        }
        // Dated-tree (clock) cases → Mode 2 with the matching tree prior.
        if (c.clock === 'strict') args.push('--strict-clock');
        if (c.treePrior === 'yule') args.push('--yule');
        else if (c.treePrior === 'coalescent') args.push('--time-tree');   // constant-Ne coalescent is the Mode-2 default

        const notes: string[] = [];
        if (!c.fixedAlignment) notes.push('joint alignment+tree run (the alignment is co-sampled)');

        // The `--trace` columns: iteration, log_likelihood, tree_height, total_tree_length, alignment_length, …
        return {
            files: {},
            // The runner substitutes the actual binary/CLI for `evolmoves`; `{EVOLMOVES}` is the placeholder.
            commands: [`{EVOLMOVES} ${args.join(' ')}`],
            logFile,
            columnMap: {
                likelihood: 'log_likelihood',
                treeLength: 'total_tree_length',
                treeHeight: 'tree_height',
            },
            notes,
        };
    },
};
