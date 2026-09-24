/**
 * BAli-Phy tool adapter (F4.5) — the JOINT alignment+tree sampler, EvolMoves's closest comparator.
 *
 * BAli-Phy takes the unaligned/aligned FASTA directly and a substitution + indel model on the command
 * line; it writes a Tracer-readable `C1.log`.  For the FIXED-alignment comparison we pass `--imodel=none`
 * (hold the alignment); dropped for the joint run (its default RS07 indel model co-samples the MSA).
 *
 * v1: emitter + column map from the documented `C1.log` header. NOT yet validated against a live BAli-Phy
 * run on this box (no binary here); the run path is exercised when a user runs it on a machine with it
 * installed. See benchmarks/README.md "Adapter status".
 */

import { type BenchmarkCase, type SubstModel, resolvePriors } from '../spec';
import type { ToolAdapter, EmitResult, EmitContext } from '../adapter';

// BAli-Phy `--smodel` spellings.
const SMODEL: Record<SubstModel, string> = {
    JC: 'jc69', K80: 'k80', HKY: 'hky85', GTR: 'gtr',
    LG: 'lg08', WAG: 'wag', JTT: 'jtt', GY94: 'gy94',
};

export const baliphyAdapter: ToolAdapter = {
    name: 'baliphy',
    displayName: 'BAli-Phy',
    iterationUnit: 'ONE full sweep (every alignment/branch/parameter move + ~0.5·√#branches+1 SPR-all, SPR-path/flat and NNI attempts)',

    appliesTo() { return true; },   // BAli-Phy does both fixed (--imodel=none) and joint

    binaryCandidates() { return ['bali-phy']; },

    emit(c: BenchmarkCase, ctx: EmitContext): EmitResult {
        let smodel = SMODEL[c.substModel];
        if (c.gammaCategories && c.gammaCategories > 0) smodel += `+Rates.gamma[${c.gammaCategories}]`;
        if (c.invariant) smodel += '+inv';

        const dirName = `${ctx.runName}.baliphy`;
        const args: string[] = [
            `"${ctx.dataAbsPath}"`,
            `--smodel=${smodel}`,
            `--iterations=${c.chainLength}`,
            `--subsample=${c.sampleEvery}`,
            `--seed=${c.seed}`,
            `--name="${dirName}"`,
        ];
        if (c.fixedAlignment) args.push('--imodel=none');   // hold the alignment fixed

        const pr = resolvePriors(c);
        const notes = ['v1 emitter — not yet validated against a live BAli-Phy run'];
        if (!c.fixedAlignment) notes.push('joint run (RS07 indel model co-samples the alignment)');
        // Shared prior residual (audit H2): BAli-Phy sets the branch-length prior through its own
        // default (a gamma on tree length); this emitter does NOT override it to the case's
        // branchLengthMean (the --branch-prior/T: spelling is version-dependent and this emitter is
        // unvalidated). Documented so the residual is explicit, not hidden.
        notes.push(`shared branch-length prior mean is ${pr.branchLengthMean} (RevBayes/EvolMoves); BAli-Phy uses its own default (residual — align manually if strict prior parity is needed)`);

        // BAli-Phy writes `<name>-1/C1.log`; columns: iter, prior, likelihood, posterior, |T| (tree length), …
        return {
            files: {},
            commands: [`{BALIPHY} ${args.join(' ')}`],
            logFile: `${dirName}-1/C1.log`,
            columnMap: {
                posterior: 'posterior',
                likelihood: 'likelihood',
                prior: 'prior',
                // BAli-Phy logs BOTH `|T|` (the UNSCALED topology length) and `scale*|T|` (the actual
                // branch-length sum, in expected substitutions/site). Use the scaled one — `|T|` alone
                // read ~1.07 vs the true ~5.4, which produced a false "treeLength DIFFERS" vs EvolMoves.
                treeLength: 'scale*|T|',
            },
            notes,
        };
    },
};
