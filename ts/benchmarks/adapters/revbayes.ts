/**
 * RevBayes tool adapter (F4.5) — FIXED-alignment Bayesian phylogenetics via a generated Rev script.
 *
 * RevBayes reads a `.Rev` script; we emit one that loads the alignment, builds the model from the case,
 * and runs an `mcmc` with a `mnModel` file monitor (a Tracer-readable `.log`).  RevBayes does NOT sample
 * alignments, so it only applies to `fixedAlignment` cases.
 *
 * v1: the Rev script is a best-effort template (unrooted GTR/HKY/JC or a fixed aa matrix, optional +Γ).
 * NOT yet validated against a live `rb` run. See benchmarks/README.md "Adapter status".
 */

import type { ToolAdapter, EmitResult, EmitContext } from '../adapter';
import { type BenchmarkCase, resolvePriors } from '../spec';

function substModelBlock(c: BenchmarkCase): string {
    const pr = resolvePriors(c);
    const kappaPrior = `dnLognormal(${pr.kappaLogMean},${pr.kappaLogSd})`;
    switch (c.substModel) {
        case 'JC': return 'Q := fnJC(4)';
        case 'K80': return `kappa ~ ${kappaPrior}\nmoves.append( mvScale(kappa) )\nQ := fnK80(kappa)`;
        case 'HKY': return `kappa ~ ${kappaPrior}\nmoves.append( mvScale(kappa) )\npi ~ dnDirichlet(v(1,1,1,1))\nmoves.append( mvSimplex(pi) )\nQ := fnHKY(kappa, pi)`;
        case 'GTR': return 'er ~ dnDirichlet(v(1,1,1,1,1,1))\nmoves.append( mvSimplex(er) )\npi ~ dnDirichlet(v(1,1,1,1))\nmoves.append( mvSimplex(pi) )\nQ := fnGTR(er, pi)';
        case 'LG': return 'Q := fnLG()';
        case 'WAG': return 'Q := fnWAG()';
        case 'JTT': return 'Q := fnJones()';
        default: throw new Error(`revbayes adapter: substModel ${c.substModel} not supported (no codon GY94 template yet)`);
    }
}

export const revbayesAdapter: ToolAdapter = {
    name: 'revbayes',
    displayName: 'RevBayes',
    iterationUnit: 'ONE pass of the move schedule (Σ move weights proposals)',

    appliesTo(c: BenchmarkCase) { return c.fixedAlignment; },

    binaryCandidates() { return ['rb', 'revbayes']; },

    emit(c: BenchmarkCase, ctx: EmitContext): EmitResult {
        if (c.seqType === 'codon') throw new Error('revbayes adapter: codon GY94 template not implemented yet');
        const logFile = `${ctx.runName}.revbayes.log`;
        const pr = resolvePriors(c);
        const gamma = c.gammaCategories && c.gammaCategories > 0
            ? `alpha ~ dnExponential(${1 / pr.gammaShapeMean})\nmoves.append( mvScale(alpha) )\nsiteRates := fnDiscretizeGamma(alpha, alpha, ${c.gammaCategories})\n`
            : '';
        const seqReader = c.seqType === 'aa' ? 'readDiscreteCharacterData' : 'readDiscreteCharacterData';
        const phyloFn = gamma
            ? `dnPhyloCTMC(tree=psi, Q=Q, siteRates=siteRates, type="${c.seqType === 'aa' ? 'AA' : 'DNA'}")`
            : `dnPhyloCTMC(tree=psi, Q=Q, type="${c.seqType === 'aa' ? 'AA' : 'DNA'}")`;

        const script = [
            `# RevBayes benchmark script for case "${c.name}" (F4.5, v1 template)`,
            `seed(${c.seed})`,
            `data = ${seqReader}("${ctx.dataAbsPath}")`,
            `taxa = data.taxa()`,
            `moves = VectorMoves()`,
            `monitors = VectorMonitors()`,
            ``,
            `# --- substitution model ---`,
            substModelBlock(c),
            gamma.trimEnd(),
            ``,
            `# --- tree (unrooted, exponential branch lengths; mean ${pr.branchLengthMean}) ---`,
            `topology ~ dnUniformTopology(taxa)`,
            `moves.append( mvNNI(topology, weight=taxa.size()) )`,
            `moves.append( mvSPR(topology, weight=taxa.size()/2) )`,
            `for (i in 1:(2*taxa.size()-3)) {`,
            `    bl[i] ~ dnExponential(${1 / pr.branchLengthMean})`,
            `    moves.append( mvScale(bl[i]) )`,
            `}`,
            `psi := treeAssembly(topology, bl)`,
            ``,
            `# --- likelihood ---`,
            `seq ~ ${phyloFn}`,
            `seq.clamp(data)`,
            `mymodel = model(psi)`,
            ``,
            `monitors.append( mnModel(filename="${logFile}", printgen=${c.sampleEvery}) )`,
            `mymcmc = mcmc(mymodel, monitors, moves)`,
            `mymcmc.run(generations=${c.chainLength})`,
            `q()`,
        ].join('\n');

        return {
            files: { [`${ctx.runName}.Rev`]: script + '\n' },
            commands: [`{REVBAYES} ${ctx.runName}.Rev`],
            logFile,
            // mnModel writes: Iteration, Posterior, Likelihood, Prior, <named params>.  Tree length is
            // not logged by default (would need an mnFile of psi.treeLength()); left out of the map for v1.
            columnMap: {
                posterior: 'Posterior',
                likelihood: 'Likelihood',
                prior: 'Prior',
                ...(c.substModel === 'HKY' || c.substModel === 'K80' ? { kappa: 'kappa' } : {}),
                ...(c.gammaCategories ? { gammaShape: 'alpha' } : {}),
            },
            notes: ['v1 Rev template — not yet validated against a live rb run; tree length not logged (add mnFile(psi.treeLength()))'],
        };
    },
};
