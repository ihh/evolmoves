/**
 * BEAST2 tool adapter (F4.5) — FIXED-alignment Bayesian phylogenetics via a generated BEAST2 XML.
 *
 * Emits a BEAST 2.7 analysis XML (alignment embedded as `<sequence>` blocks, a site model + clock + tree
 * prior from the case, standard operators, and a `<logger>` writing a Tracer `.log`).  BEAST2 does NOT
 * sample the alignment, so it only applies to `fixedAlignment` cases.
 *
 * v1: the XML is a best-effort BEAUti-style template. NOT yet validated against a live `beast` run on this
 * box (no binary here). See benchmarks/README.md "Adapter status" — hardening (schema-exact operators,
 * running to completion) is the delegated follow-up.
 */

import type { ToolAdapter, EmitResult, EmitContext } from '../adapter';
import { type BenchmarkCase, resolvePriors } from '../spec';

function dataType(c: BenchmarkCase): string {
    return c.seqType === 'aa' ? 'aminoacid' : c.seqType === 'codon' ? 'nucleotide' : 'nucleotide';
}

function siteModelXml(c: BenchmarkCase): string {
    // Substitution block. Nucleotide: JC/HKY/GTR; amino-acid: an empirical matrix.
    let subst: string;
    switch (c.substModel) {
        case 'JC': subst = '<substModel id="JC" spec="JukesCantor"/>'; break;
        case 'HKY': subst = '<substModel id="HKY" spec="HKY" kappa="@kappa"><frequencies id="freqs" spec="Frequencies" data="@aln"/></substModel>'; break;
        case 'GTR': subst = '<substModel id="GTR" spec="GTR" rateAC="@rateAC" rateAG="@rateAG" rateAT="@rateAT" rateCG="@rateCG" rateGT="@rateGT"><frequencies id="freqs" spec="Frequencies" data="@aln"/></substModel>'; break;
        // LG is NOT in BEAST.base — it ships in the OBAMA package (install: `packagemanager -add OBAMA`).
        case 'LG': subst = '<substModel spec="obama.substitutionmodel.OBAMA_LG"/>'; break;
        case 'WAG': subst = '<substModel spec="WAG"/>'; break;
        case 'JTT': subst = '<substModel spec="JTT"/>'; break;
        default: throw new Error(`beast adapter: substModel ${c.substModel} not supported (no codon template yet)`);
    }
    const gammaAttrs = c.gammaCategories && c.gammaCategories > 0
        ? ` gammaCategoryCount="${c.gammaCategories}" shape="@gammaShape"` : '';
    const propInv = c.invariant ? ' proportionInvariant="@pInv"' : '';
    return `<siteModel id="siteModel" spec="SiteModel"${gammaAttrs}${propInv}>${subst}</siteModel>`;
}

export const beastAdapter: ToolAdapter = {
    name: 'beast2',
    displayName: 'BEAST2',
    iterationUnit: 'ONE operator proposal',

    appliesTo(c: BenchmarkCase) { return c.fixedAlignment; },

    binaryCandidates() { return ['beast', 'beast2']; },

    emit(c: BenchmarkCase, ctx: EmitContext): EmitResult {
        if (c.seqType === 'codon') throw new Error('beast adapter: codon GY94 template not implemented yet');
        const logFile = `${ctx.runName}.beast2.log`;
        const seqs = ctx.sequences.map((s, i) =>
            `        <sequence id="seq_${i}" taxon="${s.name.replace(/[^\w.-]/g, '_')}" totalcount="${c.seqType === 'aa' ? 20 : 4}" value="${s.seq}"/>`
        ).join('\n');

        // Minimal parameter state (only what the chosen model needs) + a couple of standard operators.
        // Shared prior hyperparameters (audit H2): BEAST fixes κ at the prior median exp(kappaLogMean)
        // (no κ operator in this template — a documented residual vs RevBayes, which estimates it),
        // and seeds gammaShape at the case's prior mean.
        const pr = resolvePriors(c);
        const kappaInit = Math.exp(pr.kappaLogMean);
        const kappaState = (c.substModel === 'HKY') ? `    <parameter id="kappa" name="stateNode">${kappaInit}</parameter>\n` : '';
        const gtrState = (c.substModel === 'GTR')
            ? ['rateAC', 'rateAG', 'rateAT', 'rateCG', 'rateGT'].map((r) => `    <parameter id="${r}" name="stateNode">1.0</parameter>`).join('\n') + '\n' : '';
        const gammaState = (c.gammaCategories && c.gammaCategories > 0) ? `    <parameter id="gammaShape" name="stateNode">${pr.gammaShapeMean}</parameter>\n` : '';
        const pInvState = c.invariant ? '    <parameter id="pInv" name="stateNode" lower="0" upper="1">0.1</parameter>\n' : '';

        // BEAST2 is a TIME-tree sampler and has no true uniform prior over unrooted free-branch trees; the
        // operators below are node-height/topology operators, so we run a time tree with strict clock rate 1
        // (branch length = height difference) under a WEAK Yule prior (fixed birth rate) as the closest
        // comparable analog of the case's "uniform" tree prior.  Birth rate / pop size from the shared priors.
        const treePriorXml = c.treePrior === 'coalescent'
            ? `<distribution id="Coalescent" spec="Coalescent" tree="@tree"><populationModel spec="beast.base.evolution.tree.coalescent.ConstantPopulation"><parameter name="popSize" id="popSize" estimate="false">${pr.popSize}</parameter></populationModel></distribution>`
            : `<distribution id="YuleModel" spec="beast.base.evolution.speciation.YuleModel" tree="@tree"><parameter name="birthDiffRate" id="birthRate" estimate="false">${pr.birthRate}</parameter></distribution>`;

        const xml = [
            `<?xml version="1.0" encoding="UTF-8"?>`,
            `<!-- BEAST2 benchmark XML for case "${c.name}" (F4.5, v1 template — NOT yet validated on a live run) -->`,
            `<beast version="2.7" namespace="beast.base.evolution:beast.base.evolution.alignment:beast.base.evolution.tree:beast.base.inference:beast.base.inference.parameter:beast.base.evolution.likelihood:beast.base.evolution.substitutionmodel:beast.base.evolution.sitemodel:beast.base.evolution.branchratemodel:beast.base.evolution.operator">`,
            `    <data id="aln" spec="Alignment" dataType="${dataType(c)}">`,
            seqs,
            `    </data>`,
            ``,
            `    <run id="mcmc" spec="MCMC" chainLength="${c.chainLength}">`,
            `      <state id="state">`,
            `        <tree id="tree" spec="beast.base.evolution.tree.Tree" name="stateNode"><taxonset id="TaxonSet0" spec="beast.base.evolution.alignment.TaxonSet"><alignment idref="aln"/></taxonset></tree>`,
            kappaState + gtrState + gammaState + pInvState,
            `      </state>`,
            `      <init spec="beast.base.evolution.tree.coalescent.RandomTree" id="rndTree" taxa="@aln" estimate="false"><populationModel spec="beast.base.evolution.tree.coalescent.ConstantPopulation"><parameter name="popSize">${pr.popSize}</parameter></populationModel></init>`,
            `      <distribution id="posterior" spec="beast.base.inference.CompoundDistribution">`,
            `        <distribution id="prior" spec="beast.base.inference.CompoundDistribution">`,
            `          ${treePriorXml}`,
            `        </distribution>`,
            `        <distribution id="likelihood" spec="beast.base.inference.CompoundDistribution">`,
            `          <distribution id="treeLikelihood" spec="TreeLikelihood" data="@aln" tree="@tree">`,
            `            ${siteModelXml(c)}`,
            `          </distribution>`,
            `        </distribution>`,
            `      </distribution>`,
            ``,
            `      <operator spec="beast.base.evolution.operator.SubtreeSlide" tree="@tree" weight="15"/>`,
            `      <operator spec="beast.base.evolution.operator.Exchange" tree="@tree" weight="15" isNarrow="true"/>`,
            `      <operator spec="beast.base.evolution.operator.Exchange" tree="@tree" weight="3" isNarrow="false"/>`,
            `      <operator spec="beast.base.evolution.operator.WilsonBalding" tree="@tree" weight="3"/>`,
            `      <operator spec="beast.base.evolution.operator.ScaleOperator" tree="@tree" weight="3" scaleFactor="0.5"/>`,
            `      <operator spec="beast.base.evolution.operator.Uniform" tree="@tree" weight="30"/>`,
            ``,
            `      <logger id="tracelog" fileName="${logFile}" logEvery="${c.sampleEvery}">`,
            `        <log idref="posterior"/>`,
            `        <log idref="likelihood"/>`,
            `        <log idref="prior"/>`,
            `        <log id="treeLength" spec="beast.base.evolution.tree.TreeStatLogger" tree="@tree"/>`,
            `      </logger>`,
            `    </run>`,
            `</beast>`,
        ].join('\n');

        return {
            files: { [`${ctx.runName}.xml`]: xml + '\n' },
            commands: [`{BEAST2} -seed ${c.seed} -overwrite ${ctx.runName}.xml`],
            logFile,
            // BEAST tracelog columns: Sample, posterior, likelihood, prior, TreeHeight, treeLength.*, …
            columnMap: {
                posterior: 'posterior',
                likelihood: 'likelihood',
                prior: 'prior',
                treeHeight: 'TreeHeight',
                treeLength: 'treeLength.tree',
                ...(c.substModel === 'HKY' ? { kappa: 'kappa' } : {}),
                ...(c.gammaCategories ? { gammaShape: 'gammaShape' } : {}),
            },
            notes: ['v1 BEAST2 XML template — not yet validated against a live beast run; operator set + logger column ids need confirming against BEAST 2.7'],
        };
    },
};
