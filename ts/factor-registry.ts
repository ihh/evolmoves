/**
 * Likelihood-factor plugin registry — the `exclusiveGroup: 'substitution-factor'` and
 * `'indel-factor'` members.  A plugin may own the substitution-felsenstein factor, the
 * indel-pairhmm factor, or (MixDom / summed-out) both; at most one owner of each factor may be
 * active.  `checkFactorExclusivity` replaces the ~8 scattered, asymmetric, gap-prone
 * "mutually exclusive with X / Y / Z" lists in the CLI with one automatic check — so adding a
 * substitution plugin (codon site-ω, RASER, …) is a registry entry, not an edit to every
 * sibling's list.  See `doc/plans/plugin-registry.md`.
 */
import { PluginDescriptor } from './plugin-registry';

export interface FactorPluginDescriptor extends PluginDescriptor {
    cliFlag: string;
    ownsSubstitution?: boolean;   // owns the 'substitution-felsenstein' factor
    ownsIndel?: boolean;          // owns the 'indel-pairhmm' factor
}

/** The likelihood-factor owners.  (GTR is the opt-in base substitution; the +Γ / +I modifiers
 *  compose with it and are NOT factor owners — see the CLI's cmixture-vs-gamma/invariable rule.) */
export const factorPluginRegistry: FactorPluginDescriptor[] = [
    { name: 'gtr', displayName: 'GTR', category: 'substitution', description: 'General time-reversible substitution.', flagKey: 'gtr', cliFlag: '--gtr', exclusiveGroup: 'substitution-factor', ownsSubstitution: true },
    { name: 'c-mixture', displayName: 'Site-class mixture', category: 'substitution', description: 'Data-informed site-class substitution mixture.', flagKey: 'sampleCmixture', cliFlag: '--sample-cmixture', exclusiveGroup: 'substitution-factor', ownsSubstitution: true },
    { name: 'goldman-yang', displayName: 'Goldman-Yang M0 (Ka/Ks)', category: 'substitution', description: 'Codon dN/dS (ω) substitution.', flagKey: 'sampleGyOmega', cliFlag: '--sample-gy-omega', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, outputs: ['scalar-posterior'] },
    { name: 'codon-site-omega', displayName: 'Codon site-ω selection mixture', category: 'substitution', description: 'Per-site dN/dS (ω) mixture over GY94 matrices — positive-selection detection (FUBAR/M8-style).', flagKey: 'sampleSiteOmega', cliFlag: '--sample-site-omega', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, outputs: ['site-quantity', 'scalar-posterior'] },
    // v1 is the GLOBAL-ν covarion (one switching rate ν over m Γ rate classes ⇒ heterotachy);
    // per-site ν (the full RASER rate-shift report ⇒ site-quantity + node-label) is a named later increment.
    { name: 'raser', displayName: 'RASER covarion (heterotachy)', category: 'substitution', description: 'Markov-modulated rate-switch substitution (covarion/SSRV) — a hidden rate class switches along branches at rate ν.', flagKey: 'sampleRaser', cliFlag: '--sample-raser', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, outputs: ['scalar-posterior'] },
    // Per-site RASER (increment 2): a per-column ν-grid mixture (FUBAR-style) + the shift-branch
    // report ⇒ per-site rate-shift detection (site-quantity) + which branches shift (node-label).
    { name: 'raser-persite', displayName: 'RASER per-site rate shifts', category: 'substitution', description: 'Per-site covarion: a per-column switching-rate (ν) mixture over a fixed grid + a shift-branch report (which branches a site’s rate shifts on).', flagKey: 'sampleRaserPersite', cliFlag: '--sample-raser-persite', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, outputs: ['site-quantity', 'node-label', 'scalar-posterior'] },
    // Branch-site ω (F2.12 worked example): the PAML two-ratio branch model — a foreground clade
    // with its own dN/dS ω, a background ω for the rest (positive selection on specific lineages).
    { name: 'branch-omega', displayName: 'Branch-site ω (lineage selection)', category: 'substitution', description: 'Per-branch codon dN/dS (ω): a foreground clade under its own ω vs a background ω — detects positive selection on specific lineages (PAML branch test).', flagKey: 'branchOmega', cliFlag: '--branch-omega', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, outputs: ['scalar-posterior', 'node-label'] },
    { name: 'branch-site-omega', displayName: 'Branch-SITE ω (Yang-Nielsen model A)', category: 'substitution', description: 'Branch-site codon dN/dS: a 4-class site×branch mixture where a foreground clade may carry sites under positive selection (ω2>1) while the background stays purifying/neutral — per-site empirical-Bayes P(positive) (PAML branch-site test / model A).', flagKey: 'branchSiteOmega', cliFlag: '--branch-site-omega', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, outputs: ['site-quantity', 'scalar-posterior', 'node-label'] },
    { name: 'tkfdp', displayName: 'TKF-DP covariation', category: 'substitution', description: 'Column-clustering covariation substitution.', flagKey: 'sampleTkfdp', cliFlag: '--sample-tkfdp', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, outputs: ['coupling-matrix'] },
    { name: 'dynfield', displayName: 'Dynamic latent field', category: 'substitution', description: 'Cap>2 covariation latent field.', flagKey: 'sampleDynfield', cliFlag: '--sample-dynfield', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, outputs: ['coupling-matrix'] },
    { name: 'cat', displayName: 'CAT (PhyloBayes DP)', category: 'substitution', description: 'Dirichlet-process site-profile mixture.', flagKey: 'sampleCat', cliFlag: '--sample-cat', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, outputs: ['site-label'] },
    { name: 'mixdom', displayName: 'MixDom (domains)', category: 'substitution', description: 'Domain-wise Phylo-HMM (owns substitution + indel).', flagKey: 'mixdom', cliFlag: '--mixdom', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, ownsIndel: true, outputs: ['site-label'] },
    { name: 'mixdom-sampled', displayName: 'MixDom (sampled)', category: 'substitution', description: 'MixDom with resampled parameters.', flagKey: 'sampleMixdom', cliFlag: '--sample-mixdom', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, ownsIndel: true, outputs: ['site-label'] },
    { name: 'summed-out', displayName: 'Summed-out MSA', category: 'substitution', description: 'Summed-out ancestral-sequence target (owns substitution + indel).', flagKey: 'summedOutMsa', cliFlag: '--summed-out-msa', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, ownsIndel: true },
    { name: 'mixfrag', displayName: 'MixFrag indels', category: 'indel', description: 'Fragment-mixture indel model.', flagKey: 'mixfrag', cliFlag: '--mixfrag', exclusiveGroup: 'indel-factor', ownsIndel: true },
    { name: 'mixfrag-sampled', displayName: 'MixFrag (sampled)', category: 'indel', description: 'MixFrag with resampled parameters.', flagKey: 'sampleMixfrag', cliFlag: '--sample-mixfrag', exclusiveGroup: 'indel-factor', ownsIndel: true },
];

/** Reject (exit 1) if two owners of the same likelihood factor are active — the single-owner
 *  contract for the 'substitution-felsenstein' / 'indel-pairhmm' factors.  A superset of the old
 *  scattered checks (it also closes their latent gaps, e.g. `--summed-out-msa --sample-cat`). */
export function checkFactorExclusivity(opts: any): void {
    const subOwners = factorPluginRegistry.filter(p => p.ownsSubstitution && opts[p.flagKey]);
    if (subOwners.length > 1) {
        process.stderr.write(`Error: ${subOwners.map(p => p.cliFlag).join(' / ')} each own the substitution-felsenstein likelihood factor; choose one.\n`);
        process.exit(1);
    }
    const indelOwners = factorPluginRegistry.filter(p => p.ownsIndel && opts[p.flagKey]);
    if (indelOwners.length > 1) {
        process.stderr.write(`Error: ${indelOwners.map(p => p.cliFlag).join(' / ')} each own the indel-pairhmm likelihood factor; choose one.\n`);
        process.exit(1);
    }
}
