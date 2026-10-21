/**
 * BEAST2 XML → EvolMoves converter (read-only, additive).
 *
 * Takes a parsed BEAST2 (or BEAST1-tutorial) XML — {@link parseBeastXML} — and
 * produces an EvolMoves *invocation*:
 *
 *   - the INPUT ALIGNMENT as a FASTA string built from the BEAST
 *     `<data>`/`<sequence>` rows (EvolMoves reads the tree from the Stockholm
 *     `#=GF NH` line or warm-starts from FASTA; see {@link BeastConversion});
 *   - a DATES TSV (leaf → decimal-year sampling date) from `<date>`/`<trait
 *     traitname="date">`, so `--dates` reproduces the heterochronous timeline;
 *   - a DEME/TRAIT TSV (leaf → value) from `<trait>` / `<attr>`, for `--masco`
 *     / `--trait-ctmc`;
 *   - the optional starting Newick TREE (BEAST `<newick>` / inline `<tree>`);
 *   - the EvolMoves CLI FLAGS mapping the BEAST tree prior + substitution/site
 *     model + clock + calibrations onto the SHIPPED EvolMoves surface.
 *
 * This module TOUCHES NOTHING in the validated MCMC kernel.  It maps BEAST
 * constructs to CLI flags that already exist (see `ts/options-spec.ts`); a
 * construct with no EvolMoves equivalent is recorded as an UNSUPPORTED warning
 * (never silently dropped).  The BEAST↔EvolMoves feature matrix
 * (`doc/beast-compatibility-matrix.md`) is the human-readable companion.
 *
 * Design note — EvolMoves CO-SAMPLES THE ALIGNMENT, which BEAST does not.  A
 * BEAST run takes a FIXED alignment; the converted EvolMoves run treats that
 * alignment as a warm-start and jointly samples it with the tree.  To
 * reproduce BEAST's fixed-alignment semantics, add `--electric-monk` (the
 * converter notes this in `warnings`).
 */

import {
    ParsedBeastXML, BeastXmlNode, BeastTaxon,
    findAllNodes, specLeaf,
} from './beast-xml';
import { OPTION_SPECS, OptionSpec } from '../options-spec';
import { PluginDescriptor } from '../plugin-registry';
import { allPlugins } from '../plugin-registry-index';
import { BuilderConfig } from '../evolbrew/manifest-builder';

/** One CLI flag the converter emits (or a plain toggle). */
export interface CliFlag {
    /** The long flag, e.g. `--gtr`, `--bdsky`, `--time-tree`. */
    flag: string;
    /** The value, if the flag takes one (e.g. `--gamma 4`, `--dates dates.tsv`). */
    value?: string;
    /** Which BEAST construct produced it (for the report / matrix). */
    from: string;
}

/** A BEAST construct that has no EvolMoves equivalent (recorded, not dropped). */
export interface UnsupportedConstruct {
    /** The BEAST element / spec / package. */
    construct: string;
    /** Why it can't map + the closest EvolMoves alternative, if any. */
    reason: string;
}

export interface BeastConversion {
    /** FASTA of the BEAST alignment rows (taxon → sequence).  EvolMoves reads
     *  this as `-i` after a warm-start, OR it can be embedded in a Stockholm
     *  file with a `#=GF NH` starting tree — see {@link toStockholm}. */
    alignmentFasta: string;
    /** The alignment's dataType, normalised to `'nucleotide' | 'aminoacid' |
     *  'codon' | ''`. */
    dataType: string;
    /** TSV (leaf<TAB>date) when the XML carries tip dates; else undefined. */
    datesTSV?: string;
    /** TSV (leaf<TAB>value) for the deme/discrete trait, when present. */
    traitTSV?: string;
    /** The trait's name (`location`, `deme`, …), when a trait TSV is emitted. */
    traitName?: string;
    /** The starting Newick tree, if the XML gives a fixed/starting one. */
    startingNewick?: string;
    /** The EvolMoves CLI flags (order-independent; render with {@link cliString}). */
    flags: CliFlag[];
    /** Non-fatal warnings (fixed-alignment note, partial mappings, defaults). */
    warnings: string[];
    /** BEAST constructs with no EvolMoves equivalent. */
    unsupported: UnsupportedConstruct[];
    /** The taxon ids seen (order of first appearance). */
    taxa: string[];
}

// ============================================================================
// Public entry point
// ============================================================================

/**
 * Convert a parsed BEAST XML into an EvolMoves invocation plan.
 *
 * The returned {@link BeastConversion} is data-only (no file I/O); the caller
 * writes `alignmentFasta` / `datesTSV` / `traitTSV` / `startingNewick` to disk
 * and assembles the command line from `flags` (see {@link cliString}).
 */
export function beastToEvolMoves(parsed: ParsedBeastXML): BeastConversion {
    const warnings: string[] = [];
    const unsupported: UnsupportedConstruct[] = [];
    const flags: CliFlag[] = [];
    const root = parsed.root;

    // ---- Alignment ----
    const aln = pickAlignment(parsed, warnings);
    const dataType = normaliseDataType(aln?.dataType ?? '', root);
    const alignmentFasta = aln ? rowsToFasta(aln.rows) : '';
    if (!aln) warnings.push('No <alignment>/<data> with sequences found — the alignment FASTA is empty.');
    if (aln && dataType && !['nucleotide', 'aminoacid', 'codon'].includes(dataType)) {
        unsupported.push({
            construct: `Alignment dataType="${aln.dataType}"`,
            reason: 'Automatic datatype mapping is unsupported. Review the state definitions and supply an explicit ' +
                '--alphabet with a compatible --subst-model or -m model before running; DNA auto-detection is not a conversion.',
        });
    }

    // ---- Tip dates + discrete trait TSVs ----
    const { datesTSV, traitTSV, traitName } = extractTipData(parsed, warnings);

    // ---- Starting tree ----
    const startingNewick = parsed.newickTrees.length > 0 ? ensureSemicolon(parsed.newickTrees[0]) : undefined;
    if (parsed.newickTrees.length > 1) {
        warnings.push(`Multiple starting trees in the XML; using the first (${parsed.newickTrees.length} found).`);
    }

    // ---- Tree prior (owns Mode-2 / --time-tree implication) ----
    const treePrior = mapTreePrior(root, datesTSV !== undefined, traitName, flags, warnings, unsupported);

    // ---- Substitution + site model ----
    mapSubstitutionModel(root, parsed, dataType, flags, warnings, unsupported);

    // ---- Clock model ----
    mapClockModel(root, treePrior.impliesTimeTree, flags, warnings, unsupported);

    // ---- Calibrations / monophyly (MRCAPrior) ----
    mapCalibrations(root, flags, warnings);

    // ---- Tip dates flag ----
    if (datesTSV !== undefined) flags.push({ flag: '--dates', value: 'dates.tsv', from: '<date>/<trait traitname="date">' });

    // ---- Fixed-alignment reminder (BEAST does NOT co-sample the MSA) ----
    warnings.push(
        'EvolMoves CO-SAMPLES the alignment (BEAST does not): the converted run treats the BEAST ' +
        'alignment as a warm-start and jointly samples it. To reproduce BEAST\'s FIXED-alignment ' +
        'semantics add: --electric-monk. This holds the alignment fixed, treats gaps as missing data, ' +
        'and switches off the indel likelihood while retaining non-realigning tree and parameter moves.',
    );

    return {
        alignmentFasta, dataType, datesTSV, traitTSV, traitName, startingNewick,
        flags, warnings, unsupported, taxa: parsed.taxa.map(t => t.id),
    };
}

// ============================================================================
// BuilderConfig projection (S1 — round-trip through the shared funnel)
// ============================================================================

/**
 * The BEAST → EvolMoves conversion projected onto a {@link BuilderConfig}, so a BEAST analysis
 * round-trips through the SAME funnel as the dashboard / CLI / MCP importer:
 * `validateComposition` → `buildRunManifest` → `buildRunFromConfig`.
 */
export interface BeastBuilderConversion {
    /** Selected plugins + option values + inline Stockholm — a SELF-CONTAINED run config. */
    config: BuilderConfig;
    /** Non-fatal warnings carried through from {@link beastToEvolMoves} (fixed-alignment note, …). */
    warnings: string[];
    /** BEAST constructs with no EvolMoves equivalent (never silently dropped). */
    unsupported: UnsupportedConstruct[];
    /** TSV (leaf<TAB>date) when the XML carries tip dates; else undefined. */
    datesTSV?: string;
    /** TSV (leaf<TAB>value) for the deme/discrete trait, when present. */
    traitTSV?: string;
    /** The trait's name (`location`, `deme`, …), when a trait TSV is emitted. */
    traitName?: string;
    /** The alignment's normalised dataType (see {@link BeastConversion.dataType}); an unmapped
     *  BEAST dataType (e.g. `standard`, `binary`) is passed through verbatim (lower-cased). */
    dataType: string;
}

/**
 * The normalised BEAST alignment dataTypes the importer can map onto an EvolMoves alphabet:
 * `nucleotide`, `aminoacid`, `codon`, and `''` (no dataType attribute — BEAST's default for a
 * `<data>` block is nucleotide).  Anything else (`standard` user-defined/morphological states,
 * `binary`, …) has no automatic mapping, and a manifest built from it cannot launch.
 */
export function isImportableBeastDataType(dataType: string): boolean {
    return dataType === '' || dataType === 'nucleotide' || dataType === 'aminoacid' || dataType === 'codon';
}

/** Extract the long flag token (`--foo`) from a commander cliFlag string or a plugin's cliFlag.
 *  `'-i, --input <file>'` → `'--input'`; `'--gamma <K>'` → `'--gamma'`; `'--gtr'` → `'--gtr'`. */
function longFlagToken(cliFlag: string | undefined): string | undefined {
    if (!cliFlag) return undefined;
    const m = cliFlag.match(/--[A-Za-z0-9][A-Za-z0-9-]*/);
    return m ? m[0] : undefined;
}

/**
 * Project a parsed BEAST XML onto a {@link BuilderConfig} (deliverable S1).  It REUSES
 * {@link beastToEvolMoves}'s mapping verbatim (the `CliFlag[]` form is kept a thin projection —
 * NOT rewritten), then maps each emitted flag onto EITHER a plugin activation or an option value via
 * a single flag→(plugin|option) lookup built from the registry (`allPlugins()`) + `OPTION_SPECS`:
 *
 *   - a flag matching a plugin descriptor's `cliFlag` → an `activePlugins` entry (the descriptor `name`);
 *   - a flag matching an `OPTION_SPECS` value/boolean key → an `optionValues[key]` entry (booleans
 *     coerced to `true`, everything else kept as the raw string a form yields; `buildManifestOptions`
 *     runs the SAME `parseOptions` coercion the CLI uses);
 *   - a value-flag plugin (e.g. `--gamma <K>`, `--calibrate <spec>`) matches BOTH, so it activates the
 *     plugin AND records the value (the builder requires the value for such plugins);
 *   - a flag matching NEITHER is recorded in `unsupported` (never silently dropped — the importer's discipline).
 *
 * The alignment rows (+ any starting tree) are embedded INLINE as Stockholm in `config.inputData`, so
 * the emitted config is self-contained (no external file needed for `buildRunManifest`).
 */
export function beastToBuilderConfig(parsed: ParsedBeastXML): BeastBuilderConversion {
    const conv = beastToEvolMoves(parsed);

    // Build the flag→(plugin|option) lookup ONCE from the registry + options-spec (no parallel list).
    const plugins = allPlugins();
    const pluginByFlag = new Map<string, PluginDescriptor>();
    for (const p of plugins) {
        const key = longFlagToken(p.cliFlag);
        // First-wins: `allPlugins()` orders tree priors before clocks, so a shared cliFlag like
        // `--time-tree` (constant-coalescent vs ucln-clock) resolves to the tree-prior descriptor.
        if (key && !pluginByFlag.has(key)) pluginByFlag.set(key, p);
    }
    const optionByFlag = new Map<string, OptionSpec>();
    for (const s of OPTION_SPECS) {
        if (s.command !== 'mcmc') continue;
        const key = longFlagToken(s.cliFlag);
        if (key && !optionByFlag.has(key)) optionByFlag.set(key, s);
    }

    const activePlugins: string[] = [];
    const optionValues: Record<string, string | boolean | undefined> = {};
    const unsupported: UnsupportedConstruct[] = [...conv.unsupported];

    for (const f of conv.flags) {
        const lf = longFlagToken(f.flag) ?? f.flag;
        const plugin = pluginByFlag.get(lf);
        const opt = optionByFlag.get(lf);
        if (plugin && !activePlugins.includes(plugin.name)) activePlugins.push(plugin.name);
        if (opt) {
            // Coerce to the form representation: a boolean flag → `true`; a value flag → its raw
            // string (numeric coercion happens downstream in `buildManifestOptions`/`parseOptions`).
            optionValues[opt.key] = opt.kind === 'boolean' ? true : (f.value ?? true);
        }
        if (!plugin && !opt) {
            unsupported.push({
                construct: `CLI flag ${f.flag}${f.value !== undefined ? ` ${f.value}` : ''} (from ${f.from})`,
                reason: 'Emitted by the BEAST importer but maps to no known plugin activation flag or ' +
                    'option key — cannot be projected into a BuilderConfig.',
            });
        }
    }

    // Embed the alignment (+ starting tree) INLINE as Stockholm so the config is self-contained.
    const aln = parsed.alignments.find(a => a.rows.size > 0);
    const config: BuilderConfig = { activePlugins, optionValues };
    if (aln) config.inputData = toStockholm(aln.rows, conv.startingNewick);

    return {
        config,
        warnings: conv.warnings,
        unsupported,
        datesTSV: conv.datesTSV,
        traitTSV: conv.traitTSV,
        traitName: conv.traitName,
        dataType: conv.dataType,
    };
}

// ============================================================================
// Alignment
// ============================================================================

function pickAlignment(parsed: ParsedBeastXML, warnings: string[]) {
    const withRows = parsed.alignments.filter(a => a.rows.size > 0);
    if (withRows.length === 0) return undefined;
    if (withRows.length > 1) {
        warnings.push(`Multiple alignments/partitions found (${withRows.length}); using the first ('${withRows[0].id}'). ` +
            'EvolMoves runs one partition per invocation — run the converter per partition, or use --families for a joint fit.');
    }
    return withRows[0];
}

/** Normalise a BEAST dataType/spec into EvolMoves's alphabet families. */
function normaliseDataType(dataType: string, root?: BeastXmlNode): string {
    const dt = dataType.toLowerCase();
    if (dt.includes('codon')) return 'codon';
    if (dt.includes('nucleotide') || dt === 'dna' || dt === 'rna') return 'nucleotide';
    if (dt.includes('amino') || dt.includes('protein')) return 'aminoacid';
    // BEAST2 sometimes puts the dataType on a <userDataType>/<data spec=...>.
    if (root) {
        for (const n of findAllNodes(root, x => x.tag === 'userDataType' || x.tag === 'data')) {
            const s = specLeaf(n.attrs.get('spec'));
            if (s.includes('codon')) return 'codon';
        }
    }
    return dt;   // pass through unknown (e.g. 'standard' / 'binary')
}

/** Render taxon→sequence rows as FASTA. */
export function rowsToFasta(rows: Map<string, string>, wrap = 0): string {
    const lines: string[] = [];
    for (const [name, seq] of rows) {
        lines.push('>' + name);
        if (wrap > 0) for (let k = 0; k < seq.length; k += wrap) lines.push(seq.slice(k, k + wrap));
        else lines.push(seq);
    }
    return lines.join('\n') + '\n';
}

/**
 * Embed a converted alignment (+ optional starting tree) in an EvolMoves
 * Stockholm file — the `#=GF NH` starting tree + aligned rows the `mcmc`
 * subcommand reads directly (no warm-start needed when the alignment is
 * already a valid MSA and a tree is supplied).  Rows must be equal length
 * (an MSA); pass the BEAST `<sequence>` rows only if they are aligned.
 */
export function toStockholm(rows: Map<string, string>, newick?: string): string {
    const lines = ['# STOCKHOLM 1.0'];
    if (newick) lines.push(`#=GF NH ${ensureSemicolon(newick)}`);
    for (const [name, seq] of rows) lines.push(`${name}\t${seq}`);
    lines.push('//');
    return lines.join('\n') + '\n';
}

// ============================================================================
// Tip dates + discrete traits
// ============================================================================

function extractTipData(parsed: ParsedBeastXML, warnings: string[]):
    { datesTSV?: string; traitTSV?: string; traitName?: string } {
    const dateRows: string[] = [];
    // discrete traits: name → (taxon → value)
    const traits = new Map<string, Map<string, string>>();
    for (const t of parsed.taxa) {
        if (t.date !== undefined) dateRows.push(`${t.id}\t${t.date}`);
        for (const [name, value] of t.attrs) {
            if (!traits.has(name)) traits.set(name, new Map());
            traits.get(name)!.set(t.id, value);
        }
    }
    const datesTSV = dateRows.length > 0 ? dateRows.join('\n') + '\n' : undefined;
    if (datesTSV !== undefined) for (const note of parsed.dateNotes ?? []) warnings.push(note);

    let traitTSV: string | undefined;
    let traitName: string | undefined;
    // Prefer a location/deme/host/type trait for the discrete-trait TSV.
    const preferred = ['location', 'deme', 'host', 'type', 'region', 'country'];
    const traitKeys = Array.from(traits.keys());
    const chosen = preferred.find(p => traits.has(p)) ?? traitKeys[0];
    if (chosen) {
        traitName = chosen;
        const rows = Array.from(traits.get(chosen)!.entries()).map(([k, v]) => `${k}\t${v}`);
        traitTSV = rows.join('\n') + '\n';
        if (traitKeys.length > 1) {
            warnings.push(`Multiple discrete traits present (${traitKeys.join(', ')}); emitted TSV for '${chosen}'. ` +
                'EvolMoves samples one trait CTMC / structured coalescent per run.');
        }
    }
    return { datesTSV, traitTSV, traitName };
}

// ============================================================================
// Tree prior
// ============================================================================

interface TreePriorResult { impliesTimeTree: boolean; }

/**
 * Map the BEAST tree prior (the `<distribution spec="...">` under the
 * `<prior>`/`posterior` block) onto an EvolMoves tree-prior flag.
 */
function mapTreePrior(
    root: BeastXmlNode | undefined,
    hasDates: boolean,
    traitName: string | undefined,
    flags: CliFlag[],
    warnings: string[],
    unsupported: UnsupportedConstruct[],
): TreePriorResult {
    if (!root) return { impliesTimeTree: false };

    // Every <distribution>/<treePrior>/model element carrying a spec we can key on.
    const specNodes = findAllNodes(root, n => n.attrs.has('spec'));
    const specs = specNodes.map(n => ({ node: n, leaf: specLeaf(n.attrs.get('spec')) }));
    const has = (pred: (leaf: string) => boolean) => specs.find(s => pred(s.leaf));

    // Recognize unsupported epidemic models even when their surrounding XML also
    // contains a generic coalescent. Keep the existing fallback explicit and named.
    const bdsir = has(l => l.startsWith('bdsir'));
    const phydyn = specs.find(s => s.node.attrs.get('spec')?.toLowerCase().startsWith('phydyn.'));
    for (const model of [bdsir, phydyn]) {
        if (model) unsupported.push({
            construct: model.node.attrs.get('spec')!,
            reason: 'Automatic epidemic-model conversion is unsupported; the fallback tree prior does not reproduce this model. ' +
                (model === bdsir ? 'Configure --bdsir manually.' : 'Configure --phydyn or --seir-phydyn manually after reviewing the ODE model.'),
        });
    }

    // --- Birth-death skyline (bdsky package) — the R_e(t) estimator ---
    const bdsky = has(l => l === 'birthdeathskylinemodel' || l === 'birthdeathskylineserial' ||
        l === 'bdskyserial' || l.startsWith('birthdeathskyline'));
    if (bdsky) {
        flags.push({ flag: '--bdsky', from: `<distribution spec="${bdsky.node.attrs.get('spec')}">` });
        mapBdskyDetails(bdsky.node, flags, warnings);
        return { impliesTimeTree: true };
    }

    // --- BDMM / BDMM-Prime (multi-type / structured birth-death) → --bdmm ---
    const bdmm = has(l => l.startsWith('bdmm') || l.startsWith('birthdeathmigration'));
    if (bdmm) {
        flags.push({ flag: '--bdmm', from: `BDMM (${bdmm.node.attrs.get('spec')})` });
        if (traitName) flags.push({ flag: '--bdmm-deme-data', value: 'trait.tsv', from: 'BDMM type trait' });
        else unsupported.push({
            construct: `BDMM (${bdmm.node.attrs.get('spec')}) without a type trait`,
            reason: 'EvolMoves --bdmm requires per-leaf types via --bdmm-deme-data; no discrete trait TSV could be built from the XML.',
        });
        warnings.push('BDMM → --bdmm (multi-type birth-death): per-leaf types must be supplied via ' +
            '--bdmm-deme-data (a leaf→type TSV — use the emitted trait TSV if the BEAST XML carries a type trait). ' +
            'Review the epidemic parameterization, priors and skyline settings; origin type-frequency sampling is opt-in via --bdmm-origin-freq.');
        return { impliesTimeTree: true };
    }

    // --- Fossilised birth-death (serial sampling) ---
    const fbd = has(l => l.startsWith('fossilizedbirthdeath') || l === 'sabirthdeathmodel' ||
        l.includes('fossilbirthdeath'));
    if (fbd) {
        flags.push({ flag: '--fbd', from: `<distribution spec="${fbd.node.attrs.get('spec')}">` });
        if (specLeaf(fbd.node.attrs.get('spec')).startsWith('sa')) {
            warnings.push('SABirthDeathModel allows SAMPLED ANCESTORS; EvolMoves --fbd has no sampled-ancestor moves (each sample is a terminal tip). Partial.');
        }
        return { impliesTimeTree: true };
    }

    // --- Yule (pure birth) ---
    if (has(l => l === 'yulemodel' || l === 'yule')) {
        flags.push({ flag: '--yule', from: '<distribution spec="YuleModel">' });
        return { impliesTimeTree: true };
    }

    // --- Constant-rate / calibrated birth-death ---
    const bd = has(l => l === 'birthdeathgernhard08model' || l === 'birthdeathmodel' ||
        l === 'calibratedyulemodel' || l === 'birthdeath');
    if (bd) {
        const leaf = specLeaf(bd.node.attrs.get('spec'));
        if (leaf === 'calibratedyulemodel') {
            flags.push({ flag: '--yule', from: '<distribution spec="CalibratedYuleModel">' });
            warnings.push('CalibratedYuleModel → --yule (+ node calibrations map via --calibrate; see calibrations).');
        } else {
            flags.push({ flag: '--birth-death', from: `<distribution spec="${bd.node.attrs.get('spec')}">` });
        }
        return { impliesTimeTree: true };
    }

    // --- Structured coalescent (Mascot / StructuredCoalescent distributions) ---
    // Match the specific model before the generic "coalescent" substring below.
    // Otherwise StructuredCoalescent silently selects a panmictic constant-Ne prior.
    const struct = has(l => l === 'mascot' || l === 'structuredcoalescent' ||
        l.includes('structuredcoalescent') || l === 'mascotstructuredcoalescent');
    if (struct) {
        if (traitName) {
            flags.push({ flag: '--masco', from: `<distribution spec="${struct.node.attrs.get('spec')}">` });
            flags.push({ flag: '--masco-deme-data', value: 'trait.tsv', from: 'structured-coalescent trait' });
            return { impliesTimeTree: true };
        }
        unsupported.push({
            construct: `Structured coalescent (${struct.node.attrs.get('spec')}) without a deme trait`,
            reason: 'EvolMoves --masco needs a per-leaf deme via --masco-deme-data; no discrete trait TSV could be built from the XML.',
        });
        return { impliesTimeTree: true };
    }

    // --- Coalescent (constant / exponential / logistic) ---
    const coal = has(l => l === 'coalescent' || l.includes('coalescent'));
    if (coal) {
        return mapCoalescent(coal.node, root, hasDates, flags, warnings, unsupported);
    }

    // --- Non-parametric coalescent skyline (Bayesian Skyline / SkyGrid / EBSP) ---
    const skyline = has(l => l === 'bayesianskyline' || l === 'skygrid' || l === 'skygridpopulation' ||
        l === 'extendedbayesianskyline' || l === 'ebsp' || (l.includes('skyline') && !l.includes('birthdeath')));
    if (skyline) {
        unsupported.push({
            construct: `Non-parametric coalescent skyline (${skyline.node.attrs.get('spec')})`,
            reason: 'EvolMoves has no non-parametric coalescent skyline (Bayesian Skyline / SkyGrid / EBSP). ' +
                'Closest: --growth-coalescent-exp / --growth-coalescent-logistic (parametric growth), or --bdsky (piecewise-constant birth-death R_e(t)).',
        });
        warnings.push(`${skyline.node.attrs.get('spec')} → falling back to the constant-Ne coalescent (parametric skyline unsupported).`);
        flags.push({ flag: '--time-tree', from: 'skyline fallback (constant Ne)' });
        return { impliesTimeTree: true };
    }

    // Nothing matched → default panmictic constant-Ne coalescent (Mode-2 if dated).
    if (hasDates) {
        warnings.push('No recognised tree-prior spec; defaulting to the constant-Ne coalescent (--time-tree, serial/heterochronous via --dates).');
        flags.push({ flag: '--time-tree', from: 'default coalescent (dated tips)' });
        return { impliesTimeTree: true };
    }
    warnings.push('No recognised tree-prior spec; EvolMoves uses its default (Mode-1 uniform tree prior, or add --time-tree for the constant-Ne coalescent).');
    return { impliesTimeTree: false };
}

/** Map a BEAST <coalescent> onto the constant / exp-growth / logistic flag by
 *  inspecting its <populationModel spec="..."> child. */
function mapCoalescent(
    coalNode: BeastXmlNode,
    root: BeastXmlNode,
    hasDates: boolean,
    flags: CliFlag[],
    warnings: string[],
    unsupported: UnsupportedConstruct[],
): TreePriorResult {
    // Find the population model, either nested in the coalescent or referenced.
    const popModels = findAllNodes(coalNode, n => n.tag === 'populationModel' || specLeaf(n.attrs.get('spec')).includes('population'));
    let popLeaf = '';
    for (const p of popModels) { const l = specLeaf(p.attrs.get('spec')); if (l) { popLeaf = l; break; } }
    // Also scan the whole doc for a population-model spec if not nested.
    if (!popLeaf) {
        for (const p of findAllNodes(root, n => specLeaf(n.attrs.get('spec')).includes('population'))) {
            popLeaf = specLeaf(p.attrs.get('spec')); if (popLeaf) break;
        }
    }
    if (popLeaf.includes('exponential')) {
        flags.push({ flag: '--growth-coalescent-exp', from: '<coalescent> + ExponentialGrowth' });
        return { impliesTimeTree: true };
    }
    if (popLeaf.includes('logistic')) {
        flags.push({ flag: '--growth-coalescent-logistic', from: '<coalescent> + LogisticGrowth' });
        return { impliesTimeTree: true };
    }
    if (popLeaf.includes('bayesianskyline') || popLeaf.includes('skyline') || popLeaf.includes('skygrid') || popLeaf.includes('extendedbayesianskyline')) {
        unsupported.push({
            construct: `Non-parametric skyline population (${popLeaf})`,
            reason: 'EvolMoves has no non-parametric coalescent skyline (Bayesian Skyline / SkyGrid / EBSP). ' +
                'Closest: --growth-coalescent-exp / --growth-coalescent-logistic (parametric growth), or --bdsky for a piecewise-constant birth-death R_e(t).',
        });
        warnings.push(`${popLeaf} → falling back to the constant-Ne coalescent (parametric skyline unsupported).`);
        flags.push({ flag: '--time-tree', from: 'skyline fallback (constant Ne)' });
        return { impliesTimeTree: true };
    }
    // ConstantPopulation (or unspecified) → the panmictic constant-Ne coalescent.
    flags.push({ flag: '--time-tree', from: '<coalescent> + ConstantPopulation' });
    if (!hasDates) warnings.push('Constant-coalescent (contemporaneous): --time-tree gives EvolMoves\'s constant-Ne coalescent (the panmictic default, no extra flag).');
    return { impliesTimeTree: true };
}

/** Pull BDSKY specifics (intervals / rho / change-times) onto sub-flags. */
function mapBdskyDetails(node: BeastXmlNode, flags: CliFlag[], warnings: string[]): void {
    // dimension of reproductiveNumber → number of intervals.
    const rn = findAllNodes(node, n => (n.attrs.get('name') === 'reproductiveNumber') || /reproductivenumber/i.test(n.attrs.get('id') ?? ''));
    let dim: number | undefined;
    for (const p of rn) {
        const d = p.attrs.get('dimension');
        if (d) { const n = parseInt(d, 10); if (!Number.isNaN(n) && n > 0) dim = n; break; }
        // else count the whitespace-separated values.
        const v = p.attrs.get('value') ?? p.text.trim();
        if (v) { const n = v.split(/\s+/).filter(Boolean).length; if (n > 0) dim = n; break; }
    }
    if (dim) flags.push({ flag: '--bdsky-intervals', value: String(dim), from: 'reproductiveNumber dimension' });
    // rho present → contemporaneous present-day sample.
    const rho = findAllNodes(node, n => n.attrs.get('name') === 'rho' || /(^|\.)rho($|\.)/i.test(n.attrs.get('id') ?? ''));
    if (rho.length > 0) {
        const v = rho[0].attrs.get('value') ?? rho[0].text.trim();
        if (v) flags.push({ flag: '--bdsky-rho', value: v.split(/\s+/)[0], from: 'rho' });
    }
    warnings.push('BDSKY: EvolMoves reparameterises as R_e (per interval), δ=becomeUninfectious, s=samplingProportion. ' +
        'BEAST becomeUninfectiousRate → --bdsky-delta-prior scale; samplingProportion → s. Map explicit priors/change-times manually if the BEAST run used them.');
}

// ============================================================================
// Substitution + site model
// ============================================================================

function mapSubstitutionModel(
    root: BeastXmlNode | undefined,
    parsed: ParsedBeastXML,
    dataType: string,
    flags: CliFlag[],
    warnings: string[],
    unsupported: UnsupportedConstruct[],
): void {
    // Collect substitution-model specs (BEAST2) + BEAST1 model fragments.
    let substLeaf = '';
    let substSpec = '';
    if (root) {
        for (const n of findAllNodes(root, x => x.tag === 'substModel' || specLeaf(x.attrs.get('spec')) !== '' && isSubstSpec(specLeaf(x.attrs.get('spec'))))) {
            const l = n.tag === 'substModel' ? specLeaf(n.attrs.get('spec')) : specLeaf(n.attrs.get('spec'));
            if (l && isSubstSpec(l)) { substLeaf = l; substSpec = n.attrs.get('spec') ?? l; break; }
        }
    }
    if (!substLeaf && parsed.models.length > 0) { substLeaf = parsed.models[0].kind; substSpec = parsed.models[0].kind; }

    const isCodon = dataType === 'codon';
    const isProtein = dataType === 'aminoacid';

    if (isCodon || substLeaf.includes('codon') || substLeaf === 'mg94' || substLeaf === 'gy94' || substLeaf === 'yangcodonmodel' || substLeaf === 'yang') {
        // A branch / branch-site codon model OWNS the substitution factor and supersedes M0, so
        // detect it FIRST (the site-model block below is skipped by this codon early-return).
        if (root && mapBranchOrBranchSiteSelection(root, flags, warnings)) return;
        // Otherwise: plain codon dN/dS (Goldman-Yang / Muse-Gaut) M0.
        flags.push({ flag: '--sample-gy-omega', from: `codon model (${substSpec})` });
        warnings.push('Codon GY94/MG94 dN/dS → --sample-gy-omega (Goldman-Yang M0). Requires a 61-codon model, e.g. -m ecm-rest.json. ' +
            'κ fixed at 2 unless you add --sample-gy-kappa.');
        return;
    }

    if (substLeaf === 'gtr') {
        flags.push({ flag: '--gtr', from: `<substModel spec="GTR">` });
    } else if (substLeaf === 'hky' || substLeaf === 'tn93' || substLeaf === 'tn' || substLeaf === 'k80' || substLeaf === 'k2p' || substLeaf === 'trn') {
        // HKY/TN93/K80 are GTR sub-models; EvolMoves has no HKY-constrained sampler → GTR.
        flags.push({ flag: '--gtr', from: `${substSpec} → --gtr (EvolMoves has no HKY/TN93-constrained sampler)` });
        warnings.push(`${substSpec}: EvolMoves has no HKY/TN93/K80-CONSTRAINED substitution sampler; using the full --gtr (a superset). ` +
            'If you need the exact HKY constraint (single κ), fix the model matrix instead.');
    } else if (substLeaf === 'jc' || substLeaf === 'jc69' || substLeaf === 'jukescantor') {
        warnings.push('JC69: the equal-rate default. EvolMoves runs the fixed -m model matrix (a JC/uniform DNA matrix); no substitution-parameter sampling needed.');
    } else if (isProtein || substLeaf === 'wag' || substLeaf === 'lg' || substLeaf === 'jtt' || substLeaf === 'dayhoff' || substLeaf === 'blosum62' || substLeaf === 'cprev' || substLeaf === 'mtrev') {
        // Empirical protein models: supplied via the -m model JSON, not a flag.
        warnings.push(`Empirical protein model (${substLeaf || 'protein'}): supply the exchangeability matrix via -m (e.g. the bundled LG/WAG model JSON). No substitution-sampling flag emitted (fixed empirical model).`);
    } else if (substLeaf) {
        unsupported.push({
            construct: `Substitution model spec ${substSpec}`,
            reason: 'Not a recognised BEAST substitution model. Supply an explicit rate matrix via -m; EvolMoves has no matching sampler.',
        });
    } else {
        warnings.push('No substitution model spec found; EvolMoves uses the -m model matrix as-is.');
    }

    // --- Site model: +Γ categories, +I invariant, per-site / branch-site selection ---
    if (root) {
        for (const sm of findAllNodes(root, n => n.tag === 'siteModel' || specLeaf(n.attrs.get('spec')) === 'sitemodel' || specLeaf(n.attrs.get('spec')) === 'gammasitemodel' || specLeaf(n.attrs.get('spec')) === 'gammasitebeastmodel')) {
            const gcc = sm.attrs.get('gammaCategoryCount');
            if (gcc) { const k = parseInt(gcc, 10); if (k > 1) flags.push({ flag: '--gamma', value: String(k), from: 'siteModel gammaCategoryCount' }); }
            // proportionInvariant may be an attr or a nested <parameter name="proportionInvariant">.
            const hasPinv = sm.attrs.has('proportionInvariant') ||
                findAllNodes(sm, n => n.attrs.get('name') === 'proportionInvariant').length > 0;
            if (hasPinv) flags.push({ flag: '--invariable', from: 'siteModel proportionInvariant' });
        }
        // FUBAR / per-site selection (site-omega mixture).
        const fubar = findAllNodes(root, n => /fubar|mgsitemodel|omegamixture|m8|renaissance|dnds/i.test(n.attrs.get('spec') ?? '') || /fubar/i.test(n.attrs.get('id') ?? ''));
        if (fubar.length > 0 && isCodon) {
            // Replace the M0 --sample-gy-omega if a per-site mixture was requested.
            const idx = flags.findIndex(f => f.flag === '--sample-gy-omega');
            if (idx >= 0) flags.splice(idx, 1);
            flags.push({ flag: '--sample-site-omega', from: `per-site selection (${fubar[0].attrs.get('spec') ?? fubar[0].tag})` });
            warnings.push('Per-site dN/dS selection (FUBAR/M8-style) → --sample-site-omega. FIXED ALIGNMENT (alignment + topology moves disabled).');
        }
        // Branch / branch-site (foreground clade) selection is codon-only and OWNS the substitution
        // factor — handled in `mapBranchOrBranchSiteSelection`, called from the codon branch above.
    }
}

/** The BEAST codon branch / branch-SITE selection models, mapped onto the two shipped EvolMoves flags:
 *   - `--branch-site-omega` : Yang-Nielsen branch-SITE model A (per-branch × per-site ω classes; PAML branch-site test)
 *   - `--branch-omega`      : the two-ratio BRANCH model (one ω per branch class, NO per-site variation)
 *  Disambiguates by the spec string + presence of per-site ω-class structure, resolves the FOREGROUND
 *  clade's leaf taxa from the referenced taxonset, and sets stem/clade mode.  Returns `true` if it
 *  emitted a flag (⇒ the caller must NOT also emit the M0 `--sample-gy-omega`). */
function mapBranchOrBranchSiteSelection(root: BeastXmlNode, flags: CliFlag[], warnings: string[]): boolean {
    const specId = (n: BeastXmlNode) => ((n.attrs.get('spec') ?? '') + ' ' + (n.attrs.get('id') ?? '')).toLowerCase();
    const branchSite = findAllNodes(root, n => /branchsite|tworatio|clademodel/i.test(specId(n)));
    if (branchSite.length === 0) return false;

    const node = branchSite[0];
    const sid = specId(node);
    const hasSiteClasses = hasSiteClassStructure(node);
    // Disambiguate branch-SITE (per-branch × per-site) vs the two-ratio BRANCH model.
    let useBranchSite: boolean;
    let kind: string;
    if (/branchsite/.test(sid)) { useBranchSite = true; kind = 'BranchSiteModel (per-branch × per-site classes)'; }
    else if (/tworatio/.test(sid) && !hasSiteClasses) { useBranchSite = false; kind = 'two-ratio branch model (one ω per branch class, no per-site variation)'; }
    else if (hasSiteClasses) { useBranchSite = true; kind = 'branch model with per-site ω classes → branch-SITE'; }
    else { useBranchSite = true; kind = 'ambiguous branch(-site) spec — preferring the branch-SITE model'; }

    const flag = useBranchSite ? '--branch-site-omega' : '--branch-omega';
    const modeFlag = useBranchSite ? '--branch-site-omega-mode' : '--branch-omega-mode';
    // This model OWNS the substitution factor — drop any per-M0 / per-site ω flag already emitted.
    for (const owned of ['--sample-gy-omega', '--sample-site-omega']) {
        const idx = flags.findIndex(f => f.flag === owned);
        if (idx >= 0) flags.splice(idx, 1);
    }
    const fg = resolveForegroundTaxa(node, root);
    if (fg.taxa.length > 0) {
        flags.push({ flag, value: fg.taxa.join(','), from: `${kind} on {${fg.taxa.join(',')}}` });
        if (fg.mode === 'clade') flags.push({ flag: modeFlag, value: 'clade', from: 'foreground = whole clade (stem + subtree)' });
        warnings.push(`Branch(-site) selection: ${kind} → ${flag} ${fg.taxa.join(',')}` +
            (fg.mode === 'clade' ? ` ${modeFlag} clade` : '') +
            '. Resolved the foreground clade from the XML taxonset. Requires a 61-codon model (e.g. -m ecm-rest.json); ' +
            'FIXED ALIGNMENT + FIXED TOPOLOGY (branch-length scaling stays).');
    } else {
        warnings.push(`Branch(-site) selection (${kind}) detected → ${flag} <taxa>, but the foreground clade ` +
            'could not be resolved to leaf names from the XML (no <taxonset>/<taxa> reference found). ' +
            'Supply the foreground taxa manually.');
    }
    return true;
}

/** Does this node carry per-SITE ω-class structure (⇒ a branch-SITE model, not a plain two-ratio
 *  branch model)?  Signalled by an ω parameter with dimension>1 or >2 values (2 = background+foreground
 *  two-ratio), or an explicit site-class / category / proportion / mixture element. */
function hasSiteClassStructure(node: BeastXmlNode): boolean {
    for (const p of findAllNodes(node, n => /omega/i.test((n.attrs.get('name') ?? '') + (n.attrs.get('id') ?? '')))) {
        // >2 ω classes ⇒ per-SITE mixture (branch-site model A has 4).  Exactly 2 ω values is the
        // two-ratio BRANCH model (background + foreground branch classes), NOT per-site structure.
        const dim = parseInt(p.attrs.get('dimension') ?? '', 10);
        if (!Number.isNaN(dim) && dim > 2) return true;
        const vals = (p.attrs.get('value') ?? p.text.trim()).split(/\s+/).filter(Boolean);
        if (vals.length > 2) return true;
    }
    return findAllNodes(node, n => /siteclass|category|proportion|mixture/i.test(
        (n.attrs.get('name') ?? '') + (n.attrs.get('spec') ?? ''))).length > 0;
}

/** Collect the leaf taxon names referenced under a node (a `<taxonset>`/`<taxa>` with
 *  `<taxon idref="…"/>` / `<taxon id="…"/>` children). */
function collectTaxonRefs(node: BeastXmlNode): string[] {
    const taxa: string[] = [];
    for (const t of findAllNodes(node, n => n.tag === 'taxon')) {
        const id = t.attrs.get('idref') ?? t.attrs.get('id');
        if (id) taxa.push(id);
    }
    return taxa;
}

/** Resolve a branch(-site) model's FOREGROUND clade to its leaf taxon names + whether the whole
 *  clade (stem + subtree) or just the stem is foreground.  Traces (1) a nested `<taxonset>`/`<taxa>`,
 *  then (2) a `taxonset`/`clade`/`foreground`/`rates`/`set`/`group` attribute referencing a taxonset id
 *  defined elsewhere in the document. */
function resolveForegroundTaxa(node: BeastXmlNode, root: BeastXmlNode): { taxa: string[]; mode: 'stem' | 'clade' } {
    // (1) Directly-nested taxonset/taxa.
    let taxa = collectTaxonRefs(node);
    // (2) A referenced taxonset id (BEAST idrefs may be written `@id` or bare `id`).
    if (taxa.length === 0) {
        for (const attr of ['taxonset', 'clade', 'foreground', 'rates', 'set', 'group']) {
            const ref = node.attrs.get(attr);
            if (!ref) continue;
            const id = ref.replace(/^@/, '').trim();
            if (!id) continue;
            for (const target of findAllNodes(root, n => n.attrs.get('id') === id)) {
                const t = collectTaxonRefs(target);
                if (t.length > 0) { taxa = t; break; }
            }
            if (taxa.length > 0) break;
        }
    }
    // Whole-clade vs stem-only.  Default is stem (the shipped default); switch to 'clade' on an
    // explicit `mode="clade"` / `includeStem="false"` marker or a CladeModel spec.
    const sid = ((node.attrs.get('spec') ?? '') + ' ' + (node.attrs.get('id') ?? '')).toLowerCase();
    let mode: 'stem' | 'clade' = 'stem';
    if (/clademodel/.test(sid) && !/tworatio/.test(sid)) mode = 'clade';
    if ((node.attrs.get('mode') ?? '').toLowerCase() === 'clade') mode = 'clade';
    const inclStem = node.attrs.get('includeStem') ?? node.attrs.get('includestem');
    if (inclStem !== undefined && /^(false|0|no)$/i.test(inclStem)) mode = 'clade';
    return { taxa, mode };
}

function isSubstSpec(leaf: string): boolean {
    return ['gtr', 'hky', 'jc', 'jc69', 'jukescantor', 'tn93', 'tn', 'trn', 'k80', 'k2p',
        'wag', 'lg', 'jtt', 'dayhoff', 'blosum62', 'cprev', 'mtrev',
        'mtart', 'gy94', 'mg94', 'yangcodonmodel', 'yang', 'musegaut'].includes(leaf) ||
        leaf.includes('codon');
}

// ============================================================================
// Clock model
// ============================================================================

function mapClockModel(
    root: BeastXmlNode | undefined,
    impliesTimeTree: boolean,
    flags: CliFlag[],
    warnings: string[],
    unsupported: UnsupportedConstruct[],
): void {
    if (!root) return;
    const clocks = findAllNodes(root, n => n.tag === 'branchRateModel' ||
        /clock/i.test(specLeaf(n.attrs.get('spec'))) || specLeaf(n.attrs.get('spec')).includes('clock'));
    if (clocks.length === 0) return;
    let leaf = '';
    for (const c of clocks) { const l = specLeaf(c.attrs.get('spec')); if (l) { leaf = l; break; } }

    const needTimeTree = () => { if (!impliesTimeTree && !flags.some(f => f.flag === '--time-tree')) flags.push({ flag: '--time-tree', from: 'clock model (Mode-2)' }); };

    if (leaf.includes('strict')) {
        // A strict clock is ONE substitution rate shared across all branches.  `--time-tree`
        // ALONE selects EvolMoves's DEFAULT UCLN *relaxed* clock, so a strict-clock analysis
        // must emit the shipped `--strict-clock` flag (which implies --time-tree) — an exact match.
        needTimeTree();
        if (!flags.some(f => f.flag === '--strict-clock')) {
            flags.push({ flag: '--strict-clock', from: '<branchRateModel spec="StrictClockModel">' });
        }
        warnings.push('StrictClockModel → --strict-clock (a strict molecular clock: one substitution rate ' +
            'shared across all branches — an exact match; implies --time-tree, tuned via --clock-mean/--clock-sd). ' +
            'Note: --time-tree ALONE would give the default UCLN *relaxed* clock, not a strict clock.');
    } else if (leaf.includes('exp') && (leaf.includes('relax') || leaf.includes('uc'))) {
        // Uncorrelated EXPONENTIAL relaxed clock (UCED) — checked before the
        // generic ucrelaxed so the exponential variant isn't mis-read as lognormal.
        needTimeTree();
        unsupported.push({
            construct: 'Uncorrelated EXPONENTIAL relaxed clock (UCED)',
            reason: 'EvolMoves ships the uncorrelated LOGNORMAL relaxed clock (UCLN) only. Using --time-tree UCLN as the closest relaxed clock.',
        });
        warnings.push('UCED (exponential relaxed clock) → --time-tree UCLN (EvolMoves\'s only relaxed clock). Partial.');
    } else if (leaf.includes('ucrelaxed') || leaf.includes('ucln') || leaf.includes('ucld') || leaf.includes('relaxedclock') || leaf.includes('logn')) {
        needTimeTree();
        warnings.push('UCRelaxedClock (uncorrelated lognormal) → EvolMoves --time-tree UCLN relaxed clock (the default Mode-2 clock; tune with --clock-mean/--clock-sd).');
    } else if (leaf.includes('randomlocal') || leaf.includes('rlc')) {
        needTimeTree();
        unsupported.push({
            construct: 'Random Local Clock (RLC)',
            reason: 'No random-local-clock model in EvolMoves. Using the UCLN relaxed clock (--time-tree) as the closest.',
        });
    } else if (leaf) {
        needTimeTree();
        unsupported.push({ construct: `Clock model ${leaf}`, reason: 'Unrecognised clock model; using the Mode-2 UCLN default.' });
    }
}

// ============================================================================
// Calibrations / monophyly (MRCAPrior)
// ============================================================================

function mapCalibrations(root: BeastXmlNode | undefined, flags: CliFlag[], warnings: string[]): void {
    if (!root) return;
    // BEAST2 MRCAPrior: <distribution spec="MRCAPrior" tree="@Tree" monophyletic="true">
    //   <taxonset><taxon idref="A"/>...</taxonset>
    //   <LogNormal .../> (or Exponential / Normal / Uniform / Gamma)
    // </distribution>
    const priors = findAllNodes(root, n => specLeaf(n.attrs.get('spec')) === 'mrcaprior' || n.tag === 'mrcaprior');
    for (const p of priors) {
        const taxonSets = findAllNodes(p, n => n.tag === 'taxonset' || n.tag === 'taxa');
        const taxa: string[] = [];
        if (taxonSets.length > 0) {
            for (const t of findAllNodes(taxonSets[0], n => n.tag === 'taxon')) {
                const id = t.attrs.get('idref') ?? t.attrs.get('id');
                if (id) taxa.push(id);
            }
        }
        if (taxa.length === 0) continue;
        const mono = (p.attrs.get('monophyletic') ?? 'false').toLowerCase() === 'true';
        const cal = readCalibrationDensity(p);
        if (cal) {
            flags.push({ flag: '--calibrate', value: `${taxa.join(',')}:${cal}`, from: `MRCAPrior on {${taxa.join(',')}}` });
            // --calibrate binds monophyly implicitly.
        } else if (mono) {
            flags.push({ flag: '--constraint', value: taxa.join(','), from: `monophyletic MRCAPrior on {${taxa.join(',')}}` });
        } else {
            warnings.push(`MRCAPrior on {${taxa.join(',')}}: no monophyly + unrecognised density → not mapped (EvolMoves calibrations are monophyletic node-age priors).`);
        }
    }
}

/** Read a MRCAPrior density child into an EvolMoves --calibrate `family:params[:offset]` spec. */
function readCalibrationDensity(prior: BeastXmlNode): string | undefined {
    for (const c of prior.children) {
        const leaf = specLeaf(c.attrs.get('spec')) || c.tag.toLowerCase();
        // BEAST2 puts `offset` (the hard minimum age) on the DENSITY element
        // (the LogNormal / Exponential / Gamma), not the MRCAPrior; fall back
        // to the prior for BEAST1-style calibrations.
        const offsetVal = parseFloat(c.attrs.get('offset') ?? prior.attrs.get('offset') ?? findParam(prior, 'offset') ?? '0') || 0;
        const off = offsetVal > 0 ? `:${offsetVal}` : '';
        if (leaf.includes('lognormal')) {
            const m = num(c, 'M') ?? num(c, 'meanlog') ?? 1;
            const s = num(c, 'S') ?? num(c, 'sdlog') ?? 0.5;
            return `lognormal:${m},${s}${off}`;
        }
        if (leaf.includes('exponential')) {
            const mean = num(c, 'mean') ?? 1;
            return `exponential:${mean}${off}`;
        }
        if (leaf.includes('gamma')) {
            const a = num(c, 'alpha') ?? num(c, 'shape') ?? 2;
            const b = num(c, 'beta') ?? num(c, 'rate') ?? 1;
            return `gamma:${a},${b}${off}`;
        }
        if (leaf.includes('normal')) {
            const mean = num(c, 'mean') ?? 0;
            const sd = num(c, 'sigma') ?? num(c, 'sd') ?? 1;
            return `normal:${mean},${sd}`;
        }
        if (leaf.includes('uniform')) {
            const lower = num(c, 'lower') ?? 0;
            const upper = num(c, 'upper') ?? 1;
            return `uniform:${upper - lower}:${lower}`;
        }
    }
    return undefined;
}

function num(node: BeastXmlNode, name: string): number | undefined {
    const a = node.attrs.get(name);
    if (a !== undefined) { const n = parseFloat(a); if (!Number.isNaN(n)) return n; }
    const p = findParam(node, name);
    if (p !== undefined) { const n = parseFloat(p); if (!Number.isNaN(n)) return n; }
    return undefined;
}

function findParam(node: BeastXmlNode, name: string): string | undefined {
    for (const c of findAllNodes(node, n => n.attrs.get('name') === name || n.tag === name)) {
        const v = c.attrs.get('value') ?? c.text.trim();
        if (v) return v;
    }
    return undefined;
}

// ============================================================================
// CLI rendering helpers
// ============================================================================

function ensureSemicolon(nwk: string): string {
    const t = nwk.trim();
    return t.endsWith(';') ? t : t + ';';
}

/**
 * Render the converted flags as an `evolmoves mcmc` command line.  The caller
 * supplies the input/model paths; this stitches the flags in a stable order.
 */
export function cliString(conv: BeastConversion, opts?: { input?: string; model?: string; output?: string }): string {
    const parts = ['evolmoves', 'mcmc'];
    parts.push('-i', opts?.input ?? 'input.sto');
    parts.push('-m', opts?.model ?? 'model.json');
    if (opts?.output) parts.push('-o', opts.output);
    // Fill --dates / --masco-deme-data / --trait-data paths from the emitted TSVs.
    for (const f of conv.flags) {
        parts.push(f.flag);
        if (f.value !== undefined) parts.push(f.value);
    }
    return parts.join(' ');
}
