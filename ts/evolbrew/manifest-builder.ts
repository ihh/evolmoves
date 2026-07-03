/**
 * EvolBrew manifest-builder — the browser-safe, pure core of the v1 config builder.
 *
 * It maps a set of plugin SELECTIONS + option VALUES (what the dashboard form collects) to a
 * `RunManifest` object byte-compatible with the one `evolmoves mcmc --manifest` writes, so the
 * emitted `manifest.json` runs unchanged via `evolmoves launch <manifest>` (the §4 UI→kernel
 * contract; execution-plan Phase 1).  Keeping the logic here (not in a React component) makes it
 * unit-testable and reusable, and keeps the form a thin projection of the registry + options-spec.
 *
 * Platform-agnostic and kernel-DECOUPLED: its only runtime import is the (pure, dependency-free)
 * options-spec.  The plugin descriptors are passed in as DATA — the frontend passes the plugins
 * array parsed from `registry.json`, the Node/test path passes `allPlugins()` — so this module
 * never pulls `plugin-registry-index` (whose tree-prior registry dynamic-imports heavy kernel
 * modules).  No `fs`, no `commander`, no term factories.  Safe in `ts/browser.ts` / the Vite app.
 */
import { OPTION_SPECS, optionSpecsFor, parseOptions, ParsedOptions } from '../options-spec';
import { PluginDescriptor } from '../plugin-registry';

/** The run-manifest shape (mirrors `RunManifest` in `cli/evolmoves.ts`; kept here browser-safe). */
export interface RunManifest {
    manifestVersion: 1;
    evolmovesVersion: string;
    gitSha: string | null;
    timestamp: string;
    command: 'mcmc';
    options: Record<string, unknown>;
    inputs: {
        inputAbsPath: string;
        /** null when the run used --alphabet + a built-in model instead of a -m file. */
        modelAbsPath: string | null;
        leafAnnotationAbsPaths?: { feature: string; path: string }[];
    };
    outputs: {
        outputAbsPath: string | null;
        traceAbsPath: string | null;
    };
}

/** What the dashboard form collects. */
export interface BuilderConfig {
    /** Selected plugin `name`s (tree-prior/factor radios + compositional checkboxes). */
    activePlugins: string[];
    /** Raw form values keyed by `OPTION_SPECS` key (strings/booleans, as a form yields them). */
    optionValues?: Record<string, string | boolean | undefined>;
    /** Input alignment (Stockholm) path — becomes `inputs.inputAbsPath` + `options.input`. */
    inputPath: string;
    /** Model JSON path — becomes `inputs.modelAbsPath` + `options.model`. Optional: omit and set
     *  `alphabet` instead to run from a built-in model (no file). */
    modelPath?: string;
    /** Alphabet spec (preset dna/rna/protein/codon, or a custom set) used when there is no model file
     *  — emits `--alphabet`. */
    alphabet?: string;
    /** Built-in substitution model to force with `alphabet` (emits `--subst-model`); default auto-picks. */
    substModel?: string;
    outputPath?: string;
    tracePath?: string;
    /** Per-leaf annotation sidecars (`--leaf-annotations feature=file`). */
    leafAnnotations?: { feature: string; path: string }[];
    /** Stamped verbatim (the builder is otherwise deterministic — see `buildRunManifest`). */
    evolmovesVersion?: string;
    gitSha?: string | null;
    timestamp?: string;
}

/** Look up a plugin descriptor by `name` (throws on an unknown name — a form/logic bug). */
function pluginByName(plugins: PluginDescriptor[], name: string): PluginDescriptor {
    const p = plugins.find((x) => x.name === name);
    if (!p) throw new Error(`manifest-builder: unknown plugin '${name}'`);
    return p;
}

/**
 * Reject a selection with two active plugins in the same exclusive group (two tree priors, two
 * substitution factors, …) — the UI enforces this with radios, but the builder is the backstop so
 * a bad programmatic config never emits a manifest the CLI would exit-1 on.
 */
export function validateSelection(activePlugins: string[], plugins: PluginDescriptor[]): void {
    const seenGroup = new Map<string, string>();
    for (const name of activePlugins) {
        const p = pluginByName(plugins, name);
        if (p.exclusiveGroup) {
            const prior = seenGroup.get(p.exclusiveGroup);
            if (prior) {
                throw new Error(
                    `manifest-builder: '${name}' and '${prior}' both own the '${p.exclusiveGroup}' group; choose one.`,
                );
            }
            seenGroup.set(p.exclusiveGroup, name);
        }
    }
}

/** The raw (string) default for every mcmc option that declares one — the seed a real commander
 *  run starts from, so the emitted manifest carries the same defaults a `mcmc --manifest` would. */
export function defaultOptionSeed(): Record<string, string> {
    const seed: Record<string, string> = {};
    for (const s of optionSpecsFor('mcmc')) {
        if (s.default !== undefined) seed[s.key] = s.default;
    }
    return seed;
}

/**
 * Build the coerced `options` bag: start from the option defaults, turn ON each active plugin's
 * `flagKey`, imply `--time-tree` when any active plugin requires it, overlay the user's option
 * values, pin the input/model paths, then run the SAME `parseOptions` coercion the CLI uses (so the
 * form and the CLI agree byte-for-byte, web-readiness §8).
 */
export function buildManifestOptions(config: BuilderConfig, plugins: PluginDescriptor[]): ParsedOptions {
    validateSelection(config.activePlugins, plugins);

    const raw: Record<string, string | boolean | undefined> = { ...defaultOptionSeed() };
    const specByKey = new Map(optionSpecsFor('mcmc').map((s) => [s.key, s]));

    // Turn on each selected plugin's selecting flag + imply Mode-2 where required.  A BOOLEAN
    // flagKey (`--gtr`, `--time-tree`) is a plain toggle.  A value flagKey splits by whether its
    // argument is REQUIRED (`--branch-omega <clades>`, `--trait-ctmc <states>`) — the plugin's
    // primary input, which the user MUST supply via `optionValues` — or OPTIONAL (`--sample-mixfrag
    // [file]`, "no argument ⇒ built-in defaults"), which is valid on its own (flag → `true`).
    for (const name of config.activePlugins) {
        const p = pluginByName(plugins, name);
        // Structure/sampling collapse: a model with a fixed + a "sample its parameters" variant
        // (MixFrag/MixDom) is ONE UI entry.  When its sample toggle is on, emit the SAMPLED flag
        // (--sample-mixfrag) instead of the fixed one (--mixfrag); the two share an exclusive group,
        // so only one is ever set.
        if (p.sampledFlagKey && config.optionValues?.[p.sampledFlagKey]) {
            raw[p.sampledFlagKey] = config.optionValues[p.sampledFlagKey] as string | boolean;
            if (p.impliesTimeTree) raw.timeTree = true;
            continue;   // do NOT also set the fixed flagKey
        }
        const spec = specByKey.get(p.flagKey);
        const optionalArg = !!spec?.cliFlag && spec.cliFlag.includes('[');   // `[file]` vs `<taxa>`
        if (spec && spec.kind === 'boolean') {
            raw[p.flagKey] = true;
        } else if (config.optionValues?.[p.flagKey] === undefined) {
            if (optionalArg) {
                raw[p.flagKey] = true;   // an optional-argument flag stands alone (defaults apply)
            } else {
                throw new Error(
                    `manifest-builder: plugin '${name}' is selected via the value-flag '${spec?.cliFlag ?? p.flagKey}'; ` +
                    `supply a value for option '${p.flagKey}'.`,
                );
            }
        }
        if (p.impliesTimeTree) raw.timeTree = true;
    }

    // User-supplied per-option values win over defaults (and carry each value-flag plugin's input).
    for (const [k, v] of Object.entries(config.optionValues ?? {})) {
        if (v !== undefined) raw[k] = v;
    }

    // Pin the mandatory inputs (also carried in `inputs.*AbsPath`, which `rerun` prefers).
    raw.input = config.inputPath;
    if (config.modelPath) {
        raw.model = config.modelPath;
    } else if (config.alphabet) {
        raw.alphabet = config.alphabet;
        if (config.substModel) raw.substModel = config.substModel;
    }
    if (config.outputPath !== undefined) raw.output = config.outputPath;
    if (config.tracePath !== undefined) raw.trace = config.tracePath;
    if (config.leafAnnotations && config.leafAnnotations.length > 0) {
        raw.leafAnnotations = config.leafAnnotations.map((la) => `${la.feature}=${la.path}`) as unknown as string;
    }

    const parsed = parseOptions(raw, 'mcmc');
    // Drop keys that coerced to `undefined` (absent value-flags with no default) so the emitted
    // `options` is exactly the set of flags a real run carries — nothing spurious, nothing missing.
    for (const k of Object.keys(parsed)) {
        if (parsed[k] === undefined) delete parsed[k];
    }
    // `manifest` is never part of a run-config (it's the write target); never emit it.
    delete parsed.manifest;
    return parsed;
}

/**
 * Assemble a full `RunManifest` from a builder config.  Deterministic given its inputs (the only
 * non-reproducible fields, `evolmovesVersion`/`gitSha`/`timestamp`, are passed in), so identical
 * selections yield byte-identical manifests — the Phase-1 "byte-identical manifests for identical
 * choices" acceptance criterion.
 */
export function buildRunManifest(config: BuilderConfig, plugins: PluginDescriptor[]): RunManifest {
    if (!config.inputPath) throw new Error('manifest-builder: inputPath (the alignment) is required');
    if (!config.modelPath && !config.alphabet) throw new Error('manifest-builder: a modelPath (model JSON) or an alphabet is required');
    const options = buildManifestOptions(config, plugins);
    const manifest: RunManifest = {
        manifestVersion: 1,
        evolmovesVersion: config.evolmovesVersion ?? '0.0.0',
        gitSha: config.gitSha ?? null,
        timestamp: config.timestamp ?? '',
        command: 'mcmc',
        options,
        inputs: {
            inputAbsPath: config.inputPath,
            modelAbsPath: config.modelPath ?? null,
        },
        outputs: {
            outputAbsPath: config.outputPath ?? null,
            traceAbsPath: config.tracePath ?? null,
        },
    };
    if (config.leafAnnotations && config.leafAnnotations.length > 0) {
        manifest.inputs.leafAnnotationAbsPaths = config.leafAnnotations;
    }
    return manifest;
}

/** The mcmc option specs, re-exported so the config form can render controls without reaching into
 *  the CLI layer (it reads `kind`/`choices`/`default`/`group`/`help` off these). */
export const MCMC_OPTION_SPECS = OPTION_SPECS.filter((s) => s.command === 'mcmc');
