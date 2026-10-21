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
import { OPTION_SPECS, optionSpecsFor, parseOptions, ParsedOptions, isNegationBoolean } from '../options-spec';
import { PluginDescriptor, exclusiveGroupsOf, pluginsDeclaredConflict, pluginServesAlphabet } from '../plugin-registry';

/** The run-manifest shape (mirrors `RunManifest` in `cli/evolmoves.ts`; kept here browser-safe). */
export interface RunManifest {
    manifestVersion: 1;
    evolmovesVersion: string;
    gitSha: string | null;
    timestamp: string;
    command: 'mcmc';
    options: Record<string, unknown>;
    inputs: {
        /** Absolute path to the input alignment on the run machine.  May be an empty string /
         *  placeholder when `inputData` carries the alignment INLINE (a self-contained manifest that
         *  needs no external file — the EvolBrew browser-entry path). */
        inputAbsPath: string;
        /** null when the run used --alphabet + a built-in model instead of a -m file, OR when the model
         *  JSON is carried INLINE in `modelData`. */
        modelAbsPath: string | null;
        leafAnnotationAbsPaths?: { feature: string; path: string }[];
        /** INLINE input alignment (prepared Stockholm content).  When present, `launch` writes it to a
         *  temp file and runs against that — so the manifest is self-contained and needs no `inputAbsPath`
         *  file to exist.  Set when the data was entered in the browser (EvolBrew), not typed as a path. */
        inputData?: string;
        /** INLINE model JSON content (same self-contained semantics as `inputData`). */
        modelData?: string;
        /** INLINE per-leaf annotation sidecars (feature + TSV content), materialised by `launch` to temp
         *  files routed through `--leaf-annotations feature=file` — the inline analogue of
         *  `leafAnnotationAbsPaths`.  `--dates` content is carried here under feature `sampling.date`. */
        leafAnnotationData?: { feature: string; content: string }[];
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
    /** Input alignment (Stockholm) path — becomes `inputs.inputAbsPath` + `options.input`.  May be empty
     *  when `inputData` carries the alignment inline (browser-entered data → self-contained manifest). */
    inputPath?: string;
    /** INLINE input alignment (prepared Stockholm content) → `inputs.inputData`.  Preferred over a path
     *  when the data was entered/prepared in the browser: the emitted manifest is self-contained and
     *  `launch` materialises it to a temp file.  When set, no `inputAbsPath` file is required. */
    inputData?: string;
    /** Model JSON path — becomes `inputs.modelAbsPath` + `options.model`. Optional: omit and set
     *  `alphabet` instead to run from a built-in model (no file). */
    modelPath?: string;
    /** INLINE model JSON content → `inputs.modelData` (self-contained, like `inputData`).  Mutually
     *  exclusive in practice with `modelPath` / `alphabet` — a pasted model wins over a preset alphabet. */
    modelData?: string;
    /** INLINE per-leaf annotation sidecars (feature + content) → `inputs.leafAnnotationData`, materialised
     *  by `launch` to temp files.  Tip dates entered in the browser are carried here as `sampling.date`. */
    leafAnnotationData?: { feature: string; content: string }[];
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

/** One rule shared by the reporting and throwing required-input gates. */
function hasRequiredInput(config: BuilderConfig, plugin: PluginDescriptor, key: string): boolean {
    const value = config.optionValues?.[key];
    if (value !== undefined && String(value).trim() !== '') return true;
    const feature = plugin.inputLeafAnnotations?.[key];
    return feature !== undefined && (config.leafAnnotationData?.some(
        (entry) => entry.feature === feature && entry.content.trim() !== '') ?? false);
}

/** One legality problem found by {@link validateComposition}. `code` is a stable machine-readable
 *  tag (for an MCP/importer consumer to branch on); `message` is the human-facing explanation. */
export interface CompositionViolation {
    code:
        | 'exclusive-group'         // two active plugins occupy the same exclusive group
        | 'conflicts-with'          // two active plugins declared mutually exclusive (conflictsWith)
        | 'required-group'          // a plugin needs an active occupant of some group (e.g. clock ⇒ tree-prior)
        | 'alphabet-mismatch'       // an alphabet-restricted plugin on an incompatible preset alphabet
        | 'missing-required-input'  // a shared top-level input the plugin declares it requires (M10)
        | 'missing-required-option';// a plugin's own sub-form option it requires (M8)
    message: string;
}

/** The result of the pure {@link validateComposition} gate: legal iff `violations` is empty. */
export interface CompositionResult {
    ok: boolean;
    violations: CompositionViolation[];
}

/**
 * The SINGLE build/start-time legality gate over a {@link BuilderConfig} — the one place the builder,
 * the CLI, the BEAST importer, and the future MCP `check_composition` tool all funnel through
 * (doc/archive/foundational-work-plan.md §0 S2.2; `compatibility-by-default.md` §3b "Single composition layer").
 * It COMPOSES the previously-scattered config-expressible validators into one pass and RETURNS the
 * violations rather than throwing — so a "report legality without crashing" consumer (an MCP tool)
 * and the fail-loud {@link assertComposition} wrapper share one implementation.
 *
 * **Purity:** never throws for a legality violation (that is a `{ok:false}` result); throws ONLY on
 * genuinely malformed input — an `activePlugins` name absent from the descriptor set (a form/logic
 * bug, not a user-legal-but-wrong selection).
 *
 * **Checks it COVERS** (everything a `BuilderConfig` can express at build time):
 *  - exclusive-group clashes + declarative `conflictsWith` (the old {@link validateSelection} body);
 *  - `requiresGroup` (M5) — a plugin needing an active group occupant (a molecular clock ⇒ a dated tree prior);
 *  - `alphabetKinds` (M9) — an alphabet-restricted factor on an incompatible PRESET alphabet;
 *  - `requiresInput` (M10) — a shared top-level input (e.g. serial tree priors need `--dates`);
 *  - `requiredOptionKeys` (M8) — a plugin's own required sub-form option (e.g. BDMM/MASCO deme-data).
 *
 * **Checks that stay RUNTIME-only** (they need a live `ChainState` / assembled `terms` / resolved
 * host that a `BuilderConfig` can't see, so they remain at runner startup — see `mcmc-runner.ts`):
 *  - `validateTermOpModeCompatibility` (term-op `effectClass` × tree-mode / fixed-topology);
 *  - the ownership validators (`validateCanonicalSlotOwnership` / `validateLikelihoodOverrideOwnership` /
 *    `validateTreePriorOwnership` / `validateMoveWeightOverrideOwnership`) — over the assembled terms;
 *  - `validateTreeStateMode` / `validateCalibrationMandate` — over the built `extra` + tree;
 *  - `validateBackend` / GPU-policy — over the resolved host/backend.
 */
export function validateComposition(config: BuilderConfig, plugins: PluginDescriptor[]): CompositionResult {
    const violations: CompositionViolation[] = [];
    // Resolve descriptors up-front; an unknown name is MALFORMED input, not a legality violation.
    const active = (config.activePlugins ?? []).map((name) => pluginByName(plugins, name));

    // (M-group) Two active plugins in one exclusive group (two tree priors, two substitution factors…).
    const seenGroup = new Map<string, string>();
    for (const p of active) {
        for (const group of exclusiveGroupsOf(p)) {
            const prior = seenGroup.get(group);
            if (prior && prior !== p.name) {
                violations.push({ code: 'exclusive-group', message: `manifest-builder: '${p.name}' and '${prior}' both occupy the '${group}' group; choose one.` });
            } else if (!prior) {
                seenGroup.set(group, p.name);
            }
        }
    }
    // (M2) Declarative `conflictsWith` — cross-category exclusions BEYOND shared groups (the
    // site-class mixture vs +Γ / +I).  The SAME source the CLI's opts-level check reads.
    for (let i = 0; i < active.length; i++) {
        for (let j = i + 1; j < active.length; j++) {
            if (pluginsDeclaredConflict(active[i], active[j])) {
                violations.push({ code: 'conflicts-with', message: `manifest-builder: '${active[i].name}' and '${active[j].name}' are mutually exclusive (conflictsWith); choose one.` });
            }
        }
    }
    // (M5) `requiresGroup` — a plugin that needs an active occupant of some exclusive group (a
    // molecular clock needs an active dated tree prior).  Satisfied iff SOME active plugin fills the group.
    const activeGroups = new Set<string>();
    for (const p of active) for (const g of exclusiveGroupsOf(p)) activeGroups.add(g);
    for (const p of active) {
        if (p.requiresGroup && !activeGroups.has(p.requiresGroup)) {
            violations.push({ code: 'required-group', message: `manifest-builder: '${p.name}' requires an active '${p.requiresGroup}' plugin (e.g. a dated tree prior); select one.` });
        }
    }
    // (M9) An alphabet-restricted factor on an incompatible PRESET alphabet (a 61-codon GY94 on
    // protein data).  Fires only for an explicit preset; a model file / auto-detect leaves the kind
    // unknown, so the kernel validates it at run time (ONE generic rule, no per-factor codon test).
    const presetKind = config.modelPath ? undefined
        : (['dna', 'rna', 'protein', 'codon'] as const).find((k) => k === config.alphabet);
    if (presetKind) {
        for (const p of active) {
            if (!pluginServesAlphabet(p, presetKind)) {
                violations.push({ code: 'alphabet-mismatch', message: `manifest-builder: '${p.name}' is defined only for ${(p.alphabetKinds ?? []).join('/')} data; it cannot run on the '${presetKind}' alphabet.` });
            }
        }
    }
    // (M10) Required SHARED top-level inputs (serial/dated tree priors need `dates`).  Distinct from
    // M8's `requiredOptionKeys` (a plugin's OWN sub-form options); these are inputs owned by the Files panel.
    for (const p of active) {
        for (const key of p.requiresInput ?? []) {
            if (!hasRequiredInput(config, p, key)) {
                violations.push({ code: 'missing-required-input', message: `manifest-builder: '${p.name}' requires the '${key}' input to be provided.` });
            }
        }
    }
    // (M8) A plugin's OWN required option beyond its selecting flagKey (BDMM/MASCO need `--*-deme-data`).
    // Treat an option carrying an OPTION_SPECS default as satisfied (mirrors the parsed-options check in
    // `buildManifestOptions`, which seeds defaults) so this never rejects a config the builder accepts.
    const specByKey = new Map(optionSpecsFor('mcmc').map((s) => [s.key, s]));
    for (const p of active) {
        for (const key of p.requiredOptionKeys ?? []) {
            const spec = specByKey.get(key);
            const v = config.optionValues?.[key] ?? spec?.default;
            if (v === undefined || v === '' || v === false) {
                violations.push({ code: 'missing-required-option', message: `manifest-builder: plugin '${p.name}' requires option '${spec?.cliFlag ?? key}' — supply a value for '${key}'.` });
            }
        }
    }
    return { ok: violations.length === 0, violations };
}

/**
 * Fail-loud wrapper over {@link validateComposition}: throws ONE aggregated error listing every
 * violation if the config is not legal.  This is the form the builder enforces at
 * {@link buildRunManifest} time (the enforcement point) and the CLI/importer call to abort early.
 */
export function assertComposition(config: BuilderConfig, plugins: PluginDescriptor[]): void {
    const { ok, violations } = validateComposition(config, plugins);
    if (!ok) {
        throw new Error(
            `manifest-builder: composition is not legal:\n  - ` +
            violations.map((v) => `[${v.code}] ${v.message}`).join('\n  - '),
        );
    }
}

/**
 * Reject a selection with two active plugins in the same exclusive group (two tree priors, two
 * substitution factors, …) OR a declared `conflictsWith` clash — the UI enforces this with radios,
 * but the builder is the backstop so a bad programmatic config never emits a manifest the CLI would
 * exit-1 on.  Back-compat throwing wrapper: a thin projection of {@link validateComposition} over its
 * two selection-only violation classes (its historical scope; it takes no option values so it never
 * enforces M5/M8/M9/M10 — those live in {@link buildManifestOptions} / {@link assertComposition}).
 */
export function validateSelection(activePlugins: string[], plugins: PluginDescriptor[]): void {
    const { violations } = validateComposition({ activePlugins }, plugins);
    const first = violations.find((v) => v.code === 'exclusive-group' || v.code === 'conflicts-with');
    if (first) throw new Error(first.message);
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
 * (M1) Build the option-OWNERSHIP map: every option key is owned by the plugin(s) whose `flagKey` or
 * `optionKeys` names it.  A key owned by NO plugin is a global/input option (iterations, seed, input).
 * A key can have several owners (e.g. `timeTree` is both the constant-coalescent and the UCLN-clock
 * flag) — it counts as active if ANY owner is active.  Used to drop a deselected plugin's stale value.
 */
export function buildOwnershipMap(plugins: PluginDescriptor[]): Map<string, string[]> {
    const owners = new Map<string, string[]>();
    const add = (key: string, name: string) => {
        const cur = owners.get(key);
        if (cur) { if (!cur.includes(name)) cur.push(name); } else owners.set(key, [name]);
    };
    for (const p of plugins) {
        add(p.flagKey, p.name);
        for (const k of p.optionKeys ?? []) add(k, p.name);
        if (p.sampledFlagKey) add(p.sampledFlagKey, p.name);
    }
    return owners;
}

/**
 * Build the coerced `options` bag: start from the option defaults, turn ON each active plugin's
 * `flagKey`, imply `--time-tree` when any active plugin requires it, overlay the user's option
 * values, pin the input/model paths, then run the SAME `parseOptions` coercion the CLI uses (so the
 * form and the CLI agree byte-for-byte, web-readiness §8).
 */
export function buildManifestOptions(config: BuilderConfig, plugins: PluginDescriptor[]): ParsedOptions {
    validateSelection(config.activePlugins, plugins);

    // (M9) Reject a factor whose model the resolved alphabet can't be (e.g. a 61-codon GY94 factor on
    // protein data) — belt-and-suspenders to the panel hiding.  Fires only for an explicit, unambiguous
    // preset alphabet; a model file / auto-detect leaves the kind unknown, so the kernel validates it at
    // run time.  ONE generic rule (`pluginServesAlphabet`) — no per-factor codon test.
    const presetKind = config.modelPath ? undefined
        : (['dna', 'rna', 'protein', 'codon'] as const).find((k) => k === config.alphabet);
    if (presetKind) {
        for (const name of config.activePlugins) {
            const d = plugins.find((p) => p.name === name);
            if (d && !pluginServesAlphabet(d, presetKind)) {
                throw new Error(`manifest-builder: '${d.name}' is defined only for ${(d.alphabetKinds ?? []).join('/')} data; it cannot run on the '${presetKind}' alphabet.`);
            }
        }
    }

    // (M10) Required SHARED top-level inputs (e.g. serial/dated tree priors need `dates`, or all tips are
    // age 0 and the run is degenerate at launch).  ONE generic rule — each active plugin's declared
    // `requiresInput` — NO tree-prior name list.  (Distinct from M8's `requiredOptionKeys`, which are a
    // plugin's OWN sub-form options; these are shared inputs owned by the Files panel.)
    for (const name of config.activePlugins) {
        const d = plugins.find((p) => p.name === name);
        for (const key of d?.requiresInput ?? []) {
            if (!hasRequiredInput(config, d!, key)) {
                throw new Error(`manifest-builder: '${d!.name}' requires the '${key}' input to be provided.`);
            }
        }
    }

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

    // (M1) User-supplied per-option values win over defaults (and carry each value-flag plugin's
    // input) — EXCEPT a value whose owning plugin is deselected: a deselected model must not silently
    // re-emit (findings 1,3,5,8,10,11).  Unowned/global keys (iterations, seed, input, …) always pass.
    // One central rule replaces the per-panel hand-clearing hacks.
    const owners = buildOwnershipMap(plugins);
    const activeSet = new Set(config.activePlugins);
    for (const [k, v] of Object.entries(config.optionValues ?? {})) {
        if (v === undefined) continue;
        const owned = owners.get(k);
        if (owned && owned.length > 0 && !owned.some((name) => activeSet.has(name))) continue;   // stale — skip
        raw[k] = v;
    }

    // Pin the mandatory inputs (also carried in `inputs.*AbsPath`, which `rerun` prefers).  When the
    // alignment is carried INLINE (`inputData`), leave `options.input` unset — `launch` materialises the
    // inline content to a temp file and supplies the path there (the manifest is self-contained).
    if (config.inputPath) raw.input = config.inputPath;
    if (config.modelPath) {
        raw.model = config.modelPath;
    } else if (config.modelData) {
        // Inline model JSON: like inputData, `launch` materialises it; do not emit --model or --alphabet.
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
    // A `--no-…` negation boolean (`realignOnlyWhenNecessary`, `minimalRealignEnvelope`,
    // `gtrNormalize`, `cmixtureNormalize`) defaults to TRUE (feature ON).  `coerceOption` now maps an
    // absent one to `true`, so at its default it must be OMITTED — matching the CLI's absence-of-flag
    // (default-on) semantics that `launch` reproduces (`opts.x !== false` reads an OMITTED key as ON).
    // Emit it ONLY when the user flipped it OFF (`false`); that faithfully encodes the "preserve
    // alignments"/"unit-rate normalize" toggles instead of the old always-`false` (reflective) bug.
    for (const s of specByKey.values()) {
        if (isNegationBoolean(s) && parsed[s.key] === true) delete parsed[s.key];
    }
    // `manifest` is never part of a run-config (it's the write target); never emit it.
    delete parsed.manifest;

    // (M8) Required-option validation: an active plugin may need a SEPARATE option beyond its selecting
    // flagKey (e.g. BDMM/MASCO need a `--*-deme-data` file) — mirror the value-flag `<taxa>` check with
    // a clear build-error naming the missing option, so the manifest never builds a run that would fail.
    for (const name of config.activePlugins) {
        const p = pluginByName(plugins, name);
        for (const key of p.requiredOptionKeys ?? []) {
            const val = parsed[key];
            if (val === undefined || val === '' || val === false) {
                const spec = specByKey.get(key);
                throw new Error(
                    `manifest-builder: plugin '${name}' requires option '${spec?.cliFlag ?? key}' — supply a value for '${key}'.`,
                );
            }
        }
    }
    return parsed;
}

/**
 * Assemble a full `RunManifest` from a builder config.  Deterministic given its inputs (the only
 * non-reproducible fields, `evolmovesVersion`/`gitSha`/`timestamp`, are passed in), so identical
 * selections yield byte-identical manifests — the Phase-1 "byte-identical manifests for identical
 * choices" acceptance criterion.
 */
export function buildRunManifest(config: BuilderConfig, plugins: PluginDescriptor[]): RunManifest {
    // The alignment may come as a run-machine PATH or as INLINE content (browser-entered) — one or the
    // other is required, so the manifest is always runnable.
    if (!config.inputPath && !config.inputData) {
        throw new Error('manifest-builder: an input alignment is required (inputPath or inputData)');
    }
    // The builder is the single legality-enforcement point (S2.2): assert the composition BEFORE
    // building options, so an illegal selection aborts with ONE aggregated error rather than the first
    // scattered inline throw.  A legal config passes this untouched ⇒ `buildManifestOptions` proceeds
    // exactly as before (DB-neutral: byte-identical manifests for every currently-legal run).
    assertComposition(config, plugins);
    // No modelPath / modelData and no alphabet is fine — the run auto-detects the alphabet from the alignment.
    const options = buildManifestOptions(config, plugins);
    const manifest: RunManifest = {
        manifestVersion: 1,
        evolmovesVersion: config.evolmovesVersion ?? '0.0.0',
        gitSha: config.gitSha ?? null,
        timestamp: config.timestamp ?? '',
        command: 'mcmc',
        options,
        inputs: {
            // Empty string when the alignment is inline: `inputData` is the source of truth, no file needed.
            inputAbsPath: config.inputPath ?? '',
            modelAbsPath: config.modelPath ?? null,
        },
        outputs: {
            outputAbsPath: config.outputPath ?? null,
            traceAbsPath: config.tracePath ?? null,
        },
    };
    if (config.inputData !== undefined) manifest.inputs.inputData = config.inputData;
    if (config.modelData !== undefined) manifest.inputs.modelData = config.modelData;
    if (config.leafAnnotations && config.leafAnnotations.length > 0) {
        manifest.inputs.leafAnnotationAbsPaths = config.leafAnnotations;
    }
    if (config.leafAnnotationData && config.leafAnnotationData.length > 0) {
        manifest.inputs.leafAnnotationData = config.leafAnnotationData;
    }
    return manifest;
}

/** The mcmc option specs, re-exported so the config form can render controls without reaching into
 *  the CLI layer (it reads `kind`/`choices`/`default`/`group`/`help` off these). */
export const MCMC_OPTION_SPECS = OPTION_SPECS.filter((s) => s.command === 'mcmc');
