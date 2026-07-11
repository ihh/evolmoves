/**
 * High-level MODEL structure selectors (CLI reframe, task #18).
 *
 * `--subst-model <name>` and `--indel-model <name>` are ERGONOMIC FRONT-DOORS: a single
 * name maps to the right factor plugin + defaults, so a user does not have to know the
 * individual `--gtr` / `--sample-cat` / `--mixfrag` / `--electric-monk` flags.  They set the
 * underlying option flags as DEFAULTS — an explicit flag always wins (composes, never
 * clobbers) — so the actual run behaviour for any given set of explicit flags is unchanged.
 *
 * This module is PLATFORM-AGNOSTIC and browser-safe: it imports only the (pure) proposal-model
 * registry.  The translation is applied by {@link applyModelSelectors}, which is idempotent
 * (re-running on already-translated options is a no-op) so it is safe to call on both the
 * fresh-parse and the `launch`-replay paths.
 *
 * Two name classes for `--subst-model`:
 *   - FIXED built-in matrices (jc69/k80/hky85/f81/lg/wag/jtt/dayhoff/gy94/…): pass through to
 *     the modelless base-matrix builder (`buildModellessParams`) — the historical `--subst-model`
 *     meaning, unchanged.  These hold the substitution parameters constant.
 *   - STRUCTURE families (gtr/cat/cat-gtr/cmixture/mutsel/m0/raser/fubar): enable the matching
 *     substitution-factor plugin (`--gtr`, `--sample-cat`, …), which SAMPLES that model.  The
 *     base matrix is then auto-picked (or taken from `-m`), so `--subst-model` is cleared.
 */

import { proposalModelByName } from './proposal-models';

/** A resolved `--subst-model` selection. */
export interface SubstModelResolution {
    /** Option flags to enable (as defaults) — set for the STRUCTURE families; absent for a fixed matrix. */
    optsFlags?: Record<string, unknown>;
    /** Canonical fixed built-in matrix name to hand to the modelless base builder, or `undefined`
     *  (a structure family: the base matrix is auto-picked / taken from `-m`). */
    baseModel?: string;
}

/** A resolved `--indel-model` selection. */
export interface IndelModelResolution {
    optsFlags: Record<string, unknown>;
}

/** STRUCTURE-family `--subst-model` names → the option flags that select the plugin.  A family
 *  name takes priority over a same-named fixed matrix (so `--subst-model gtr` SAMPLES GTR — it
 *  equals `--gtr` — rather than picking the fixed 'gtr' warm-init matrix). */
const SUBST_FAMILY_SELECTORS: Record<string, Record<string, unknown>> = {
    gtr: { gtr: true },
    cat: { sampleCat: true },
    'cat-gtr': { sampleCat: true, catGtr: true },
    catgtr: { sampleCat: true, catGtr: true },
    cmixture: { sampleCmixture: true },
    'c-mixture': { sampleCmixture: true },
    mutsel: { sampleMutsel: true },
    fmutsel: { sampleMutsel: true },
    m0: { sampleGyOmega: true },
    'gy-omega': { sampleGyOmega: true },
    kaks: { sampleGyOmega: true },
    raser: { sampleRaser: true },
    covarion: { sampleRaser: true },
    fubar: { sampleSiteOmega: true },
    'site-omega': { sampleSiteOmega: true },
};

/** Common aliases → the canonical fixed built-in matrix name in the proposal-model registry. */
const SUBST_FIXED_ALIASES: Record<string, string> = {
    jc: 'jc69',
    k2p: 'k80',
    hky: 'hky85',
    lg08: 'lg',
    gy: 'gy94',
};

/** STRUCTURE-family / preset `--indel-model` names → the option flags that select the indel model. */
const INDEL_MODEL_SELECTORS: Record<string, Record<string, unknown>> = {
    tkf92: {},           // the default TKF92 indel model (nothing to enable)
    tkf: {},
    mixfrag: { mixfrag: true },
    'sample-mixfrag': { sampleMixfrag: true },
    off: { electricMonk: true },
    none: { electricMonk: true },
    'electric-monk': { electricMonk: true },
    electricmonk: { electricMonk: true },
    beast: { electricMonk: true },
};

/** The names a user may pass, for error messages / documentation. */
export function knownSubstModelSelectors(): string[] {
    const fixed = ['jc69', 'k80', 'hky85', 'f81', 'gtr', 'gy94', 'lg', 'wag', 'jtt', 'dayhoff', 'mtrev', 'hivb'];
    return [...new Set([...Object.keys(SUBST_FAMILY_SELECTORS), ...fixed])].sort();
}
export function knownIndelModelSelectors(): string[] {
    return Object.keys(INDEL_MODEL_SELECTORS);
}

/** Resolve a `--subst-model <name>` value.  Throws on an unknown name. */
export function resolveSubstModelSelector(name: string): SubstModelResolution {
    const key = name.trim().toLowerCase();
    if (key in SUBST_FAMILY_SELECTORS) return { optsFlags: SUBST_FAMILY_SELECTORS[key], baseModel: undefined };
    const canonical = SUBST_FIXED_ALIASES[key] ?? key;
    if (proposalModelByName(canonical)) return { baseModel: canonical };
    throw new Error(
        `--subst-model '${name}' is not a known model. Structure families: ${Object.keys(SUBST_FAMILY_SELECTORS).sort().join(', ')}. `
        + `Fixed built-in matrices: jc69, k80, hky85, f81, gy94, lg, wag, jtt, dayhoff, mtrev, hivb (+ aliases jc/k2p/hky/lg08/gy).`);
}

/** Resolve an `--indel-model <name>` value.  Throws on an unknown name. */
export function resolveIndelModelSelector(name: string): IndelModelResolution {
    const key = name.trim().toLowerCase();
    if (key in INDEL_MODEL_SELECTORS) return { optsFlags: INDEL_MODEL_SELECTORS[key] };
    throw new Error(`--indel-model '${name}' is not a known indel model. Choices: ${knownIndelModelSelectors().join(', ')}.`);
}

/**
 * Translate the high-level `--subst-model` / `--indel-model` selectors on a raw commander
 * option bag into the concrete plugin flags, IN PLACE.  Structure-family flags are set only
 * where the target flag is not already truthy, so an explicit `--gtr` / `--mixfrag` / …
 * always wins.  A consumed selector is rewritten to its canonical form (a fixed base-matrix
 * name for `--subst-model`, or cleared) so the call is idempotent.  Throws on an unknown name.
 */
export function applyModelSelectors(opts: Record<string, unknown>): void {
    if (typeof opts.substModel === 'string' && opts.substModel.length > 0) {
        const r = resolveSubstModelSelector(opts.substModel);
        if (r.optsFlags) for (const [k, v] of Object.entries(r.optsFlags)) if (!opts[k]) opts[k] = v;
        opts.substModel = r.baseModel;   // fixed → canonical name; family → undefined (auto-pick base)
    }
    if (typeof opts.indelModel === 'string' && opts.indelModel.length > 0) {
        const r = resolveIndelModelSelector(opts.indelModel);
        for (const [k, v] of Object.entries(r.optsFlags)) if (!opts[k]) opts[k] = v;
        opts.indelModel = undefined;     // consumed
    }
}
