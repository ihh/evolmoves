/**
 * ledger-safe.ts — CLIENT-SIDE manifest-role pre-flight for ledger blocks.
 *
 * A posted manifest declares WHAT the result is, not HOW to compute it.  This module lets the CLI / web
 * client inspect a run's manifest, BEFORE burning compute posting blocks, and act on each option's role:
 *   - `binding`     — defines the sampled trajectory (model / alphabet / moves / priors / seed / iterations
 *                     / tier / dates / inputs).  Belongs in the posted manifest.
 *   - `non-binding` — does NOT affect the trajectory (output sinks, recording, display, run-control / stop,
 *                     execution / perf tuning).  Harmless noise in a posted manifest — the client warns but
 *                     still posts.
 *   - `tier-forcing`— forces a specific compute backend (`--gpu`): an unenforceable / uncheckable HOW.  It
 *                     must NOT appear in a posted manifest (the client DECLINES to post) — the backend is
 *                     already recorded in the block's platform attestation.
 *
 * A COURTESY check, NOT a server gate.  The ledger server is deliberately reproducibility-agnostic:
 * concordance (independent volunteers re-running a manifest and agreeing on the block hash) is the real
 * arbiter of a confirmed block.
 *
 * SOURCE OF TRUTH: the required `manifestRole` on every `OptionSpec` (`../options-spec`), guard-tested so a
 * newly-added option MUST be classified (`ledger-safe-classification.test.ts`).  There is no hand-maintained
 * key list here and no schema uploaded to the server — the role sets are DERIVED from the spec, so they can
 * never silently drift from the CLI surface.
 */
import { optionSpecsFor, parseOptions, type OptionSpec, type ParsedOptions } from '../options-spec';

/** The mcmc option specs (a ledger run is always a `command: 'mcmc'` manifest). */
const MCMC_SPECS: OptionSpec[] = optionSpecsFor('mcmc');
const MCMC_SPEC_BY_KEY = new Map<string, OptionSpec>(MCMC_SPECS.map((s) => [s.key, s]));

/** Every mcmc option coerced at its declared default — so the pre-flight can tell a deliberately-set
 *  value apart from the manifest builder emitting an option at its harmless default. */
const COERCED_DEFAULTS: ParsedOptions = parseOptions(
    Object.fromEntries(MCMC_SPECS.filter((s) => s.default !== undefined).map((s) => [s.key, s.default!])),
    'mcmc',
);

/** The keys of every mcmc option with the given manifest role. */
function mcmcKeysWithRole(role: OptionSpec['manifestRole']): Set<string> {
    return new Set(MCMC_SPECS.filter((s) => s.manifestRole === role).map((s) => s.key));
}

/** The keys of every mcmc option classified `binding` (defines the sampled trajectory). */
export function bindingOptionKeys(): Set<string> {
    return mcmcKeysWithRole('binding');
}
/** The keys of every mcmc option classified `non-binding` (does not affect the trajectory). */
export function nonBindingOptionKeys(): Set<string> {
    return mcmcKeysWithRole('non-binding');
}
/** The keys of every mcmc option classified `tier-forcing` (forces a compute backend). */
export function tierForcingOptionKeys(): Set<string> {
    return mcmcKeysWithRole('tier-forcing');
}

/**
 * Is `value` a deliberately-active choice for `spec` (vs absent / left at its harmless default)?
 * The manifest builder emits EVERY mcmc option (booleans as `false`, others coerced to their
 * default), so "carries an option" must mean an option the volunteer actually turned on or moved off
 * its default — otherwise every manifest would trip on `gpu: false` / `quiet: false`.
 *   - boolean → active only when `true`;
 *   - everything else → active when defined AND different from its coerced default (or no default).
 */
function isActiveValue(spec: OptionSpec, value: unknown): boolean {
    if (spec.kind === 'boolean') return value === true;
    if (value === undefined) return false;
    if (spec.default !== undefined) return value !== COERCED_DEFAULTS[spec.key];
    return true;
}

/**
 * Is the mcmc option `key` DELIBERATELY ACTIVE in a manifest, per the SAME {@link isActiveValue} notion this
 * module's pre-flight uses (boolean → only when `true`; else defined AND moved off its coerced default)?
 * Public so other ledger provenance code (e.g. active-plugin inference in `plugin-provenance.ts`) reuses the
 * ONE active-value definition rather than duplicating it.  An unknown key (not in the mcmc spec) is inactive
 * — there is no spec to judge it against.
 */
export function isOptionActive(key: string, value: unknown): boolean {
    const spec = MCMC_SPEC_BY_KEY.get(key);
    return spec ? isActiveValue(spec, value) : false;
}

export interface ManifestRoleResult {
    /** true iff the manifest carries no deliberately-active tier-forcing option (non-binding does NOT
     *  make it not-ok — non-binding fields are harmless noise, only warned about). */
    ok: boolean;
    /** Deliberately-active `tier-forcing` keys — the client DECLINES to post when this is non-empty. */
    tierForcing: string[];
    /** Deliberately-active `non-binding` keys — the client WARNS but still posts. */
    nonBinding: string[];
}

/**
 * Classify a manifest's `options` bag by manifest role.  Keys not known to the mcmc spec are ignored (they
 * cannot be classified — not our concern here).  Options at their default / inactive value never appear.
 */
export function checkLedgerSafeManifest(options: Record<string, unknown> | undefined): ManifestRoleResult {
    const tierForcing: string[] = [];
    const nonBinding: string[] = [];
    for (const [key, value] of Object.entries(options ?? {})) {
        const spec = MCMC_SPEC_BY_KEY.get(key);
        if (!spec || spec.manifestRole === 'binding') continue;   // unknown key, or belongs in the manifest
        if (!isActiveValue(spec, value)) continue;                // at default / inactive
        if (spec.manifestRole === 'tier-forcing') tierForcing.push(key);
        else nonBinding.push(key);
    }
    return { ok: tierForcing.length === 0, tierForcing, nonBinding };
}

/** The human-facing refusal naming the tier-forcing options (the client DECLINES to post when present). */
export function tierForcingWarning(tierForcing: string[]): string {
    return (
        `Refusing to post: option(s) [${tierForcing.join(', ')}] force a specific compute backend — a manifest ` +
        `declares WHAT the result is, not HOW to compute it (GPU choice is unenforceable/uncheckable, and is ` +
        `already recorded in the block's platform attestation).`
    );
}

/** The human-facing note naming the non-binding options (warned about, but the block is still posted). */
export function nonBindingWarning(nonBinding: string[]): string {
    return `Manifest contains non-binding field(s) [${nonBinding.join(', ')}] that do not affect the MCMC run.`;
}
