/**
 * ledger-safe.ts — CLIENT-SIDE reproducibility pre-flight for ledger blocks.
 *
 * A COURTESY check, NOT a server gate.  The ledger server is deliberately
 * reproducibility-agnostic: concordance (independent volunteers re-running a manifest and
 * agreeing on the block hash) is the real arbiter of a confirmed block.  This module lets the
 * CLI / web client warn a volunteer, BEFORE they burn compute posting blocks, when the run's
 * manifest carries an option that is not "ledger-safe" — a debug / diagnostic / verbosity /
 * output-formatting / ambient-execution flag that isn't part of the reproducible sampled
 * trajectory (or defines it non-reproducibly, e.g. `--gpu` / `--max-seconds`).  Blocks produced
 * under such an option can never be independently confirmed, so we decline to post them.
 *
 * SOURCE OF TRUTH: the required `ledgerSafe` boolean on every `OptionSpec` (`../options-spec`),
 * guard-tested so a newly-added option MUST be classified (`ledger-safe-classification.test.ts`).
 * There is no hand-maintained key list here and no schema uploaded to the server — the safe set is
 * DERIVED from the spec, so it can never silently drift from the CLI surface.
 */
import { optionSpecsFor, parseOptions, type OptionSpec, type ParsedOptions } from '../options-spec';

/** The mcmc option specs (a ledger run is always a `command: 'mcmc'` manifest). */
const MCMC_SPECS: OptionSpec[] = optionSpecsFor('mcmc');
const MCMC_SPEC_BY_KEY = new Map<string, OptionSpec>(MCMC_SPECS.map((s) => [s.key, s]));

/** Every mcmc option coerced at its declared default — so the pre-flight can tell a deliberately-set
 *  non-safe value apart from the manifest builder emitting an option at its harmless default. */
const COERCED_DEFAULTS: ParsedOptions = parseOptions(
    Object.fromEntries(MCMC_SPECS.filter((s) => s.default !== undefined).map((s) => [s.key, s.default!])),
    'mcmc',
);

/** The keys of every mcmc option classified reproducibility-safe (`ledgerSafe: true`). */
export function ledgerSafeOptionKeys(): Set<string> {
    return new Set(MCMC_SPECS.filter((s) => s.ledgerSafe).map((s) => s.key));
}

/**
 * Is `value` a deliberately-active choice for `spec` (vs absent / left at its harmless default)?
 * The manifest builder emits EVERY mcmc option (booleans as `false`, others coerced to their
 * default), so "carries a non-safe option" must mean an option the volunteer actually turned on or
 * moved off its default — otherwise every manifest would trip on `gpu: false` / `quiet: false`.
 *   - boolean → active only when `true`;
 *   - everything else → active when defined AND different from its coerced default (or no default).
 */
function isActiveValue(spec: OptionSpec, value: unknown): boolean {
    if (spec.kind === 'boolean') return value === true;
    if (value === undefined) return false;
    if (spec.default !== undefined) return value !== COERCED_DEFAULTS[spec.key];
    return true;
}

export interface LedgerSafeResult {
    /** true iff the manifest carries no deliberately-active non-ledger-safe option. */
    ok: boolean;
    /** The offending option keys (deliberately-active AND `ledgerSafe: false`), for the warning. */
    offending: string[];
}

/**
 * Check a manifest's `options` bag for deliberately-active non-ledger-safe flags.  Keys not known to
 * the mcmc spec are ignored (they cannot be classified — not our concern here).  Options at their
 * default / inactive value never offend.
 */
export function checkLedgerSafeManifest(options: Record<string, unknown> | undefined): LedgerSafeResult {
    const offending: string[] = [];
    for (const [key, value] of Object.entries(options ?? {})) {
        const spec = MCMC_SPEC_BY_KEY.get(key);
        if (!spec || spec.ledgerSafe) continue;         // unknown key, or classified safe
        if (isActiveValue(spec, value)) offending.push(key);
    }
    return { ok: offending.length === 0, offending };
}

/** The human-facing warning naming the offending options (used by the client's post pre-flight). */
export function ledgerSafeWarning(offending: string[]): string {
    return (
        `Refusing to post to the ledger: manifest option(s) ${offending.join(', ')} are not ledger-safe — ` +
        `your blocks can't be reproducibly confirmed (they are debug / diagnostic / non-reproducible flags ` +
        `that don't define the sampled trajectory). Re-run with a bit-reproducible configuration (wasm-f64, ` +
        `no debug/diagnostic flags) to contribute confirmable work.`
    );
}
